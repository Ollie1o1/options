"""Nights recorded by the cloud job (`src/cloud_recorder.py`) and how they reach this PC.

The PC cannot be on every evening, and no free source serves yesterday's option quotes or analyst estimates. A job in
the private repository `options-data` records them each night, one compressed (xz) SQLite file per night and dataset with the
same tables as the local databases. The PC keeps a clone in `data/cloud_records/` and copies in what it lacks.

A symbol's night is one unit: snapshots, follow-ups, quote times and the earnings date come from one capture. A symbol
the PC captured itself that evening is left alone, so two capture times never mix. Everything here is idempotent.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Union
from zoneinfo import ZoneInfo

from src import chain_archive, estimates_archive
from src.paths import repo_path

try:
    import fcntl
except ImportError:      # Windows
    fcntl = None  # type: ignore[assignment]
    import msvcrt

PathLike = Union[str, Path]
CHAINS, ESTIMATES = "chains", "estimates"
STATUS_FILE = "state/last_night.json"
CRYPTO_STATUS_FILE = "state/last_crypto_night.json"
KNOWN_ACTIONS = "state/known_actions.db.xz"
NOTE = "recorded in the cloud"

_CHAIN_TABLES = {"chain_snapshots": "snap_date", "chain_followups": "snap_date", "archive_attempts": "snap_date",
                 "archive_earnings": "snap_date", "archive_quote_times": "snap_date", "archive_runs": "session"}


def default_store() -> Path:
    # OPTIONS_CLOUD_RECORDS keeps the test suite off the real clone (tests/conftest.py).
    return Path(os.environ.get("OPTIONS_CLOUD_RECORDS") or repo_path("data/cloud_records"))


# ---- files ------------------------------------------------------------------------------------------------------

@contextmanager
def _unpacked(path: PathLike) -> Iterator[str]:
    with tempfile.TemporaryDirectory() as folder:
        plain = os.path.join(folder, "night.db")
        with lzma.open(path, "rb") as packed, open(plain, "wb") as out:
            shutil.copyfileobj(packed, out)
        yield plain


@contextmanager
def opened(path: PathLike) -> Iterator[sqlite3.Connection]:
    """A saved night as a database connection."""
    with _unpacked(path) as plain, closing(sqlite3.connect(plain)) as conn:
        yield conn


def _columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> list[str]:
    return [str(row[1]) for row in conn.execute(f"PRAGMA {schema}.table_info({table})")]


def copy_rows(conn: sqlite3.Connection, table: str, *, source: str, verb: str = "INSERT OR IGNORE", where: str = "1",
          args: tuple = (), tail: str = "") -> int:
    """Copy rows of one table between attached databases by column name. Row ids are never carried over."""
    theirs = set(_columns(conn, table, source))
    names = ",".join(c for c in _columns(conn, table) if c in theirs and c != "id")
    before = conn.total_changes
    conn.execute(f"{verb} INTO main.{table} ({names}) SELECT {names} FROM {source}.{table} WHERE {where} {tail}", args)
    return conn.total_changes - before


def write_night(target: Path, source: PathLike, schema: Callable[[str], Any], picks: dict[str, tuple[str, tuple]],
                extra: Optional[Callable[[sqlite3.Connection], None]] = None) -> Path:
    """Write the picked rows of `source`, and what `extra` adds, as one compressed database, replacing `target` in one step."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        plain = os.path.join(folder, "night.db")
        schema(plain)
        with closing(sqlite3.connect(plain)) as conn:
            conn.execute("ATTACH DATABASE ? AS src", (str(source),))
            for table, (where, args) in picks.items():
                copy_rows(conn, table, source="src", where=where, args=args)
            if extra is not None:
                extra(conn)
            conn.commit()
        partial = target.with_name(target.name + ".tmp")
        with open(plain, "rb") as raw, lzma.open(partial, "wb") as packed:
            shutil.copyfileobj(raw, packed)
    os.replace(partial, target)
    return target


def night_files(store: PathLike, dataset: str) -> list[tuple[str, Path]]:
    """(day, file) of every saved night of one dataset, oldest first."""
    return sorted((path.name[:10], path) for path in (Path(store) / dataset).glob("????-??-??.db.xz"))


def night_file(store: PathLike, dataset: str, day: str) -> Path:
    return Path(store) / dataset / f"{day}.db.xz"


def save_chain_day(db_path: PathLike, day: str, store: PathLike) -> Path:
    return write_night(night_file(store, CHAINS, day), db_path, chain_archive.ensure_db,
                        {table: (f"{key}=?", (day,)) for table, key in _CHAIN_TABLES.items()})


def estimates_schema(path: str) -> None:
    estimates_archive.connect(path).close()


def save_estimates_day(db_path: PathLike, day: str, store: PathLike) -> Path:
    """The day's estimates, and only the analyst actions first seen that day."""
    midnight = dt.datetime.fromisoformat(day).replace(tzinfo=ZoneInfo("America/New_York"))
    return write_night(night_file(store, ESTIMATES, day), db_path, estimates_schema, {
        "estimate_snapshots": ("snap_date=?", (day,)),
        "analyst_actions": ("first_seen>=?", (midnight.astimezone(dt.timezone.utc).isoformat(),))})


def save_known_actions(db_path: PathLike, store: PathLike) -> Path:
    """Every analyst action this PC has seen, so the cloud does not stamp old ones as new."""
    return write_night(Path(store) / KNOWN_ACTIONS, db_path, estimates_schema, {"analyst_actions": ("1", ())})


# ---- merging ----------------------------------------------------------------------------------------------------

@contextmanager
def merging(db_path: PathLike, night: PathLike) -> Iterator[sqlite3.Connection]:
    """`night` attached to `db_path` inside one transaction: a night is copied whole or not at all."""
    with _unpacked(night) as plain, closing(sqlite3.connect(str(db_path), timeout=60.0, isolation_level=None)) as conn:
        conn.execute("ATTACH DATABASE ? AS night", (plain,))
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.execute("DETACH DATABASE night")


def merge_chain_day(conn: sqlite3.Connection, day: str, *, note: str = "") -> dict[str, int]:
    """Copy the attached night for each symbol this database lacks or already took from the same capture.

    Quotes this PC stored while the market was open are replaced: the night holds that day's closing quotes.
    """
    in_night = {s for s, in conn.execute("SELECT DISTINCT symbol FROM night.chain_snapshots WHERE snap_date=?", (day,))}
    for symbol in sorted(chain_archive.daytime_symbols(conn, day) & in_night):
        chain_archive.drop_daytime_quotes(conn, day, symbol)
    stamps = "SELECT symbol, MIN(snapshot_ts) AS stamp FROM {}.chain_snapshots WHERE snap_date=:day GROUP BY symbol"
    taken = conn.execute(f"SELECT n.symbol, h.symbol IS NULL FROM ({stamps.format('night')}) n LEFT JOIN "
                         f"({stamps.format('main')}) h ON h.symbol=n.symbol WHERE h.symbol IS NULL OR h.stamp IS n.stamp",
                         {"day": day}).fetchall()
    new = sum(is_new for _, is_new in taken)
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS taken (symbol TEXT PRIMARY KEY)")
    conn.execute("DELETE FROM temp.taken")
    conn.executemany("INSERT INTO temp.taken VALUES (?)", [(symbol,) for symbol, _ in taken])
    ours = "snap_date=? AND symbol IN (SELECT symbol FROM temp.taken)"
    rows = copy_rows(conn, "chain_snapshots", source="night", where=ours, args=(day,))
    followups = copy_rows(conn, "chain_followups", source="night", where=ours, args=(day,))
    copy_rows(conn, "archive_earnings", source="night", where=ours, args=(day,))
    copy_rows(conn, "archive_attempts", source="night", where=ours, args=(day,), verb="INSERT OR REPLACE")
    copy_rows(conn, "archive_attempts", source="night", where="snap_date=?", args=(day,))
    copy_rows(conn, "archive_quote_times", source="night", args=(day,), where=(
        "snap_date=? AND contract IN (SELECT contract FROM night.chain_snapshots WHERE symbol IN (SELECT symbol FROM temp.taken) "
        "UNION SELECT contract FROM night.chain_followups WHERE symbol IN (SELECT symbol FROM temp.taken))"))
    last = conn.execute("SELECT status FROM main.archive_runs WHERE session=? ORDER BY id DESC LIMIT 1", (day,)).fetchone()
    if new and (last is None or last[0] != "complete"):
        copy_rows(conn, "archive_runs", source="night", where="id=(SELECT MAX(id) FROM night.archive_runs WHERE session=?)", args=(day,))
        if note:
            conn.execute("UPDATE main.archive_runs SET detail=? || COALESCE('; ' || NULLIF(detail, ''), '') "
                         "WHERE id=(SELECT MAX(id) FROM main.archive_runs WHERE session=?)", (note, day))
    return {"symbols": new, "rows": rows, "followups": followups}


def merge_estimates(conn: sqlite3.Connection, *, snapshots: bool = True) -> dict[str, int]:
    """Copy the attached estimates where this database has none, and keep the earliest time each action was seen."""
    symbols = rows = 0
    if snapshots:
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS wanted (snap_date TEXT, symbol TEXT)")
        conn.execute("DELETE FROM temp.wanted")
        symbols = conn.execute(
            "INSERT INTO temp.wanted SELECT DISTINCT n.snap_date, n.symbol FROM night.estimate_snapshots n WHERE NOT EXISTS "
            "(SELECT 1 FROM main.estimate_snapshots h WHERE h.snap_date=n.snap_date AND h.symbol=n.symbol)").rowcount
        rows = copy_rows(conn, "estimate_snapshots", source="night",
                     where="(snap_date, symbol) IN (SELECT snap_date, symbol FROM temp.wanted)")
    actions = copy_rows(conn, "analyst_actions", source="night", verb="INSERT", tail=(
        "ON CONFLICT(symbol, grade_date, firm, action) DO UPDATE SET first_seen=excluded.first_seen "
        "WHERE excluded.first_seen < first_seen"))
    return {"symbols": symbols, "rows": rows, "actions": actions}


def merge_estimates_file(source: PathLike, db_path: PathLike = estimates_archive.DEFAULT_DB) -> dict[str, int]:
    """Merge another machine's whole estimates archive (a plain SQLite file) into `db_path`, in one transaction.

    Moving to the server (docs/SERVER.md): each machine archived snapshots on days the other did not, and the
    revisions read needs four snapshots 21 days apart, so the copies are merged rather than one replacing the other.
    """
    estimates_schema(str(db_path))
    with closing(sqlite3.connect(str(db_path), timeout=60.0, isolation_level=None)) as conn:
        conn.execute("ATTACH DATABASE ? AS night", (str(source),))           # read only: nothing writes to it
        conn.execute("BEGIN IMMEDIATE")
        try:
            counts = merge_estimates(conn)
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.execute("DETACH DATABASE night")
    return counts


# ---- import on the PC -------------------------------------------------------------------------------------------

def import_nights(store: PathLike, dataset: str, db_path: PathLike, schema: Callable[[str], Any],
            merge: Callable[[sqlite3.Connection, str], dict[str, int]], keys: tuple[str, ...]) -> dict[str, Any]:
    """Merge every saved night not merged before. A night that cannot be read is reported and tried again next time."""
    out: dict[str, Any] = {"files": 0, **dict.fromkeys(keys, 0)}
    failed: list[str] = []
    files = night_files(store, dataset)
    if not files:
        return out
    schema(str(db_path))
    with closing(sqlite3.connect(str(db_path), timeout=60.0)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS cloud_imports (name TEXT PRIMARY KEY, digest TEXT NOT NULL, imported_at TEXT NOT NULL)")
        seen = dict(conn.execute("SELECT name, digest FROM cloud_imports").fetchall())
    for day, path in files:
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if seen.get(path.name) == digest:
                continue
            with merging(db_path, path) as conn:
                counts = merge(conn, day)
                conn.execute("INSERT OR REPLACE INTO main.cloud_imports VALUES (?,?,?)",
                             (path.name, digest, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")))
        except (OSError, EOFError, lzma.LZMAError, sqlite3.Error):
            failed.append(day)
            continue
        out["files"] += 1
        for key in keys:
            out[key] += counts[key]
    if failed:
        out["failed"] = failed
    return out


def import_chains(store: PathLike, db_path: PathLike = chain_archive.DEFAULT_DB) -> dict[str, Any]:
    return import_nights(store, CHAINS, db_path, chain_archive.ensure_db,
                   lambda conn, day: merge_chain_day(conn, day, note=NOTE), ("symbols", "rows", "followups"))


def import_estimates(store: PathLike, db_path: PathLike = estimates_archive.DEFAULT_DB) -> dict[str, Any]:
    return import_nights(store, ESTIMATES, db_path, estimates_schema,
                   lambda conn, _day: merge_estimates(conn), ("symbols", "rows", "actions"))


def _git(*args: str, timeout: float = 120.0) -> tuple[int, str]:
    """Run git without a console window and without ever asking for a password."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}
    try:
        done = subprocess.run(["git", *args], capture_output=True, text=True, timeout=timeout, env=env, stdin=subprocess.DEVNULL,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, type(exc).__name__
    return done.returncode, (done.stderr or done.stdout).strip()


def _outcome(code: int, text: str) -> str:
    return "ok" if code == 0 else f"failed: {text.splitlines()[-1] if text else 'git gave no reason'}"


def set_up(url: str, store: Optional[PathLike] = None) -> str:
    """Clone the private repository once. Until then this PC never looks for cloud records."""
    target = Path(store or default_store())
    if (target / ".git").exists():
        return "already_set_up"
    target.parent.mkdir(parents=True, exist_ok=True)
    return _outcome(*_git("clone", "--quiet", url, str(target), timeout=600.0))


SYNC_WAIT = 900.0      # seconds a job waits for another job's download and import to finish


@contextmanager
def _one_at_a_time(folder: Path, *, wait: float = SYNC_WAIT, poll: float = 0.1) -> Iterator[bool]:
    """One download and import at a time. Yields False if another job still holds it after `wait` seconds.

    On 2026-12-15 at 21:02 three scheduled jobs started in the same second and two pulled at once; one failed with
    "cannot lock ref". The OS releases the lock if a job dies, so a crash never leaves it held.
    """
    deadline = time.monotonic() + wait
    with open(folder / ".git" / "options-sync.lock", "a+b") as handle:
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(poll)
        try:
            yield True
        finally:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_UN)
            else:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def sync_and_import(store: Optional[PathLike] = None, *, chain_db: PathLike = chain_archive.DEFAULT_DB,
                    estimates_db: PathLike = estimates_archive.DEFAULT_DB, crypto_files: Any = None,
                    wait: float = SYNC_WAIT) -> dict[str, Any]:
    """Download new nights and copy them in. Without a network, what was downloaded before is still imported."""
    folder = Path(store or default_store())
    if not (folder / ".git").exists():
        return {"sync": "not_set_up"}
    with _one_at_a_time(folder, wait=wait) as mine:
        if not mine:      # its files may be half pulled; the next start, job or `opt lab cloud-sync` imports them
            return {"sync": "skipped: another job was still importing"}
        sync = _outcome(*_git("-C", str(folder), "pull", "--ff-only", "--quiet"))
        from src.cloud_crypto import import_crypto      # it builds on this module

        return {"sync": sync, "chains": import_chains(folder, chain_db),
                "estimates": import_estimates(folder, estimates_db), "crypto": import_crypto(folder, crypto_files)}


def sync_in_background(run_async: Optional[Callable[[Callable[[], None]], Any]] = None) -> bool:
    """Import new nights without holding up the app. False when this PC has no cloud records."""
    if not (default_store() / ".git").exists():
        return False

    def work() -> None:
        try:
            from src.web_pace import ensure_loaded

            ensure_loaded()        # the pages load the same code; doing it from two threads can fail
            sync_and_import()
        except Exception:      # the next start, the evening job or `opt lab cloud-sync` tries again
            pass

    (run_async or (lambda fn: threading.Thread(target=fn, daemon=True, name="cloud-records").start()))(work)
    return True


def _status(store: Optional[PathLike], name: str) -> Optional[dict[str, Any]]:
    try:
        status = json.loads((Path(store or default_store()) / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return status if isinstance(status, dict) else None


def store_status(store: Optional[PathLike] = None) -> Optional[dict[str, Any]]:
    """What the cloud job last reported, or None when this PC has no cloud records."""
    return _status(store, STATUS_FILE)


def crypto_status(store: Optional[PathLike] = None) -> Optional[dict[str, Any]]:
    """The same for the nightly crypto job."""
    return _status(store, CRYPTO_STATUS_FILE)


def write_status(store: PathLike, name: str, value: Any) -> None:
    path = Path(store) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
