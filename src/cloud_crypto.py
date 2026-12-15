"""The nightly crypto record from a GitHub runner, and its import on the PC.

Usage on the runner: `python -m src.cloud_crypto --store <checkout of options-data>`. It prints counts only.
Guide: docs/CLOUD_RECORDING.md. File format and sync: `src/cloud_records.py`.

Three locked forward studies need a record every UTC day, weekends included: crowding, Hyperliquid's liquidation map, and
long pullbacks. This runs the PC's own recorders soon after 00:00 UTC, as the PC task does, into one file per day:

- A coin's day the PC recorded itself is left alone.
- The map registration stores the first map per coin per UTC day, so the earlier of the two is kept.
- A pullback leg is logged once, at its earliest signal.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from src import cloud_records as cr
from src.crypto_desk import crowding_archive as ca, crowding_forward as cf, pullback_forward as pf
from src.crypto_desk.db import DEFAULT_MARKET_DB_PATH, connect as market_connect
from src.paths import repo_path

CRYPTO = "crypto"
# Crowding is measured for an origin of 00:00 UTC. Later in the day it would hold hours the origin did not know.
LAST_HOUR_UTC = 4
MIN_SCANNED = pf.MIN_SCANNED     # share of the pullback universe that must be read for the scan to count as done
PARTS = ("crowding", "maps", "pullbacks")
_LOG_KEYS = {"crowding": ("coin", "origin"), "pullbacks": ("coin", "side", "extreme_day")}

_EXTRA_TABLES = """
CREATE TABLE liq_map_snapshots (coin TEXT NOT NULL, day INTEGER NOT NULL, ts_ms INTEGER NOT NULL, payload_json TEXT NOT NULL,
                                PRIMARY KEY (coin, day));
CREATE TABLE forward_lines (log TEXT NOT NULL, line TEXT NOT NULL);
"""


@dataclass(frozen=True)
class CryptoFiles:
    """Where the recorders keep their rows."""
    crowding_db: str
    market_db: str
    crowding_log: str
    pullback_log: str

    @classmethod
    def on_this_pc(cls) -> "CryptoFiles":
        return cls(*map(repo_path, (ca.DEFAULT_DB, DEFAULT_MARKET_DB_PATH, cf.LOG, pf.LOG)))

    @classmethod
    def inside(cls, folder: cr.PathLike) -> "CryptoFiles":
        Path(folder).mkdir(parents=True, exist_ok=True)
        return cls(*(str(Path(folder) / name) for name in ("crowding.db", "market.db", "crowding.jsonl", "pullbacks.jsonl")))

    def log(self, name: str) -> Path:
        return Path({"crowding": self.crowding_log, "pullbacks": self.pullback_log}[name])


def _epoch_day(day: str) -> int:
    return (dt.date.fromisoformat(day) - dt.date(1970, 1, 1)).days


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] if path.exists() else []


def _night_schema(path: str) -> None:
    ca.ensure_db(path)
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(_EXTRA_TABLES)


def save_crypto_day(files: CryptoFiles, day: str, store: cr.PathLike) -> Path:
    """One UTC day: its snapshots and maps, the prices fetched with them, and the study rows logged that day."""
    signal_date = (dt.date.fromisoformat(day) - dt.timedelta(days=1)).isoformat()     # the pullback scan reads the day before

    def add(conn: sqlite3.Connection) -> None:
        with market_connect(files.market_db) as market:
            maps = market.execute("SELECT coin, day, ts_ms, payload_json FROM liq_map_snapshots WHERE day=?", (_epoch_day(day),))
            conn.executemany("INSERT INTO liq_map_snapshots VALUES (?,?,?,?)", [tuple(row) for row in maps])
        for name, field, wanted in (("crowding", "origin", day), ("pullbacks", "signal_date", signal_date)):
            conn.executemany("INSERT INTO forward_lines VALUES (?,?)",
                             [(name, line) for line in _lines(files.log(name)) if json.loads(line).get(field) == wanted])

    return cr.write_night(cr.night_file(store, CRYPTO, day), files.crowding_db, _night_schema, {
        "crypto_daily_snapshot": ("snap_date=?", (day,)), "etf_daily_flow": ("fetched_at>=?", (day,)),
        "equity_macro_daily": ("fetched_at>=?", (day,))}, extra=add)


def _merge_log(path: Path, name: str, incoming: Iterable[str]) -> int:
    """Add the rows this log lacks. A pullback leg already logged later than `incoming` moves to the earlier signal."""
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row.get(field) for field in _LOG_KEYS[name])

    current = _lines(path)
    at = {key(json.loads(line)): i for i, line in enumerate(current)}
    new: list[str] = []
    replaced = 0
    for line in incoming:
        row = json.loads(line)
        place = at.get(key(row))
        if place is None:
            at[key(row)] = len(current) + len(new)
            new.append(line)
        elif name == "pullbacks" and place < len(current) and row["signal_day"] < json.loads(current[place])["signal_day"]:
            current[place] = line
            replaced += 1
    path.parent.mkdir(parents=True, exist_ok=True)
    if replaced:
        partial = path.with_name(path.name + ".tmp")
        partial.write_text("".join(f"{line}\n" for line in [*current, *new]), encoding="utf-8")
        os.replace(partial, path)
    elif new:
        with path.open("a", encoding="utf-8") as fh:
            fh.writelines(f"{line}\n" for line in new)
    return len(new) + replaced


def merge_crypto_day(conn: sqlite3.Connection, files: CryptoFiles) -> dict[str, int]:
    """Copy the night attached to `conn` (the crowding archive) into the files of this machine."""
    snapshots = cr.copy_rows(conn, "crypto_daily_snapshot", source="night")
    cr.copy_rows(conn, "etf_daily_flow", source="night")
    cr.copy_rows(conn, "equity_macro_daily", source="night")
    maps = [tuple(row) for row in conn.execute("SELECT coin, day, ts_ms, payload_json FROM night.liq_map_snapshots")]
    with market_connect(files.market_db) as market:
        before = market.total_changes
        market.executemany(
            "INSERT INTO liq_map_snapshots (coin, day, ts_ms, payload_json) VALUES (?,?,?,?) ON CONFLICT(coin, day) DO UPDATE "
            "SET ts_ms=excluded.ts_ms, payload_json=excluded.payload_json WHERE excluded.ts_ms < liq_map_snapshots.ts_ms", maps)
        stored = market.total_changes - before
    logged = sum(_merge_log(files.log(name), name, [line for line, in conn.execute(
        "SELECT line FROM night.forward_lines WHERE log=? ORDER BY rowid", (name,))]) for name in _LOG_KEYS)
    return {"snapshots": snapshots, "maps": stored, "log_rows": logged}


def import_crypto(store: cr.PathLike, files: Optional[CryptoFiles] = None, *,
                  heartbeats: Optional[str] = None) -> dict[str, Any]:
    """Merge the saved nights, then carry the last night's pullback scan over as this PC's heartbeat.

    A night without signals adds no log row, so the heartbeat is what shows the scan ran. It goes to `heartbeats`
    when given, else to the default file when importing into this PC's own files (`files` left out).
    """
    target = files or CryptoFiles.on_this_pc()
    out = cr.import_nights(store, CRYPTO, target.crowding_db, ca.ensure_db,
                           lambda conn, _day: merge_crypto_day(conn, target), ("snapshots", "maps", "log_rows"))
    if heartbeats is not None or files is None:
        carry_pullback_heartbeat(store, heartbeats)
    return out


def carry_pullback_heartbeat(store: cr.PathLike, path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """The cloud runner's last pullback scan as a heartbeat. Counts only; a later run on this PC is never replaced."""
    from src.capture_heartbeats import write_heartbeat

    night = cr.crypto_status(store) or {}
    part, at, day = night.get("pullbacks"), night.get("recorded_at"), night.get("day")
    if part not in ("complete", "partial") or not at or not day:
        return None
    raw = night.get("pullback_scan")
    scan: dict[str, Any] = raw if isinstance(raw, dict) else {}
    counts = {key: int(scan[key]) for key in ("scanned", "universe", "logged")
              if isinstance(scan.get(key), int) and not isinstance(scan.get(key), bool)}
    try:
        signal_date = (dt.date.fromisoformat(str(day)) - dt.timedelta(days=1)).isoformat()
    except ValueError:
        return None
    return write_heartbeat(pf.STUDY_ID, {"last_run_utc": str(at), "signal_date": signal_date, **counts,
                                         "complete": part == "complete", "source": "cloud"}, path=path, only_if_newer=True)


# ---- the night job ----------------------------------------------------------------------------------------------

def _done(files: CryptoFiles, day: str) -> dict[str, bool]:
    with closing(sqlite3.connect(files.crowding_db)) as conn:
        snapshots = conn.execute("SELECT COUNT(*) FROM crypto_daily_snapshot WHERE snap_date=?", (day,)).fetchone()[0]
    logged = sum(json.loads(line)["origin"] == day for line in _lines(files.log("crowding")))
    with market_connect(files.market_db) as market:
        maps = market.execute("SELECT COUNT(*) FROM liq_map_snapshots WHERE day=?", (_epoch_day(day),)).fetchone()[0]
    return {"crowding": min(snapshots, logged) >= len(ca.COINS), "maps": maps >= len(ca.COINS)}


def record(store: cr.PathLike, *, clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc),
           crowd: Callable[..., Any] = cf.record, levels: Callable[..., Any] = cf.record_levels,
           pullbacks: Callable[..., Any] = pf.record) -> dict[str, Any]:
    """Record whatever this UTC day still lacks. The parts are independent: one that breaks never costs the others."""
    now = clock().astimezone(dt.timezone.utc)
    if now.hour >= LAST_HOUR_UTC:
        return {"status": "outside_window", "day": None}
    folder, today, day = Path(store), now.date(), now.date().isoformat()
    saved = cr.crypto_status(folder) or {}
    night: dict[str, Any] = saved if saved.get("day") == day else {"day": day}
    todo = [part for part in PARTS if night.get(part) != "complete"]
    if not todo:
        return {**night, "status": "already_recorded"}
    errors: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as temp:
        files = CryptoFiles.inside(temp)
        ca.ensure_db(files.crowding_db)
        for _, path in cr.night_files(folder, CRYPTO):
            with cr.merging(files.crowding_db, path) as conn:
                merge_crypto_day(conn, files)
        jobs: dict[str, Callable[[], Any]] = {
            "crowding": lambda: crowd(today, archive_db=files.crowding_db, log_path=files.crowding_log),
            "maps": lambda: levels(market_db=files.market_db),
            "pullbacks": lambda: pullbacks(today, log_path=files.pullback_log)}
        scan: dict[str, Any] = {}
        for part in todo:
            try:
                out = jobs[part]()
            except Exception as exc:
                errors[part] = type(exc).__name__
                continue
            if part == "pullbacks":
                scan = out
        done = _done(files, day)
        if "pullbacks" in todo:
            done["pullbacks"] = bool(scan.get("universe")) and scan["scanned"] >= MIN_SCANNED * scan["universe"]
            if scan:
                night["pullback_scan"] = {key: int(scan[key]) for key in ("scanned", "universe", "logged")
                                          if isinstance(scan.get(key), int) and not isinstance(scan.get(key), bool)}
        night.update({part: "complete" if done[part] else "partial" for part in todo})
        save_crypto_day(files, day, folder)
    night["recorded_at"] = clock().astimezone(dt.timezone.utc).isoformat(timespec="seconds")
    cr.write_status(folder, cr.CRYPTO_STATUS_FILE, night)
    return {**night, "status": "recorded", **({"errors": errors} if errors else {})}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, help="Checkout of the private options-data repository")
    result = record(parser.parse_args(argv).store)
    print(json.dumps(result))
    return int(result["status"] == "recorded" and any(result.get(part) != "complete" for part in PARTS))


if __name__ == "__main__":
    raise SystemExit(main())
