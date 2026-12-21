"""Nightly off-site copy of the records that cannot be fetched again (docs/SERVER.md).

Market data can be downloaded again or is kept by the cloud recorder; these cannot: the paper books, the forward
studies' own records, the two-week read log and the read-day log. If the server's disk failed, months of locked
forward data would go with it. Each night they are written as plain SQL text (append-only tables change by a few
lines, so git keeps every night cheaply) into a clone of the private `options-data` repository and pushed to its
`server-backup` branch, apart from the cloud recorder's commits on `main`. Nothing is read or printed but sizes.

    python -m src.server_backup --setup https://x-access-token:TOKEN@github.com/OWNER/options-data.git   # once
    python -m src.server_backup                       # the scheduled job
    python -m src.server_backup --restore FOLDER      # rebuild the files from the backup into an empty FOLDER

The token needs Contents: Read and write on `options-data` only. It is kept in the clone's .git/config, inside the
server folder that only the owner can read.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.paths import repo_path

BRANCH = "server-backup"
STORE = "data/server_backup"
MAX_BYTES = 40 * 1024 * 1024        # GitHub refuses files over 100 MB; a record this large is a sign of trouble
FILES: Tuple[str, ...] = (
    "paper_trades.db", "paper_trades_crypto.db", "paper_trades.db.calibration_marker.json", "longterm_plan.json",
    "settings.json",
    "data/crypto_paper.db", "data/selector_study.db", "data/o1_paper.db", "data/trend_paper.db",
    "data/trend_etf_paper.db",
    "data/sector_relative_forward.db", "data/lens_forward.db", "data/pick_log.db", "data/own_picks.db",
    "data/fills.db", "data/decision_journal.db", "data/thesis_forward_log.db", "data/longterm.db",
    "data/squeeze_sleeve.db", "data/predmarkets.db",
    "data/interim_looks.jsonl", "data/read_days.jsonl", "data/crypto_crowding_forward_log.jsonl",
    "data/crypto_pullback_forward_log.jsonl", "data/earnings_move_forward_log.jsonl",
    "data/news_volume_forward_log.jsonl", "data/pop_forward_log.jsonl", "data/capture_heartbeats.json",
)


def store_path(store: Optional[str] = None) -> Path:
    return Path(store or os.environ.get("OPTIONS_SERVER_BACKUP") or repo_path(STORE))


def _git(folder: Path, *args: str, timeout: float = 600.0) -> Tuple[int, str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=timeout,
                              env=env, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, type(exc).__name__
    return done.returncode, (done.stderr or done.stdout).strip()


def set_up(url: str, store: Optional[str] = None) -> str:
    """Make the backup clone: the existing `server-backup` branch if there is one, else a new empty branch."""
    folder = store_path(store)
    if (folder / ".git").exists():
        return "already set up"
    folder.mkdir(parents=True, exist_ok=True)
    for args in (("init", "-q"), ("remote", "add", "origin", url), ("config", "user.name", "options-server"),
                 ("config", "user.email", "options-server@localhost")):
        code, out = _git(folder, *args)
        if code:
            return f"failed: git {args[0]}: {out}"
    code, _ = _git(folder, "fetch", "-q", "--depth", "30", "origin", BRANCH)
    code, out = (_git(folder, "checkout", "-q", "-B", BRANCH, "FETCH_HEAD") if code == 0
                 else _git(folder, "checkout", "-q", "--orphan", BRANCH))
    return "ok" if code == 0 else f"failed: {out}"


def _dump(db: Path, target: Path) -> None:
    """A consistent copy of a live database (the backup API), written as SQL text."""
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=60.0)) as src, \
            closing(sqlite3.connect(":memory:")) as copy:
        src.backup(copy)
        tmp = target.with_name(target.name + ".tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
            for line in copy.iterdump():
                fh.write(line + "\n")
        os.replace(tmp, target)


def write_files(store: Optional[str] = None, *, root: Optional[str] = None) -> Dict[str, Any]:
    """Write every record into the clone. Returns sizes and anything skipped."""
    base = Path(root or repo_path("."))
    folder = store_path(store)
    out: Dict[str, Any] = {"written": 0, "bytes": 0, "skipped": [], "too_large": [], "failed": []}
    for rel in FILES:
        source = base / rel
        if not source.is_file():
            continue
        if source.stat().st_size > MAX_BYTES:
            out["too_large"].append(rel)
            continue
        target = folder / (rel + ".sql" if rel.endswith(".db") else rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            if rel.endswith(".db"):
                _dump(source, target)
            else:
                shutil.copyfile(source, target)
        except (OSError, sqlite3.Error) as exc:
            out["failed"].append(f"{rel}: {type(exc).__name__}")
            continue
        out["written"] += 1
        out["bytes"] += target.stat().st_size
    (folder / "MANIFEST.json").write_text(json.dumps(
        {"files": [f for f in FILES if (base / f).is_file()], "note": "restore: python -m src.server_backup --restore"},
        indent=1) + "\n", encoding="utf-8")
    return out


def run(store: Optional[str] = None, *, root: Optional[str] = None, push: bool = True) -> Dict[str, Any]:
    folder = store_path(store)
    if not (folder / ".git").exists():
        return {"status": "not_set_up"}
    out = write_files(store, root=root)
    code, msg = _git(folder, "add", "-A")
    if code:
        return {**out, "status": f"failed: git add: {msg}"}
    if _git(folder, "diff", "--cached", "--quiet")[0] == 0:
        return {**out, "status": "unchanged"}
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    code, msg = _git(folder, "commit", "-q", "-m", f"backup {stamp}")
    if code:
        return {**out, "status": f"failed: git commit: {msg}"}
    if push:
        code, msg = _git(folder, "push", "-q", "origin", f"HEAD:{BRANCH}")
        if code:
            return {**out, "status": f"failed: git push: {msg.splitlines()[-1] if msg else ''}"}
    return {**out, "status": "pushed" if push else "committed"}


def last_backup(store: Optional[str] = None) -> Optional[dt.datetime]:
    """When the last backup commit was made, or None if there is none."""
    folder = store_path(store)
    if not (folder / ".git").exists():
        return None
    code, out = _git(folder, "log", "-1", "--format=%cI", timeout=30.0)
    if code or not out:
        return None
    try:
        return dt.datetime.fromisoformat(out.strip())
    except ValueError:
        return None


def restore(dest: str, store: Optional[str] = None) -> List[str]:
    """Rebuild each backed-up file under `dest` (which must not already hold it). Returns what was written."""
    folder, base = store_path(store), Path(dest)
    made: List[str] = []
    for rel in FILES:
        saved = folder / (rel + ".sql" if rel.endswith(".db") else rel)
        if not saved.is_file():
            continue
        target = base / rel
        if target.exists():
            raise FileExistsError(f"{target} exists; restore into an empty folder")
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.endswith(".db"):
            with closing(sqlite3.connect(target)) as conn:
                conn.executescript(saved.read_text(encoding="utf-8"))
        else:
            shutil.copyfile(saved, target)
        made.append(rel)
    return made


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--setup"] and len(args) == 2:
        outcome = set_up(args[1])
        print(outcome)
        return 0 if not outcome.startswith("failed") else 1
    if args[:1] == ["--restore"] and len(args) == 2:
        print("\n".join(restore(args[1])) or "nothing to restore")
        return 0
    result: Dict[str, Any] = run()
    print(json.dumps(result))
    if result["status"] == "not_set_up":
        print("Off-site backup is not set up: python -m src.server_backup --setup URL (docs/SERVER.md)",
              file=sys.stderr)
        return 0
    return 1 if str(result["status"]).startswith("failed") or result.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
