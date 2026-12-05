"""Run a scheduled job without a console window, keeping its output in `logs/scheduled/`.

The Windows tasks used to start `python.exe`, which opens a console window, and closing that window stops the job
with 0xC000013A. That code ended the research job 40 s after the computer started on 2026-12-02 and the chain
archive 45 s into its 18:15 run on 2026-12-03. The installer now starts `pythonw.exe -m src.scheduled_run <job>`:
there is no window to close, and what the job prints (its JSON result, any traceback) goes to a dated log, which
the jobs never had.

Usage: `pythonw.exe -X utf8 -m src.scheduled_run src.research_capture [args...]`
"""
from __future__ import annotations

import datetime as dt
import runpy
import sys
import traceback
from pathlib import Path
from typing import Optional, Sequence

from src.paths import repo_path

JOBS = frozenset({"src.daily_archive", "src.research_capture", "src.cli.main", "src.crypto_desk.crowding_forward"})
LOG_DIR = "logs/scheduled"
KEEP_DAYS = 60


def _prune(folder: Path, today: dt.date) -> None:
    """Drop logs older than KEEP_DAYS; the receipts in the databases are the lasting record."""
    for old in folder.glob("*.log"):
        try:
            if (today - dt.date.fromtimestamp(old.stat().st_mtime)).days > KEEP_DAYS:
                old.unlink()
        except OSError:
            pass


def main(argv: Optional[Sequence[str]] = None, *, log_dir: Optional[str] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    module = args[0] if args else ""
    known = module in JOBS
    folder = Path(log_dir or repo_path(LOG_DIR))
    folder.mkdir(parents=True, exist_ok=True)
    today = dt.date.today()
    _prune(folder, today)
    name = module.rsplit(".", 1)[-1] if known else "unknown"
    saved_out, saved_err, saved_argv = sys.stdout, sys.stderr, sys.argv
    with open(folder / f"{name}_{today.isoformat()}.log", "a", encoding="utf-8", buffering=1) as log:
        sys.stdout = sys.stderr = log
        print(f"--- {dt.datetime.now().isoformat(timespec='seconds')} {' '.join(args) or '(no job)'}")
        code = 2
        try:
            if not known:
                print(f"{module or '(none)'} is not a scheduled job; allowed: {', '.join(sorted(JOBS))}")
            else:
                sys.argv = [module, *args[1:]]
                try:
                    runpy.run_module(module, run_name="__main__", alter_sys=True)
                    code = 0
                except SystemExit as stop:
                    code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
                except BaseException:  # the log is all a windowless run leaves behind
                    traceback.print_exc()
                    code = 1
        finally:
            print(f"--- exit {code}")
            sys.stdout, sys.stderr, sys.argv = saved_out, saved_err, saved_argv
    return code


if __name__ == "__main__":
    raise SystemExit(main())
