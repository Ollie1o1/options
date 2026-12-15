"""Counts-only heartbeat receipts for sparse forward logs.

A sparse log, such as the crypto pullback study's, can go days without a new row while its recorder runs every night:
no row is also what a stalled job leaves. Each recorder run writes one receipt here, keyed by the study's id in
`configs/research_ledger.json`, so Mission Control (`src/mission_control.py`) can tell a quiet night from a gap.

A receipt holds when the recorder ran and how much it read, never what any signal went on to do: only the keys in
`FIELDS` are ever written. The file is replaced in one step so a reader never sees half of it.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from src.paths import repo_path

DEFAULT_PATH = "data/capture_heartbeats.json"
PATH_ENV = "OPTIONS_CAPTURE_HEARTBEATS"     # the test suite points this at a temporary file (tests/conftest.py)
FIELDS = ("last_run_utc", "signal_date", "scanned", "universe", "logged", "complete", "source")


def heartbeat_path(path: Optional[str] = None) -> Path:
    """Explicit path > $OPTIONS_CAPTURE_HEARTBEATS > data/capture_heartbeats.json."""
    chosen = path or os.environ.get(PATH_ENV) or DEFAULT_PATH
    return Path(chosen) if os.path.isabs(chosen) else Path(repo_path(chosen))


def load_heartbeats(path: Optional[str] = None) -> dict[str, dict[str, Any]]:
    """Every saved receipt by study id; an absent or unreadable file reads as none."""
    try:
        raw = json.loads(heartbeat_path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items() if isinstance(v, dict)}


def _when(value: Any) -> Optional[dt.datetime]:
    try:
        parsed = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write_heartbeat(study_id: str, record: Mapping[str, Any], *, path: Optional[str] = None,
                    only_if_newer: bool = False) -> Optional[dict[str, Any]]:
    """Save one study's receipt, keeping the others. Returns what was saved, or None when nothing was.

    `only_if_newer` keeps a receipt whose `last_run_utc` is later than the new one, so importing an earlier cloud
    night never hides a later run on this PC. A disk error is swallowed: a receipt must never cost the recording.
    """
    clean = {key: record[key] for key in FIELDS if key in record}
    target = heartbeat_path(path)
    saved = load_heartbeats(str(target))
    if only_if_newer:
        old, new = _when(saved.get(study_id, {}).get("last_run_utc")), _when(clean.get("last_run_utc"))
        if old is not None and (new is None or new <= old):
            return None
    saved[study_id] = clean
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        partial.write_text(json.dumps(saved, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(partial, target)
    except OSError:
        return None
    return clean
