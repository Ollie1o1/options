"""Registered test results for the desk's playbooks (`configs/crypto_evidence.json`).

The scoreboard lives in `data/crypto_market.db`, which is not in git. On a machine that has not run the study, a
playbook that failed its test would look merely untested. These rows carry each published result with the code, so a
failed rule is blocked everywhere. A scoreboard row in the local database wins when there is one.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.crypto_desk.db import DEFAULT_MARKET_DB_PATH, latest_validation_scoreboard
from src.paths import repo_path

DEFAULT_EVIDENCE_PATH = "configs/crypto_evidence.json"
_FIELDS = (
    "strategy_id", "run_ts", "universe_size", "horizon", "oos_windows", "oos_passing", "net_sharpe", "gross_sharpe",
    "max_drawdown_pct", "win_rate", "avg_net_bps", "status", "notes",
)


def registered_rows(path: str = DEFAULT_EVIDENCE_PATH) -> List[Dict[str, Any]]:
    """Published results in scoreboard-row form. A missing or damaged file is an error, never an all-clear."""
    raw = json.loads(Path(repo_path(path)).read_text(encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    for row in raw["playbooks"]:
        out.append({**{f: row.get(f) for f in _FIELDS}, "details": {**row.get("details", {}), "source": row["source"]}})
    return out


def desk_scoreboard(
    *, db_path: str = DEFAULT_MARKET_DB_PATH, registry_path: Optional[str] = DEFAULT_EVIDENCE_PATH
) -> List[Dict[str, Any]]:
    """Latest local scoreboard, completed with the published result of every playbook it has no row for."""
    rows = latest_validation_scoreboard(db_path=db_path)
    have = {str(r["strategy_id"]) for r in rows}
    if registry_path is not None:
        rows += [r for r in registered_rows(registry_path) if r["strategy_id"] not in have]
    return sorted(rows, key=lambda r: str(r["strategy_id"]))


__all__ = ["DEFAULT_EVIDENCE_PATH", "desk_scoreboard", "registered_rows"]
