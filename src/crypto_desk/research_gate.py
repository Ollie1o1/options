"""Which playbooks may not be staged because their registered test is closed (configs/research_ledger.json).

The ledger decides, so a playbook that later passes a test opens up again by changing its study here and there.
Signals stay listed and the shadow book keeps logging them: running forward studies record both.
"""
from __future__ import annotations

import json
from typing import Dict, Optional

from src.paths import repo_path

LEDGER = "configs/research_ledger.json"
GATE = "RESEARCH_CLOSED"
PLAYBOOK_STUDY: Dict[str, str] = {
    "xsect_momentum": "crypto-playbooks", "funding_carry": "crypto-playbooks", "oi_washout_reversal": "crypto-playbooks",
    "neg_funding_squeeze": "crypto-playbooks", "oi_compression_squeeze": "crypto-microstructure",
    "persistent_carry": "crypto-microstructure",
}
_CLOSED = frozenset({"CLOSED", "NULL"})


def closed_playbooks(path: Optional[str] = None) -> Dict[str, str]:
    """{playbook id: study id} for every playbook whose study is closed. Empty when the ledger cannot be read."""
    try:
        with open(path or repo_path(LEDGER), encoding="utf-8") as fh:
            status = {str(s.get("id")): str(s.get("status")) for s in json.load(fh)["studies"]}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return {pb: study for pb, study in PLAYBOOK_STUDY.items() if status.get(study) in _CLOSED}


__all__ = ["GATE", "PLAYBOOK_STUDY", "closed_playbooks"]
