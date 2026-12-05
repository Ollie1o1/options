"""Whether each probability the system shows has been checked against what happened.

Read from `configs/probability_labels.json`; a label with a `ledger_id` takes its status from the research ledger at
call time, so a result changes every screen that shows the number. Unreadable files give "unchecked", never "checked".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from src.paths import repo_path

REGISTRY = "configs/probability_labels.json"
LEDGER = "configs/research_ledger.json"
WORDS = {"checked": "CHECKED", "failed": "FAILED CHECK", "unchecked": "UNCHECKED", "descriptive": "DESCRIPTIVE"}


def _read(path: str) -> Mapping[str, Any]:
    try:
        return json.loads(Path(repo_path(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _verdict(universe: str) -> Optional[str]:
    try:
        from src.odds.equity_odds import VERDICTS

        return VERDICTS.get(universe)
    except Exception:                 # noqa: BLE001
        return None


def resolve(entry: Mapping[str, Any], ledger: Mapping[str, Any]) -> Dict[str, Any]:
    """One label with its status worked out."""
    status = str(entry.get("status") or "unchecked")
    text = str(entry.get("text") or "")
    lid = entry.get("ledger_id")
    if lid:
        led = next((s.get("status") for s in ledger.get("studies", []) if s.get("id") == lid), None)
        uni = entry.get("universe")
        verdict = _verdict(str(uni)) if uni else ("PASS" if led == "VALIDATED" else "FAIL" if led == "CLOSED" else None)
        if led in ("VALIDATED", "LEAD") and verdict == "PASS":
            status, text = "checked", str(entry.get("checked_text") or text)
        elif led in ("VALIDATED", "LEAD", "CLOSED") and verdict == "FAIL":
            status, text = "failed", str(entry.get("failed_text") or text or "Failed its registered check.")
        else:
            status, text = "unchecked", "Its registered check has not been read yet."
    return {"id": entry.get("id"), "name": entry.get("name"), "where": entry.get("where"), "status": status,
            "badge": WORDS.get(status, status.upper()), "text": text, "doc": entry.get("doc")}


def all_labels() -> List[Dict[str, Any]]:
    ledger = _read(LEDGER)
    return [resolve(e, ledger) for e in _read(REGISTRY).get("labels", [])]


def label(label_id: str) -> Dict[str, Any]:
    """The label for one probability; unknown ids are unchecked."""
    for lab in all_labels():
        if lab["id"] == label_id:
            return lab
    return {"id": label_id, "name": label_id, "where": "", "status": "unchecked", "badge": WORDS["unchecked"],
            "text": "Not in the probability registry: unchecked.", "doc": None}


def footnote(label_id: str) -> str:
    """One line for a screen: the badge and the reason."""
    lab = label(label_id)
    return f"[{lab['badge']}] {lab['name']}: {lab['text']}"


__all__ = ["REGISTRY", "WORDS", "all_labels", "footnote", "label", "resolve"]
