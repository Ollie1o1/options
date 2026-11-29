"""The research ledger must register every study document and stay in sync with its page."""
import json
import math
from pathlib import Path

import pytest

from scripts.research_ledger import LEDGER, OUTPUT, ORDER, Z_80, Z_95, min_detectable_effect, render
from src.paths import repo_path

DOCS = Path(repo_path("docs"))


def _ledger():
    return json.loads(Path(repo_path(LEDGER)).read_text(encoding="utf-8"))


def test_every_preregistration_and_result_is_registered():
    ledger = _ledger()
    linked = {s["prereg"] for s in ledger["studies"]} | {r for s in ledger["studies"] for r in s["results"]}
    on_disk = {p.name for p in DOCS.glob("PREREG_*.md")} | {p.name for p in DOCS.glob("RESULT_*.md")}
    assert sorted(on_disk - linked) == [], "Register these in configs/research_ledger.json"
    assert all((DOCS / name).is_file() for name in linked), "The ledger links a missing document"


def test_entries_are_well_formed():
    ledger = _ledger()
    ids = [s["id"] for s in ledger["studies"]]
    assert len(ids) == len(set(ids))
    for s in ledger["studies"]:
        assert s["status"] in ORDER and s["finding"]
        if s["status"] == "LOCKED" and s.get("read_date"):
            assert len(s["read_date"]) == 10
        if s.get("interval"):
            assert s["interval"]["low"] <= s["interval"]["mean"] <= s["interval"]["high"]


def test_generated_page_is_current():
    assert Path(repo_path(OUTPUT)).read_text(encoding="utf-8") == render(_ledger())


def test_min_detectable_effect():
    # An interval of ±z95 has a standard error of 1, so the MDE is z95 + z80 ≈ 2.80.
    assert math.isclose(min_detectable_effect(-Z_95, Z_95), Z_95 + Z_80)
    with pytest.raises(ValueError):
        min_detectable_effect(1, -1)
