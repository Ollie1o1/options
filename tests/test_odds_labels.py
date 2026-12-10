"""Probability labels: read from the registry and the research ledger, never assumed checked."""
import json
from pathlib import Path

from src.odds import labels as lb
from src.paths import repo_path


def test_every_registry_entry_resolves_and_links_a_real_document():
    labs = lb.all_labels()
    ids = [l["id"] for l in labs]
    assert len(ids) == len(set(ids)) and "screener_pop" in ids and "crypto_odds" in ids
    for l in labs:
        assert l["status"] in lb.WORDS and l["text"]
        assert l["doc"] and Path(repo_path(l["doc"])).exists(), l["doc"]


def test_status_follows_the_ledger():
    entry = {"id": "x", "name": "X", "ledger_id": "s", "checked_text": "ok", "failed_text": "bad"}
    assert lb.resolve(entry, {"studies": [{"id": "s", "status": "VALIDATED"}]})["status"] == "checked"
    assert lb.resolve(entry, {"studies": [{"id": "s", "status": "CLOSED"}]})["status"] == "failed"
    assert lb.resolve(entry, {"studies": [{"id": "s", "status": "LOCKED"}]})["status"] == "unchecked"
    assert lb.resolve(entry, {})["status"] == "unchecked"


def test_current_labels_match_the_results():
    by = {l["id"]: l["status"] for l in lb.all_labels()}
    assert by["crypto_odds"] == "checked" and by["equity_odds_etf"] == "checked"
    assert by["equity_odds_stock"] == "failed" and by["trade_lab_fat_tail"] == "failed"
    assert by["screener_pop"] == "unchecked" and by["book_bad_week"] == "descriptive"
    for score_id in (
        "screener_short_interest_bonus",
        "screener_macro_penalty_48h",
        "screener_vix_multipliers",
        "screener_gex_score",
        "crypto_pullback_plan",
        "crypto_deribit_gex",
        "crypto_intraday_micro_flow",
    ):
        assert by[score_id] == "unchecked"
        assert lb.footnote(score_id).startswith("[UNCHECKED]")
    # Measured 2026-12-10: docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md and RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md
    assert by["crypto_intraday_odds"] == "failed" and by["crypto_sweep_reclaim"] == "failed"
    assert lb.label("nope")["status"] == "unchecked"
    assert lb.footnote("screener_pop").startswith("[UNCHECKED]")
