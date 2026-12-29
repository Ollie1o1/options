"""Integration tests verifying seamless wiring across both_sides, web_words, web_pace, and data_status."""
from __future__ import annotations

import importlib

from src import both_sides as bs
from src.topdown.lenses import LENSES
from src.web_pace import ENGINES
from src.web_words import SCREEN_WORDS

LEDGER = {"studies": [{"id": "vol-managed-outlook", "status": "VALIDATED"}]}


def _base_card(**overrides):
    card = {
        "ticker": "ACME",
        "dossier": {
            "ticker": "ACME", "spot": 50.0, "dist_sma200_pct": 5.0, "mom_12_1_pct": 10.0,
            "chg_21d_pct": 1.0, "rv_20_ann": 30.0, "atm_iv": 32.0, "iv_vs_rv_ratio": 1.06,
            "chain_source": "chain_archive", "sector_etf": "XLK", "sector_posture": "NEUTRAL",
            "rev_breadth_30d": 0.0, "closes_60d": [],
        },
        "sector": {"etf": "XLK", "posture": "NEUTRAL", "rs_63d_pct": 1.0},
        "lens_hits": [],
        "lens_sides": [],
        "peers": {"standing": {}},
        "portfolio_fit": None,
    }
    card.update(overrides)
    return card


def test_insider_cluster_in_both_sides_dedupes_lens_and_warns_horizon() -> None:
    ins_title = next(l.title for l in LENSES if l.id == "insiders")
    card = _base_card(
        insider={
            "label": "CLUSTER BUY", "conviction_tier": "CLUSTER_OPP",
            "n_buyers": 3, "n_opportunistic_buyers": 3, "buy_value": 1_250_000.0,
            "has_c_suite": True, "median_stake_increase_pct": 22.0, "dist_52w_high_pct": -28.0,
        },
        lens_hits=[[ins_title, "WATCHLIST"]],
        lens_sides=["bull"],
    )
    out = bs.stock_sides(card, ledger=LEDGER)
    ins_signs = [x for x in out["up"] if x["kind"] == "insiders"]
    assert len(ins_signs) == 1
    assert "3 insiders bought $1,250,000" in ins_signs[0]["text"]
    assert "CEO/CFO" in ins_signs[0]["text"]
    assert "multi-month equity signal" in ins_signs[0]["why"]
    assert ins_signs[0]["test"]["label"] == "Not tested here"
    # Lens hit must not be double-counted alongside the structured insider sign
    assert not any(ins_title in x["text"] for x in out["up"])


def test_missing_insider_lands_in_not_checked_gaps() -> None:
    card = _base_card(insider=None)
    out = bs.stock_sides(card, ledger=LEDGER)
    assert any(g["what"] == "Insider filings" for g in out["gaps"])


def test_edgar_landmines_and_chain_overlays_in_both_sides() -> None:
    card = _base_card(
        edgar_landmines=[
            {"event_type": "DILUTION_424B5", "filed_date": "2026-12-18"},
            {"event_type": "MERGER_ARB_DEAL", "filed_date": "2026-12-15"},
        ],
        option_flow_overlay={
            "implied_borrow_pct": 14.5, "htb_flag": True,
            "skew_velocity_label": "CALL_SKEW_SURGE", "cw_spread_delta_5d": 3.4,
        },
    )
    out = bs.stock_sides(card, ledger=LEDGER)
    assert any("dilution" in x["text"].lower() and x["test"]["tone"] == "fact" for x in out["down"])
    assert any("merger" in x["text"].lower() and x["test"]["tone"] == "fact" for x in out["either"])
    assert any("hard-to-borrow" in x["text"].lower() and x["kind"] == "option prices" for x in out["either"])
    assert any("call prices jumped" in x["text"].lower() and x["kind"] == "option prices" for x in out["up"])


def test_new_codes_have_plain_english_and_web_pace_entry() -> None:
    expected_codes = (
        "RESTATEMENT_8K_402", "AUDITOR_CHANGE_8K_401", "EXEC_DEPARTURE_8K_502",
        "DILUTION_424B5", "SHELF_S3", "FORM_144_SALE", "MERGER_ARB_DEAL",
        "C_SUITE_BUY", "CLUSTER_OPP", "NOTABLE_EXEC", "EXERCISE_HOLD",
        "HTB_IMPLIED_BORROW", "CALL_SKEW_SURGE", "PUT_SMIRK_SURGE", "TERM_INVERT_NON_EARNINGS",
    )
    for code in expected_codes:
        assert code in SCREEN_WORDS, f"Missing plain-English entry in web_words.py for {code}"

    assert "src.insider.store" in ENGINES
    mod = importlib.import_module("src.insider.store")
    assert hasattr(mod, "load_ticker_insider")
