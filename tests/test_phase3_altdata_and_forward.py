"""Offline tests for Phase 3 alt-data modules (contracts, 13F, supply-chain, congress) and skew_velocity_forward."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing

import pytest

from src import both_sides as bs
from src.alpha.congress import save_congress_trades, scan_congress_clusters
from src.alpha.gov_contracts import (
    load_contractor_map,
    load_gov_contracts,
    load_ticker_gov_contracts,
    refresh_gov_contracts,
)
from src.alpha.inst_13f import parse_13f_infotable, save_13f_holdings, scan_13f_signals
from src.alpha.supply_chain import compute_supply_chain_signals
from src.odds.pop_forward import ReadLocked
from src.odds.skew_velocity_forward import counts_summary, read_study
from src.web_pace import ENGINES
from src.web_words import SCREEN_WORDS


def test_gov_contracts_strict_mapping_and_persistence(tmp_path) -> None:
    db = str(tmp_path / "gov_contracts.db")
    cmap = load_contractor_map()
    assert "LMT" in cmap and "PLTR" in cmap

    def fake_post(url: str, payload: dict) -> dict:
        return {
            "results": [
                {
                    "Award ID": "FA8650-26-C-0001",
                    "Recipient Name": "LOCKHEED MARTIN CORPORATION",
                    "Start Date": "2026-12-15",
                    "Award Amount": 150_000_000.0,
                    "Awarding Agency": "Department of Defense",
                    "Description": "Next-gen avionics",
                },
                {
                    "Award ID": "UNKNOWN-001",
                    "Recipient Name": "PRIVATE UNLISTED LLC",
                    "Start Date": "2026-12-15",
                    "Award Amount": 90_000_000.0,
                    "Awarding Agency": "Department of Energy",
                    "Description": "Unmapped contractor",
                },
                {
                    "Award ID": "SMALL-001",
                    "Recipient Name": "PALANTIR TECHNOLOGIES INC",
                    "Start Date": "2026-12-15",
                    "Award Amount": 5_000_000.0,
                    "Awarding Agency": "Department of Defense",
                    "Description": "Below materiality floor",
                },
            ]
        }

    res = refresh_gov_contracts(
        db_path=db, poster=fake_post, today=dt.date(2026, 12, 28), min_award_usd=25_000_000.0
    )
    assert res["errors"] == []
    assert res["saved"] == 1
    assert res["unresolved_count"] == 1

    all_rows = load_gov_contracts(db_path=db, today=dt.date(2026, 12, 28))
    assert len(all_rows) == 1 and all_rows[0].ticker == "LMT"
    assert len(load_ticker_gov_contracts("LMT", db_path=db, today=dt.date(2026, 12, 28))) == 1
    assert load_ticker_gov_contracts("PLTR", db_path=db, today=dt.date(2026, 12, 28)) == []


def test_13f_xml_parsing_crowding_and_superinvestor_discount(tmp_path) -> None:
    xml_ns = """<?xml version="1.0" encoding="UTF-8"?>
    <informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
      <infoTable>
        <nameOfIssuer>ACME CORP</nameOfIssuer>
        <cusip>000111222</cusip>
        <value>5000000</value>
        <shrsOrPrnAmt><sshPrnamt>50000</sshPrnamt></shrsOrPrnAmt>
      </infoTable>
      <infoTable>
        <nameOfIssuer>ACME CORP</nameOfIssuer>
        <cusip>000111222</cusip>
        <value>1000000</value>
        <shrsOrPrnAmt><sshPrnamt>10000</sshPrnamt></shrsOrPrnAmt>
        <putCall>Put</putCall>
      </infoTable>
    </informationTable>"""
    parsed = parse_13f_infotable(xml_ns)
    assert len(parsed) == 1
    assert parsed[0]["shares"] == 50000.0  # Put option line excluded
    assert parse_13f_infotable('<!DOCTYPE x [<!ENTITY a "b">]>' + xml_ns) == []

    db = str(tmp_path / "inst_13f.db")
    ohlcv_db = str(tmp_path / "ohlcv.db")
    with closing(sqlite3.connect(ohlcv_db)) as con:
        con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
        # Q3 avg price for VALUE = 100.0, current spot = 88.0 (-12% discount!)
        con.execute("INSERT INTO ohlcv VALUES ('VALUE', '2026-08-15', 100.0, 102.0, 98.0, 1000)")
        con.execute("INSERT INTO ohlcv VALUES ('VALUE', '2026-09-25', 100.0, 102.0, 98.0, 1000)")
        con.execute("INSERT INTO ohlcv VALUES ('VALUE', '2026-12-28', 88.0, 90.0, 87.0, 1000)")
        con.commit()

    # 4 crowding funds own CROWD
    for i in range(4):
        save_13f_holdings(
            cik=1000 + i, fund_name=f"HF {i}", bucket="crowding",
            period_end="2026-09-30", filed_date="2026-11-14",
            rows=[{"ticker": "CROWD", "issuer": "CROWD INC", "cusip": "111", "value_usd": 1e6, "shares": 1000}],
            db_path=db,
        )
    # 1 superinvestor owns VALUE trading below quarter avg
    save_13f_holdings(
        cik=9001, fund_name="Value Fund", bucket="superinvestor",
        period_end="2026-09-30", filed_date="2026-11-14",
        rows=[{"ticker": "VALUE", "issuer": "VALUE CORP", "cusip": "222", "value_usd": 5e6, "shares": 50000}],
        db_path=db,
    )

    sigs = {s.ticker: s for s in scan_13f_signals(db_path=db, ohlcv_db=ohlcv_db)}
    assert sigs["CROWD"].signal_label == "CROWDED_HF_RISK"
    assert sigs["CROWD"].crowding_count == 4
    assert sigs["VALUE"].signal_label == "SUPERINVESTOR_DISCOUNT"
    assert sigs["VALUE"].discount_pct == -12.0


def test_supply_chain_lead_lag_detection() -> None:
    # Quiet 1% daily vol for 21 bars, then customer jumps +12% in 5 bars while supplier moves +1%
    base = [100.0 + (0.5 if i % 2 == 0 else -0.5) for i in range(25)]
    cust = base + [102.0, 104.0, 107.0, 110.0, 112.0]
    supp = base + [100.2, 100.4, 100.5, 100.8, 101.0]
    sigs = compute_supply_chain_signals(
        {"NVDA": ("2026-12-28", cust), "VRT": ("2026-12-28", supp)},
        {"NVDA": ["VRT"]},
    )
    assert len(sigs) == 1
    assert sigs[0].supplier == "VRT"
    assert sigs[0].customer == "NVDA"
    assert sigs[0].signal_label == "SUPPLY_CHAIN_LEAD_BULL"
    assert sigs[0].lag_gap_pct >= 9.0


def test_congress_requires_cluster_never_single_member(tmp_path) -> None:
    db = str(tmp_path / "congress.db")
    save_congress_trades(
        [
            {"ticker": "SOLO", "member_name": "Rep A", "chamber": "House", "committee": "Energy",
             "tx_type": "PURCHASE", "tx_date": "2026-12-01", "disclosure_date": "2026-12-20", "amount_low_usd": 50_000},
            {"ticker": "CLST", "member_name": "Rep A", "chamber": "House", "committee": "Armed Services",
             "tx_type": "PURCHASE", "tx_date": "2026-12-01", "disclosure_date": "2026-12-20", "amount_low_usd": 50_000},
            {"ticker": "CLST", "member_name": "Sen B", "chamber": "Senate", "committee": "Armed Services",
             "tx_type": "PURCHASE", "tx_date": "2026-12-05", "disclosure_date": "2026-12-22", "amount_low_usd": 100_000},
        ],
        db_path=db,
    )
    clusters = scan_congress_clusters(db_path=db, today=dt.date(2026, 12, 28))
    assert len(clusters) == 1
    assert clusters[0].ticker == "CLST"
    assert clusters[0].member_count == 2
    assert clusters[0].est_min_usd == 150_000.0


def test_phase3_overlays_in_both_sides_words_and_pace() -> None:
    card = {
        "ticker": "LMT",
        "dossier": {"ticker": "LMT", "spot": 500.0, "dist_sma200_pct": 5.0, "mom_12_1_pct": 10.0, "chain_source": "chain_archive", "atm_iv": 20.0},
        "sector": {"etf": "XLI", "posture": "NEUTRAL"},
        "lens_hits": [], "lens_sides": [], "peers": {"standing": {}},
        "gov_contracts": [{"award_amount_usd": 150_000_000.0, "agency": "Department of Defense"}],
        "inst_13f": {"signal_label": "CROWDED_HF_RISK", "crowding_count": 5},
        "supply_chain": [{"customer": "BA", "customer_5d_pct": 8.0, "lag_gap_pct": 5.5, "signal_label": "SUPPLY_CHAIN_LEAD_BULL"}],
        "congress": {"member_count": 2},
    }
    out = bs.stock_sides(card, ledger={"studies": []})
    assert any("federal contracts" in x["text"].lower() for x in out["up"])
    assert any("hedge funds" in x["text"].lower() for x in out["either"])
    assert any("major customer ba" in x["text"].lower() for x in out["up"])
    assert any("members of Congress" in x["text"] for x in out["up"])

    for code in ("LARGE_GOV_CONTRACT", "CROWDED_HF_RISK", "SUPERINVESTOR_DISCOUNT", "SUPPLY_CHAIN_LEAD_BULL", "CONGRESS_CLUSTER"):
        assert code in SCREEN_WORDS
    for mod in ("src.alpha.gov_contracts", "src.alpha.inst_13f", "src.alpha.supply_chain", "src.alpha.congress", "src.odds.skew_velocity_forward"):
        assert mod in ENGINES


def test_skew_velocity_forward_is_locked_before_read_date(tmp_path) -> None:
    log_p = tmp_path / "fwd.jsonl"
    log_p.write_text(json.dumps({"asof": "2026-12-28", "ticker": "SPY", "htb_flag": False, "skew_velocity_label": "NONE"}) + "\n", encoding="utf-8")
    cnt = counts_summary(str(log_p))
    assert cnt["total_rows"] == 1 and cnt["distinct_weeks"] == 1
    with pytest.raises(ReadLocked):
        read_study(today=dt.date(2027, 1, 15), log_path=str(log_p))
