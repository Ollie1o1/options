"""Offline tests for upgraded SEC Form 4 parser, opportunistic scoring, and SQLite store."""
from __future__ import annotations

import datetime as dt

from src.insider.parse import classify_role, parse_form4
from src.insider.signal import cluster_score
from src.insider.store import (
    latest_insider_fetch_date,
    load_insider_rollups,
    load_ticker_insider,
    save_ticker_form4,
)


FORM4_CEO_OPP = """<?xml version="1.0"?>
<ownershipDocument>
  <aff10b5One>0</aff10b5One>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>ALICE CEO</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>1</isDirector><isOfficer>1</isOfficer>
      <officerTitle>Chief Executive Officer</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-10</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>10000</value></transactionShares>
        <transactionPricePerShare><value>50.00</value></transactionPricePerShare>
      </transactionAmounts>
      <postTransactionAmounts>
        <sharesOwnedFollowingTransaction><value>50000</value></sharesOwnedFollowingTransaction>
      </postTransactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
</ownershipDocument>"""


FORM4_10B5_1_DOC = FORM4_CEO_OPP.replace("<aff10b5One>0</aff10b5One>", "<aff10b5One>1</aff10b5One>").replace(
    "ALICE CEO", "BOB SCHEDULED"
)

FORM4_10B5_1_FOOTNOTE = """<?xml version="1.0"?>
<ownershipDocument>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>CAROL PLAN</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>0</isDirector><isOfficer>1</isOfficer>
      <officerTitle>Chief Financial Officer</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-12</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>4000</value></transactionShares>
        <transactionPricePerShare><value>50.00</value></transactionPricePerShare>
      </transactionAmounts>
      <footnoteId id="F1"/>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
  <footnotes>
    <footnote id="F1">Purchased pursuant to a Rule 10b5-1 trading plan adopted in 2025.</footnote>
  </footnotes>
</ownershipDocument>"""

FORM4_EXERCISE_HOLD = """<?xml version="1.0"?>
<ownershipDocument>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>DAVE HOLDER</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship>
      <isDirector>0</isDirector><isOfficer>1</isOfficer>
      <officerTitle>Chief Operating Officer</officerTitle>
    </reportingOwnerRelationship>
  </reportingOwner>
  <derivativeTable>
    <derivativeTransaction>
      <transactionDate><value>2026-12-15</value></transactionDate>
      <transactionCoding><transactionCode>M</transactionCode></transactionCoding>
      <conversionOrExercisePrice><value>25.00</value></conversionOrExercisePrice>
      <underlyingSecurity>
        <underlyingSecurityShares><value>8000</value></underlyingSecurityShares>
      </underlyingSecurity>
    </derivativeTransaction>
  </derivativeTable>
</ownershipDocument>"""

FORM4_EXERCISE_AND_SELL = FORM4_EXERCISE_HOLD.replace(
    "<derivativeTable>",
    """<nonDerivativeTable>
    <nonDerivativeTransaction>
      <transactionDate><value>2026-12-15</value></transactionDate>
      <transactionCoding><transactionCode>S</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>8000</value></transactionShares>
        <transactionPricePerShare><value>60.00</value></transactionPricePerShare>
      </transactionAmounts>
    </nonDerivativeTransaction>
  </nonDerivativeTable>
  <derivativeTable>""",
)


def test_role_classification_and_stake_increase() -> None:
    assert classify_role(is_officer=True, is_director=False, is_ten_pct=False, officer_title="CFO") == "CEO_CFO"
    assert classify_role(is_officer=True, is_director=False, is_ten_pct=False, officer_title="General Counsel") == "EXEC"
    assert classify_role(is_officer=False, is_director=True, is_ten_pct=False, officer_title="") == "DIRECTOR"

    txs = parse_form4(FORM4_CEO_OPP, filed_date="2026-12-11")
    assert len(txs) == 1
    t = txs[0]
    assert t["role_tier"] == "CEO_CFO"
    assert t["is_10b5_1"] is False
    assert t["filed_date"] == "2026-12-11"
    assert t["shares_post"] == 50000.0
    # Prior was 40,000; bought 10,000 => +25.0% stake increase
    assert t["stake_increase_pct"] == 25.0


def test_10b5_1_excluded_from_cluster_score() -> None:
    tx_doc = parse_form4(FORM4_10B5_1_DOC, filed_date="2026-12-11")
    tx_fn = parse_form4(FORM4_10B5_1_FOOTNOTE, filed_date="2026-12-13")
    assert tx_doc[0]["is_10b5_1"] is True
    assert tx_fn[0]["is_10b5_1"] is True

    s = cluster_score(tx_doc + tx_fn, today="2026-12-20")
    assert s["label"] == "NONE"
    assert s["n_buyers"] == 0
    assert s["n_10b5_1_excluded"] == 2


def test_routine_calendar_buyer_excluded() -> None:
    prior = [
        {"owner": "REPEAT BUYER", "code": "P", "date": "2024-12-05", "value": 200_000.0},
        {"owner": "REPEAT BUYER", "code": "P", "date": "2025-12-08", "value": 200_000.0},
    ]
    current = [
        {"owner": "REPEAT BUYER", "code": "P", "date": "2026-12-10", "value": 250_000.0, "is_officer": True, "is_director": False},
    ]
    s = cluster_score(current, today="2026-12-20", prior_transactions=prior)
    assert s["label"] == "NONE"
    assert s["n_routine_excluded"] == 1


def test_exercise_and_hold_vs_exercise_and_sell() -> None:
    hold_txs = parse_form4(FORM4_EXERCISE_HOLD, filed_date="2026-12-16")
    assert len(hold_txs) == 1
    assert hold_txs[0]["code"] == "M_HOLD"
    s_hold = cluster_score(hold_txs, today="2026-12-20")
    assert s_hold["label"] == "EXERCISE HOLD"
    assert s_hold["conviction_tier"] == "EXERCISE_HOLD"
    assert s_hold["exercise_hold_buyers"] == 1

    sell_txs = parse_form4(FORM4_EXERCISE_AND_SELL, filed_date="2026-12-16")
    assert not any(t["code"] == "M_HOLD" for t in sell_txs)


def test_xxe_doctype_rejected() -> None:
    evil = '<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>' + FORM4_CEO_OPP
    assert parse_form4(evil) == []


def test_sqlite_insider_store_roundtrip(tmp_path) -> None:
    db = str(tmp_path / "insider_store.db")
    tx1 = parse_form4(FORM4_CEO_OPP, filed_date="2026-12-11")
    tx2 = parse_form4(FORM4_CEO_OPP.replace("ALICE CEO", "ED DIRECTOR").replace("Chief Executive Officer", ""), filed_date="2026-12-12")
    all_tx = tx1 + tx2
    summ = cluster_score(all_tx, today="2026-12-20", dist_52w_high_pct=-24.5)
    assert summ["label"] == "CLUSTER BUY"
    assert summ["conviction_tier"] == "CLUSTER_OPP"
    assert summ["has_c_suite"] is True
    assert summ["median_stake_increase_pct"] == 25.0
    assert summ["dist_52w_high_pct"] == -24.5

    n_saved = save_ticker_form4("ACME", all_tx, summ, as_of="2026-12-20", cik=12345, filings_checked=2, db_path=db)
    assert n_saved == 2
    assert latest_insider_fetch_date(db) == "2026-12-20"

    got = load_ticker_insider("ACME", db_path=db, today=dt.date(2026, 12, 22))
    assert got is not None
    assert got["conviction_tier"] == "CLUSTER_OPP"
    assert got["has_c_suite"] is True
    assert got["dist_52w_high_pct"] == -24.5

    # Respects staleness cutoff
    assert load_ticker_insider("ACME", db_path=db, max_age_days=5, today=dt.date(2027, 1, 15)) is None

    rollups = load_insider_rollups(db_path=db, min_score=0.8, today=dt.date(2026, 12, 22))
    assert len(rollups) == 1 and rollups[0]["ticker"] == "ACME"
