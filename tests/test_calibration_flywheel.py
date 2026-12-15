"""Personal execution & calibration flywheel (roadmap 2026-12-14, Phase 2).

O1 20-fill sprint with 1-click post-fill markouts, the 60-second Core holdings sync, the Mastery Flywheel strip and
the Sunday digest. O1 is a locked study (docs/PREREG_O1_FILL_K_20261125.md): before 20 fills these screens show
counts only, never a k or markout value.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from src import execution_coach, fill_experiment as fx

NOW = dt.datetime(2026, 12, 15, 16, 0, tzinfo=dt.timezone.utc)


def _fill(db: str, *, minutes_ago: float, filled: bool = True, structure: str = "O1 Bull Put 550/520",
          side: str = "SELL", legs: Any = None, mark: Any = None) -> int:
    ts = (NOW - dt.timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return fx.log_real_fill(broker="ibkr", ticker="SPY", structure=structure, side=side, bid=1.00, ask=1.20,
                            limit_posted=1.10, filled=filled, legs=legs, ts_utc=ts, mark_after_mid=mark, db_path=db)


# ---- pending markouts -----------------------------------------------------------------------------------------

def test_filled_attempts_without_a_markout_are_pending_once_old_enough(tmp_path: Path) -> None:
    db = str(tmp_path / "fills.db")
    old = _fill(db, minutes_ago=40)
    _fill(db, minutes_ago=5)                     # too young: the markout horizon has not passed
    _fill(db, minutes_ago=50, filled=False)      # an aborted order has no fill to mark
    _fill(db, minutes_ago=60, mark=1.05)         # already marked
    older = _fill(db, minutes_ago=90)
    pending = fx.list_pending_markouts(db, min_age_minutes=15, now=NOW)
    assert [p["fill_id"] for p in pending] == [older, old]
    assert pending[0]["age_minutes"] == 90.0 and pending[0]["ticker"] == "SPY" and pending[0]["side"] == "SELL"


def test_no_database_means_nothing_pending(tmp_path: Path) -> None:
    assert fx.list_pending_markouts(str(tmp_path / "none.db"), now=NOW) == []
    assert not (tmp_path / "none.db").exists()


def test_a_markout_is_saved_with_the_minutes_since_the_fill(tmp_path: Path) -> None:
    db = str(tmp_path / "fills.db")
    fid = _fill(db, minutes_ago=32)
    got = fx.update_fill_markout(fid, 1.04, db_path=db, now=NOW)
    assert got == {"ok": True, "fill_id": fid, "mark_after_minutes": 32.0}
    row = fx.list_real_fills(db)[0]
    assert (row["mark_after_mid"], row["mark_after_minutes"]) == (1.04, 32.0)
    assert fx.list_pending_markouts(db, now=NOW) == []


def test_a_markout_is_never_silently_replaced(tmp_path: Path) -> None:
    db = str(tmp_path / "fills.db")
    fid = _fill(db, minutes_ago=30)
    fx.update_fill_markout(fid, 1.04, 15, db_path=db, now=NOW)
    with pytest.raises(ValueError, match="already has a markout"):
        fx.update_fill_markout(fid, 0.90, 15, db_path=db, now=NOW)
    fx.update_fill_markout(fid, 0.90, 15, db_path=db, now=NOW, overwrite=True)
    assert fx.list_real_fills(db)[0]["mark_after_mid"] == 0.90


@pytest.mark.parametrize("mid", [math.nan, math.inf, -0.5])
def test_a_markout_mid_must_be_a_real_price(tmp_path: Path, mid: float) -> None:
    db = str(tmp_path / "fills.db")
    fid = _fill(db, minutes_ago=30)
    with pytest.raises(ValueError):
        fx.update_fill_markout(fid, mid, db_path=db, now=NOW)


def test_an_unknown_fill_cannot_be_marked(tmp_path: Path) -> None:
    db = str(tmp_path / "fills.db")
    _fill(db, minutes_ago=30)
    with pytest.raises(ValueError, match="not found"):
        fx.update_fill_markout(999, 1.0, db_path=db, now=NOW)


@pytest.mark.parametrize("side, mark, adverse", [
    ("BUY", 1.00, True),     # bought at 1.10, worth 1.00 later: the market moved against the buyer
    ("BUY", 1.20, False),
    ("SELL", 1.20, True),    # sold at 1.10, costs 1.20 to buy back: against the seller
    ("SELL", 1.00, False),
])
def test_the_markout_sign_follows_the_side(tmp_path: Path, side: str, mark: float, adverse: bool) -> None:
    db = str(tmp_path / "fills.db")
    fid = _fill(db, minutes_ago=30, side=side)
    fx.update_fill_markout(fid, mark, db_path=db, now=NOW)
    summary = fx.o1_markout_summary(fx.list_real_fills(db))
    assert (summary["filled_mean_markout"] < 0) is adverse


# ---- the O1 sprint (counts only) ------------------------------------------------------------------------------

def test_the_sprint_counts_filled_o1_orders_and_pending_markouts_only(tmp_path: Path) -> None:
    db = str(tmp_path / "fills.db")
    for minutes in (30, 45, 70):
        _fill(db, minutes_ago=minutes)
    _fill(db, minutes_ago=20, filled=False)
    _fill(db, minutes_ago=25, structure="Covered Call")
    marked = _fill(db, minutes_ago=80)
    fx.update_fill_markout(marked, 1.31, 15, db_path=db, now=NOW)
    sprint = execution_coach.build_o1_sprint(fills_db=db, now=NOW)
    assert (sprint["filled"], sprint["attempts"], sprint["target"], sprint["remaining"]) == (4, 5, 20, 16)
    assert sprint["pending_markouts"] == 4                 # every filled order, O1 or not, gets a markout
    assert sprint["counts_only"] is True
    text = json.dumps(sprint)
    for forbidden in ("mean_k", "median_k", "ks", "markout\":", "1.31", "effective_k", "k_hi", "k_lo"):
        assert forbidden not in text, forbidden


def test_the_execution_coach_carries_the_sprint(tmp_path: Path) -> None:
    db = str(tmp_path / "fills.db")
    _fill(db, minutes_ago=30)
    ec = execution_coach.build_execution_coach(fills_db=db, crypto_paper_db=str(tmp_path / "cp.db"))
    assert ec["o1_sprint"]["filled"] == 1 and ec["o1_sprint"]["pending_markouts"] == 1


# ---- live mid for a markout -----------------------------------------------------------------------------------

LEGS = [{"contract": "SPY261218P00550000", "ratio": 1}, {"contract": "SPY261218P00520000", "ratio": -1}]


def test_a_live_combo_mid_needs_every_leg_quoted_on_both_sides() -> None:
    chain = [{"contract": "SPY261218P00550000", "bid": 2.00, "ask": 2.20},
             {"contract": "SPY261218P00520000", "bid": 0.80, "ask": 0.90}]
    got = execution_coach.live_markout_mid({"ticker": "SPY", "legs_json": json.dumps(LEGS)}, fetch_chain=lambda s: chain)
    assert got["available"] is True and got["mid"] == pytest.approx(2.10 - 0.85)


@pytest.mark.parametrize("chain, reason", [
    ([{"contract": "SPY261218P00550000", "bid": 2.00, "ask": 2.20}], "SPY261218P00520000 not quoted"),
    ([{"contract": "SPY261218P00550000", "bid": 2.00, "ask": 2.20},
      {"contract": "SPY261218P00520000", "bid": None, "ask": 0.90}], "one-sided"),
    ([{"contract": "SPY261218P00550000", "bid": 2.00, "ask": 2.20},
      {"contract": "SPY261218P00520000", "bid": 0.0, "ask": 0.90}], "one-sided"),
    ([{"contract": "SPY261218P00550000", "bid": 2.00, "ask": 2.20},
      {"contract": "SPY261218P00520000", "bid": 0.0, "ask": 0.0}], "one-sided"),
])
def test_a_missing_or_one_sided_leg_is_unavailable_never_filled(chain: list, reason: str) -> None:
    got = execution_coach.live_markout_mid({"ticker": "SPY", "legs_json": json.dumps(LEGS)}, fetch_chain=lambda s: chain)
    assert got["available"] is False and got["mid"] is None and reason in got["reason"]


def test_a_fill_logged_without_legs_asks_for_a_manual_mid() -> None:
    def never(symbol: str) -> list:
        raise AssertionError("fetched a chain for a fill without legs")

    got = execution_coach.live_markout_mid({"ticker": "SPY", "legs_json": "[]"}, fetch_chain=never)
    assert got == {"available": False, "mid": None, "reason": "no legs saved with this fill: enter the mid manually"}


def test_a_failed_chain_fetch_is_unavailable() -> None:
    def down(symbol: str) -> list:
        raise ConnectionError("yahoo 429")

    got = execution_coach.live_markout_mid({"ticker": "SPY", "legs_json": json.dumps(LEGS)}, fetch_chain=down)
    assert got["available"] is False and "ConnectionError" in got["reason"]


# ---- the desk API ---------------------------------------------------------------------------------------------

def test_the_desk_lists_pending_markouts_and_saves_one(tmp_path: Path) -> None:
    from src import web_terminal as wt

    db = str(tmp_path / "fills.db")
    fid = _fill(db, minutes_ago=30)
    listed = wt.build_desk_pending_markouts(fills_db=db, now=NOW)
    assert listed["count"] == 1 and listed["pending"][0]["fill_id"] == fid and listed["o1_sprint"]["filled"] == 1
    saved = wt.run_desk_fill_markout({"fill_id": fid, "mark_after_mid": "1.07"}, fills_db=db, now=NOW)
    assert (saved["ok"], saved["source"], saved["mark_after_minutes"]) == (True, "manual", 30.0)
    assert saved["o1_sprint"]["pending_markouts"] == 0
    assert "1.07" not in json.dumps(saved)


def test_the_desk_uses_a_live_mid_only_when_one_exists(tmp_path: Path) -> None:
    from src import web_terminal as wt

    db = str(tmp_path / "fills.db")
    fid = _fill(db, minutes_ago=30, legs=LEGS)
    with pytest.raises(ValueError, match="enter the mid manually"):
        wt.run_desk_fill_markout({"fill_id": fid, "live": True}, fills_db=db, now=NOW, fetch_chain=lambda s: [])
    chain = [{"contract": "SPY261218P00550000", "bid": 2.00, "ask": 2.20},
             {"contract": "SPY261218P00520000", "bid": 0.80, "ask": 0.90}]
    saved = wt.run_desk_fill_markout({"fill_id": fid, "live": True}, fills_db=db, now=NOW, fetch_chain=lambda s: chain)
    assert saved["source"] == "live"
    assert fx.list_real_fills(db)[0]["mark_after_mid"] == pytest.approx(1.25)
    # Already marked: refuses before touching the live chain unless overwrite=True.
    with pytest.raises(ValueError, match="already has a markout"):
        wt.run_desk_fill_markout({"fill_id": fid, "live": True}, fills_db=db, now=NOW,
                                 fetch_chain=lambda s: (_ for _ in ()).throw(AssertionError("fetched chain for marked fill")))


def test_the_desk_refuses_a_markout_without_a_mid(tmp_path: Path) -> None:
    from src import web_terminal as wt

    db = str(tmp_path / "fills.db")
    fid = _fill(db, minutes_ago=30)
    with pytest.raises(ValueError, match="mark_after_mid"):
        wt.run_desk_fill_markout({"fill_id": fid}, fills_db=db, now=NOW)


def test_a_desk_fill_carries_its_timing_bucket(tmp_path: Path, monkeypatch) -> None:
    from src.structure import staging

    db = tmp_path / "fills.db"
    monkeypatch.setattr(staging, "repo_path", lambda p: str(db))
    staging.record_desk_real_fill({"ticker": "SPY", "structure": "O1 Bull Put", "side": "SELL", "bid": 1.0, "ask": 1.2,
                                   "limit_posted": 1.1, "filled": True, "ts_utc": "2026-12-15T17:05:00Z"})
    assert fx.list_real_fills(str(db))[0]["timing_bucket"] == "11:30-13:30 ET (12:00 Optimal)"


# ---- Core holdings --------------------------------------------------------------------------------------------

def test_core_holdings_are_cleaned_and_zero_rows_dropped() -> None:
    from src.profile import validate_core_holdings

    assert validate_core_holdings({" vti ": "10.5", "XEQT.TO": 3, "QQQM": 0}) == {"VTI": 10.5, "XEQT.TO": 3.0}
    assert validate_core_holdings([{"ticker": "spy", "shares": 2}]) == {"SPY": 2.0}


@pytest.mark.parametrize("raw, message", [
    ({"VTI": -1}, "negative"),
    ({"VTI": "abc"}, "number"),
    ({"VTI": math.nan}, "number"),
    ({"VTI; DROP": 1}, "ticker"),
    ({"CASH": 100}, "cash"),
    ([{"ticker": "VTI", "shares": 1}, {"ticker": "vti", "shares": 2}], "twice"),
    ({f"T{i}": 1 for i in range(41)}, "at most 40"),
])
def test_bad_core_holdings_are_refused(raw: Any, message: str) -> None:
    from src.profile import validate_core_holdings

    with pytest.raises(ValueError, match=message):
        validate_core_holdings(raw)


def test_the_desk_saves_core_holdings_into_the_profile(tmp_path: Path) -> None:
    from src import web_terminal as wt
    from src.profile import load_profile

    path = str(tmp_path / "tfsa_profile.json")
    got = wt.run_desk_core_holdings({"holdings": {"vti": 12, "VXUS": 4.25}}, profile_path=path)
    assert got["ok"] is True and got["core_holdings"] == {"VTI": 12.0, "VXUS": 4.25} and got["count"] == 2
    assert load_profile(path).core_holdings == {"VTI": 12.0, "VXUS": 4.25}
    with pytest.raises(ValueError):
        wt.run_desk_core_holdings({"holdings": {"VTI": -3}}, profile_path=path)
    assert load_profile(path).core_holdings == {"VTI": 12.0, "VXUS": 4.25}


# ---- Mastery Flywheel -----------------------------------------------------------------------------------------

def _ms(days_ago: float) -> int:
    return int((NOW - dt.timedelta(days=days_ago)).timestamp() * 1000)


def _flywheel_dbs(tmp_path: Path) -> dict:
    fills = str(tmp_path / "fills.db")
    for minutes in (60, 3 * 1440, 10 * 1440):
        _fill(fills, minutes_ago=minutes)
    _fill(fills, minutes_ago=90, filled=False)
    crypto_replay = str(tmp_path / "crypto_replay.db")
    with closing(sqlite3.connect(crypto_replay)) as con, con:
        con.execute("CREATE TABLE crypto_replay_reps (id INTEGER PRIMARY KEY, ts_ms INTEGER, breaks_stop_trap INTEGER)")
        con.executemany("INSERT INTO crypto_replay_reps (ts_ms, breaks_stop_trap) VALUES (?, ?)",
                        [(_ms(1), 1), (_ms(2), 0), (_ms(20), 1)])
    options_replay = str(tmp_path / "options_replay.db")
    with closing(sqlite3.connect(options_replay)) as con, con:
        con.execute("CREATE TABLE options_replay_reps (id INTEGER PRIMARY KEY, ts_ms INTEGER)")
        con.executemany("INSERT INTO options_replay_reps (ts_ms) VALUES (?)", [(_ms(0.5),), (_ms(9),)])
    picks = str(tmp_path / "own_picks.db")
    with closing(sqlite3.connect(picks)) as con, con:
        con.execute("CREATE TABLE picks (pick_id INTEGER PRIMARY KEY, date TEXT, thesis_note TEXT, setup_tag TEXT)")
        con.executemany("INSERT INTO picks (date, thesis_note, setup_tag) VALUES (?,?,?)", [
            ("2026-12-14", "breakout over 600", ""), ("2026-12-13", "", ""), ("2026-11-20", "", "PULLBACK")])
    plans = str(tmp_path / "crypto_paper.db")
    with closing(sqlite3.connect(plans)) as con, con:
        con.execute("CREATE TABLE plan_journal (id INTEGER PRIMARY KEY, logged_ms INTEGER, thesis_note TEXT, setup_tag TEXT)")
        con.executemany("INSERT INTO plan_journal (logged_ms, thesis_note, setup_tag) VALUES (?,?,?)", [
            (_ms(1), None, "BREAKOUT"), (_ms(15), None, None)])
    return {"fills_db": fills, "crypto_replay_db": crypto_replay, "options_replay_db": options_replay,
            "own_picks_db": picks, "crypto_paper_db": plans}


def test_the_flywheel_counts_the_week_and_the_whole_record(tmp_path: Path) -> None:
    from src.trader_review import build_mastery_flywheel

    fly = build_mastery_flywheel(**_flywheel_dbs(tmp_path), days=7, now_ms=_ms(0))
    assert fly["o1_fills"] == {"week": 2, "total": 3, "target": 20, "pct": 15.0}
    assert fly["replay_reps"] == {"week": 3, "total": 5, "target": 50, "pct": 10.0, "crypto_total": 3, "options_total": 2}
    assert fly["thesis_tags"] == {"week_tagged": 2, "week_total": 3, "week_pct": 66.7,
                                  "tagged": 3, "total": 5, "pct": 60.0}


def test_the_flywheel_on_an_empty_desk_is_all_zero(tmp_path: Path) -> None:
    from src.trader_review import build_mastery_flywheel

    fly = build_mastery_flywheel(fills_db=str(tmp_path / "a.db"), crypto_replay_db=str(tmp_path / "b.db"),
                                 options_replay_db=str(tmp_path / "c.db"), own_picks_db=str(tmp_path / "d.db"),
                                 crypto_paper_db=str(tmp_path / "e.db"), now_ms=_ms(0))
    assert fly["o1_fills"]["total"] == 0 and fly["replay_reps"]["total"] == 0
    assert fly["thesis_tags"]["pct"] is None and fly["thesis_tags"]["week_pct"] is None


def test_replay_breaks_traps_are_counted_on_the_real_column(tmp_path: Path) -> None:
    """`crypto_replay_reps` stamps reps in `ts_ms`; the count read a `created_ms` column that does not exist."""
    from src.trader_review import _count_replay_breaks_traps

    dbs = _flywheel_dbs(tmp_path)
    assert _count_replay_breaks_traps(dbs["crypto_replay_db"], since_ms=_ms(7)) == 1
    assert _count_replay_breaks_traps(dbs["crypto_replay_db"], since_ms=None) == 2


def test_the_weekly_review_carries_the_flywheel(tmp_path: Path) -> None:
    from src.trader_review import build_weekly_review

    dbs = _flywheel_dbs(tmp_path)
    rev = build_weekly_review(days=7, own_picks_db=dbs["own_picks_db"], paper_trades_db=str(tmp_path / "pt.db"),
                              crypto_paper_db=dbs["crypto_paper_db"], crypto_replay_db=dbs["crypto_replay_db"],
                              decision_journal_db=str(tmp_path / "dj.db"), fills_db=dbs["fills_db"],
                              options_replay_db=dbs["options_replay_db"], profile_path=str(tmp_path / "p.json"),
                              crypto_profile_path=str(tmp_path / "cp.json"), now_ms=_ms(0))
    assert rev["mastery_flywheel"]["replay_reps"]["week"] == 3
