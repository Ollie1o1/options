"""The evening price refresh stops early when the provider is not ready, and can finish.

Measured 2026-12-13 on the stored provider answers: at 20:15 and 21:15 ET the day's bar had no price yet for all 801
US symbols (12-09 and 12-10), so two of the three evening runs each made about 800 requests for nothing. And the
refresh could never be called complete, because ten Toronto funds were held to the New York calendar and 49 US stocks
had a real one-day move above 45% somewhere in their history.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from src.breakout import refresh
from src.breakout.data import load_series
from src.discovery_research import collection
from src.discovery_research.coverage import price_coverage
from src.exchange_calendar import is_session, previous_session

UTC = dt.timezone.utc
TUE_NIGHT = dt.datetime(2026, 11, 24, 23, tzinfo=UTC)      # 18:00 ET, session 2026-11-24
PAST = ["2026-11-19", "2026-11-20", "2026-11-23"]
TODAY = "2026-11-24"
NAN = float("nan")


def bars(days, *, unfinished=False, jump=False):
    out = []
    for i, d in enumerate(days):
        px = 100.0 + i + (900.0 if jump and i else 0.0)
        out.append({"date": d, "close": px, "high": px + 1, "low": px - 1, "volume": 1000.0,
                    "source_close": px, "dividend": 0.0, "split": 0.0})
    if unfinished:
        out[-1].update(close=NAN, high=NAN, low=NAN, source_close=NAN)
    return out


def run(db, symbols, fetcher, now=TUE_NIGHT):
    return refresh.refresh_universe(db, symbols, now=now, fetcher=fetcher, pause=0)


def seed(db, symbols, days=PAST):
    """Store `days` for every symbol as the evening of the last of them would have."""
    last = dt.date.fromisoformat(days[-1])
    night = dt.datetime(last.year, last.month, last.day, 23, 30, tzinfo=UTC)
    run(db, symbols, lambda s, start: bars(days), now=night)


# ── the provider is not ready ────────────────────────────────────────────

def test_refresh_stops_asking_once_the_provider_has_clearly_not_published(tmp_path):
    db = str(tmp_path / "p.db")
    names = [f"S{i:02d}" for i in range(40)]
    seed(db, names)
    asked = []
    out = run(db, names, lambda s, start: asked.append(s) or bars([*PAST, TODAY], unfinished=True))
    assert len(asked) == refresh.NOT_READY_AFTER
    assert not out["complete"] and {r["status"] for r in out["symbols"].values()} == {"stale"}
    assert "not published" in out["symbols"]["S39"]["error"]
    assert len(out["symbols"]) == 40                           # every symbol is still reported


def test_a_symbol_missing_an_earlier_session_is_still_fetched(tmp_path):
    # The computer was off last night: tonight's bar is not out, but last night's is, and must be collected.
    db = str(tmp_path / "p.db")
    current, behind = [f"S{i:02d}" for i in range(20)], ["ZLATE", "ZNEW"]
    seed(db, current)
    seed(db, ["ZLATE"], PAST[:2])
    asked = []
    run(db, current + behind, lambda s, start: asked.append(s) or bars([*PAST, TODAY], unfinished=True))
    assert asked[refresh.NOT_READY_AFTER:] == behind
    assert load_series(db, "ZLATE").dates[-1] == load_series(db, "ZNEW").dates[-1] == PAST[-1]


def test_one_finished_bar_means_the_provider_is_publishing(tmp_path):
    db = str(tmp_path / "p.db")
    names = [f"S{i:02d}" for i in range(20)]
    seed(db, names)
    asked = []

    def fetch(s, start):
        asked.append(s)
        return bars([*PAST, TODAY], unfinished=s != "S02")
    run(db, names, fetch)
    assert asked == names


def test_a_finished_toronto_bar_does_not_hide_that_new_york_is_not_out(tmp_path):
    db = str(tmp_path / "p.db")
    names = ["XIC.TO"] + [f"S{i:02d}" for i in range(20)] + ["ZEB.TO"]
    seed(db, names)
    asked = []

    def fetch(s, start):
        asked.append(s)
        return bars([*PAST, TODAY], unfinished=not s.endswith(".TO"))
    out = run(db, names, fetch)
    assert asked == ["XIC.TO", *names[1:1 + refresh.NOT_READY_AFTER], "ZEB.TO"]
    assert out["symbols"]["ZEB.TO"]["status"] == "updated"


# ── calendars ────────────────────────────────────────────────────────────

def test_toronto_sessions_follow_the_toronto_calendar():
    # Victoria Day, Canada Day, Civic Holiday, Canadian Thanksgiving: New York open, Toronto closed.
    for day in ("2026-05-18", "2026-07-01", "2026-08-03", "2026-10-12"):
        assert is_session("SPY", day) and not is_session("XIC.TO", day)
    # Memorial Day, Juneteenth, July 3rd observed, US Thanksgiving: the other way round.
    for day in ("2026-05-25", "2026-06-19", "2026-07-03", "2026-11-26"):
        assert not is_session("SPY", day) and is_session("XIC.TO", day)
    for day in ("2026-01-01", "2026-02-16", "2026-04-03", "2026-09-07", "2026-12-25", "2026-12-12"):
        assert not is_session("XIC.TO", day)
    assert not is_session("XIC.TO", "2026-12-28")              # Boxing Day observed (the 26th is a Saturday)
    assert not is_session("XIC.TO", "2027-12-27") and not is_session("XIC.TO", "2027-12-28")
    assert previous_session("SPY", "2026-11-27") == "2026-11-25"
    assert previous_session("XIC.TO", "2026-11-27") == "2026-11-26"


def test_toronto_fund_is_current_across_both_countries_holidays(tmp_path):
    db = str(tmp_path / "p.db")
    ny = ["2026-10-09", "2026-10-12", "2026-10-13"]            # 10-12: Canadian Thanksgiving
    tsx = ["2026-10-09", "2026-10-13"]
    now = dt.datetime(2026, 10, 13, 23, tzinfo=UTC)
    out = run(db, ["SPY", "XIC.TO"], lambda s, start: bars(tsx if s.endswith(".TO") else ny), now=now)
    assert out["complete"]
    cov = price_coverage(db, ["SPY", "XIC.TO"], "2026-10-09", now)
    assert {r["symbol"]: r["status"] for r in cov["symbols"]} == {"SPY": "current", "XIC.TO": "current"}


def test_toronto_fund_is_not_stale_on_a_toronto_holiday(tmp_path):
    db = str(tmp_path / "p.db")
    now = dt.datetime(2026, 10, 12, 23, tzinfo=UTC)
    out = run(db, ["SPY", "XIC.TO"], lambda s, start: bars(
        ["2026-10-08", "2026-10-09"] + ([] if s.endswith(".TO") else ["2026-10-12"])), now=now)
    assert out["symbols"]["XIC.TO"]["status"] == "updated" and out["complete"]
    cov = price_coverage(db, ["SPY", "XIC.TO"], "2026-10-08", now)
    assert cov["status"] == "current"


def test_a_real_gap_in_a_toronto_fund_is_still_reported(tmp_path):
    db = str(tmp_path / "p.db")
    now = dt.datetime(2026, 10, 14, 23, tzinfo=UTC)
    run(db, ["SPY", "XIC.TO"], lambda s, start: bars(
        ["2026-10-09", "2026-10-14"] if s.endswith(".TO") else ["2026-10-09", "2026-10-12", "2026-10-13", "2026-10-14"]),
        now=now)
    cov = price_coverage(db, ["SPY", "XIC.TO"], "2026-10-09", now)
    row = next(r for r in cov["symbols"] if r["symbol"] == "XIC.TO")
    assert row["status"] == "quality_review" and row["missing_spy_dates"] == ["2026-10-13"]


# ── collect can finish, and then only asks for what is still missing ─────

def _collect(tmp_path, fetcher, now=TUE_NIGHT, universe=("SPY", "GME", "AAA")):
    cfg = tmp_path / "spec.json"
    cfg.write_text(json.dumps({"universe": list(universe), "evaluation": {"start": PAST[0]}}))
    db = str(tmp_path / "p.db")
    real = refresh.refresh_universe
    with patch.object(collection, "refresh_universe",
                      side_effect=lambda path, symbols, now: real(path, symbols, now=now, fetcher=fetcher, pause=0)):
        return collection.collect(config_path=str(cfg), prices_path=db, news_path=db + ".n", analysts_path=db + ".a",
                                  output_dir=str(tmp_path), now=now)


def test_a_past_jump_is_flagged_for_review_but_does_not_stop_completion(tmp_path):
    out = _collect(tmp_path, lambda s, start: bars([*PAST, TODAY], jump=s == "GME"))
    gme = next(r for r in out["coverage"]["prices"]["symbols"] if r["symbol"] == "GME")
    assert gme["status"] == "quality_review" and gme["large_moves"]
    assert out["complete"]


def test_a_gap_still_stops_completion(tmp_path):
    out = _collect(tmp_path, lambda s, start: bars([PAST[0], PAST[2], TODAY] if s == "AAA" else [*PAST, TODAY]))
    assert not out["complete"]


def test_a_second_run_the_same_evening_only_asks_for_what_is_missing(tmp_path):
    down = {"AAA"}
    asked = []

    def fetch(s, start):
        asked.append(s)
        if s in down:
            raise ConnectionError("offline")
        return bars([*PAST, TODAY], jump=s == "GME")
    assert not _collect(tmp_path, fetch)["complete"]
    asked.clear()
    down.clear()
    later = TUE_NIGHT + dt.timedelta(hours=2)
    out = _collect(tmp_path, fetch, now=later)
    assert asked == ["AAA"] and out["complete"]
    asked.clear()
    assert _collect(tmp_path, fetch, now=later)["complete"] and asked == []
    # The next evening every symbol is asked for again, so provider corrections are still found.
    next_night = dt.datetime(2026, 11, 25, 23, tzinfo=UTC)
    _collect(tmp_path, lambda s, start: asked.append(s) or bars([*PAST, TODAY, "2026-11-25"], jump=s == "GME"), now=next_night)
    assert sorted(asked) == ["AAA", "GME", "SPY"]


def test_a_bar_stored_before_the_close_is_asked_for_again(tmp_path):
    db = str(tmp_path / "p.db")
    _collect(tmp_path, lambda s, start: bars([*PAST, TODAY]))
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("UPDATE price_state SET last_success='2026-11-24T18:00:00+00:00' WHERE ticker='AAA'")  # 13:00 ET
    asked = []
    _collect(tmp_path, lambda s, start: asked.append(s) or bars([*PAST, TODAY]), now=TUE_NIGHT + dt.timedelta(hours=1))
    assert asked == ["AAA"]
    assert Path(db).exists()
