"""Every contract quoted at one session is quoted again at the next, without changing what the studies see.

Between 2026-12-04 and 2026-12-11 the archive lost up to 7,566 of 21,393 open contracts overnight: the fallback feed
keeps six expirations near fixed days-to-expiry targets and that choice rotates, and strikes drift out of the configured moneyness band (25%).
The follow-up quotes go to their own table, because the selector and PoP studies pick "the archived expiration nearest
35 days" from `chain_snapshots`, and extra expirations there would change their picks part-way.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src import chain_archive
from src.capture_health import capture_health
from src.topdown.expiry_replay import load_replay_quotes, load_replay_timeline

THU, FRI, MON = "2026-12-10", "2026-12-11", "2026-12-14"
NEAR, FAR = "2026-12-24", "2027-02-19"


def occ(strike, exp, right="P", sym="ABC"):
    return f"{sym}{exp.replace('-', '')[2:]}{right}{int(strike * 1000):08d}"


def snap(con, day, strike, exp, *, sym="ABC", bid=1.0, ask=1.1, table="chain_snapshots", spot=100.0):
    con.execute(f"INSERT INTO {table} (symbol,snap_date,contract,type,strike,expiration,bid,ask,spot,source,open_interest) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,10)", (sym, day, occ(strike, exp, sym=sym), "put", strike, exp, bid, ask, spot, "yfinance"))


@pytest.fixture
def db(tmp_path):
    path = str(tmp_path / "chain.db")
    chain_archive.ensure_db(path)
    return path


def fill(path, rows):
    with closing(sqlite3.connect(path)) as con, con:
        for args, kw in rows:
            snap(con, *args, **kw)


def provider(asked, *, missing=()):
    """Quotes whatever it is asked for, plus a contract nobody follows."""
    def fetch(symbol, expiration, spot):
        asked.append((symbol, expiration, spot))
        if (symbol, expiration) in missing:
            raise ConnectionError("offline")
        return [{"contract": occ(k, expiration, sym=symbol), "type": "put", "strike": k, "expiration": expiration,
                 "bid": 0.5, "ask": 0.6, "spot": spot, "open_interest": 0, "source": "yfinance",
                 "snapshot_ts": f"{MON}T23:20:00Z"} for k in (70.0, 95.0, 100.0, 999.0)]
    return fetch


def stored(path, table, day):
    with closing(sqlite3.connect(path)) as con:
        return {c for c, in con.execute(f"SELECT contract FROM {table} WHERE snap_date=?", (day,))}


def test_a_dropped_expiration_and_a_strike_outside_the_band_are_both_quoted_again(db):
    fill(db, [((FRI, 100.0, NEAR), {}), ((FRI, 95.0, FAR), {}), ((FRI, 70.0, NEAR), {}),
              ((MON, 100.0, NEAR), {"spot": 112.0})])                       # FAR rotated out, 70 left the band
    asked = []
    out = chain_archive.archive_followups(MON, db_path=db, fetcher=provider(asked))
    assert asked == [("ABC", NEAR, 112.0), ("ABC", FAR, 112.0)]
    assert stored(db, "chain_followups", MON) == {occ(95.0, FAR), occ(70.0, NEAR)}
    assert out["wanted"] == 2 and out["saved"] == 2


def test_the_table_the_studies_read_is_untouched(db):
    fill(db, [((FRI, 100.0, NEAR), {}), ((FRI, 95.0, FAR), {}), ((MON, 100.0, NEAR), {})])
    before = stored(db, "chain_snapshots", MON)
    chain_archive.archive_followups(MON, db_path=db, fetcher=provider([]))
    assert stored(db, "chain_snapshots", MON) == before == {occ(100.0, NEAR)}


def test_a_contract_stays_followed_from_one_follow_up_to_the_next(db):
    fill(db, [((THU, 95.0, FAR), {}), ((THU, 100.0, NEAR), {}), ((FRI, 100.0, NEAR), {}), ((MON, 100.0, NEAR), {})])
    chain_archive.archive_followups(FRI, db_path=db, fetcher=provider([]))
    chain_archive.archive_followups(MON, db_path=db, fetcher=provider([]))
    assert stored(db, "chain_followups", MON) == {occ(95.0, FAR)}


def test_a_contract_missed_for_one_session_is_picked_up_again(db):
    # The follow-up failed on Friday (offline); the contract was last quoted on Thursday.
    fill(db, [((THU, 95.0, FAR), {}), ((FRI, 100.0, NEAR), {}), ((MON, 100.0, NEAR), {})])
    chain_archive.archive_followups(MON, db_path=db, fetcher=provider([]))
    assert occ(95.0, FAR) in stored(db, "chain_followups", MON)


def test_expired_contracts_and_symbols_without_a_chain_today_are_not_requested(db):
    fill(db, [((FRI, 100.0, FRI), {}), ((FRI, 95.0, MON), {}), ((FRI, 95.0, FAR), {"sym": "GONE"}),
              ((FRI, 100.0, NEAR), {}), ((MON, 100.0, NEAR), {})])
    asked = []
    assert chain_archive.archive_followups(MON, db_path=db, fetcher=provider(asked))["wanted"] == 0
    assert asked == []


def test_a_second_run_only_asks_for_what_failed(db):
    fill(db, [((FRI, 95.0, FAR), {}), ((FRI, 95.0, NEAR), {}), ((MON, 100.0, NEAR), {})])
    asked = []
    out = chain_archive.archive_followups(MON, db_path=db, fetcher=provider(asked, missing={("ABC", FAR)}))
    assert out["saved"] == 1 and out["failed"] == [f"ABC {FAR}"]
    asked.clear()
    chain_archive.archive_followups(MON, db_path=db, fetcher=provider(asked))
    assert [a[:2] for a in asked] == [("ABC", FAR)]


def test_it_stops_on_a_dead_feed_and_at_the_end_of_the_window(db):
    syms = [f"S{i:02d}" for i in range(12)]
    fill(db, [((FRI, 95.0, FAR), {"sym": s}) for s in syms] + [((MON, 100.0, NEAR), {"sym": s}) for s in syms])
    asked = []
    out = chain_archive.archive_followups(MON, db_path=db, fetcher=provider(asked, missing={(s, FAR) for s in syms}))
    assert len(asked) == 6 and out["stopped"] == "feed_down"
    asked.clear()
    out = chain_archive.archive_followups(MON, db_path=db, fetcher=provider(asked), can_continue=lambda: len(asked) < 3)
    assert len(asked) == 3 and out["stopped"] == "window_closed"


def test_health_and_replay_exits_use_follow_ups_but_the_entry_menu_does_not(db, tmp_path):
    fill(db, [((FRI, 100.0, NEAR), {}), ((FRI, 95.0, FAR), {}), ((MON, 100.0, NEAR), {})])
    none = str(tmp_path / "none.db")
    when = dt.datetime(2026, 12, 14, 23, 30)

    def exits():
        return capture_health(now=when, days=1, chain_db=db, equity_db=none, study_db=none)["sessions"][0]["exit_quotes"]
    assert exits() == {"previous": FRI, "checked": 2, "not_recaptured": 1, "one_sided": 0}
    chain_archive.archive_followups(MON, db_path=db, fetcher=provider([]))
    from src import capture_health as module
    module._EXIT_CACHE.clear()
    assert exits() == {"previous": FRI, "checked": 2, "not_recaptured": 0, "one_sided": 0}

    entry = [q for q in load_replay_quotes("ABC", FRI, "put", chain_db=db) if q.expiration == FAR]
    marks = load_replay_timeline(entry, chain_db=db, equity_db=none)
    assert [(m.day, m.status, m.bid) for m in marks] == [(FRI, "Entry snapshot", 1.0), (MON, "Archived quote", 0.5)]
    assert {q.expiration for q in load_replay_quotes("ABC", MON, "put", chain_db=db)} == {NEAR}


def test_an_archive_from_before_follow_ups_is_still_readable(db, tmp_path):
    fill(db, [((FRI, 100.0, NEAR), {}), ((MON, 100.0, NEAR), {})])
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("DROP TABLE chain_followups")
    none = str(tmp_path / "none.db")
    report = capture_health(now=dt.datetime(2026, 12, 14, 23, 30), days=1, chain_db=db, equity_db=none, study_db=none)
    assert report["sessions"][0]["exit_quotes"]["not_recaptured"] == 0
    quote, = load_replay_quotes("ABC", FRI, "put", chain_db=db)
    assert load_replay_timeline([quote], chain_db=db, equity_db=none)[-1].status == "Archived quote"


def test_the_fallback_fetch_returns_every_listed_strike_for_one_expiration():
    tkr = MagicMock()
    frame = pd.DataFrame([
        {"strike": 70.0, "bid": 0.0, "ask": 0.05, "openInterest": 0, "volume": 0, "contractSymbol": "ABC270219P00070000", "impliedVolatility": 0.3},
        {"strike": 95.0, "bid": 1.0, "ask": 1.1, "openInterest": 5, "volume": 1, "contractSymbol": "ABC270219P00095000", "impliedVolatility": 0.3}])
    tkr.option_chain.return_value = MagicMock(calls=frame.iloc[0:0], puts=frame)
    with patch("yfinance.Ticker", return_value=tkr), patch("src.radar.wide_spread_rule.risk_free_rate", return_value=(0.04, "t")), \
            patch("src.structure.chain_data.cached_dividend_yield", return_value=0.0):
        rows = chain_archive.fetch_yfinance_expiration("ABC", FAR, 100.0)
    assert [(r["contract"], r["bid"]) for r in rows] == [("ABC270219P00070000", 0.0), ("ABC270219P00095000", 1.0)]
    assert rows[1]["spot"] == 100.0 and rows[1]["source"] == "yfinance" and rows[1]["delta"] < 0
