"""Forward record of Decision Hub picks: idempotent recording, counts-only before the read date, frozen grading."""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List
from zoneinfo import ZoneInfo

import pytest

from src.decision_hub import pick_log as pl

ET = ZoneInfo("America/New_York")


def _ms(day: dt.date, hour: int = 12) -> int:
    return int(dt.datetime(day.year, day.month, day.day, hour, tzinfo=ET).timestamp() * 1000)


def _item(symbol: str, signal_id: str, *, asset_class: str = "equity", direction: str = "bull",
          horizon_days: float = 7.0) -> Dict[str, Any]:
    return {
        "asset_class": asset_class, "symbol": symbol, "direction": direction, "badge": "X", "signal_id": signal_id,
        "evidence": {"status": "UNTESTED"}, "ref_px": 100.0, "ref_asof": "2026-12-04", "ref_source": "equity_ohlcv",
        "evaluate_params": {"horizon_days": horizon_days, "stop_pct": 0.05},
    }


def _finder(t1: List[Dict[str, Any]], t2: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {"tier1_proven": list(t1), "tier2_confluence": list(t2), "tier3_on_deck": []}


def _mondays(first: dt.date, n: int) -> List[dt.date]:
    return [first + dt.timedelta(weeks=i) for i in range(n)]


def _weekday_closes(start: dt.date, end: dt.date, *, growth: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    d, k = start, 0
    while d <= end:
        if d.weekday() < 5:
            out[d.isoformat()] = 100.0 * (1.0 + growth) ** k
            k += 1
        d += dt.timedelta(days=1)
    return out


def test_record_is_idempotent_per_et_day(tmp_path: Path) -> None:
    db = str(tmp_path / "picks.db")
    out = _finder([_item("XLK", "core_sleeve")], [_item("AAPL", "equity_lens_confluence")])
    day = dt.date(2026, 12, 7)
    assert pl.record_picks(out, now_ms=_ms(day), db_path=db) == {"seen": 2, "new": 2}
    assert pl.record_picks(out, now_ms=_ms(day, 15), db_path=db) == {"seen": 2, "new": 0}
    assert pl.record_picks(out, now_ms=_ms(day + dt.timedelta(days=1)), db_path=db)["new"] == 2
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT tier, signal_id, symbol, ref_px FROM picks ORDER BY et_date, tier").fetchall()
    assert rows[0] == (1, "core_sleeve", "XLK", 100.0) and len(rows) == 4


def test_report_is_counts_only_before_the_read_date(tmp_path: Path) -> None:
    db = str(tmp_path / "picks.db")
    for d in _mondays(dt.date(2026, 12, 7), 30):
        pl.record_picks(_finder([], [_item("AAA", "equity_lens_confluence")]), now_ms=_ms(d), db_path=db)

    def explode(_ac: str, _sym: str) -> Dict[str, float]:
        raise AssertionError("no price may be read before the read date")

    rep = pl.forward_report(today=dt.date(2027, 5, 31), db_path=db, closes_fn=explode)
    assert rep["locked"] is True and "results" not in rep
    assert rep["counts"]["rows"] == 30 and rep["counts"]["weeks"] == 30
    assert rep["read_not_before"] == "2027-06-01"


def test_report_grades_synthetic_prices_after_the_read_date(tmp_path: Path) -> None:
    db = str(tmp_path / "picks.db")
    for d in _mondays(dt.date(2026, 12, 7), 27):
        pl.record_picks(_finder([], [_item("AAA", "equity_lens_confluence")]), now_ms=_ms(d), db_path=db)
    closes = {
        "AAA": _weekday_closes(dt.date(2026, 12, 1), dt.date(2027, 8, 31), growth=0.01),
        "SPY": _weekday_closes(dt.date(2026, 12, 1), dt.date(2027, 8, 31), growth=0.0),
    }
    rep = pl.forward_report(today=dt.date(2027, 7, 1), db_path=db, closes_fn=lambda _ac, sym: closes[sym])
    assert rep["locked"] is False
    t2 = rep["results"]["tier2"]
    # 7 calendar days -> 5 sessions; entry the session after the record date; SPY flat; 10 bps cost
    expected = 5 * math.log(1.01) - 0.001
    assert t2["n_weeks"] == 27 and t2["mean"] == pytest.approx(expected)
    assert t2["ci_decision"][0] == pytest.approx(expected) and t2["ci_decision"][1] == pytest.approx(expected)
    assert rep["results"]["by_signal"]["equity_lens_confluence"]["n_weeks"] == 27


def test_bear_picks_are_graded_on_the_short_side(tmp_path: Path) -> None:
    db = str(tmp_path / "picks.db")
    for d in _mondays(dt.date(2026, 12, 7), 27):
        pl.record_picks(_finder([], [_item("SOL", "crypto_compass_confluence", asset_class="crypto",
                                           direction="bear", horizon_days=3.0)]), now_ms=_ms(d), db_path=db)
    days = [dt.date(2026, 12, 1) + dt.timedelta(days=i) for i in range(300)]
    sol = {d.isoformat(): 100.0 * 1.02 ** i for i, d in enumerate(days)}
    btc = {d.isoformat(): 100.0 for d in days}
    rep = pl.forward_report(today=dt.date(2027, 7, 1), db_path=db,
                            closes_fn=lambda _ac, sym: {"SOL": sol, "BTC": btc}[sym])
    # A 3-day short against a 2%/day riser loses 3 x ln(1.02) plus 20 bps
    assert rep["results"]["tier2"]["mean"] == pytest.approx(-3 * math.log(1.02) - 0.002)


def test_crypto_trend_rows_are_read_with_the_rest_since_the_2026_12_16_amendment(tmp_path: Path) -> None:
    # They were held back to 2028-01-03; docs/AMENDMENT_SEQUENTIAL_READS_20261216.md reads them on 2027-06-01.
    db = str(tmp_path / "picks.db")
    for d in _mondays(dt.date(2026, 12, 7), 27):
        out = _finder([_item("BTC", "btc_trend_long", asset_class="crypto")], [_item("AAA", "equity_lens_confluence")])
        pl.record_picks(out, now_ms=_ms(d), db_path=db)
    first, last = dt.date(2026, 12, 1), dt.date(2027, 8, 31)
    closes = {
        ("equity", "AAA"): _weekday_closes(first, last, growth=0.01),
        ("equity", "SPY"): _weekday_closes(first, last, growth=0.0),
        ("crypto", "BTC"): {(first + dt.timedelta(days=i)).isoformat(): 100.0 for i in range((last - first).days + 1)},
    }
    priced: set = set()

    def fn(ac: str, sym: str) -> Dict[str, float]:
        priced.add(ac)
        return closes[(ac, sym)]

    assert pl.forward_report(today=dt.date(2027, 5, 31), db_path=db, closes_fn=fn)["locked"] and not priced
    rep = pl.forward_report(today=dt.date(2027, 7, 1), db_path=db, closes_fn=fn)
    assert rep["results"]["excluded_until"] == {} and "btc_trend_long" in rep["results"]["by_signal"]
    assert priced == {"equity", "crypto"}


def test_finder_records_to_the_env_database_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.decision_hub.engine import DecisionHub
    from src.topdown.best_action import ActionCard, BestActionBundle

    db = tmp_path / "env_picks.db"
    monkeypatch.setenv(pl.DB_PATH_ENV, str(db))
    best = BestActionBundle(
        as_of="2026-12-01", execution_window="MIDDAY", execution_note="",
        actions=[ActionCard("TFSA_CORE", "TFSA", "PROVEN", "Hold XLK", "p", "w", tickers=("XLK",))],
    )
    dh = DecisionHub(equity_hub_loader=lambda: None, equity_best_loader=lambda _h: best, crypto_desk_loader=lambda: None,
                     ohlcv_db=str(tmp_path / "none.db"), chain_db=str(tmp_path / "none2.db"),
                     journal_db=str(tmp_path / "j.db"), clock=lambda: _ms(dt.date(2026, 12, 7)) / 1000.0)
    out = dh.finder(asset_filter="equity")
    assert out["pick_log"]["new"] >= 1
    with sqlite3.connect(str(db)) as con:
        assert con.execute("SELECT COUNT(*) FROM picks").fetchone()[0] >= 1


def test_nonpositive_benchmark_returns_none_and_cli_accepts_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    unit = {"et_date": "2026-12-07", "asset_class": "equity", "symbol": "AAA", "direction": "bull",
            "horizon_days": 7.0, "recorded_ms": _ms(dt.date(2026, 12, 7))}
    aaa = _weekday_closes(dt.date(2026, 12, 1), dt.date(2026, 12, 31), growth=0.01)
    bad_spy = {d: 0.0 for d in aaa}
    assert pl.pick_outcome(unit, lambda _ac, sym: aaa if sym == "AAA" else bad_spy, today="2026-12-31") is None

    monkeypatch.setenv(pl.DB_PATH_ENV, str(tmp_path / "cli_picks.db"))
    assert pl.main(["--report"]) == 0
    assert '"locked": true' in capsys.readouterr().out


def test_the_evening_run_marks_every_pick_it_saw(tmp_path: Path) -> None:
    # Amendment 2026-12-03: the evening research job records the stock picks whether or not anyone looks.
    db = str(tmp_path / "picks.db")
    day = dt.date(2026, 12, 7)
    pl.record_picks(_finder([_item("XLK", "core_sleeve")], []), now_ms=_ms(day), db_path=db)
    evening = _finder([_item("XLK", "core_sleeve")], [_item("AAPL", "equity_lens_confluence")])
    assert pl.record_picks(evening, now_ms=_ms(day, 20), db_path=db, scheduled=True) == {"seen": 2, "new": 1}
    with sqlite3.connect(db) as con:
        rows = con.execute("SELECT symbol, scheduled, recorded_ms FROM picks ORDER BY symbol").fetchall()
    # The first sighting keeps its time; the flag only says the evening run saw it too.
    assert rows == [("AAPL", 1, _ms(day, 20)), ("XLK", 1, _ms(day))]
    pl.record_picks(_finder([], [_item("MSFT", "equity_lens_confluence")]), now_ms=_ms(day, 22), db_path=db)
    counts = pl.forward_report(today=day, db_path=db)["counts"]
    assert counts["scheduled_rows"] == 2 and counts["scheduled_days"] == 1 and counts["rows"] == 3


def test_a_database_from_before_the_amendment_gains_the_flag(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as con:
        con.execute(pl._SCHEMA.replace(",\n    scheduled INTEGER NOT NULL DEFAULT 0", ""))
        con.execute("INSERT INTO picks VALUES ('2026-12-07',2,'s','equity','AAA','bull','X','UNTESTED',"
                    "7,0.05,100,'2026-12-07','equity_ohlcv',1)")
    pl.ensure_db(str(db))
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT scheduled FROM picks").fetchall() == [(0,)]


def test_the_schedule_only_result_is_context_after_the_read_date(tmp_path: Path) -> None:
    db = str(tmp_path / "picks.db")
    for i, d in enumerate(_mondays(dt.date(2026, 12, 7), 27)):
        pl.record_picks(_finder([], [_item("AAA", "equity_lens_confluence")]), now_ms=_ms(d), db_path=db,
                        scheduled=i % 3 == 0)
    closes = {
        "AAA": _weekday_closes(dt.date(2026, 12, 1), dt.date(2027, 8, 31), growth=0.01),
        "SPY": _weekday_closes(dt.date(2026, 12, 1), dt.date(2027, 8, 31), growth=0.0),
    }
    rep = pl.forward_report(today=dt.date(2027, 7, 1), db_path=db, closes_fn=lambda _ac, sym: closes[sym])
    assert rep["results"]["tier2"]["n_weeks"] == 27
    context = rep["results"]["schedule_only"]
    assert context["tier2"]["n_weeks"] == 9 and "decides nothing" in context["note"]


def test_record_scheduled_runs_the_stock_finder_only(tmp_path: Path) -> None:
    from src.decision_hub.engine import DecisionHub
    from src.topdown.best_action import ActionCard, BestActionBundle

    db = str(tmp_path / "picks.db")
    best = BestActionBundle(
        as_of="2026-12-01", execution_window="MIDDAY", execution_note="",
        actions=[ActionCard("TFSA_CORE", "TFSA", "PROVEN", "Hold XLK", "p", "w", tickers=("XLK",))],
    )

    def no_crypto() -> None:
        raise AssertionError("the evening run must not build or refresh the crypto desk")

    def hub() -> DecisionHub:
        return DecisionHub(equity_hub_loader=lambda: None, equity_best_loader=lambda _h: best,
                           crypto_desk_loader=no_crypto, ohlcv_db=str(tmp_path / "none.db"),
                           chain_db=str(tmp_path / "none2.db"), journal_db=str(tmp_path / "j.db"),
                           clock=lambda: _ms(dt.date(2026, 12, 7), 20) / 1000.0, pick_log_db=db)
    logged = pl.record_scheduled(hub_factory=hub)
    assert logged["new"] >= 1
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT DISTINCT asset_class, scheduled FROM picks").fetchall() == [("equity", 1)]
