"""Offline unit tests for macro_calendar and macro_study."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np

from src.odds import macro_calendar as mc
from src.odds import macro_study as ms


def test_deterministic_structure_events():
    # Dec 2026: 3rd Friday is Dec 18 (Quad Witching), last Friday is Dec 25 (Deribit Quarterly)
    eq = mc.structure_events_between(dt.date(2026, 12, 1), dt.date(2026, 12, 31), asset_class="equity")
    kinds = {(e.date, e.kind) for e in eq}
    assert ("2026-12-18", "QUAD_WITCH") in kinds
    assert any(e.kind == "VIX_EXP" for e in eq)

    cr = mc.structure_events_between(dt.date(2026, 12, 1), dt.date(2026, 12, 31), asset_class="crypto")
    assert ("2026-12-25", "DERIBIT_QUARTERLY") in {(e.date, e.kind) for e in cr}


def test_fed_and_fred_parsers():
    hist_html = "<h5>January 31-February 1 Meeting - 1995</h5><h5>March 28 Meeting - 1995</h5>"
    assert mc.parse_fed_historical_html(hist_html, 1995) == ["1995-02-01", "1995-03-28"]

    curr_html = (
        "<h4>2026 FOMC Meetings</h4>"
        '<div class="fomc-meeting__month"><strong>Jan/Feb</strong></div>'
        '<div class="fomc-meeting__date">31-1</div>'
        '<div class="fomc-meeting__month"><strong>December</strong></div>'
        '<div class="fomc-meeting__date">8-9*</div>'
    )
    assert mc.parse_fed_calendars_html(curr_html) == ["2026-02-01", "2026-12-09"]

    fred_json = json.dumps({"release_dates": [{"date": "1993-12-10"}, {"date": "1994-01-13"}, {"date": "2015-12-15"}]})
    assert mc.parse_fred_release_dates(fred_json, min_year=1994) == ["1994-01-13", "2015-12-15"]


def test_macro_study_runs_cleanly_on_synthetic_data(tmp_path):
    # Build synthetic 900-session OHLCV ending 2015-12-31 with amplified moves on synthetic macro dates.
    rng = np.random.default_rng(123)
    dates = []
    cur = dt.date(2015, 12, 31)
    while len(dates) < 900:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= dt.timedelta(days=1)
    dates.reverse()

    macro_days = set(dates[10::10])
    rets = np.array([rng.normal(0.0, 0.025 if d in macro_days else 0.01) for d in dates])
    closes = 100.0 * np.exp(np.cumsum(rets))

    odb = tmp_path / "ohlcv.db"
    con = sqlite3.connect(str(odb))
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    con.executemany(
        "INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
        [("SPY", d, float(c), float(c * 1.008), float(c * 0.992), 1e7) for d, c in zip(dates, closes)],
    )
    con.commit()
    con.close()

    cal_path = tmp_path / "cal.json"
    cal_path.write_text(json.dumps({"events": {"FOMC": sorted(macro_days), "CPI": [], "NFP": []}}), encoding="utf-8")

    res = ms.run_study(
        tickers=("SPY",),
        ohlcv_db=str(odb),
        calendar_path=str(cal_path),
        end_date="2015-12-31",
        n_paths=400,
    )
    assert res["total_windows"] > 50
    assert res["macro_windows"] > 20
    assert res["k_event_median"] > 1.5
    assert res["verdict"] in ("PASS", "FAIL")
