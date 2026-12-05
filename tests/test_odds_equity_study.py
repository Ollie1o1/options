"""The registered stock and ETF odds check, on synthetic data only."""
import datetime as dt
import math

import numpy as np
import pandas as pd

from src.odds import equity_study as st


def _sessions(n, start=dt.date(2012, 1, 2)):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return out


def _garch_frame(n=2900, seed=1, a=0.08, b=0.9, var=0.0001):
    rng = np.random.default_rng(seed)
    s2, r = var, np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = (1 - a - b) * var + a * r[t] ** 2 + b * s2
    c = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"date": _sessions(n), "close": c, "high": c * 1.003, "low": c * 0.997, "volume": 1e6})


def test_origins_are_week_ends_and_long_ones_do_not_overlap():
    dates = _sessions(2900)
    o5 = st.origins(dates, "2016-01-01", 5)
    assert all(dt.date.fromisoformat(dates[i]).weekday() == 4 for i in o5)
    assert dates[o5[0]] == "2016-01-01"          # synthetic sessions have no holidays
    o21 = st.origins(dates, "2016-01-01", 21)
    assert all(b - a >= 21 for a, b in zip(o21, o21[1:]))
    assert all(i + 21 < len(dates) for i in o21)


def test_history_count_and_outcome():
    c = 100 * 1.01 ** np.arange(1200)
    hc = st.history_count(c, c, c, 1100, 5, st.levels(5))
    assert hc["touch"]["up5"] == 1.0 and hc["touch"]["up10"] == 0.0 and hc["touch"]["down2.5"] == 0.0
    o = st.outcome(c, c * 1.02, c * 0.98, 1100, 5)
    assert math.isclose(o["end"], 5 * math.log(1.01))


def test_constant_vol_matches_the_decision_hub_rv20():
    c = 100 * np.exp(np.cumsum(np.random.default_rng(2).standard_normal(100) * 0.01))
    f = st.constant_vol(c, 80, 5, st.levels(5))
    sd = np.std(np.diff(np.log(c[59:81])), ddof=1)
    assert math.isclose(f["sigma"], sd * math.sqrt(5))


def test_score_resamples_whole_dates():
    rows = []
    for d in range(40):
        for t in range(10):
            end = 0.0 if d % 2 else 0.5
            rows.append({"date": f"2020-01-{d:02d}", "out": {"end": end, "high": max(end, 0), "low": 0.0},
                         "model": {"bands": {c: (-0.1, 0.1) for c in st.BANDS}, "touch": {n: 0.5 for n, _ in st.levels(5)}},
                         "b0": {"bands": {c: (-0.1, 0.1) for c in st.BANDS}, "touch": {n: 0.5 for n, _ in st.levels(5)}}})
    s = st.score(rows, "model", 5)
    assert s["dates"] == 40 and math.isclose(s["coverage"]["50"]["coverage"], 0.5)
    # Ten copies a date add no information: the error is that of 40 independent dates
    assert 0.06 < s["coverage"]["50"]["se"] < 0.10
    assert s["skill_vs_history"]["skill"] == 0.0


def test_end_to_end_on_synthetic_prices():
    frames = {"SPY": _garch_frame(seed=1), "QQQ": _garch_frame(seed=2)}
    stock = _garch_frame(seed=3)
    dates = stock["date"].tolist()
    reacts = list(range(1200, 2890, 63))
    c = stock["close"].to_numpy().copy()
    rng = np.random.default_rng(5)
    for i in reacts:
        c[i:] *= math.exp(rng.choice([-1, 1]) * 0.06)
    stock["close"], stock["high"], stock["low"] = c, c * 1.003, c * 0.997
    frames["AAA"] = stock
    accepted = {"AAA": [f"{dates[i]}T12:00:00.000Z" for i in reacts]}      # 07:00 New York: reacts that session
    out = st.evaluate(frames, ["AAA"], accepted, n_paths=1500, workers=1, basket=False)
    a5 = out["universes"]["A"]["H5"]["model"]
    assert a5["n"] > 100 and 0.3 < a5["coverage"]["50"]["coverage"] < 0.7
    b5 = out["universes"]["B"]["H5"]
    assert b5["earnings_windows"]["n"] > 10 and b5["other_windows"]["n"] > 10
    assert out["earnings_reactions"]["5%"]["n"] > 10
    assert out["verdict"]["A"] in ("PASS", "FAIL")
