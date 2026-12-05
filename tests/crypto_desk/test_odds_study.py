"""The registered calibration check of the Odds model, on synthetic data only."""
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.crypto_desk import odds_study as st

DAY = st.DAY_MS


def _frame(start_ms: int, closes, highs=None, lows=None) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame({
        "open_time_ms": [start_ms + i * DAY for i in range(n)],
        "open": closes, "high": highs if highs is not None else closes,
        "low": lows if lows is not None else closes, "close": closes, "volume": [1.0] * n,
    })


def _flat(start: int, end: int) -> pd.DataFrame:
    return _frame(start, [100.0] * ((end - start) // DAY))


def test_origins_are_mondays_and_skip_the_holdout():
    df = _flat(st._ms(2019, 12, 1), st._ms(2024, 7, 1))
    o = st.origins(df, cutoff_ms=st._ms(2024, 7, 1))
    assert o["evaluated"][0] == st._ms(2020, 1, 6)
    assert all(((t // DAY) + 3) % 7 == 0 for t in o["evaluated"])          # 1970-01-01 was a Thursday
    assert st._ms(2023, 5, 22) in o["evaluated"] and st._ms(2023, 5, 29) in o["holdout"]
    assert st._ms(2024, 4, 22) in o["holdout"] and st._ms(2024, 4, 29) in o["evaluated"]
    assert not o["missing_bar"]


def test_an_incomplete_week_is_not_an_origin_and_a_gap_is_counted():
    df = _flat(st._ms(2019, 12, 1), st._ms(2020, 2, 1))
    df = df[df["open_time_ms"] != st._ms(2020, 1, 15)]
    o = st.origins(df, cutoff_ms=st._ms(2020, 1, 26))
    assert st._ms(2020, 1, 13) in o["missing_bar"]
    assert st._ms(2020, 1, 20) not in o["evaluated"] + o["holdout"] + o["missing_bar"]   # ends 01-27


def test_outcome_reads_the_week_from_the_previous_close():
    start = st._ms(2020, 1, 5)
    closes = [100, 101, 102, 103, 104, 105, 106, 110]
    highs = [100, 101, 120, 103, 104, 105, 106, 110]
    lows = [100, 101, 102, 80, 104, 105, 106, 110]
    o = st.outcome(_frame(start, closes, highs, lows), st._ms(2020, 1, 6))
    assert o["p0"] == 100
    assert math.isclose(o["end"], math.log(1.10))
    assert math.isclose(o["high"], math.log(1.20)) and math.isclose(o["low"], math.log(0.80))
    assert st.touched(o, math.log(1.2)) == 1 and st.touched(o, math.log(0.8)) == 1 and st.touched(o, math.log(0.79)) == 0


def test_history_count_counts_every_complete_window():
    start = st._ms(2016, 1, 1)
    closes = list(100 * 1.01 ** np.arange(2000))
    df = _frame(start, closes)
    b0 = st.history_count(df, start + 1800 * DAY)
    assert b0["windows"] == st.om.WINDOW_DAYS - 7
    assert b0["touch"]["up5"] == 1.0 and b0["touch"]["up20"] == 0.0 and b0["touch"]["down5"] == 0.0
    lo, hi = b0["bands"][0.8]
    assert math.isclose(lo, 7 * math.log(1.01)) and math.isclose(hi, 7 * math.log(1.01))


def test_dvol_forecast_uses_the_day_before_and_the_driftless_barrier():
    origin = st._ms(2022, 3, 7)
    dvol = pd.DataFrame({"open_time_ms": [origin - DAY, origin], "dvol": [73.0, 999.0]})
    f = st.dvol_forecast(dvol, origin)
    s7 = 0.73 * math.sqrt(7 / 365)
    assert math.isclose(f["sigma7"], s7)
    assert math.isclose(f["touch"]["down10"], 2 * norm.cdf(math.log(0.9) / s7))
    assert math.isclose(f["bands"][0.8][1], norm.ppf(0.9) * s7)
    assert st.dvol_forecast(dvol, origin + 7 * DAY) is None


def test_tolerance_and_skill():
    assert math.isclose(st.tolerance(0.5, 100), 2.5 * 0.05)
    same = np.array([0.2, 0.3, 0.1, 0.4])
    s = st.skill(same, same, n_boot=200)
    assert s["skill"] == 0 and s["low"] <= 0 <= s["high"]
    better = st.skill(np.full(50, 0.1), np.full(50, 0.2), n_boot=200)
    assert math.isclose(better["skill"], 0.5) and better["low"] > 0


def test_download_pages_through_bitstamp_and_drops_empty_bars():
    calls = []

    def fake(url, params):
        calls.append(params["start"])
        t0 = params["start"]
        bars = [{"timestamp": str(t0 + i * 86_400), "open": "1", "high": "2", "low": "0.5", "close": "1.5",
                 "volume": "0" if i == 1 else "3"} for i in range(params["limit"])]
        return {"data": {"ohlc": bars}}

    start = st._ms(2020, 1, 1)
    df = st.download_daily("btcusd", start, start + 1500 * DAY, get=fake)
    assert len(calls) == 2 and len(df) == 1498                              # one empty bar per page
    assert df["open_time_ms"].is_monotonic_increasing


def test_evaluate_coin_end_to_end_on_synthetic_garch_prices():
    rng = np.random.default_rng(3)
    n, a, b, var = 1900, 0.1, 0.85, 0.0009
    s2, r = var, np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = (1 - a - b) * var + a * r[t] ** 2 + b * s2
    closes = 100 * np.exp(np.cumsum(r))
    start = st._ms(2015, 2, 1)
    df = _frame(start, list(closes), list(closes * 1.01), list(closes * 0.99))
    cutoff = start + n * DAY
    res = st.evaluate_coin(df, "BTC", cutoff_ms=cutoff, n_paths=2000, first_ms=st._ms(2020, 1, 6))
    assert res["origins"]["evaluated"] > 10
    for c in ("50", "80", "95"):
        assert 0 <= res["model"]["coverage"][c]["coverage"] <= 1
    assert res["trade_lab"]["n"] == res["origins"]["evaluated"]
    assert res["options_market"]["n"] == 0
    assert isinstance(res["pass"], bool) and "_rows" in res
