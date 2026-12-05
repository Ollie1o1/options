"""The registered stock and ETF Odds model, and its SEC earnings dates, on synthetic data."""
import datetime as dt
import math

import numpy as np
import pandas as pd

from src.odds import earnings as er
from src.odds import equity_model as em


def _sessions(n: int, start=dt.date(2015, 1, 2)):
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return out


def _frame(n: int = 1400, seed: int = 1, vol: float = 0.012) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(n) * vol
    close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"date": _sessions(n), "close": close, "high": close * 1.004, "low": close * 0.996,
                         "volume": 1e6})


def test_fit_returns_window_gaps_and_reactions():
    df = _frame()
    r = em.fit_returns(df, 1200)
    assert len(r) == em.SESSIONS - 1 - 0                  # weekends are not gaps (3 days)
    df2 = df.drop(index=list(range(1100, 1104))).reset_index(drop=True)   # a 6-day hole
    assert len(em.fit_returns(df2, 1196)) == em.SESSIONS - 2
    without = em.fit_returns(df, 1200, reaction_idx=[1150, 1180])
    assert len(without) == len(r) - 2
    c = df["close"].to_numpy()
    assert math.log(c[1150] / c[1149]) not in set(without.tolist())


def test_reaction_returns_keeps_the_last_twelve_before_the_origin():
    df = _frame()
    idx = list(range(300, 1300, 60))
    got = em.reaction_returns(df, 1000, idx)
    c = df["close"].to_numpy()
    want = [math.log(c[i] / c[i - 1]) for i in idx if i <= 1000][-12:]
    assert np.allclose(got, want)


def test_without_a_jump_the_paths_are_the_crypto_engines():
    df = _frame()
    f = em.forecast(df, 1200, 5, seed=3, n_paths=2000)
    g = em.core.simulate(f.fit, 5, n_paths=2000, seed=3)
    assert np.array_equal(f.paths.close, g.close) and f.jump_day is None


def test_an_earnings_jump_lands_on_its_session_with_both_signs():
    df = _frame()
    reactions = list(range(400, 1200, 63))
    c = df["close"].to_numpy()
    c[reactions] = c[[i - 1 for i in reactions]] * 1.12          # every past reaction was +12%
    df["close"] = c
    f = em.forecast(df, 1200, 5, seed=4, n_paths=20_000, reaction_idx=reactions, future_reaction=2)
    assert f.jump_day == 2
    day = f.paths.close[:, 2] - f.paths.close[:, 1]
    assert np.allclose(np.abs(day), math.log(1.12))                # the reaction session is exactly a past reaction
    assert 0.45 < np.mean(day > 0) < 0.55                          # with a random sign: no direction


def test_too_few_past_reactions_means_no_jump():
    df = _frame()
    f = em.forecast(df, 1200, 5, seed=4, n_paths=1000, reaction_idx=[1100, 1150], future_reaction=1)
    assert f.jump_day is None and f.jump_short


def test_too_little_history():
    assert em.forecast(_frame(400), 399, 5, seed=1, n_paths=100) is None


def test_nyse_calendar():
    h = em.nyse_holidays(2026)
    assert dt.date(2026, 4, 3) in h                               # Good Friday
    assert dt.date(2026, 11, 26) in h and dt.date(2026, 12, 25) in h
    assert dt.date(2026, 7, 3) in h                               # July 4 on a Saturday
    s = em.sessions_between(dt.date(2026, 12, 4), dt.date(2026, 12, 31))
    assert dt.date(2026, 12, 25) not in s and len(s) == 18


def test_reaction_date_uses_the_new_york_close():
    assert er.reaction_date("2026-11-02T21:30:23.000Z") == dt.date(2026, 11, 3)     # 16:30 New York
    assert er.reaction_date("2026-10-28T11:05:00.000Z") == dt.date(2026, 10, 28)    # 07:05 New York
    sessions = ["2026-10-30", "2026-11-02", "2026-11-03"]
    assert er.reaction_indices(sessions, ["2026-10-30T21:00:00.000Z"]) == [1]      # Friday after close -> Monday


def test_filings_202_reads_every_page_and_only_item_202():
    pages = {
        "https://data.sec.gov/submissions/CIK0000000001.json": {"filings": {
            "recent": {"form": ["8-K", "8-K", "10-Q"], "items": ["2.02,9.01", "5.02", ""],
                       "acceptanceDateTime": ["2025-01-30T21:00:00.000Z", "2025-02-01T12:00:00.000Z", "x"]},
            "files": [{"name": "old.json", "filingTo": "2016-12-31"}, {"name": "older.json", "filingTo": "2009-01-01"}]}},
        "https://data.sec.gov/submissions/old.json": {"form": ["8-K"], "items": ["2.02"],
                                                      "acceptanceDateTime": ["2016-04-28T20:05:00.000Z"]},
    }
    got = er.filings_202(1, fetch=lambda u: pages[u])
    assert got == ["2016-04-28T20:05:00.000Z", "2025-01-30T21:00:00.000Z"]
