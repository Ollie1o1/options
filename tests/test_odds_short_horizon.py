"""The 1 to 3 session ETF Odds check, on synthetic prices only (docs/PREREG_ODDS_SHORT_HORIZON_20261221.md)."""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List

import numpy as np
import pytest

from src.odds import short_horizon_study as s


def _dates(n: int, end: dt.date = dt.date(2016, 6, 30)) -> List[str]:
    out: List[str] = []
    d = end
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= dt.timedelta(days=1)
    return out[::-1]


def test_no_window_reaches_past_2015():
    dates = _dates(600)
    idx = s.origins(dates)
    assert idx and max(dates[i + 3] for i in idx) <= "2015-12-31"
    weeks = [dt.date.fromisoformat(dates[i]).isocalendar()[:2] for i in idx]
    assert len(weeks) == len(set(weeks))


def test_the_registered_universe_is_the_16_unread_etfs():
    from src.odds.equity_study import ETFS
    from src.odds.v2_study import TICKERS as SPENT

    assert set(s.TICKERS) == set(ETFS) - set(SPENT) - {"SPY", "QQQ", "IWM"} and len(s.TICKERS) == 16


def _rows(vol_said: float, vol_true: float, n: int = 900, seed: int = 1) -> List[Dict[str, Any]]:
    """Forecasts from one volatility and outcomes from another, both by simulation."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    for k in range(n):
        row: Dict[str, Any] = {"ticker": "T", "date": f"d{k:04d}", "fallback": False}
        scale = 1.0 if k % 2 else 2.0                       # the model knows the calm weeks from the wild ones
        for h in s.HORIZONS:
            lv = s.levels(h)

            def fc(v: float) -> Dict[str, Any]:
                p = rng.normal(0.0, v * np.sqrt(h), 800)
                return {"bands": {c: (float(np.quantile(p, (1 - c) / 2)), float(np.quantile(p, (1 + c) / 2))) for c in s.BANDS},
                        "touch": {name: float(np.mean(p >= x) if x >= 0 else np.mean(p <= x)) for name, x in lv}}

            end = float(rng.normal(0.0, vol_true * scale * np.sqrt(h)))
            row[str(h)] = {**fc(vol_said * scale), "base": fc(vol_said * 1.5),
                           "out": {"end": end, "high": max(end, 0.0), "low": min(end, 0.0)}}
        rows.append(row)
    return rows


def test_a_model_that_knows_the_volatility_passes_and_one_that_understates_it_fails():
    good = s.score(_rows(0.02, 0.02, n=2500), 2, n_boot=400)
    assert good["checks"]["ranges"] and good["checks"]["beats_counting"], good
    bad = s.score(_rows(0.012, 0.02), 2, n_boot=400)
    assert not bad["pass"] and not bad["checks"]["ranges"]


def test_small_buckets_are_reported_but_not_judged():
    got = s.score(_rows(0.02, 0.02, n=60), 1, n_boot=200)
    assert all(not b["tested"] and b["ok"] is None for b in got["buckets"])


def test_an_empty_sample_never_passes():
    assert s.score([{"ticker": "T", "date": "d", "skip": "too_little_history"}], 1)["pass"] is False


def test_main_does_nothing_without_run(capsys: pytest.CaptureFixture[str]):
    assert s.main([]) == 0 and "--run" in capsys.readouterr().out
