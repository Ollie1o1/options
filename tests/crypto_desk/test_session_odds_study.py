"""The registered session-odds calibration estimator on made-up data (docs/PREREG_CRYPTO_SESSION_ODDS_20261210.md)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import session_odds_study as so

HOUR = 3_600_000
DAY = 86_400_000


def ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def gbm_hourly(start_ms: int, n: int, sd: float = 0.006, seed: int = 1) -> pd.DataFrame:
    """Driftless constant-vol hourly bars with Brownian-ish highs and lows from four 15-minute steps."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, sd / 2.0, size=(n, 4))
    logp = np.cumsum(steps.ravel()).reshape(n, 4)
    prev = np.concatenate([[0.0], logp[:-1, -1]])
    hi = np.maximum(logp.max(axis=1), prev)
    lo = np.minimum(logp.min(axis=1), prev)
    t = start_ms + np.arange(n) * HOUR
    return pd.DataFrame({"open_time_ms": t, "open": 100 * np.exp(prev), "high": 100 * np.exp(hi),
                         "low": 100 * np.exp(lo), "close": 100 * np.exp(logp[:, -1]), "volume": 1.0})


def test_origins_skip_sealed_window_and_rotate_hours():
    o = so.origins()
    assert o[0] == ms("2020-11-01")                           # day 0, hour 0
    assert o[1] == ms("2020-11-02") + 5 * HOUR
    assert max(o) <= ms("2026-11-23") + 23 * HOUR
    sealed_lo, sealed_hi = ms("2022-07-01"), ms("2023-06-01")
    for t in o:
        assert t + 168 * HOUR <= sealed_lo or t - 30 * DAY >= sealed_hi
    assert min(t for t in o if t > sealed_lo) >= ms("2023-07-01")


def test_origin_fit_uses_no_future():
    h = gbm_hourly(ms("2021-01-01"), 24 * 60)
    origin = ms("2021-01-01") + 24 * 40 * HOUR
    a = so.forecast(h, origin, "BTC", n_paths=500)
    b = so.forecast(h[h["open_time_ms"] < origin], origin, "BTC", n_paths=500)
    assert a is not None and b is not None
    assert a["bands"][24]["0.8"] == b["bands"][24]["0.8"]
    assert a["touch"][(24, 0.02, "up")] == b["touch"][(24, 0.02, "up")]


def test_outcome_requires_all_hours():
    h = gbm_hourly(ms("2021-01-01"), 24 * 20)
    origin = ms("2021-01-01") + 24 * 10 * HOUR
    gap = h[h["open_time_ms"] != origin + 10 * HOUR]
    out = so.outcome(gap, origin)
    assert out[4] is not None and out[12] is None and out[168] is None


def test_counting_baseline_touch_share():
    # 30 days flat at 100 except one hour every day that spikes 1.5% up: every 24h window touches +1%.
    n = 24 * 31
    t = ms("2021-01-01") + np.arange(n) * HOUR
    high = np.full(n, 100.0)
    high[::24] = 101.5
    h = pd.DataFrame({"open_time_ms": t, "open": 100.0, "high": high, "low": 100.0, "close": 100.0, "volume": 1.0})
    base = so.baseline(h, int(t[-1]) + HOUR)
    assert base["touch"][(24, 0.01, "up")] == pytest.approx(1.0)
    assert base["touch"][(24, 0.01, "down")] == pytest.approx(0.0)
    assert base["touch"][(4, 0.01, "up")] == pytest.approx(4 / 24, abs=0.01)


def test_coverage_on_model_generated_paths_is_near_nominal():
    start = ms("2021-01-01")
    h = gbm_hourly(start, 24 * 400, seed=3)
    origins = [start + (31 + d) * DAY + (5 * d % 24) * HOUR for d in range(300)]
    res = so.evaluate({"BTC": h}, origin_list=origins, n_paths=1500)
    cov80 = res["coins"]["BTC"]["horizons"]["24"]["coverage"]["0.8"]["coverage"]
    assert cov80 == pytest.approx(0.8, abs=0.08)
    assert res["coins"]["BTC"]["n_origins"] == 300


def test_reading_rules():
    ok_cov = {"coverage": {b: {"ok": True} for b in ("0.5", "0.8", "0.95")}}
    bad_cov = {"coverage": {"0.5": {"ok": True}, "0.8": {"ok": False}, "0.95": {"ok": True}}}
    good = {"horizons": {"24": ok_cov, "72": ok_cov}, "rule_skill": {"low": 0.01}}
    assert so.reading(good) == "PASS"
    assert so.reading({**good, "rule_skill": {"low": -0.01}}) == "FAIL"
    assert so.reading({**good, "horizons": {"24": ok_cov, "72": bad_cov}}) == "FAIL"


def test_tolerance_uses_effective_n():
    assert so.tolerance(0.8, 1000, 72) == pytest.approx(2.5 * np.sqrt(0.16 / (1000 / 3)))
    assert so.tolerance(0.8, 1000, 24) == pytest.approx(2.5 * np.sqrt(0.16 / 1000))


def test_cli_refuses_a_second_run(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from src.cli.main import cli

    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "crypto_session_odds_20990101T000000.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("src.paths.repo_path", lambda p: str(tmp_path / p))
    res = CliRunner().invoke(cli, ["crypto", "validate-session-odds", "--run", "--data-dir", str(tmp_path)])
    assert res.exit_code == 1
    assert "already been made" in res.output


def test_cli_without_run_prints_counts_only(tmp_path):
    from click.testing import CliRunner

    from src.cli.main import cli

    res = CliRunner().invoke(cli, ["crypto", "validate-session-odds", "--data-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert '"registered_origins"' in res.output
