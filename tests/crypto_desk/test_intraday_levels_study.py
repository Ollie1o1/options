"""The registered intraday levels estimator on made-up bars (docs/PREREG_CRYPTO_INTRADAY_LEVELS_20261210.md)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import intraday_levels_study as st

BAR = 900_000
HOUR = 3_600_000
DAY = 86_400_000


def ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def arr(*xs):
    return np.array(xs, dtype=float)


# ── windows and alignment ───────────────────────────────────────────────────


def test_phase_windows_are_disjoint_and_end_before_2023_06():
    d, h = st.PHASES["discovery"], st.PHASES["holdout"]
    assert d.end == h.start == ms("2022-07-01")
    assert h.end == ms("2023-06-01")
    assert d.load_from == ms("2020-09-01") and h.load_from == ms("2022-05-01")
    assert d.start == ms("2020-10-01")


def test_oi_alignment_uses_latest_row_no_older_than_a_bar():
    t = np.array([0, BAR, 2 * BAR], dtype=np.int64)                      # bar closes at BAR, 2BAR, 3BAR
    m = pd.DataFrame({"ts_ms": [BAR - 5 * 60_000, BAR, 2 * BAR - 10 * 60_000], "oi_base": [1.0, 2.0, 3.0]})
    oi = st.align_oi(t, m)
    assert oi[0] == 2.0                                                  # the row at the close itself
    assert oi[1] == 3.0                                                  # 5 minutes old: fine
    assert np.isnan(oi[2])                                               # newest row is 25 minutes old


# ── placebos, touches and holds ─────────────────────────────────────────────


def test_placebo_grid_skips_prices_near_real_lines():
    pl = st.placebo_prices(100.0, 4.0, real=[101.0])                     # 0.25 ATR = 1.0; 101 sits on +1.0
    pxs = sorted(p for p, _ in pl)
    assert 101.0 not in pxs and 99.0 in pxs and 102.0 in pxs
    assert len(pl) == 23
    assert all((s == "above") == (p > 100.0) for p, s in pl)


def test_touch_index_and_rejection_outcomes():
    hi = arr(100.2, 100.8, 101.1, 100.9, 100.4)
    lo = arr(99.9, 100.3, 100.6, 100.4, 99.6)
    k = st.touch_index(hi, lo, 0, 5, 101.0, above=True)
    assert k == 2
    # u = 0.5: back = 100.5 (reached by bar 4's low 99.6), through = 101.5 (never) → rejection.
    assert st.rejection(hi, lo, k, 101.0, True, 0.5, last=5) == 1.0
    # touching bar trading u through counts as a break
    hi2 = hi.copy()
    hi2[2] = 101.6
    assert st.rejection(hi2, lo, 2, 101.0, True, 0.5, last=5) == 0.0
    # neither within the window → None
    assert st.rejection(hi, arr(99.9, 100.3, 100.6, 100.6, 100.6), 2, 101.0, True, 0.5, last=5) is None


def test_cell_statistic_lines_minus_placebos_per_week():
    rows = []
    for week in (1, 2, 3):
        for _ in range(10):
            rows.append({"week": week, "side": "above", "dec": 3, "kind": "day_hl", "v": 0.10 + 0.01 * week})
            rows.append({"week": week, "side": "above", "dec": 3, "kind": "placebo", "v": 0.0})
        rows.append({"week": week, "side": "below", "dec": 5, "kind": "day_hl", "v": 0.9})   # no placebo: ignored
    out = st.cell_stat(rows, "day_hl")
    assert out["weeks"] == 3
    assert out["mean"] == pytest.approx(0.12)
    assert out["t"] > 2


# ── sweeps ──────────────────────────────────────────────────────────────────


def test_sweep_trade_exits_at_target_and_charges_costs():
    op = arr(100, 100, 100, 100, 100)
    hi = arr(100.2, 100.5, 101.0, 103.2, 103)
    lo = arr(99.8, 99.9, 99.9, 100.4, 102)
    cl = arr(100, 100.3, 100.8, 103, 102.5)
    exit_px, kind, idx = st.run_trade(op, hi, lo, cl, j=0, side=1, stop=99.0, target=103.0, max_bars=192, last=5)
    assert (exit_px, kind, idx) == (103.0, "target", 3)
    r = st.trade_r(1, 100.0, 103.0, stop_frac=0.01, cost_side_bps=6.0, stop_exit=False, mult=1.0)
    assert r == pytest.approx((0.03 - 0.0012) / 0.01)


def test_sweep_trade_bar_hitting_both_counts_stop_and_gap_open_exits_at_open():
    op = arr(100, 100, 98.5)
    hi = arr(100, 103.5, 99)
    lo = arr(100, 98.9, 98)
    cl = arr(100, 100, 98.6)
    assert st.run_trade(op, hi, lo, cl, j=0, side=1, stop=99.0, target=103.0, max_bars=192, last=3)[:2] == (99.0, "stop")
    op2, hi2, lo2 = arr(100, 98.5), arr(100, 99.2), arr(100, 98.0)
    assert st.run_trade(op2, hi2, lo2, arr(100, 98.6), j=0, side=1, stop=99.0, target=103.0, max_bars=192,
                        last=2)[:2] == (98.5, "stop")


def test_sweep_signal_needs_approach_from_the_line_side_and_a_reclaim():
    # line 100 beneath; bar 15 pierces to 99.5 and closes back above → signal at bar 15 (j=15).
    n = 20
    op = np.full(n, 100.6)
    hi = np.full(n, 100.8)
    lo = np.full(n, 100.4)
    cl = np.full(n, 100.6)
    lo[15] = 99.5
    sig = st.sweep_signal(op, hi, lo, cl, i=15, line=100.0, below=True, iatr=0.4, daily_atr=3.0)
    assert sig is not None and sig["j"] == 15 and sig["extreme"] == 99.5
    op_bad = op.copy()
    op_bad[15] = 99.8                                                    # opened below the line: no approach
    assert st.sweep_signal(op_bad, hi, lo, cl, i=15, line=100.0, below=True, iatr=0.4, daily_atr=3.0) is None
    cl_bad = cl.copy()
    cl_bad[15:19] = 99.9                                                 # never reclaims within 3 bars
    assert st.sweep_signal(op, hi, lo, cl_bad, i=15, line=100.0, below=True, iatr=0.4, daily_atr=3.0) is None


# ── cascades ────────────────────────────────────────────────────────────────


def test_cascade_detection_uses_only_prior_bars_and_signs_the_outcome():
    n = 800
    rng = np.random.default_rng(5)
    cl = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    op = np.concatenate([[cl[0]], cl[:-1]])
    vol = np.full(n, 10.0)
    oi = np.full(n, 1000.0)
    i = 700
    cl[i:] = cl[i:] * 0.97                                               # a -3% bar on 3% OI drop and 5x volume
    op[i + 1:] = cl[i:-1]
    vol[i] = 50.0
    oi[i:] = 970.0
    hi, lo = np.maximum(op, cl), np.minimum(op, cl)
    t = np.arange(n, dtype=np.int64) * BAR
    ev = st.find_cascades(t, op, hi, lo, cl, vol, oi, start=0, end=int(t[-1]) + BAR)
    assert [e["i"] for e in ev] == [i]
    assert ev[0]["direction"] == -1
    expected = -np.log(cl[i + 16] / cl[i]) / (ev[0]["sigma"] * 4)
    assert ev[0]["outcome"] == pytest.approx(expected)


# ── carry rule and thresholds ───────────────────────────────────────────────


def test_carry_rule_caps_at_eight_and_needs_positive_h3():
    stats = {f"h1:{k}": {"t": 2.0 + i * 0.1, "mean": 0.04} for i, k in enumerate(st.KINDS)}
    stats.update({f"h2:{k}": {"t": -2.5 - i * 0.1, "mean": -0.06} for i, k in enumerate(st.KINDS)})
    stats["h3"] = {"t": -3.0, "mean": -0.2}
    stats["h4"] = {"t": 1.9, "mean": 0.2}
    carried = st.carry(stats)
    assert len(carried) == 8
    assert "h3" not in carried and "h4" not in carried
    assert carried[0] == "h2:est_liq"                                    # largest |t| first


@pytest.mark.parametrize("m,thr", [(1, 1.645), (4, 2.241), (8, 2.498)])
def test_holdout_threshold(m: int, thr: float):
    assert st.threshold(m) == pytest.approx(thr, abs=1e-3)


def test_readings_respect_effect_size_and_direction():
    assert st.read_candidate("h1:day_hl", {"mean": 0.04, "t": 2.5}, thr=2.24) == "DRAW"
    assert st.read_candidate("h1:day_hl", {"mean": 0.02, "t": 5.0}, thr=2.24) == "NO DIFFERENCE"
    assert st.read_candidate("h2:round", {"mean": -0.06, "t": -2.5}, thr=2.24) == "BREAKS"
    assert st.read_candidate("h4", {"mean": -0.12, "t": -2.4}, thr=2.24) == "REVERSAL"
    assert st.read_candidate("h3", {"mean": 0.1, "t": 2.5, "n": 40, "mean_2x": 0.05}, thr=2.24) == "LEAD"
    assert st.read_candidate("h3", {"mean": 0.1, "t": 2.5, "n": 20, "mean_2x": 0.05}, thr=2.24) == "INSUFFICIENT"
    assert st.read_candidate("h3", {"mean": 0.1, "t": 2.5, "n": 40, "mean_2x": -0.01}, thr=2.24) == "FAILED"


# ── end to end on a small random walk ───────────────────────────────────────


def test_run_coin_end_to_end_on_a_random_walk_stays_inside_its_window():
    start = ms("2021-01-04")
    n = 96 * 70
    rng = np.random.default_rng(11)
    cl = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, n)))
    op = np.concatenate([[100.0], cl[:-1]])
    hi = np.maximum(op, cl) * (1 + np.abs(rng.normal(0, 0.001, n)))
    lo = np.minimum(op, cl) * (1 - np.abs(rng.normal(0, 0.001, n)))
    t = start + np.arange(n, dtype=np.int64) * BAR
    k15 = pd.DataFrame({"open_time_ms": t, "open": op, "high": hi, "low": lo, "close": cl, "volume": 10.0,
                        "quote_volume": 1e9, "taker_buy_quote": 5e8})
    met = pd.DataFrame({"ts_ms": t + BAR, "oi_base": 1000.0 + np.cumsum(rng.normal(0, 1, n))})
    window = st.Phase("test", start=start + 40 * DAY, end=start + 60 * DAY, load_from=start)
    out = st.run_coin("TEST", k15, met, window, n_paths=300)
    assert out["h1"], "expected touch instances"
    assert all(window.start <= r["origin"] < window.end for r in out["h1"])
    assert all(r["exit_ms"] < window.end for r in out["h3"])
    assert {r["kind"] for r in out["h1"]} >= {"placebo", "round"}


# ── CLI guards ──────────────────────────────────────────────────────────────


def _cli(args, tmp_path, monkeypatch):
    from click.testing import CliRunner

    from src.cli.main import cli

    monkeypatch.setattr("src.paths.repo_path", lambda p: str(tmp_path / p))
    return CliRunner().invoke(cli, ["crypto", "validate-intraday-levels", *args, "--data-dir", str(tmp_path)])


def test_cli_refuses_second_discovery_run(tmp_path, monkeypatch):
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "crypto_intraday_levels_discovery_1.json").write_text("{}", encoding="utf-8")
    res = _cli(["--phase", "discovery", "--run"], tmp_path, monkeypatch)
    assert res.exit_code == 1 and "already been made" in res.output


def test_cli_refuses_holdout_without_discovery(tmp_path, monkeypatch):
    (tmp_path / "reports").mkdir()
    res = _cli(["--phase", "holdout", "--run"], tmp_path, monkeypatch)
    assert res.exit_code == 1 and "discovery" in res.output.lower()


def test_cli_refuses_holdout_without_pre_holdout_note(tmp_path, monkeypatch):
    import json

    (tmp_path / "reports").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "reports" / "crypto_intraday_levels_discovery_1.json").write_text(
        json.dumps({"carried": {"h1:day_hl": 1}}), encoding="utf-8")
    (tmp_path / "docs" / "PREREG_CRYPTO_INTRADAY_LEVELS_20261210.md").write_text("# no note", encoding="utf-8")
    res = _cli(["--phase", "holdout", "--run"], tmp_path, monkeypatch)
    assert res.exit_code == 1 and "pre-holdout note" in res.output.lower()


def test_cli_counts_without_run(tmp_path, monkeypatch):
    res = _cli(["--phase", "discovery"], tmp_path, monkeypatch)
    assert res.exit_code == 0, res.output
    assert '"BTC"' in res.output and "bars" in res.output
