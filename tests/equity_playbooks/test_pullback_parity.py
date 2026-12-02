"""Parity test pinning live `scan_equity_pullbacks` to preregistered `simulate_symbol_pullbacks`.

Verifies C3 for `equity_pullback` (docs/PREREG_EQUITY_PULLBACKS_20261124.md): on the exact same
OHLCV histories and earnings schedule, the live strict scanner (excluding flagged rows, as
`build_best_action` does) agrees 100% with the preregistered study estimator on whether day `t`
fires a strict uptrend pullback signal.
"""
from __future__ import annotations

import datetime as dt
from typing import Dict, List, Tuple

import numpy as np

from scripts.backtest_equity_pullbacks import simulate_symbol_pullbacks
from src.equity_playbooks.backtest import BenchmarkSeries
from src.radar.playbooks import load_playbooks
from src.radar.scanners import scan_equity_pullbacks


def _trading_dates(n: int, start: dt.date = dt.date(2025, 1, 2)) -> List[str]:
    out: List[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return out


def _uptrend_pullback_series(
    n_sig: int,
    *,
    start_px: float = 100.0,
    drift: float = 0.0012,
    drop_steps: Tuple[float, float, float] = (0.992, 0.992, 0.972),
    vol: float = 400_000.0,
    jump_at: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build `n_sig` bars ending in a 3-day pullback whose <=-3% trigger completes strictly on `n_sig - 1`."""
    total = n_sig + 15
    cs = np.empty(total, dtype=float)
    px = start_px
    for i in range(total):
        if i == jump_at:
            px *= 1.60  # >45% bad tick / unadjusted split
        elif n_sig - 3 <= i < n_sig:
            px *= drop_steps[i - (n_sig - 3)]
        else:
            px *= 1.0 + drift
        cs[i] = px
    vs = np.full(total, vol, dtype=float)
    return cs, vs


def test_live_pullback_scanner_matches_preregistered_estimator() -> None:
    n_sig = 270
    dates_full = _trading_dates(n_sig + 15)
    sig_date = dates_full[n_sig - 1]
    sig_dt = dt.date.fromisoformat(sig_date)
    spy_cs = np.linspace(500.0, 560.0, len(dates_full))
    spy_bench = BenchmarkSeries(dates_full, spy_cs)

    # Construct 6 test cases spanning every registered rule boundary:
    # 1. CLEAN: valid strict pullback ($25M-$40M dollar vol, >SMA200, mom>0, RSI2<10, 3d<=-3%)
    # 2. SMALLDROP: only -1.8% 3d drop (near pullback only -> study rejects, live strict rejects)
    # 3. BADJUMP: >45% single-day jump 5 bars ago -> both reject via bad_jump_mask
    # 4. EARN9D: earnings 9 calendar days out -> both exclude (study <=10d, live flags EARN:9d)
    # 5. ILLIQ: $5M dollar vol (<$20M floor) -> both reject
    # 6. DOWNTREND: negative drift below 200d SMA -> both reject
    cases: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        "CLEAN": _uptrend_pullback_series(n_sig, start_px=100.0, vol=300_000.0),
        "SMALLDROP": _uptrend_pullback_series(n_sig, start_px=100.0, drop_steps=(0.994, 0.994, 0.994), vol=300_000.0),
        "BADJUMP": _uptrend_pullback_series(n_sig, start_px=100.0, vol=300_000.0, jump_at=n_sig - 6),
        "EARN9D": _uptrend_pullback_series(n_sig, start_px=100.0, vol=300_000.0),
        "ILLIQ": _uptrend_pullback_series(n_sig, start_px=50.0, vol=80_000.0),
        "DOWNTREND": _uptrend_pullback_series(n_sig, start_px=100.0, drift=-0.001, vol=300_000.0),
    }

    earn_date_9d = (sig_dt + dt.timedelta(days=9)).isoformat()
    study_earnings: Dict[str, List[str]] = {"EARN9D": [earn_date_9d]}
    live_earnings: Dict[str, int] = {"EARN9D": 9}

    # Study signals on `sig_date`
    study_hits = set()
    for sym, (cs_full, vs_full) in cases.items():
        trades, _sk = simulate_symbol_pullbacks(
            sym, dates_full, cs_full, vs_full, spy_bench, study_earnings,
        )
        if any(t.signal_date == sig_date for t in trades):
            study_hits.add(sym)

    # Live scanner run strictly through `sig_date` (no future bars)
    ohlcv_live = {
        "SPY": (dates_full[:n_sig], spy_cs[:n_sig], np.full(n_sig, 50_000_000.0)),
        **{sym: (dates_full[:n_sig], cs[:n_sig], vs[:n_sig]) for sym, (cs, vs) in cases.items()},
    }
    reg = load_playbooks("configs/playbooks.json")
    opps = scan_equity_pullbacks(
        ohlcv_live, reg, earnings_map=live_earnings, include_near_setups=True,
    )
    # Strict unflagged pullbacks (exactly what build_best_action promotes to TFSA_STOCK)
    live_strict_clean = {
        o.ticker for o in opps
        if "STRICT_PULLBACK" in o.badges and not o.risk_flags
    }

    assert study_hits == {"CLEAN"}
    assert live_strict_clean == study_hits
    # Verify EARN9D was flagged (so it stays out of TFSA_STOCK) and BADJUMP was dropped completely
    earn_row = next((o for o in opps if o.ticker == "EARN9D"), None)
    assert earn_row is not None and any("EARN:9d" in f for f in earn_row.risk_flags)
    assert not any(o.ticker == "BADJUMP" for o in opps)
