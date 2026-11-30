"""Lookahead control: on driftless random walks the backtest engine must find no price edge.

Any use of information from after the signal bar shows up here as a large positive mean. Seeds are
fixed, so the result is deterministic.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk.scanners import PLAYBOOK_FUNDING_CARRY, PLAYBOOK_NEG_FUNDING_SQUEEZE, PLAYBOOK_XSECT_MOMENTUM
from src.crypto_desk.validation import backtest_playbook

T0 = 1_749_945_600_000
N_COINS, N_BARS, SUB = 24, 260, 48


def _random_walk_market(seed: int) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    sig = 0.05 / np.sqrt(SUB)
    market = rng.normal(0.0, 0.6 * sig, N_BARS * SUB)
    opens = T0 + np.arange(N_BARS) * 86_400_000
    hours = N_BARS * 24 + 48
    candles: Dict[str, Any] = {}
    funding: Dict[str, Any] = {}
    oi: Dict[str, Any] = {}
    for i in range(N_COINS):
        steps = market + rng.normal(0.0, 0.8 * sig, N_BARS * SUB) - 0.5 * sig**2
        path = 100.0 * np.exp(np.cumsum(steps)).reshape(N_BARS, SUB)
        o = np.concatenate([[100.0], path[:-1, -1]])
        c = path[:, -1]
        name = "BTC" if i == 0 else f"C{i:02d}"
        idx = pd.to_datetime(opens, unit="ms", utc=True)
        candles[name] = pd.DataFrame(
            {"open_time_ms": opens, "open": o, "high": np.maximum(path.max(1), o), "low": np.minimum(path.min(1), o),
             "close": c, "volume": 4e7 / c}, index=idx)
        rates = np.repeat(rng.normal(-0.1, 0.5, hours // 24 + 1), 24)[:hours] / 8760.0
        funding[name] = pd.DataFrame(
            {"time_ms": T0 + np.arange(hours) * 3_600_000, "funding_rate": rates, "interval_hours": 1.0,
             "premium": rng.normal(0.0, 0.0002, hours)})
        oi[name] = {"source": "sim", "is_proxy": True,
                    "df": pd.DataFrame({"oi_base": np.exp(np.cumsum(rng.normal(0.0, 0.04, N_BARS)))}, index=idx)}
    return candles, funding, oi


@pytest.mark.parametrize("playbook", [PLAYBOOK_XSECT_MOMENTUM, PLAYBOOK_NEG_FUNDING_SQUEEZE, PLAYBOOK_FUNDING_CARRY])
def test_engine_finds_no_price_edge_in_random_walks(playbook: str) -> None:
    clusters: List[float] = []
    for seed in range(10):
        candles, funding, oi = _random_walk_market(seed)
        rep = backtest_playbook(
            playbook, candles, funding, oi_by_coin=oi, train_days=60, test_days=20, embargo_days=3,
            min_daily_dollar_vlm=5e6,
        )
        by_entry: Dict[int, List[float]] = {}
        for t in rep.trades:
            by_entry.setdefault(t.entry_ts_ms, []).append(t.gross_price_ret * 1e4)
        clusters.extend(float(np.mean(v)) for v in by_entry.values())
    x = np.array(clusters)
    se = x.std(ddof=1) / np.sqrt(len(x))
    assert len(x) > 200
    assert abs(x.mean()) < 3.0 * se, f"mean {x.mean():+.1f} bps, se {se:.1f}"
