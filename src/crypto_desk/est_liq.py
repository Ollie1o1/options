"""Estimated liquidation map: where leveraged positions would be liquidated, rebuilt from open-interest changes.

Binance does not publish its positions, so this is a model (the same idea as the paid "liquidation heatmaps"),
labelled **estimated** everywhere, and distinct from the measured Hyperliquid map (`liq_map.py`).

Per 15-minute bar, in this order:
  1. **Liquidations.** Inventory whose liquidation price the bar traded through is removed (longs when the low reaches
     their price, shorts when the high does) and counted.
  2. **Open interest.** A rise (in coins, valued at the bar's VWAP) is new positions entered at the VWAP, split long/short
     by the bar's taker buy share (bounded), and across fixed leverage buckets. A fall larger than what step 1 already
     liquidated closes the remaining inventory proportionally.
  3. **Age.** Inventory older than `max_age_days` is dropped.

Long liquidation at entry x (1 - 1/L + mmr); short at entry x (1 + 1/L - mmr). Pure and deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

DAY_MS = 86_400_000


@dataclass(frozen=True)
class EstLiqParams:
    lev_weights: Tuple[Tuple[float, float], ...] = ((10.0, 0.35), (25.0, 0.35), (50.0, 0.20), (100.0, 0.10))
    mmr: float = 0.005
    max_age_days: float = 30.0
    split_bounds: Tuple[float, float] = (0.3, 0.7)


class EstLiqBook:
    """Running estimated inventory of leveraged positions for one coin."""

    def __init__(self, params: EstLiqParams = EstLiqParams()) -> None:
        self.p = params
        self._ts: np.ndarray = np.empty(0, dtype=np.int64)
        self._side: np.ndarray = np.empty(0, dtype=np.int8)
        self._lev: np.ndarray = np.empty(0, dtype=float)
        self._usd: np.ndarray = np.empty(0, dtype=float)
        self._liq: np.ndarray = np.empty(0, dtype=float)
        self._levs: np.ndarray = np.array([lv for lv, _ in params.lev_weights], dtype=float)
        self._wts: np.ndarray = np.array([w for _, w in params.lev_weights], dtype=float)

    # ── steps ────────────────────────────────────────────────────────────────

    def cross(self, high: float, low: float) -> Tuple[float, float]:
        """Remove inventory the bar traded through; returns (long usd, short usd) liquidated."""
        if not len(self._usd):
            return 0.0, 0.0
        hit_long = (self._side == 1) & (low <= self._liq)
        hit_short = (self._side == -1) & (high >= self._liq)
        liq_l = float(self._usd[hit_long].sum())
        liq_s = float(self._usd[hit_short].sum())
        if liq_l or liq_s:
            self._keep(~(hit_long | hit_short))
        return liq_l, liq_s

    def add(self, ts_ms: int, vwap: float, usd: float, buy_share: float) -> None:
        lo, hi = self.p.split_bounds
        share = float(np.clip(buy_share, lo, hi)) if np.isfinite(buy_share) else 0.5
        n = len(self._levs)
        side = np.concatenate([np.ones(n, dtype=np.int8), -np.ones(n, dtype=np.int8)])
        lev = np.concatenate([self._levs, self._levs])
        amt = np.concatenate([usd * share * self._wts, usd * (1.0 - share) * self._wts])
        liq = vwap * (1.0 - side / lev + side * self.p.mmr)
        self._ts = np.concatenate([self._ts, np.full(2 * n, int(ts_ms), dtype=np.int64)])
        self._side = np.concatenate([self._side, side])
        self._lev = np.concatenate([self._lev, lev])
        self._usd = np.concatenate([self._usd, amt])
        self._liq = np.concatenate([self._liq, liq])

    def reduce(self, usd: float) -> None:
        total = float(self._usd.sum())
        if total <= 0 or usd <= 0:
            return
        self._usd = self._usd * max(0.0, 1.0 - usd / total)
        self._keep(self._usd > 1e-9)

    def age_out(self, now_ms: int) -> None:
        if len(self._ts):
            self._keep(self._ts >= int(now_ms) - int(self.p.max_age_days * DAY_MS))

    def step(self, ts_ms: int, *, high: float, low: float, vwap: float, oi_delta_usd: float,
             buy_share: float) -> Dict[str, float]:
        """One bar: liquidations, then the open-interest change, then ageing."""
        liq_l, liq_s = self.cross(high, low)
        if np.isfinite(oi_delta_usd):
            if oi_delta_usd > 0:
                self.add(ts_ms, vwap, float(oi_delta_usd), buy_share)
            elif oi_delta_usd < 0:
                self.reduce(-float(oi_delta_usd) - (liq_l + liq_s))
        self.age_out(ts_ms)
        return {"liquidated_long_usd": liq_l, "liquidated_short_usd": liq_s}

    def _keep(self, mask: np.ndarray) -> None:
        self._ts, self._side, self._lev = self._ts[mask], self._side[mask], self._lev[mask]
        self._usd, self._liq = self._usd[mask], self._liq[mask]

    # ── reads ────────────────────────────────────────────────────────────────

    def inventory(self) -> pd.DataFrame:
        return pd.DataFrame({"ts_ms": self._ts, "side": self._side, "lev": self._lev, "usd": self._usd,
                             "liq_px": self._liq})

    def total_usd(self) -> float:
        return float(self._usd.sum())

    def clusters(self, price: float, atr: float, min_share: float) -> List[Dict[str, Any]]:
        """Quarter-ATR bins holding at least `min_share` of the estimated inventory, on the side they would liquidate."""
        total = self.total_usd()
        if total <= 0 or not (atr > 0) or not (price > 0):
            return []
        width = 0.25 * atr
        out: List[Dict[str, Any]] = []
        for side, name in ((1, "long_liq"), (-1, "short_liq")):
            m = (self._side == side) & ((self._liq < price) if side == 1 else (self._liq > price))
            if not m.any():
                continue
            liq, usd = self._liq[m], self._usd[m]
            b = np.floor((liq - price) / width).astype(np.int64)
            for k in np.unique(b):
                sel = b == k
                amt = float(usd[sel].sum())
                if amt / total >= min_share:
                    out.append({"px": float(np.average(liq[sel], weights=usd[sel])), "side": name, "usd": amt,
                                "share": amt / total})
        return sorted(out, key=lambda c: abs(c["px"] - price))
