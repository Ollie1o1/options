"""Zero-network Customer -> Supplier Lead-Lag Scanner (Cohen & Frazzini 2008 economic links).

Reads curated 10-K-disclosed customer->supplier links (`configs/supply_chain_links.json`)
and local daily closes (`data/equity_ohlcv.db`). Flags suppliers that have lagged a major
customer's >= 2.0-sigma 5-session move by at least 3.0 percentage points.
Evidence label: WATCHLIST (literature effect; preregister before sizing).
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.paths import repo_path

DEFAULT_LINKS_PATH = "configs/supply_chain_links.json"
DEFAULT_OHLCV_DB = "data/equity_ohlcv.db"
MIN_CUSTOMER_SIGMA = 2.0
MIN_LAG_GAP_PCT = 3.0


@dataclass(frozen=True)
class SupplyChainSignal:
    supplier: str
    customer: str
    as_of: str
    customer_5d_pct: float
    customer_sigma: float
    supplier_5d_pct: float
    lag_gap_pct: float
    signal_label: str              # "SUPPLY_CHAIN_LEAD_BULL" | "SUPPLY_CHAIN_LEAD_BEAR"
    evidence_label: str = "WATCHLIST"
    source: str = "configs/supply_chain_links.json + equity_ohlcv.db"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_supply_chain_links(path: str = DEFAULT_LINKS_PATH) -> Dict[str, List[str]]:
    full = repo_path(path)
    if not os.path.exists(full):
        return {}
    try:
        with open(full, encoding="utf-8") as fh:
            raw = json.load(fh)
        links = raw.get("links") if isinstance(raw, dict) else {}
        if not isinstance(links, dict):
            return {}
        return {
            str(cust).upper().strip(): [str(s).upper().strip() for s in sups if str(s).strip()]
            for cust, sups in links.items()
            if str(cust).strip() and isinstance(sups, list)
        }
    except (OSError, ValueError):
        return {}


def _load_recent_closes(ohlcv_db: str, tickers: Sequence[str], n_bars: int = 35) -> Dict[str, Tuple[str, np.ndarray]]:
    full = repo_path(ohlcv_db)
    if not os.path.exists(full) or not tickers:
        return {}
    out: Dict[str, Tuple[str, np.ndarray]] = {}
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            for tk in dict.fromkeys(t.upper() for t in tickers):
                rows = con.execute(
                    "SELECT date, close FROM ohlcv WHERE ticker = ? ORDER BY date DESC LIMIT ?",
                    (tk, int(n_bars)),
                ).fetchall()
                rows = [r for r in rows if r[1] is not None and float(r[1]) > 0]
                if len(rows) >= 26:
                    rows.reverse()
                    last_d = str(rows[-1][0])[:10]
                    arr = np.asarray([float(r[1]) for r in rows], dtype=float)
                    out[tk] = (last_d, arr)
    except sqlite3.Error:
        return {}
    return out


def compute_supply_chain_signals(
    series_map: Mapping[str, Tuple[str, Any]],
    links: Mapping[str, Sequence[str]],
    *,
    min_sigma: float = MIN_CUSTOMER_SIGMA,
    min_lag_pct: float = MIN_LAG_GAP_PCT,
) -> List[SupplyChainSignal]:
    """Pure lead-lag computation over `{ticker: (as_of_date, closes_asc)}`."""
    out: List[SupplyChainSignal] = []
    for customer, suppliers in links.items():
        c_entry = series_map.get(customer.upper())
        if c_entry is None:
            continue
        c_date, c_raw = c_entry
        c = np.asarray(c_raw, dtype=float)
        if len(c) < 26 or np.any(c <= 0):
            continue
        c_5d = float(c[-1] / c[-6] - 1.0)
        # Trailing 20d daily log-return vol * sqrt(5) strictly BEFORE the 5-day move
        prev = c[:-5]
        rets = np.diff(np.log(prev[-21:]))
        if len(rets) < 15:
            continue
        vol_5d = float(np.std(rets, ddof=1) * math.sqrt(5.0))
        if vol_5d <= 1e-6:
            continue
        c_sig = c_5d / vol_5d
        if abs(c_sig) < min_sigma:
            continue
        direction = 1 if c_5d > 0 else -1
        for sup in suppliers:
            sup_u = sup.upper()
            if sup_u == customer.upper():
                continue
            s_entry = series_map.get(sup_u)
            if s_entry is None:
                continue
            s_date, s_raw = s_entry
            if s_date != c_date:
                continue
            s = np.asarray(s_raw, dtype=float)
            if len(s) < 6 or np.any(s[-6:] <= 0):
                continue
            s_5d = float(s[-1] / s[-6] - 1.0)
            lag_pct = (c_5d - s_5d) * 100.0 * direction
            if lag_pct >= min_lag_pct:
                out.append(
                    SupplyChainSignal(
                        supplier=sup_u,
                        customer=customer.upper(),
                        as_of=c_date,
                        customer_5d_pct=round(c_5d * 100.0, 2),
                        customer_sigma=round(c_sig, 2),
                        supplier_5d_pct=round(s_5d * 100.0, 2),
                        lag_gap_pct=round(lag_pct, 2),
                        signal_label="SUPPLY_CHAIN_LEAD_BULL" if direction > 0 else "SUPPLY_CHAIN_LEAD_BEAR",
                    )
                )
    out.sort(key=lambda x: (-abs(x.customer_sigma), -x.lag_gap_pct, x.supplier))
    return out


def scan_supply_chain_lead_lag(
    *,
    ohlcv_db: str = DEFAULT_OHLCV_DB,
    links_path: str = DEFAULT_LINKS_PATH,
    supplier_filter: Optional[str] = None,
) -> List[SupplyChainSignal]:
    """Zero-network scan of customer->supplier lead-lag setups from local OHLCV."""
    links = load_supply_chain_links(links_path)
    if not links:
        return []
    tickers: List[str] = []
    for cust, sups in links.items():
        tickers.append(cust)
        tickers.extend(sups)
    series_map = _load_recent_closes(ohlcv_db, tickers)
    sigs = compute_supply_chain_signals(series_map, links)
    if supplier_filter:
        sf = supplier_filter.upper().strip()
        sigs = [s for s in sigs if s.supplier == sf]
    return sigs


__all__ = [
    "DEFAULT_LINKS_PATH",
    "SupplyChainSignal",
    "compute_supply_chain_signals",
    "load_supply_chain_links",
    "scan_supply_chain_lead_lag",
]
