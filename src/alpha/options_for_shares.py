"""Option-Implied Signals Executed in SHARES + Dealer Gamma Exposure (GEX).

Economic basis (unexhausted in this repo's NULL_LEDGER):
  1. Cremers & Weinbaum (2010): ATM Call-Put IV spread (`IV_call_ATM - IV_put_ATM`)
     reflects informed options order flow; equity arbitrage lags. Rather than paying
     wide option bid-ask spreads, harvest the signal in $0-commission Wealthsimple shares!
  2. Xing, Zhang & Zhao (2010): OTM Put Smirk (`IV_put_25d - IV_call_ATM`). Unusually
     steep put skew predicts underperformance / crash fear (landmine / avoid signal).
  3. Dealer Gamma Exposure (GEX) & OI Walls: Computed free from archived CBOE chains
     (gamma * OI * 100 * spot^2 * 0.01). Positive net GEX dampens realized volatility
     (mean-reverting tape); negative net GEX amplifies moves (trending/gapping tape).

Evidence label: WATCHLIST (descriptive/literature-backed; preregister OOS before sizing up).
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.paths import repo_path
from src.stamped_cache import StampedCache
from src.utils import nearest_gamma_flip

# 150 liquid ETFs & large/mid-cap optionable leaders across all 11 sectors.
# IMPORTANT: Indices [:40] are frozen by `src/selector_study/db.py::AGREED_SYMBOLS`
# — never reorder or edit the first 40 symbols!
EXPANDED_CHAIN_UNIVERSE: Tuple[str, ...] = (
    # Core Sector & Macro ETFs (indices 0..23 — FROZEN)
    "SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP",
    "XLY", "XLU", "XLB", "XLRE", "XLC", "SMH", "GLD", "SLV", "TLT", "HYG",
    "EFA", "EEM", "GDX", "XBI",
    # Liquid Single-Name Leaders (indices 24..39 — FROZEN, 40..59 — Core 60)
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO", "AMD", "NFLX",
    "JPM", "BAC", "GS", "V", "MA", "UNH", "LLY", "JNJ", "ABBV", "MRK",
    "XOM", "CVX", "COP", "COST", "WMT", "HD", "MCD", "KO", "PG", "CAT",
    "GE", "RTX", "ORCL", "CRM", "PLTR", "COIN",
    # Broad Liquid Expansion (indices 60..149 — High-OI optionable leaders across every sector)
    "SOXX", "IGV", "KRE", "XHB", "XRT", "ITA", "XME", "XOP", "USO", "URA", "FXI", "KWEB", "ARKK", "EWZ", "INDA",
    "MU", "AMAT", "LRCX", "KLAC", "QCOM", "TXN", "INTC", "MRVL", "ARM", "TSM", "ASML", "SMCI", "ANET", "DELL", "APP",
    "PANW", "CRWD", "NOW", "SNOW", "DDOG", "NET", "SHOP", "ADBE", "CSCO", "IBM", "INTU", "UBER", "ABNB", "DASH", "SPOT",
    "RBLX", "RDDT", "SNAP", "DIS", "TMUS", "VZ", "T", "CMCSA", "BABA", "PDD", "MELI", "SE",
    "WFC", "C", "MS", "BLK", "SCHW", "AXP", "PYPL", "COF", "BX", "KKR", "APO", "HOOD", "SOFI", "XYZ", "AFRM", "MSTR",
    "PFE", "BMY", "GILD", "AMGN", "VRTX", "ISRG", "MRNA", "NVO", "CVS", "HIMS",
    "BA", "LMT", "NOC", "DE", "HON", "UNP", "UPS", "FDX", "DAL", "UAL", "AAL", "GEV", "VRT", "RKLB", "ASTS",
    "LOW", "NKE", "SBUX", "TGT", "CMG", "LULU", "GM", "F", "RIVN", "DKNG", "CVNA", "RCL", "CCL",
    "SLB", "OXY", "MPC", "VLO", "HAL", "DVN", "EQT", "CCJ", "FCX", "NEM", "NUE", "CLF", "ALB",
    "NEE", "CEG", "VST", "OKLO", "SO", "DUK", "PLD", "AMT", "O",
)
CORE_CHAIN_UNIVERSE: Tuple[str, ...] = EXPANDED_CHAIN_UNIVERSE[:60]


@dataclass(frozen=True)
class OptionShareSignal:
    ticker: str
    snap_date: str
    spot: float
    cw_iv_spread_vp: Optional[float]      # (ATM Call IV - ATM Put IV) * 100
    put_smirk_vp: Optional[float]         # (25d Put IV - ATM Call IV) * 100
    atm_iv_pct: Optional[float]
    net_gex_m: Optional[float]            # Net dealer GEX in $M per 1% spot move
    gex_regime: str                       # "POSITIVE_GEX" | "NEGATIVE_GEX" | "UNKNOWN"
    gamma_flip: Optional[float]
    call_wall: Optional[float]
    put_wall: Optional[float]
    signal_label: str                     # "BULL_FLOW_SHARES" | "CRASH_SMIRK_AVOID" | "NEUTRAL"
    evidence_label: str = "WATCHLIST"
    source: str = "data/chain_archive.db"
    # Chain-derived borrow & non-earnings skew/term velocity (zero extra network)
    implied_borrow_pct: Optional[float] = None
    htb_flag: bool = False
    term_slope_vp: Optional[float] = None
    cw_spread_delta_5d: Optional[float] = None
    smirk_delta_5d: Optional[float] = None
    term_slope_delta_5d: Optional[float] = None
    skew_velocity_label: str = "NONE"     # "CALL_SKEW_SURGE" | "PUT_SMIRK_SURGE" | "TERM_INVERT_NON_EARNINGS" | "NONE"
    earnings_in_front_window: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clean(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def compute_dealer_gex(
    rows: Sequence[Dict[str, Any]],
    spot: float,
) -> Dict[str, Any]:
    """Compute Dealer Net GEX ($M per 1% spot move), Gamma Flip strike, and Call/Put OI Walls.

    Standard dealer positioning convention:
      - Call GEX = +gamma * OI * 100 * spot^2 * 0.01  (dealers net long calls / stabilizing)
      - Put  GEX = -gamma * OI * 100 * spot^2 * 0.01  (dealers net short puts / destabilizing)
    """
    if spot <= 0 or not rows:
        return {
            "net_gex_m": None,
            "gex_regime": "UNKNOWN",
            "gamma_flip": None,
            "call_wall": None,
            "put_wall": None,
            "by_strike": [],
        }

    net_by_strike: Dict[float, float] = {}
    call_oi: Dict[float, float] = {}
    put_oi: Dict[float, float] = {}
    total_gex = 0.0
    valid_n = 0

    for r in rows:
        k = _clean(r.get("strike"))
        gamma = _clean(r.get("gamma"))
        oi = _clean(r.get("open_interest"))
        ot = str(r.get("type") or "").lower()
        if k is None or k <= 0 or oi is None or oi <= 0:
            continue
        if abs(k / spot - 1.0) > 0.20:
            continue
        if ot.startswith("c"):
            call_oi[k] = call_oi.get(k, 0.0) + oi
        elif ot.startswith("p"):
            put_oi[k] = put_oi.get(k, 0.0) + oi
        if gamma is None or gamma <= 0:
            continue
        sign = 1.0 if ot.startswith("c") else (-1.0 if ot.startswith("p") else 0.0)
        if sign == 0.0:
            continue
        gex_usd = sign * gamma * oi * 100.0 * (spot * spot) * 0.01
        total_gex += gex_usd
        net_by_strike[k] = net_by_strike.get(k, 0.0) + gex_usd
        valid_n += 1

    if valid_n == 0:
        return {
            "net_gex_m": None,
            "gex_regime": "UNKNOWN",
            "gamma_flip": None,
            "call_wall": max(call_oi, key=lambda k: call_oi[k]) if call_oi else None,
            "put_wall": max(put_oi, key=lambda k: put_oi[k]) if put_oi else None,
            "by_strike": [],
        }

    net_m = round(total_gex / 1e6, 2)
    regime = "POSITIVE_GEX" if net_m >= 0 else "NEGATIVE_GEX"

    flip = nearest_gamma_flip(net_by_strike, spot)

    call_wall = max(call_oi, key=lambda k: call_oi[k]) if call_oi else None
    put_wall = max(put_oi, key=lambda k: put_oi[k]) if put_oi else None
    top_strikes = sorted(
        [{"strike": k, "gex_m": round(v / 1e6, 2)} for k, v in net_by_strike.items()],
        key=lambda d: abs(d["gex_m"]),
        reverse=True,
    )[:8]

    return {
        "net_gex_m": net_m,
        "gex_regime": regime,
        "gamma_flip": flip,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "by_strike": top_strikes,
    }


HTB_BORROW_THRESHOLD_PCT = 5.0        # >= 5% annualized implied borrow spread flags Hard-to-Borrow
MAX_BORROW_SPREAD_ERR = 0.015         # reject strike pair if bid-ask uncertainty > 150 bps annualized
MAX_BORROW_PAIR_DISPERSION = 4.0      # reject if cross-strike implied borrow dispersion > 4.0%


def estimate_implied_borrow_pct(
    rows: Sequence[Dict[str, Any]],
    spot: float,
    snap_date: str,
    *,
    risk_free_rate: float = 0.045,
    div_yield: float = 0.0,
    has_ex_div_in_window: bool = False,
) -> Optional[float]:
    """Estimate annualized short borrow rate (%) from paired ATM/near-ATM put-call parity.

    Trust guards:
    - Returns None when an unmodeled ex-dividend falls inside the expiry window (`has_ex_div_in_window`),
      so ex-div price drops are never misreported as Hard-to-Borrow fees.
    - Rejects wide/one-sided quotes whose bid-ask uncertainty exceeds `MAX_BORROW_SPREAD_ERR` (150 bps ann.).
    - Requires >= 2 consistent strike/expiry pairs (IQR/spread <= 4.0%).
    """
    if spot <= 0 or not rows or has_ex_div_in_window:
        return None
    try:
        d0 = dt.date.fromisoformat(snap_date[:10])
    except ValueError:
        return None

    calls: Dict[Tuple[str, float], Tuple[float, float, int]] = {}
    puts: Dict[Tuple[str, float], Tuple[float, float, int]] = {}

    for r in rows:
        k = _clean(r.get("strike"))
        bid = _clean(r.get("bid"))
        ask = _clean(r.get("ask"))
        ot = str(r.get("type") or "").lower()
        exp = str(r.get("expiration") or "")[:10]
        if k is None or k <= 0 or bid is None or ask is None or bid <= 0 or ask < bid:
            continue
        if abs(k / spot - 1.0) > 0.05:
            continue
        try:
            dte = (dt.date.fromisoformat(exp) - d0).days
        except ValueError:
            continue
        if not (14 <= dte <= 90):
            continue
        if ot.startswith("c"):
            calls[(exp, k)] = (bid, ask, dte)
        elif ot.startswith("p"):
            puts[(exp, k)] = (bid, ask, dte)

    estimates: List[float] = []
    for key, (cb, ca, dte) in calls.items():
        if key not in puts:
            continue
        pb, pa, _ = puts[key]
        _, k = key
        t_yr = dte / 365.0
        half_spread_sum = 0.5 * (ca - cb) + 0.5 * (pa - pb)
        if half_spread_sum / (spot * t_yr) > MAX_BORROW_SPREAD_ERR:
            continue
        c_mid = 0.5 * (cb + ca)
        p_mid = 0.5 * (pb + pa)
        fwd = k + (c_mid - p_mid) * math.exp(risk_free_rate * t_yr)
        if fwd <= 0:
            continue
        q_total = risk_free_rate - (1.0 / t_yr) * math.log(fwd / spot)
        borrow_pct = (q_total - div_yield) * 100.0
        if -15.0 <= borrow_pct <= 200.0:
            estimates.append(borrow_pct)

    if len(estimates) < 2:
        return None
    med = float(np.median(estimates))
    q25, q75 = float(np.percentile(estimates, 25)), float(np.percentile(estimates, 75))
    if (q75 - q25) > MAX_BORROW_PAIR_DISPERSION:
        return None
    return round(med, 2)


def compute_term_slope_vp(
    rows: Sequence[Dict[str, Any]],
    spot: float,
    snap_date: str,
) -> Optional[float]:
    """Front (14-40 DTE) minus Back (50-120 DTE) ATM IV in vol points. Positive = backwardation."""
    if spot <= 0 or not rows:
        return None
    try:
        d0 = dt.date.fromisoformat(snap_date[:10])
    except ValueError:
        return None
    front: List[float] = []
    back: List[float] = []
    for r in rows:
        k = _clean(r.get("strike"))
        iv = _clean(r.get("iv"))
        bid = _clean(r.get("bid"))
        ask = _clean(r.get("ask"))
        exp = str(r.get("expiration") or "")[:10]
        if k is None or iv is None or not (0.03 <= iv <= 3.5):
            continue
        if bid is None or ask is None or bid <= 0 or ask < bid:
            continue
        if abs(k / spot - 1.0) > 0.04:
            continue
        try:
            dte = (dt.date.fromisoformat(exp) - d0).days
        except ValueError:
            continue
        if 14 <= dte <= 40:
            front.append(iv)
        elif 50 <= dte <= 120:
            back.append(iv)
    if not front or not back:
        return None
    return round((float(np.median(front)) - float(np.median(back))) * 100.0, 2)


def compute_skew_velocity(
    history_points: Sequence[Tuple[str, Optional[float], Optional[float], Optional[float]]],
    *,
    days_to_earnings: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute 5-session skew & term-structure velocity from archived `(snap_date, cw, smirk, term_slope)` tuples.

    Requires >= 6 sessions so a single noisy snapshot never fabricates a velocity alert.
    Suppresses velocity alerts when an earnings report falls within the front 35-day window.
    """
    earn_in_win = days_to_earnings is not None and 0 <= int(days_to_earnings) <= 35
    empty = {
        "cw_spread_delta_5d": None,
        "smirk_delta_5d": None,
        "term_slope_delta_5d": None,
        "skew_velocity_label": "NONE",
        "earnings_in_front_window": earn_in_win,
    }
    if len(history_points) < 6:
        return empty

    ordered = sorted(history_points, key=lambda x: x[0])

    def _delta_and_z(idx: int) -> Tuple[Optional[float], Optional[float]]:
        vals: List[float] = []
        for p in ordered:
            raw_v = p[idx]
            if isinstance(raw_v, (int, float)):
                vals.append(float(raw_v))
        if len(vals) < 6:
            return None, None
        cur = vals[-1]
        hist = vals[:-1]
        ref_slice = hist[-5:] if len(hist) >= 5 else hist
        base = float(np.median(ref_slice))
        delta = round(cur - base, 2)
        if len(hist) >= 5:
            med_h = float(np.median(hist))
            mad = float(np.median([abs(v - med_h) for v in hist]))
            scale = max(0.5, 1.4826 * mad)
            z = (cur - med_h) / scale
        else:
            z = None
        return delta, z

    cw_d, cw_z = _delta_and_z(1)
    sm_d, sm_z = _delta_and_z(2)
    tm_d, tm_z = _delta_and_z(3)

    label = "NONE"
    if not earn_in_win:
        if tm_d is not None and tm_z is not None and tm_d >= 3.0 and tm_z >= 2.2:
            label = "TERM_INVERT_NON_EARNINGS"
        elif sm_d is not None and sm_z is not None and sm_d >= 3.0 and sm_z >= 2.2:
            label = "PUT_SMIRK_SURGE"
        elif cw_d is not None and cw_z is not None and cw_d >= 2.0 and cw_z >= 2.2:
            label = "CALL_SKEW_SURGE"

    return {
        "cw_spread_delta_5d": cw_d,
        "smirk_delta_5d": sm_d,
        "term_slope_delta_5d": tm_d,
        "skew_velocity_label": label,
        "earnings_in_front_window": earn_in_win,
    }


def _snapshot_metrics(
    snap_date: str,
    rows: Sequence[Dict[str, Any]],
) -> Optional[Tuple[float, Optional[float], Optional[float], Optional[float], Optional[float], List[Dict[str, Any]]]]:
    """Extract (spot, cw_spread, put_smirk, atm_iv_pct, term_slope_vp, pool) for one snapshot."""
    spots = [_clean(r.get("spot")) for r in rows]
    valid_spots = [s for s in spots if s is not None and s > 0]
    if not valid_spots:
        return None
    spot = float(np.median(valid_spots))

    try:
        d0 = dt.date.fromisoformat(snap_date[:10])
    except ValueError:
        return None

    in_win: List[Dict[str, Any]] = []
    for r in rows:
        exp = str(r.get("expiration") or "")[:10]
        try:
            dte = (dt.date.fromisoformat(exp) - d0).days
        except ValueError:
            continue
        if 14 <= dte <= 65:
            in_win.append(r)

    pool = in_win if len(in_win) >= 6 else list(rows)

    call_atm: Dict[Tuple[str, float], float] = {}
    put_atm: Dict[Tuple[str, float], float] = {}
    all_atm_iv: List[float] = []
    put_25d_cands: List[Tuple[float, float]] = []

    for r in pool:
        k = _clean(r.get("strike"))
        iv = _clean(r.get("iv"))
        bid = _clean(r.get("bid"))
        ask = _clean(r.get("ask"))
        delta = _clean(r.get("delta"))
        ot = str(r.get("type") or "").lower()
        exp = str(r.get("expiration") or "")[:10]
        if k is None or iv is None or not (0.03 <= iv <= 3.5):
            continue
        if bid is None or ask is None or bid <= 0 or ask < bid:
            continue
        rel = abs(k / spot - 1.0)
        if rel <= 0.03:
            all_atm_iv.append(iv)
            if ot.startswith("c"):
                call_atm[(exp, k)] = iv
            elif ot.startswith("p"):
                put_atm[(exp, k)] = iv
        if ot.startswith("p") and delta is not None and -0.35 <= delta <= -0.15:
            put_25d_cands.append((abs(delta + 0.25), iv))

    paired_diffs = [
        (call_atm[key] - put_atm[key]) * 100.0
        for key in call_atm
        if key in put_atm
    ]
    cw_spread = round(float(np.median(paired_diffs)), 2) if paired_diffs else None
    atm_call_iv = float(np.median(list(call_atm.values()))) if call_atm else (float(np.median(all_atm_iv)) if all_atm_iv else None)
    atm_iv_pct = round(float(np.median(all_atm_iv)) * 100.0, 1) if all_atm_iv else None

    put_smirk: Optional[float] = None
    if put_25d_cands and atm_call_iv is not None:
        put_25d_cands.sort(key=lambda x: x[0])
        p25_iv = put_25d_cands[0][1]
        put_smirk = round((p25_iv - atm_call_iv) * 100.0, 2)

    term_slope = compute_term_slope_vp(rows, spot, snap_date)
    return spot, cw_spread, put_smirk, atm_iv_pct, term_slope, pool


def _compute_ticker_signal(
    symbol: str,
    snap_date: str,
    rows: Sequence[Dict[str, Any]],
    *,
    history_points: Optional[Sequence[Tuple[str, Optional[float], Optional[float], Optional[float]]]] = None,
    days_to_earnings: Optional[int] = None,
    div_yield: float = 0.0,
    has_ex_div_in_window: bool = False,
) -> Optional[OptionShareSignal]:
    met = _snapshot_metrics(snap_date, rows)
    if met is None:
        return None
    spot, cw_spread, put_smirk, atm_iv_pct, term_slope, pool = met

    # 2. Dealer GEX across all near-term expirations (<= 65 DTE)
    gex_info = compute_dealer_gex(pool, spot)

    # 3. Implied borrow rate from put-call parity (guarded against wide spreads & unmodeled ex-divs)
    implied_borrow = estimate_implied_borrow_pct(
        rows, spot, snap_date, div_yield=div_yield, has_ex_div_in_window=has_ex_div_in_window
    )
    htb_flag = implied_borrow is not None and implied_borrow >= HTB_BORROW_THRESHOLD_PCT

    # 4. Skew & term-structure velocity (suppressed if earnings fall inside front window)
    vel = compute_skew_velocity(history_points or (), days_to_earnings=days_to_earnings)

    # 5. Classify signal for TFSA shares execution
    if cw_spread is not None and cw_spread >= 1.5 and (put_smirk is None or put_smirk < 8.0):
        sig = "BULL_FLOW_SHARES"
    elif (put_smirk is not None and put_smirk >= 10.0) or (cw_spread is not None and cw_spread <= -2.5):
        sig = "CRASH_SMIRK_AVOID"
    else:
        sig = "NEUTRAL"

    return OptionShareSignal(
        ticker=symbol.upper(),
        snap_date=snap_date,
        spot=round(spot, 2),
        cw_iv_spread_vp=cw_spread,
        put_smirk_vp=put_smirk,
        atm_iv_pct=atm_iv_pct,
        net_gex_m=gex_info["net_gex_m"],
        gex_regime=str(gex_info["gex_regime"]),
        gamma_flip=gex_info["gamma_flip"],
        call_wall=gex_info["call_wall"],
        put_wall=gex_info["put_wall"],
        signal_label=sig,
        implied_borrow_pct=implied_borrow,
        htb_flag=htb_flag,
        term_slope_vp=term_slope,
        cw_spread_delta_5d=vel["cw_spread_delta_5d"],
        smirk_delta_5d=vel["smirk_delta_5d"],
        term_slope_delta_5d=vel["term_slope_delta_5d"],
        skew_velocity_label=str(vel["skew_velocity_label"]),
        earnings_in_front_window=bool(vel["earnings_in_front_window"]),
    )


_SCAN_CACHE = StampedCache(max_age_s=3600.0)
LIST_MAX_LAG_DAYS = 7     # how far behind the newest stored day a row may be and still stand in a market-wide list


def scan_option_signals_for_shares(
    *,
    chain_db: str = "data/chain_archive.db",
    symbols: Optional[Sequence[str]] = None,
    max_snap_age_days: int = 30,
) -> List[OptionShareSignal]:
    """Scan latest archived chains in `chain_archive.db` for CW IV spread, Put Smirk & Dealer GEX.

    The result depends only on the archive file and today's date, so it is reused until either changes
    (the desk asked for the same scan twice per page load, about 0.5 s each). Signals are frozen; each
    caller gets its own list.
    """
    key = ("scan", chain_db, tuple(symbols) if symbols else None, int(max_snap_age_days))
    return list(_SCAN_CACHE.get(key, (chain_db,), lambda: _scan_option_signals_for_shares(
        chain_db=chain_db, symbols=symbols, max_snap_age_days=max_snap_age_days)))


def _scan_option_signals_for_shares(
    *,
    chain_db: str,
    symbols: Optional[Sequence[str]],
    max_snap_age_days: int,
) -> List[OptionShareSignal]:
    full = repo_path(chain_db)
    if not os.path.exists(full):
        return []
    cutoff = (dt.date.today() - dt.timedelta(days=max_snap_age_days)).isoformat()
    con = sqlite3.connect(f"file:{full}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        if symbols:
            syms_u = [s.upper() for s in symbols]
            ph = ",".join("?" * len(syms_u))
            latest_rows = con.execute(
                f"SELECT symbol, MAX(snap_date) AS mx FROM chain_snapshots "
                f"WHERE symbol IN ({ph}) AND snap_date >= ? GROUP BY symbol",
                (*syms_u, cutoff),
            ).fetchall()
        else:
            latest_rows = con.execute(
                "SELECT symbol, MAX(snap_date) AS mx FROM chain_snapshots "
                "WHERE snap_date >= ? GROUP BY symbol",
                (cutoff,),
            ).fetchall()
            # A stock stored once weeks ago is history beside the rest: rows from 29 November stood among those of
            # 16 December and lifted COP into the ideas list.
            newest = max((str(r["mx"]) for r in latest_rows), default=cutoff)
            oldest = (dt.date.fromisoformat(newest[:10]) - dt.timedelta(days=LIST_MAX_LAG_DAYS)).isoformat()
            latest_rows = [r for r in latest_rows if str(r["mx"]) >= oldest]

        # Load trailing 12m cash dividends from equity_ohlcv.db (zero-network) so dividend
        # payers are not falsely flagged as Hard-to-Borrow in put-call parity inversion.
        div_cash_12m: Dict[str, float] = {}
        try:
            ohlcv_full = repo_path("data/equity_ohlcv.db")
            if os.path.exists(ohlcv_full):
                d_cut = (dt.date.today() - dt.timedelta(days=370)).isoformat()
                with sqlite3.connect(f"file:{ohlcv_full}?mode=ro", uri=True, timeout=2.0) as ocon:
                    syms_list = [str(lr["symbol"]).upper() for lr in latest_rows]
                    if syms_list:
                        ph_d = ",".join("?" * len(syms_list))
                        for dsym, dsum in ocon.execute(
                            f"SELECT ticker, SUM(dividend) FROM ohlcv_evidence "
                            f"WHERE ticker IN ({ph_d}) AND date >= ? AND dividend > 0 GROUP BY ticker",
                            (*syms_list, d_cut),
                        ).fetchall():
                            if dsum is not None and float(dsum) > 0:
                                div_cash_12m[str(dsym).upper()] = float(dsum)
        except sqlite3.Error:
            div_cash_12m = {}

        # Load upcoming earnings days once (zero-network) so non-earnings velocity guard works
        earn_map: Dict[str, int] = {}
        try:
            from src.radar.scanners import _load_upcoming_earnings_map

            earn_map = {str(k).upper(): int(v) for k, v in (_load_upcoming_earnings_map() or {}).items()}
        except Exception:
            earn_map = {}

        results: List[OptionShareSignal] = []
        for lr in latest_rows:
            sym = str(lr["symbol"]).upper()
            sdate = str(lr["mx"])
            q_rows = [
                dict(r)
                for r in con.execute(
                    "SELECT type, strike, expiration, bid, ask, iv, delta, gamma, open_interest, spot "
                    "FROM chain_snapshots WHERE symbol = ? AND snap_date = ?",
                    (sym, sdate),
                ).fetchall()
            ]
            # Build trailing snapshot history (up to 15 sessions) for skew/term velocity
            hist_dates = [
                str(r[0])
                for r in con.execute(
                    "SELECT DISTINCT snap_date FROM chain_snapshots "
                    "WHERE symbol = ? AND snap_date <= ? ORDER BY snap_date DESC LIMIT 15",
                    (sym, sdate),
                ).fetchall()
            ]
            hist_pts: List[Tuple[str, Optional[float], Optional[float], Optional[float]]] = []
            if len(hist_dates) >= 6:
                for hd in reversed(hist_dates):
                    h_rows = (
                        q_rows
                        if hd == sdate
                        else [
                            dict(r)
                            for r in con.execute(
                                "SELECT type, strike, expiration, bid, ask, iv, delta, spot "
                                "FROM chain_snapshots WHERE symbol = ? AND snap_date = ?",
                                (sym, hd),
                            ).fetchall()
                        ]
                    )
                    hm = _snapshot_metrics(hd, h_rows)
                    if hm is not None:
                        hist_pts.append((hd, hm[1], hm[2], hm[4]))
            spot_est = next((float(r["spot"]) for r in q_rows if _clean(r.get("spot")) and float(r["spot"]) > 0), 0.0)
            est_div_y = min(0.15, div_cash_12m.get(sym, 0.0) / spot_est) if spot_est > 0 else 0.0
            sig = _compute_ticker_signal(
                sym,
                sdate,
                q_rows,
                history_points=hist_pts,
                days_to_earnings=earn_map.get(sym),
                div_yield=est_div_y,
            )
            if sig is not None:
                results.append(sig)
    finally:
        con.close()

    # Sort bullish flow first, then highest CW IV spread, lowest put smirk
    rank_order = {"BULL_FLOW_SHARES": 0, "NEUTRAL": 1, "CRASH_SMIRK_AVOID": 2}
    results.sort(
        key=lambda x: (
            rank_order.get(x.signal_label, 9),
            -(x.cw_iv_spread_vp if x.cw_iv_spread_vp is not None else -999.0),
            x.put_smirk_vp if x.put_smirk_vp is not None else 999.0,
            x.ticker,
        )
    )
    return results
