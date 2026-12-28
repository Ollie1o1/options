"""Interactive Crypto Trade Lab: multi-model probability, asymmetry, sizing & stress engine.

100% pure mathematical core — zero network calls, zero disk I/O. Every number is tied to an
explicit, transparent model (empirical historical path replay, fat-tailed Student-t Monte Carlo
with exact Brownian-bridge intra-step extrema, or Deribit SVI risk-neutral density with user-view
tilting). Nothing here fabricates an edge or forecasts direction.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm

from src.crypto_desk import intermarket as im
from src.crypto_desk.coin_call import lean as trend_lean
from src.crypto_desk.decision import btc_correlation
from src.crypto_desk.features import MicroFeatures
from src.crypto_desk.hyperliquid import L2BookSnapshot, PerpAssetContext
from src.crypto_desk.orderbook import analyze_order_book
from src.crypto_desk.pred_bridge import (
    DeribitSurface,
    DivergenceScanReport,
    MacroCatalystAssessment,
    MAX_EXTRAPOLATED_LONG_RATIO,
    MIN_EXTRAPOLATED_SHORT_RATIO,
)
from src.crypto_desk.pricing import (
    DAYS_PER_YEAR,
    FeeSchedule,
    HL_MIN_NOTIONAL_USD,
    HOURS_PER_YEAR,
    LiquidityAssessment,
    PositionSizingPlan,
    max_safe_leverage,
    oracle_ratio,
    realized_vol_annualized,
    size_perp_position,
)
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.scanners import (
    BtcRegimeGate,
    compute_atr,
    drop_incomplete_bars,
    estimate_conservative_slippage_bps,
)
from src.crypto_desk.vehicle import (
    CryptoVehicleComparison,
    compare_perp_vs_option,
    deribit_option_fee_usd,
    select_deribit_option_for_view,
)
from src.probability_lab.rnd import Density
from src.probability_lab.view import apply_view

MC_PATHS: int = 2000
MC_MAX_STEPS: int = 96
MC_MIN_STEPS: int = 6
MIN_EMPIRICAL_WINDOWS: int = 20
MIN_REGIME_WINDOWS: int = 20
KELLY_RISK_GRID: Tuple[float, ...] = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0)
FRONTIER_ATR_MULTS: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
FRONTIER_PCT_FALLBACK: Tuple[float, ...] = (0.02, 0.04, 0.06, 0.08, 0.12, 0.16)
FRONTIER_HORIZONS_H: Tuple[float, ...] = (12.0, 24.0, 72.0, 168.0)
BTC_SHOCK_GRID: Tuple[float, ...] = (-0.15, -0.10, -0.05, 0.05, 0.10, 0.15)
EQUITY_SHOCK_GRID: Tuple[float, ...] = (-0.05, -0.03, 0.03, 0.05)
RAIL_PDF_POINTS: int = 72


# ── Pure Numerical Helpers ────────────────────────────────────────────────


def _stable_seed(*parts: Any) -> int:
    """Deterministic 32-bit seed so UI slider moves never produce random Monte Carlo jitter."""
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=4).digest(), "big")


def gbm_one_touch_shifted(
    spot_px: float,
    barrier_px: float,
    sigma: float,
    T_years: float,
    log_drift_annual: float,
) -> float:
    """Exact GBM one-touch probability `P(hit barrier before T)` for arbitrary annualized log-drift `m`.

    For `d ln S = m dt + sigma dW`:
      - Upper (`H > S`, `b = ln(H/S) > 0`):
        `N((-b + mT) / (sigma sqrt(T))) + exp(2 m b / sigma^2) * N((-b - mT) / (sigma sqrt(T)))`
      - Lower (`H < S`, `a = ln(S/H) > 0`):
        `N((-a - mT) / (sigma sqrt(T))) + exp(-2 m a / sigma^2) * N((-a + mT) / (sigma sqrt(T)))`

    Reduces identically to `gbm_one_touch_upper/lower` when `m = -0.5 * sigma^2`.
    """
    s = float(spot_px)
    h = float(barrier_px)
    sig = float(sigma)
    t = float(T_years)
    m = float(log_drift_annual)
    if not (math.isfinite(s) and math.isfinite(h) and s > 0.0 and h > 0.0):
        raise ValueError(f"spot_px ({spot_px!r}) and barrier_px ({barrier_px!r}) must be positive finite")
    if abs(h - s) <= 1e-12 * s:
        return 1.0
    if not (math.isfinite(sig) and sig > 0.0 and math.isfinite(t) and t > 0.0 and math.isfinite(m)):
        return 0.0

    vol_t = sig * math.sqrt(t)
    if vol_t <= 1e-12:
        return 0.0
    sig2 = sig * sig
    mt = m * t

    if h > s:
        b = math.log(h / s)
        z1 = (-b + mt) / vol_t
        z2 = (-b - mt) / vol_t
        exp_arg = (2.0 * m * b) / sig2
    else:
        a = math.log(s / h)
        z1 = (-a - mt) / vol_t
        z2 = (-a + mt) / vol_t
        exp_arg = (-2.0 * m * a) / sig2

    term1 = float(norm.cdf(z1))
    log_t2 = exp_arg + float(norm.logcdf(z2))
    term2 = math.exp(log_t2) if log_t2 > -700.0 else 0.0
    return max(0.0, min(1.0, term1 + term2))


def fit_student_t_df(log_returns: Sequence[float] | np.ndarray) -> float:
    """Estimate Student-t degrees of freedom from sample excess kurtosis, clamped to `[3.2, 30.0]`."""
    arr = np.asarray(log_returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 20:
        return 5.0  # honest fat-tailed crypto default when history is thin
    std = float(np.std(arr, ddof=1))
    if std <= 1e-12:
        return 12.0
    centered = (arr - float(np.mean(arr))) / std
    excess_kurt = float(np.mean(centered ** 4)) - 3.0
    if not math.isfinite(excess_kurt) or excess_kurt <= 0.25:
        return 30.0
    df = 4.0 + 6.0 / excess_kurt
    return float(max(3.2, min(30.0, df)))


def estimate_btc_beta(
    coin_daily: Optional[pd.DataFrame],
    btc_daily: Optional[pd.DataFrame],
    *,
    asof_ms: int,
    days: int = 30,
) -> Tuple[Optional[float], Optional[float]]:
    """Return `(ols_beta_to_btc, pearson_corr)` over trailing completed daily returns."""
    if coin_daily is None or btc_daily is None or coin_daily.empty or btc_daily.empty:
        return None, None
    series = []
    for df in (coin_daily, btc_daily):
        done = drop_incomplete_bars(df, asof_ms)
        if done.empty:
            return None, None
        s = pd.Series(
            pd.to_numeric(done["close"], errors="coerce").to_numpy(dtype=float),
            index=done["open_time_ms"].astype("int64"),
        ).dropna()
        series.append(s[~s.index.duplicated(keep="last")].sort_index())
    both = pd.concat(series, axis=1, join="inner").tail(days + 1)
    if len(both) < days + 1:
        return None, None
    ret = both.pct_change().dropna()
    if len(ret) < 10:
        return None, None
    x = ret.iloc[:, 1].to_numpy(dtype=float)  # BTC
    y = ret.iloc[:, 0].to_numpy(dtype=float)  # coin
    var_x = float(np.var(x, ddof=1))
    std_y = float(np.std(y, ddof=1))
    if var_x <= 1e-14 or std_y <= 1e-14:
        return None, None
    cov = float(np.cov(x, y, ddof=1)[0, 1])
    beta = cov / var_x
    corr = cov / (math.sqrt(var_x) * std_y)
    if not (math.isfinite(beta) and math.isfinite(corr)):
        return None, None
    return float(beta), float(max(-1.0, min(1.0, corr)))


def _quantiles_summary(values: np.ndarray) -> Dict[str, Optional[float]]:
    clean = values[np.isfinite(values)]
    if len(clean) == 0:
        return {"p05": None, "p25": None, "p50": None, "p75": None, "p95": None, "cvar_05": None}
    q05, q25, q50, q75, q95 = (float(x) for x in np.quantile(clean, [0.05, 0.25, 0.50, 0.75, 0.95]))
    tail = clean[clean <= q05]
    cvar = float(np.mean(tail)) if len(tail) > 0 else q05
    return {"p05": q05, "p25": q25, "p50": q50, "p75": q75, "p95": q95, "cvar_05": cvar}


# ── Core Trade Setup & Costs ──────────────────────────────────────────────


@dataclass(frozen=True)
class TradePlan:
    """Resolved, sized leveraged perp trade setup ready for simulation."""

    coin: str
    side: str
    entry_px: float
    oracle_px: float
    stop_px: float
    stop_dist_frac: float
    target_px: Optional[float]
    target_dist_frac: Optional[float]
    reward_risk_gross: Optional[float]
    hold_hours: float
    order_mode: str
    sizing: PositionSizingPlan
    notional_usd: float
    qty: float
    margin_usd: float
    leverage: float
    max_safe_leverage: float
    liq_px: Optional[float]
    liq_dist_frac: Optional[float]
    stop_to_liq_ratio: float
    liq_trap: bool
    risk_usd: float
    risk_pct: float
    entry_fee_rate: float
    exit_fee_rate: float
    stop_fee_rate: float
    entry_slip_frac: float
    exit_slip_frac: float
    slippage_source: str
    hourly_funding_rate: float
    funding_apr_simple: float
    funding_cost_usd: float          # signed: +pay, -earn over full hold_hours
    funding_cost_bps: float          # signed on notional
    round_trip_fee_usd: float        # non-stop exit fees
    round_trip_slip_usd: float       # non-stop exit slippage
    total_friction_usd: float        # fees + slip + funding at full hold_hours
    total_friction_bps: float
    breakeven_move_frac: float       # favorable price move needed at hold_hours
    breakeven_px: float
    gates: Tuple[str, ...]
    warnings: Tuple[str, ...]
    rail: Dict[str, Any]


def build_trade_plan(
    asset: PerpAssetContext,
    profile: CryptoProfile,
    *,
    side: str,
    stop_px: Optional[float] = None,
    stop_pct: Optional[float] = None,
    target_px: Optional[float] = None,
    target_r: Optional[float] = None,
    hold_hours: float = 72.0,
    risk_pct: Optional[float] = None,
    leverage: Optional[float] = None,
    order_mode: Optional[str] = None,
    book: Optional[L2BookSnapshot] = None,
    atr14: Optional[float] = None,
    rv20: Optional[float] = None,
    equity_usd: Optional[float] = None,
    open_risk_usd: float = 0.0,
    daily_pnl_usd: float = 0.0,
    fee_schedule: Optional[FeeSchedule] = None,
) -> TradePlan:
    """Resolve prices, L2 liquidity, exact Hyperliquid sizing, liquidation, and cost drag."""
    s_norm = str(side or "").strip().lower()
    if s_norm not in ("long", "short"):
        raise ValueError("side must be 'long' or 'short'.")
    sign = 1.0 if s_norm == "long" else -1.0

    hrs = float(hold_hours)
    if not math.isfinite(hrs) or hrs <= 0.0 or hrs > 8760.0:
        raise ValueError("hold_hours must be between 0 and 8760.")

    mode = str(order_mode or profile.default_order_mode or "maker_alo").strip().lower()
    if mode not in ("maker_alo", "taker"):
        raise ValueError("order_mode must be 'maker_alo' or 'taker'.")

    entry = float(book.mid_px if book is not None and book.mid_px else asset.mark_px)
    if not math.isfinite(entry) or entry <= 0.0:
        raise ValueError(f"Invalid live price for {asset.coin}.")

    # Resolve stop price
    if stop_px is not None:
        spx = float(stop_px)
    elif stop_pct is not None:
        sp = float(stop_pct)
        if not math.isfinite(sp) or sp <= 0.0 or (s_norm == "long" and sp >= 0.99):
            raise ValueError("stop_pct must be a positive fraction (and < 0.99 for longs).")
        spx = entry * (1.0 - sign * sp)
    elif atr14 is not None and math.isfinite(atr14) and atr14 > 0.0:
        spx = entry - sign * 2.0 * atr14
        if spx <= 0.0:
            spx = entry * (0.95 if s_norm == "long" else 1.05)
    else:
        spx = entry * (1.0 - sign * 0.05)

    if not math.isfinite(spx) or spx <= 0.0 or sign * (entry - spx) <= 0.0:
        raise ValueError(f"A {s_norm} stop must be {'below' if s_norm == 'long' else 'above'} entry ({entry:g}).")

    stop_dist = abs(entry - spx) / entry
    if s_norm == "long" and stop_dist >= 0.99:
        raise ValueError("Long stop distance cannot reach 100%.")

    # Resolve optional target price
    tpx: Optional[float] = None
    if target_px is not None:
        tpx = float(target_px)
    elif target_r is not None:
        tr = float(target_r)
        if not math.isfinite(tr) or tr <= 0.0:
            raise ValueError("target_r must be positive.")
        tpx = entry + sign * tr * abs(entry - spx)
        if tpx <= 0.0:
            tpx = entry * 0.05  # short target floor (95% drop)

    if tpx is not None:
        if not math.isfinite(tpx) or tpx <= 0.0 or sign * (tpx - entry) <= 0.0:
            raise ValueError(f"A {s_norm} target must be {'above' if s_norm == 'long' else 'below'} entry ({entry:g}).")
    target_dist = abs(tpx - entry) / entry if tpx is not None else None
    rr_gross = (target_dist / stop_dist) if (target_dist is not None and stop_dist > 0.0) else None

    bankroll = float(equity_usd if equity_usd is not None and equity_usd > 0.0 else profile.bankroll_usd)
    rk_pct = float(risk_pct if risk_pct is not None else profile.risk_per_trade_pct)
    if not math.isfinite(rk_pct) or rk_pct <= 0.0 or rk_pct > 25.0:
        raise ValueError("risk_pct must be between 0 and 25.")

    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(profile)

    # First-pass notional for realistic L2 assessment
    est_notional = max(HL_MIN_NOTIONAL_USD, (bankroll * rk_pct / 100.0) / max(stop_dist, 0.005))
    liq_assess: Optional[LiquidityAssessment] = (
        book.assess_liquidity(s_norm, est_notional) if book is not None else None
    )

    sizing = size_perp_position(
        side=s_norm,
        entry_px=entry,
        bankroll_usd=bankroll,
        stop_px=spx,
        rv_annual=rv20,
        risk_per_trade_pct=rk_pct,
        target_annual_vol=profile.target_annual_vol,
        requested_leverage=leverage,
        margin_table=asset.margin_table,
        asset_max_leverage=asset.max_leverage,
        user_leverage_cap=profile.max_leverage_cap,
        liq_buffer=profile.liq_safety_buffer,
        fee_schedule=fees,
        order_mode=mode,
        liquidity=liq_assess,
        open_portfolio_risk_usd=open_risk_usd,
        max_portfolio_heat_pct=profile.max_portfolio_heat_pct,
        daily_pnl_usd=daily_pnl_usd,
        daily_loss_limit_pct=profile.daily_loss_limit_pct,
    )

    # Re-assess L2 book at converged notional for exact slippage
    actual_notional = max(sizing.notional_usd, HL_MIN_NOTIONAL_USD)
    if book is not None:
        liq_final = book.assess_liquidity(s_norm, actual_notional)
        e_bps = liq_final.entry_fill.slippage_from_mid_bps
        x_bps = liq_final.exit_fill.slippage_from_mid_bps
        if e_bps is not None and x_bps is not None:
            entry_slip_bps, exit_slip_bps, slip_src = float(e_bps), float(x_bps), "l2_book"
        else:
            ce, cx, _thin = estimate_conservative_slippage_bps(asset, actual_notional)
            entry_slip_bps, exit_slip_bps, slip_src = float(ce), float(cx), "conservative_model"
    else:
        ce, cx, _thin = estimate_conservative_slippage_bps(asset, actual_notional)
        entry_slip_bps, exit_slip_bps, slip_src = float(ce), float(cx), "conservative_model"

    entry_slip = 0.0 if mode == "maker_alo" else entry_slip_bps / 10_000.0
    exit_slip_stop = exit_slip_bps / 10_000.0
    exit_slip_normal = 0.0 if mode == "maker_alo" else exit_slip_bps / 10_000.0

    entry_fee = fees.effective_perp_maker if mode == "maker_alo" else fees.effective_perp_taker
    exit_fee = fees.effective_perp_maker if mode == "maker_alo" else fees.effective_perp_taker
    stop_fee = fees.effective_perp_taker

    oracle_px = float(asset.oracle_px if asset.oracle_px and asset.oracle_px > 0.0 else entry)
    o_ratio = oracle_ratio(oracle_px, entry)
    f_hr = float(asset.funding_hourly)
    funding_frac = sign * f_hr * hrs * o_ratio

    ntl = float(sizing.notional_usd)
    qty = float(sizing.qty)
    margin = float(sizing.isolated_margin_usd)
    risk_usd = ntl * sizing.effective_stop_loss_frac if ntl > 0.0 else bankroll * rk_pct / 100.0

    rt_fee_frac = entry_fee + exit_fee
    rt_slip_frac = entry_slip + exit_slip_normal
    total_friction_frac = rt_fee_frac + rt_slip_frac + funding_frac
    be_px = entry * (1.0 + sign * total_friction_frac)

    liq_px: Optional[float] = (
        None if sizing.liq_estimate.is_unliquidatable or sizing.liq_estimate.liq_px <= 0.0
        else float(sizing.liq_estimate.liq_px)
    )
    liq_dist: Optional[float] = (
        None if liq_px is None else float(sizing.liq_estimate.liq_dist_frac)
    )

    rail = {
        "side": s_norm,
        "entry": entry,
        "stop": spx,
        "target": tpx,
        "liq": liq_px,
        "mark": float(asset.mark_px),
        "rungs": [],
    }

    return TradePlan(
        coin=asset.coin,
        side=s_norm,
        entry_px=entry,
        oracle_px=oracle_px,
        stop_px=spx,
        stop_dist_frac=stop_dist,
        target_px=tpx,
        target_dist_frac=target_dist,
        reward_risk_gross=rr_gross,
        hold_hours=hrs,
        order_mode=mode,
        sizing=sizing,
        notional_usd=ntl,
        qty=qty,
        margin_usd=margin,
        leverage=float(sizing.active_leverage),
        max_safe_leverage=float(sizing.max_safe_leverage),
        liq_px=liq_px,
        liq_dist_frac=liq_dist,
        stop_to_liq_ratio=float(sizing.stop_to_liq_ratio),
        liq_trap=bool(sizing.liq_trap),
        risk_usd=float(risk_usd),
        risk_pct=(float(risk_usd) / bankroll * 100.0) if bankroll > 0.0 else rk_pct,
        entry_fee_rate=entry_fee,
        exit_fee_rate=exit_fee,
        stop_fee_rate=stop_fee,
        entry_slip_frac=entry_slip,
        exit_slip_frac=exit_slip_stop,
        slippage_source=slip_src,
        hourly_funding_rate=f_hr,
        funding_apr_simple=float(asset.funding_apr_simple),
        funding_cost_usd=ntl * funding_frac,
        funding_cost_bps=funding_frac * 10_000.0,
        round_trip_fee_usd=ntl * rt_fee_frac,
        round_trip_slip_usd=ntl * rt_slip_frac,
        total_friction_usd=ntl * total_friction_frac,
        total_friction_bps=total_friction_frac * 10_000.0,
        breakeven_move_frac=total_friction_frac,
        breakeven_px=be_px,
        gates=sizing.gates,
        warnings=sizing.warnings,
        rail=rail,
    )


# ── Exact Path PnL Evaluator ──────────────────────────────────────────────


def _path_net_pnl_usd(
    plan: TradePlan,
    exit_ratio: float,
    outcome: str,
    realized_hours: float,
) -> float:
    """Exact net USD PnL for a single simulated/historical path with exit price ratio `P_exit / P_0`."""
    ntl = plan.notional_usd
    if ntl <= 0.0:
        return 0.0
    sign = 1.0 if plan.side == "long" else -1.0
    entry_cost = ntl * (plan.entry_fee_rate + plan.entry_slip_frac)

    if outcome == "liq":
        # Isolated margin is wiped out; cannot lose more than posted margin + entry fee/slippage
        return -(plan.margin_usd + entry_cost)

    gross_pnl = ntl * sign * (exit_ratio - 1.0)
    exit_ntl = ntl * max(0.0, exit_ratio)

    if outcome == "stop":
        exit_cost = exit_ntl * (plan.stop_fee_rate + plan.exit_slip_frac)
    elif plan.order_mode == "maker_alo":
        exit_cost = exit_ntl * plan.exit_fee_rate
    else:
        exit_cost = exit_ntl * (plan.exit_fee_rate + plan.exit_slip_frac)

    o_ratio = oracle_ratio(plan.oracle_px, plan.entry_px)
    funding_cost = ntl * sign * plan.hourly_funding_rate * max(0.0, realized_hours) * o_ratio
    net = gross_pnl - entry_cost - exit_cost - funding_cost

    # Isolated margin floor: if a gap stop would exceed total isolated loss, cap at liquidation loss
    liq_floor = -(plan.margin_usd + entry_cost)
    if plan.liq_px is not None and net < liq_floor:
        return liq_floor
    return float(net)


# ── Model A: Empirical Historical Path Replay ─────────────────────────────


def _replay_windows(
    plan: TradePlan,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    start_indices: Sequence[int],
    horizon_bars: int,
    bar_hours: float,
) -> Dict[str, Any]:
    n = len(start_indices)
    if n < MIN_EMPIRICAL_WINDOWS:
        return {"available": False, "n_windows": n}

    is_long = plan.side == "long"
    stop_d = plan.stop_dist_frac
    liq_d = plan.liq_dist_frac
    tgt_d = plan.target_dist_frac

    pnls: np.ndarray = np.empty(n, dtype=float)
    r_mults: np.ndarray = np.empty(n, dtype=float)
    hold_h: np.ndarray = np.empty(n, dtype=float)
    c_target = c_stop = c_liq = c_time = 0
    risk_denom = max(plan.risk_usd, 1e-9)

    for idx, i in enumerate(start_indices):
        p0 = float(c[i])
        if p0 <= 0.0:
            pnls[idx] = 0.0
            r_mults[idx] = 0.0
            hold_h[idx] = plan.hold_hours
            c_time += 1
            continue

        stop_ratio = (1.0 - stop_d) if is_long else (1.0 + stop_d)
        liq_ratio = ((1.0 - liq_d) if is_long else (1.0 + liq_d)) if liq_d is not None else None
        tgt_ratio = ((1.0 + tgt_d) if is_long else (1.0 - tgt_d)) if tgt_d is not None else None
        liq_before_stop = liq_d is not None and liq_d <= stop_d

        outcome = "time"
        exit_ratio = float(c[i + horizon_bars]) / p0
        exit_hrs = plan.hold_hours

        for step in range(1, horizon_bars + 1):
            j = i + step
            ro = float(o[j]) / p0
            rh = float(h[j]) / p0
            rl = float(l[j]) / p0
            elapsed = min(plan.hold_hours, (step - 0.5) * bar_hours)

            # 1. Check adverse gap at bar open first
            if liq_ratio is not None and ((is_long and ro <= liq_ratio) or (not is_long and ro >= liq_ratio)):
                outcome, exit_ratio, exit_hrs = "liq", liq_ratio, elapsed
                break
            if (is_long and ro <= stop_ratio) or (not is_long and ro >= stop_ratio):
                outcome, exit_ratio, exit_hrs = "stop", ro, elapsed
                break

            # 2. Check intra-bar adverse extremes (conservative: adverse beats target in same bar)
            adverse_liq = liq_ratio is not None and (
                (is_long and rl <= liq_ratio) or (not is_long and rh >= liq_ratio)
            )
            adverse_stop = (is_long and rl <= stop_ratio) or (not is_long and rh >= stop_ratio)

            if liq_before_stop and adverse_liq and liq_ratio is not None:
                outcome, exit_ratio, exit_hrs = "liq", liq_ratio, elapsed
                break
            if adverse_stop:
                outcome, exit_ratio, exit_hrs = "stop", stop_ratio, elapsed
                break
            if adverse_liq and liq_ratio is not None:
                outcome, exit_ratio, exit_hrs = "liq", liq_ratio, elapsed
                break

            # 3. Check favorable target touch
            if tgt_ratio is not None and ((is_long and rh >= tgt_ratio) or (not is_long and rl <= tgt_ratio)):
                outcome, exit_ratio, exit_hrs = "target", tgt_ratio, elapsed
                break

        if outcome == "target":
            c_target += 1
        elif outcome == "stop":
            c_stop += 1
        elif outcome == "liq":
            c_liq += 1
        else:
            c_time += 1

        pnl = _path_net_pnl_usd(plan, exit_ratio, outcome, exit_hrs)
        pnls[idx] = pnl
        r_mults[idx] = pnl / risk_denom
        hold_h[idx] = exit_hrs

    q_r = _quantiles_summary(r_mults)
    return {
        "available": True,
        "n_windows": n,
        "p_target": c_target / n,
        "p_stop": c_stop / n,
        "p_liq": c_liq / n,
        "p_time_exit": c_time / n,
        "p_profit": float(np.mean(pnls > 0.0)),
        "ev_usd": float(np.mean(pnls)),
        "ev_r": float(np.mean(r_mults)),
        "avg_hold_hours": float(np.mean(hold_h)),
        "quantiles_r": q_r,
    }


def empirical_barrier_replay(
    plan: TradePlan,
    *,
    daily: Optional[pd.DataFrame],
    hourly: Optional[pd.DataFrame] = None,
    asof_ms: int,
    current_rv20: Optional[float] = None,
) -> Dict[str, Any]:
    """Model A: Triple-barrier historical OHLC path replay (all history + similar-vol regime)."""
    chosen_df: Optional[pd.DataFrame] = None
    bar_interval = "1d"
    bar_hours = 24.0
    horizon_bars = max(1, int(round(plan.hold_hours / 24.0)))

    # Prefer 1h candles for horizons up to 7 days when sufficient completed history is cached
    if plan.hold_hours <= 168.0 and hourly is not None and not hourly.empty:
        h_done = drop_incomplete_bars(hourly, asof_ms).dropna(subset=["open", "high", "low", "close"])
        h_bars = max(1, int(round(plan.hold_hours)))
        if len(h_done) >= h_bars + max(MIN_EMPIRICAL_WINDOWS, 48):
            chosen_df = h_done
            bar_interval = "1h"
            bar_hours = 1.0
            horizon_bars = h_bars

    if chosen_df is None and daily is not None and not daily.empty:
        d_done = drop_incomplete_bars(daily, asof_ms).dropna(subset=["open", "high", "low", "close"])
        if len(d_done) >= horizon_bars + MIN_EMPIRICAL_WINDOWS:
            chosen_df = d_done

    if chosen_df is None:
        return {
            "available": False,
            "reason": "Too few completed historical bars for this holding period.",
            "bar_interval": None,
            "all_history": {"available": False, "n_windows": 0},
            "vol_matched": {"available": False, "n_windows": 0},
        }

    o = chosen_df["open"].to_numpy(dtype=float)
    h = chosen_df["high"].to_numpy(dtype=float)
    l = chosen_df["low"].to_numpy(dtype=float)
    c = chosen_df["close"].to_numpy(dtype=float)
    max_start = len(c) - horizon_bars
    bar_ms = int(round(bar_hours * 3_600_000.0))
    if "open_time_ms" in chosen_df.columns:
        ts = pd.to_numeric(chosen_df["open_time_ms"], errors="coerce").to_numpy(dtype=float)
        # Keep only contiguous windows with no missing-bar gaps inside [i, i + horizon_bars]
        expected_span = float(horizon_bars * bar_ms)
        all_idx = [
            i
            for i in range(max_start)
            if math.isfinite(ts[i])
            and math.isfinite(ts[i + horizon_bars])
            and abs((ts[i + horizon_bars] - ts[i]) - expected_span) <= 0.1 * bar_ms
        ]
    else:
        all_idx = list(range(max_start))
    all_res = _replay_windows(plan, o, h, l, c, all_idx, horizon_bars, bar_hours)

    # Volatility-regime matched subset (trailing 20-day equivalent vol within 0.65x..1.50x of current RV)
    vol_res: Dict[str, Any] = {"available": False, "n_windows": 0}
    if current_rv20 is not None and math.isfinite(current_rv20) and current_rv20 > 0.0:
        win_bars = 20 if bar_interval == "1d" else 168  # 20d or 7d rolling vol
        ann_factor = math.sqrt(DAYS_PER_YEAR if bar_interval == "1d" else HOURS_PER_YEAR)
        if len(c) > win_bars + horizon_bars + MIN_REGIME_WINDOWS:
            log_ret = np.diff(np.log(np.maximum(c, 1e-12)))
            rolling_rv = pd.Series(log_ret).rolling(win_bars).std(ddof=1).to_numpy(dtype=float) * ann_factor
            matched: List[int] = []
            lo_rv, hi_rv = 0.65 * current_rv20, 1.50 * current_rv20
            for i in all_idx:
                if i < win_bars:
                    continue
                rv_i = rolling_rv[i - 1]
                if math.isfinite(rv_i) and lo_rv <= rv_i <= hi_rv:
                    matched.append(i)
            if len(matched) >= MIN_REGIME_WINDOWS:
                vol_res = _replay_windows(plan, o, h, l, c, matched, horizon_bars, bar_hours)
                vol_res["rv_band"] = [lo_rv, hi_rv]

    return {
        "available": bool(all_res.get("available")),
        "bar_interval": bar_interval,
        "bar_hours": bar_hours,
        "horizon_bars": horizon_bars,
        "all_history": all_res,
        "vol_matched": vol_res,
    }


# ── Model B: Fat-Tailed Student-t Path Monte Carlo ────────────────────────


@dataclass(frozen=True)
class _MCShocks:
    """Common Random Numbers container for smooth slider & root-finding evaluations."""

    n_paths: int
    n_steps: int
    step_hours: float
    df_t: float
    z: np.ndarray            # (n_paths, n_steps) standard normal
    scale_mult: np.ndarray   # (n_paths, n_steps) sqrt((df - 2) / chi2(df))
    neg_2ln_u_hi: np.ndarray  # (n_paths, n_steps) -2*ln(U1) for Brownian bridge max
    neg_2ln_u_lo: np.ndarray  # (n_paths, n_steps) -2*ln(U2) for Brownian bridge min


def _build_mc_shocks(
    *,
    coin: str,
    side: str,
    hold_hours: float,
    df_t: float,
    n_paths: int = MC_PATHS,
) -> _MCShocks:
    if hold_hours <= 72.0:
        step_h = max(hold_hours / MC_MAX_STEPS, 1.0)
    elif hold_hours <= 192.0:
        step_h = 2.0
    elif hold_hours <= 384.0:
        step_h = 4.0
    else:
        step_h = max(6.0, hold_hours / MC_MAX_STEPS)
    n_steps = max(MC_MIN_STEPS, min(MC_MAX_STEPS, int(round(hold_hours / step_h))))
    step_h = hold_hours / n_steps

    rng = np.random.default_rng(_stable_seed("trade_lab_mc_v1", coin, side, round(hold_hours, 2)))
    z = rng.standard_normal((n_paths, n_steps))
    chi2 = rng.chisquare(df_t, size=(n_paths, n_steps))
    scale_mult = np.sqrt((df_t - 2.0) / np.maximum(chi2, 1e-6))
    u_hi = np.clip(rng.random((n_paths, n_steps)), 1e-12, 1.0 - 1e-12)
    u_lo = np.clip(rng.random((n_paths, n_steps)), 1e-12, 1.0 - 1e-12)
    return _MCShocks(
        n_paths=n_paths,
        n_steps=n_steps,
        step_hours=step_h,
        df_t=df_t,
        z=z,
        scale_mult=scale_mult,
        neg_2ln_u_hi=-2.0 * np.log(u_hi),
        neg_2ln_u_lo=-2.0 * np.log(u_lo),
    )


def _eval_mc_paths(
    plan: TradePlan,
    shocks: _MCShocks,
    *,
    sigma_annual: float,
    drift_horizon_pct: float,
    return_arrays: bool = False,
) -> Tuple[Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray]]:
    """Evaluate vectorized Student-t + Brownian-bridge paths for a given sigma & horizon drift."""
    dt_years = shocks.step_hours / HOURS_PER_YEAR
    sig_step = sigma_annual * math.sqrt(dt_years)
    d_clamped = max(-0.95, float(drift_horizon_pct))
    mu_step = (-0.5 * sigma_annual * sigma_annual) * dt_years + math.log1p(d_clamped) / shocks.n_steps

    local_sig = sig_step * shocks.scale_mult
    local_var = local_sig * local_sig
    dx = np.clip(mu_step + local_sig * shocks.z, -0.85, 0.85)

    x_end = np.cumsum(dx, axis=1)
    x_start = np.empty_like(x_end)
    x_start[:, 0] = 0.0
    x_start[:, 1:] = x_end[:, :-1]

    # Exact Brownian-bridge intra-step max/min conditional on (x_start, x_end) and local_var
    dx_eff = x_end - x_start
    dx2 = dx_eff * dx_eff
    x_hi = 0.5 * (x_start + x_end + np.sqrt(dx2 + local_var * shocks.neg_2ln_u_hi))
    x_lo = 0.5 * (x_start + x_end - np.sqrt(dx2 + local_var * shocks.neg_2ln_u_lo))

    is_long = plan.side == "long"
    stop_log = math.log(max(1e-9, (1.0 - plan.stop_dist_frac) if is_long else (1.0 + plan.stop_dist_frac)))
    liq_log: Optional[float] = (
        math.log(max(1e-9, (1.0 - plan.liq_dist_frac) if is_long else (1.0 + plan.liq_dist_frac)))
        if plan.liq_dist_frac is not None
        else None
    )
    tgt_log: Optional[float] = (
        math.log(max(1e-9, (1.0 + plan.target_dist_frac) if is_long else (1.0 - plan.target_dist_frac)))
        if plan.target_dist_frac is not None
        else None
    )

    if is_long:
        stop_hit = x_lo <= stop_log
        liq_hit = (x_lo <= liq_log) if liq_log is not None else np.zeros_like(stop_hit)
        tgt_hit = (x_hi >= tgt_log) if tgt_log is not None else np.zeros_like(stop_hit)
    else:
        stop_hit = x_hi >= stop_log
        liq_hit = (x_hi >= liq_log) if liq_log is not None else np.zeros_like(stop_hit)
        tgt_hit = (x_lo <= tgt_log) if tgt_log is not None else np.zeros_like(stop_hit)

    sentinel = shocks.n_steps + 1

    def _first_idx(mask: np.ndarray) -> np.ndarray:
        any_hit = mask.any(axis=1)
        idx = np.argmax(mask, axis=1)
        return np.where(any_hit, idx, sentinel)

    t_stop = _first_idx(stop_hit)
    t_liq = _first_idx(liq_hit)
    t_tgt = _first_idx(tgt_hit)

    liq_before_stop = plan.liq_dist_frac is not None and plan.liq_dist_frac <= plan.stop_dist_frac

    # Determine winning barrier per path (conservative tie-breaking on same step: adverse beats target)
    if liq_before_stop:
        first_adv = np.minimum(t_liq, t_stop)
        is_liq = (t_liq < sentinel) & (t_liq <= t_stop) & (t_liq <= t_tgt)
        is_stop = (~is_liq) & (t_stop < sentinel) & (t_stop <= t_tgt)
    else:
        # Stop sits strictly inside liquidation; stop hits first unless liq happens strictly earlier
        first_adv = np.minimum(t_stop, t_liq)
        is_stop = (t_stop < sentinel) & (t_stop <= t_liq) & (t_stop <= t_tgt)
        is_liq = (~is_stop) & (t_liq < sentinel) & (t_liq <= t_tgt)

    is_tgt = (~is_stop) & (~is_liq) & (t_tgt < sentinel) & (t_tgt < first_adv)
    is_time = (~is_stop) & (~is_liq) & (~is_tgt)

    # Compute exact vectorized Net PnL per path
    ntl = plan.notional_usd
    sign = 1.0 if is_long else -1.0
    o_ratio = oracle_ratio(plan.oracle_px, plan.entry_px)
    entry_cost = ntl * (plan.entry_fee_rate + plan.entry_slip_frac)
    liq_floor = -(plan.margin_usd + entry_cost)

    stop_ratio = (1.0 - plan.stop_dist_frac) if is_long else (1.0 + plan.stop_dist_frac)
    tgt_ratio = ((1.0 + plan.target_dist_frac) if is_long else (1.0 - plan.target_dist_frac)) if plan.target_dist_frac is not None else 1.0
    end_ratios = np.exp(np.clip(x_end[:, -1], -4.0, 4.0))

    exit_ratios = np.where(is_tgt, tgt_ratio, np.where(is_stop, stop_ratio, end_ratios))
    hit_steps = np.where(
        is_liq, t_liq, np.where(is_stop, t_stop, np.where(is_tgt, t_tgt, shocks.n_steps))
    )
    realized_hours = np.where(
        is_time, plan.hold_hours, np.minimum(plan.hold_hours, (hit_steps + 0.5) * shocks.step_hours)
    )

    gross_pnl = ntl * sign * (exit_ratios - 1.0)
    normal_exit_rate = (
        plan.exit_fee_rate if plan.order_mode == "maker_alo" else (plan.exit_fee_rate + plan.exit_slip_frac)
    )
    stop_exit_rate = plan.stop_fee_rate + plan.exit_slip_frac
    exit_rate_vec = np.where(is_stop, stop_exit_rate, normal_exit_rate)
    exit_cost = ntl * np.maximum(0.0, exit_ratios) * exit_rate_vec
    funding_cost = ntl * sign * plan.hourly_funding_rate * realized_hours * o_ratio

    pnls = gross_pnl - entry_cost - exit_cost - funding_cost
    if plan.liq_px is not None:
        pnls = np.maximum(pnls, liq_floor)
    pnls = np.where(is_liq, liq_floor, pnls)

    risk_denom = max(plan.risk_usd, 1e-9)
    r_mults = pnls / risk_denom
    n = float(shocks.n_paths)
    terminal_px = plan.entry_px * end_ratios

    summary: Dict[str, Any] = {
        "available": True,
        "n_paths": shocks.n_paths,
        "df_t": shocks.df_t,
        "sigma_annual": sigma_annual,
        "drift_horizon_pct": d_clamped,
        "p_target": float(np.sum(is_tgt) / n),
        "p_stop": float(np.sum(is_stop) / n),
        "p_liq": float(np.sum(is_liq) / n),
        "p_time_exit": float(np.sum(is_time) / n),
        "p_profit": float(np.mean(pnls > 0.0)),
        "ev_usd": float(np.mean(pnls)),
        "ev_se_usd": float(np.std(pnls) / math.sqrt(n)),       # how far chance alone moves the mean of this many paths
        "ev_r": float(np.mean(r_mults)),
        "avg_hold_hours": float(np.mean(realized_hours)),
        "quantiles_r": _quantiles_summary(r_mults),
    }
    return (summary, r_mults, terminal_px) if return_arrays else (summary, None, None)


def solve_breakeven_drift(
    plan: TradePlan,
    shocks: _MCShocks,
    *,
    sigma_annual: float,
) -> Optional[float]:
    """Invert the Student-t path model to find the exact horizon price drift where `EV == 0`."""
    if plan.notional_usd <= 0.0:
        return None

    def ev_at(d: float) -> float:
        res, _, _ = _eval_mc_paths(plan, shocks, sigma_annual=sigma_annual, drift_horizon_pct=d)
        return float(res["ev_usd"])

    lo, hi = -0.85, 2.50
    f_lo, f_hi = ev_at(lo), ev_at(hi)
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)):
        return None
    if f_lo * f_hi > 0.0:
        # Even extreme drift cannot flip EV across zero
        return None
    try:
        root = float(brentq(ev_at, lo, hi, xtol=1e-4, maxiter=40))
        return root if math.isfinite(root) else None
    except ValueError:
        return None


def _kde_pdf_curve(
    prices: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    """Smooth Gaussian kernel density in log-price space mapped cleanly to price grid."""
    pos = prices[np.isfinite(prices) & (prices > 0.0)]
    if len(pos) < 10:
        return np.zeros_like(grid)
    log_p = np.log(pos)
    std = float(np.std(log_p, ddof=1))
    if std <= 1e-8:
        return np.zeros_like(grid)
    bw = max(1e-4, 1.06 * std * (len(log_p) ** (-0.2)))
    log_g = np.log(np.maximum(grid, 1e-12))
    # Vectorized KDE over compact grid (len(grid) ~ 72)
    diff = (log_g[:, None] - log_p[None, :]) / bw
    dens_log = np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))
    pdf_px = dens_log / np.maximum(grid, 1e-12)
    area = float(np.trapezoid(pdf_px, grid))
    return (pdf_px / area) if area > 0.0 else np.zeros_like(grid)


# ── Model C: Deribit SVI Risk-Neutral Density + View Tilt ─────────────────


def deribit_view_analysis(
    plan: TradePlan,
    surface: Optional[DeribitSurface],
    *,
    view_drift_pct: float = 0.0,
    view_vol_mult: float = 1.0,
) -> Tuple[Dict[str, Any], Optional[Density], Optional[Density]]:
    """Model C: Exact Deribit SVI RND terminal & one-touch probabilities under Market Q and User View P."""
    if surface is None or not surface.slices:
        return {"available": False, "reason": "No Deribit options surface for this coin."}, None, None

    t_years = plan.hold_hours / HOURS_PER_YEAR
    first_t, last_t = surface.slices[0].T_years, surface.slices[-1].T_years
    if t_years < first_t * MIN_EXTRAPOLATED_SHORT_RATIO or t_years > last_t * MAX_EXTRAPOLATED_LONG_RATIO:
        return {
            "available": False,
            "reason": (
                f"Hold horizon ({plan.hold_hours / 24.0:.1f}d) sits outside listed Deribit expiries "
                f"({first_t * 365.0:.1f}d to {last_t * 365.0:.1f}d)."
            ),
        }, None, None

    targets = [plan.entry_px, plan.stop_px, plan.breakeven_px]
    if plan.target_px is not None:
        targets.append(plan.target_px)
    if plan.liq_px is not None:
        targets.append(plan.liq_px)

    try:
        rnd_info = surface.build_rnd_crosscheck(t_years, target_strikes=targets)
    except Exception as exc:
        return {"available": False, "reason": f"Options surface could not be built: {exc}"}, None, None

    market_density: Density = rnd_info["density"]
    atm_iv = float(rnd_info["atm_iv"])
    mode = str(rnd_info["interpolation_mode"])
    view_density = apply_view(market_density, view_drift_pct, view_vol_mult)

    is_long = plan.side == "long"

    def _side_probs(d: Density, drift_p: float, vol_m: float) -> Dict[str, Optional[float]]:
        p_profit_term = d.prob_above(plan.breakeven_px) if is_long else d.prob_below(plan.breakeven_px)
        p_target_term = (
            (d.prob_above(plan.target_px) if is_long else d.prob_below(plan.target_px))
            if plan.target_px is not None
            else None
        )
        p_stop_term = d.prob_below(plan.stop_px) if is_long else d.prob_above(plan.stop_px)
        p_liq_term = (
            (d.prob_below(plan.liq_px) if is_long else d.prob_above(plan.liq_px))
            if plan.liq_px is not None
            else 0.0
        )

        # One-touch barrier probabilities at strike-specific IV scaled by vol_mult
        _, _, _, _, stop_iv, _ = surface.interpolated_variance(t_years, plan.stop_px)
        eff_stop_iv = max(1e-4, float(stop_iv) * max(0.2, vol_m))
        m_stop = -0.5 * eff_stop_iv * eff_stop_iv + math.log1p(max(-0.95, drift_p)) / t_years
        p_touch_stop = gbm_one_touch_shifted(plan.entry_px, plan.stop_px, eff_stop_iv, t_years, m_stop)

        p_touch_target: Optional[float] = None
        if plan.target_px is not None:
            _, _, _, _, tgt_iv, _ = surface.interpolated_variance(t_years, plan.target_px)
            eff_tgt_iv = max(1e-4, float(tgt_iv) * max(0.2, vol_m))
            m_tgt = -0.5 * eff_tgt_iv * eff_tgt_iv + math.log1p(max(-0.95, drift_p)) / t_years
            p_touch_target = gbm_one_touch_shifted(plan.entry_px, plan.target_px, eff_tgt_iv, t_years, m_tgt)

        p_touch_liq = 0.0
        if plan.liq_px is not None:
            _, _, _, _, liq_iv, _ = surface.interpolated_variance(t_years, plan.liq_px)
            eff_liq_iv = max(1e-4, float(liq_iv) * max(0.2, vol_m))
            m_liq = -0.5 * eff_liq_iv * eff_liq_iv + math.log1p(max(-0.95, drift_p)) / t_years
            p_touch_liq = gbm_one_touch_shifted(plan.entry_px, plan.liq_px, eff_liq_iv, t_years, m_liq)

        return {
            "p_profit_terminal": p_profit_term,
            "p_target_terminal": p_target_term,
            "p_stop_terminal": p_stop_term,
            "p_liq_terminal": p_liq_term,
            "p_touch_stop": p_touch_stop,
            "p_touch_target": p_touch_target,
            "p_touch_liq": p_touch_liq,
        }

    # 25-delta risk reversal proxy: IV(-0.674 * sig_rt) minus IV(+0.674 * sig_rt)
    fwd = float(rnd_info["forward_px"])
    sig_rt = max(1e-4, atm_iv * math.sqrt(t_years))
    k_put = fwd * math.exp(-0.674 * sig_rt)
    k_call = fwd * math.exp(+0.674 * sig_rt)
    iv_25p = float(surface.interpolated_variance(t_years, k_put)[4])
    iv_25c = float(surface.interpolated_variance(t_years, k_call)[4])
    skew_25d = iv_25p - iv_25c  # positive => puts richer than calls (downside fear)

    out = {
        "available": True,
        "interpolation_mode": mode,
        "forward_px": fwd,
        "atm_iv": atm_iv,
        "one_sigma_frac": sig_rt,
        "skew_25d": skew_25d,
        "butterfly_arb_detected": bool(rnd_info["butterfly_arb_detected"]),
        "market_q": _side_probs(market_density, 0.0, 1.0),
        "view_p": _side_probs(view_density, view_drift_pct, view_vol_mult),
        "note": "Market Q probabilities are option-implied risk-neutral prices, not a directional forecast.",
    }
    return out, market_density, view_density


# ── Required-Edge & Cost Inversion ────────────────────────────────────────


def build_required_edge(
    plan: TradePlan,
    breakeven_drift_pct: Optional[float],
) -> Dict[str, Any]:
    """Invert the trade's exact cost, funding, stop, and target into required win rate & drift."""
    win_at_target: Optional[float] = None
    loss_at_stop: float = abs(_path_net_pnl_usd(
        plan,
        (1.0 - plan.stop_dist_frac) if plan.side == "long" else (1.0 + plan.stop_dist_frac),
        "stop",
        plan.hold_hours * 0.5,
    ))
    be_win_rate: Optional[float] = None
    net_rr: Optional[float] = None
    if plan.target_dist_frac is not None:
        tgt_ratio = (1.0 + plan.target_dist_frac) if plan.side == "long" else (1.0 - plan.target_dist_frac)
        win_at_target = _path_net_pnl_usd(plan, tgt_ratio, "target", plan.hold_hours * 0.5)
        if win_at_target > 0.0 and loss_at_stop > 0.0:
            be_win_rate = loss_at_stop / (win_at_target + loss_at_stop)
            net_rr = win_at_target / loss_at_stop

    sign = 1.0 if plan.side == "long" else -1.0
    favorable_drift = (sign * breakeven_drift_pct) if breakeven_drift_pct is not None else None
    return {
        "round_trip_fee_usd": plan.round_trip_fee_usd,
        "round_trip_slip_usd": plan.round_trip_slip_usd,
        "funding_cost_usd": plan.funding_cost_usd,          # positive = pay, negative = earn
        "funding_cost_bps": plan.funding_cost_bps,
        "funding_is_tailwind": plan.funding_cost_usd < 0.0,
        "total_friction_usd": plan.total_friction_usd,
        "total_friction_bps": plan.total_friction_bps,
        "breakeven_px": plan.breakeven_px,
        "breakeven_move_frac": plan.breakeven_move_frac,
        "win_at_target_usd": win_at_target,
        "loss_at_stop_usd": loss_at_stop,
        "net_reward_risk": net_rr,
        "breakeven_win_rate": be_win_rate,
        "breakeven_drift_pct": breakeven_drift_pct,          # signed price move over hold_hours
        "breakeven_favorable_drift_pct": favorable_drift,    # positive = must move in your favor
    }


# ── Exact Log-Utility Kelly & Drawdown Curve ──────────────────────────────


def kelly_growth_curve(
    r_samples: Optional[np.ndarray],
    *,
    current_risk_pct: float,
    seed: int = 42,
) -> Dict[str, Any]:
    """Exact log-utility Kelly sizing and 25-trade 20%-drawdown probability over simulated R-multiples."""
    if r_samples is None or len(r_samples) < 20:
        return {"available": False, "reason": "No simulated return distribution available."}

    r = r_samples[np.isfinite(r_samples)]
    if len(r) < 20:
        return {"available": False, "reason": "Insufficient finite return samples."}

    mean_r = float(np.mean(r))
    min_r = float(np.min(r))
    # Upper safe risk fraction so `1 + f * min_r > 0.05`
    max_f = min(0.25, 0.95 / max(-min_r, 1e-6)) if min_r < 0.0 else 0.25

    def log_growth(f: float) -> float:
        mult = 1.0 + f * r
        if np.any(mult <= 1e-6):
            return -1e9
        return float(np.mean(np.log(mult)))

    if mean_r <= 0.0 or max_f <= 1e-5:
        full_kelly_f = 0.0
    else:
        opt = minimize_scalar(lambda f: -log_growth(float(f)), bounds=(0.0, max_f), method="bounded")
        full_kelly_f = float(opt.x) if opt.success and log_growth(float(opt.x)) > 0.0 else 0.0

    # Vectorized 25-trade sequence bootstrap for P(peak-to-trough drawdown >= 20%)
    rng = np.random.default_rng(seed)
    n_seq, n_trades = 1000, 25
    draws = r[rng.integers(0, len(r), size=(n_seq, n_trades))]

    grid_pcts = sorted(set([*KELLY_RISK_GRID, round(current_risk_pct, 2)]))
    curve: List[Dict[str, Any]] = []
    for pct in grid_pcts:
        f = pct / 100.0
        g = log_growth(f)
        step_mult = np.maximum(1e-6, 1.0 + f * draws)
        eq = np.cumprod(step_mult, axis=1)
        eq_with_start = np.concatenate([np.ones((n_seq, 1)), eq], axis=1)
        peaks = np.maximum.accumulate(eq_with_start, axis=1)
        max_dd = np.max(1.0 - eq_with_start / np.maximum(peaks, 1e-9), axis=1)
        ruin_hit = np.any(1.0 + f * draws <= 0.0, axis=1)
        p_dd20 = float(np.mean((max_dd >= 0.20) | ruin_hit))
        curve.append({
            "risk_pct": pct,
            "expected_log_growth_pct": (math.expm1(g) * 100.0) if g > -10.0 else -100.0,
            "p_dd_20_in_25": p_dd20,
        })

    return {
        "available": True,
        "ev_r": mean_r,
        "full_kelly_risk_pct": full_kelly_f * 100.0,
        "half_kelly_risk_pct": full_kelly_f * 50.0,
        "quarter_kelly_risk_pct": full_kelly_f * 25.0,
        "current_risk_pct": current_risk_pct,
        "overbetting": current_risk_pct > max(0.0, full_kelly_f * 100.0) + 1e-6,
        "curve": curve,
    }


# ── Stop x Hold-Time Survival Frontier ────────────────────────────────────


def survival_frontier(
    asset: PerpAssetContext,
    profile: CryptoProfile,
    *,
    side: str,
    entry_px: float,
    active_leverage: float,
    sigma_annual: float,
    df_t: float,
    atr14: Optional[float],
    view_drift_pct: float = 0.0,
    base_hold_hours: float = 72.0,
    fee_schedule: Optional[FeeSchedule] = None,
) -> Dict[str, Any]:
    """Stop distance x Hold horizon matrix of stop-survival probabilities & max safe leverage."""
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(profile)
    is_long = side == "long"

    if atr14 is not None and math.isfinite(atr14) and atr14 > 0.0 and entry_px > 0.0:
        stop_axis = "atr"
        stops = [
            (f"{m:g} ATR", min(0.80, m * atr14 / entry_px))
            for m in FRONTIER_ATR_MULTS
            if (m * atr14 / entry_px) < (0.90 if is_long else 2.50)
        ]
    else:
        stop_axis = "pct"
        stops = [(f"{p * 100:.0f}%", p) for p in FRONTIER_PCT_FALLBACK]

    # Pre-scale volatility slightly for fat tails: Student-t tail inflation factor relative to Gaussian
    tail_stress = math.sqrt(df_t / max(df_t - 2.0, 1.2))
    eff_sig = sigma_annual * min(1.35, 0.70 + 0.30 * tail_stress)
    base_t = max(base_hold_hours / HOURS_PER_YEAR, 1e-6)
    annual_view_drift = math.log1p(max(-0.95, view_drift_pct)) / base_t
    log_drift = -0.5 * eff_sig * eff_sig + annual_view_drift

    rows: List[Dict[str, Any]] = []
    for hrs in FRONTIER_HORIZONS_H:
        t_yr = hrs / HOURS_PER_YEAR
        cells: List[Dict[str, Any]] = []
        for label, stop_d in stops:
            barrier = entry_px * (1.0 - stop_d) if is_long else entry_px * (1.0 + stop_d)
            p_touch = gbm_one_touch_shifted(entry_px, barrier, eff_sig, t_yr, log_drift)
            safe_lev = max_safe_leverage(
                stop_d,
                side,
                liq_buffer=profile.liq_safety_buffer,
                notional_usd=profile.default_staged_notional_usd,
                margin_table=asset.margin_table,
                max_leverage=asset.max_leverage,
                taker_close_fee=fees.effective_perp_taker,
                user_leverage_cap=profile.max_leverage_cap,
            )
            cells.append({
                "stop_label": label,
                "stop_dist_frac": stop_d,
                "p_survive_stop": max(0.0, min(1.0, 1.0 - p_touch)),
                "max_safe_leverage": max(0.0, float(safe_lev)),
                "liq_trap": active_leverage > safe_lev + 1e-9 or safe_lev < 1.0,
            })
        rows.append({"hold_hours": hrs, "cells": cells})

    return {
        "stop_axis": stop_axis,
        "stop_labels": [lbl for lbl, _ in stops],
        "horizons_hours": list(FRONTIER_HORIZONS_H),
        "rows": rows,
    }


# ── Directional Evidence Compass ──────────────────────────────────────────


def build_evidence_compass(
    asset: PerpAssetContext,
    *,
    daily: Optional[pd.DataFrame],
    asof_ms: int,
    btc_gate: Optional[BtcRegimeGate],
    btc_corr: Optional[float],
    micro: Optional[MicroFeatures],
    deribit_info: Mapping[str, Any],
    rv20: Optional[float],
    divergence: Optional[DivergenceScanReport],
    orderbook: Optional[Mapping[str, Any]] = None,
    intermarket: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Transparent, non-fabricated structural/market pillars comparing Long vs Short context."""
    pillars: List[Dict[str, Any]] = []

    # 1. Trend (28d return & 100d SMA — identical rule to coin_call.py)
    trend_lean_val = "unavailable"
    trend_val = "unavailable"
    trend_detail = "Needs 100 completed daily bars."
    trend_tag = "market_context"
    if daily is not None and not daily.empty:
        done = drop_incomplete_bars(daily, asof_ms)
        got = trend_lean(done["close"].to_numpy(dtype=float))
        if got.ret28 is not None and got.vs_sma100 is not None:
            trend_val = f"28d {got.ret28 * 100:+.1f}%, vs 100d {got.vs_sma100 * 100:+.1f}%"
            trend_lean_val = got.side if got.side is not None else "neutral"
            if asset.coin in ("BTC", "ETH") and got.side == "long":
                trend_tag = "historical_test"
                trend_detail = "28d & 100d agree long (supported on 2014-2019 history only; modern edge unproven)."
            elif got.side is not None:
                trend_detail = f"28d & 100d both lean {got.side}; directional timing is unproven."
            else:
                trend_detail = "28d return and 100d average disagree."
    pillars.append({
        "id": "trend",
        "label": "Trend (28d / 100d)",
        "value": trend_val,
        "lean": trend_lean_val,
        "evidence_tag": trend_tag,
        "detail": trend_detail,
    })

    # 2. BTC Regime & Correlation
    if btc_gate is not None and btc_gate.state != "unknown":
        corr_txt = f", corr {btc_corr:.2f}" if btc_corr is not None else ""
        r_lean = "neutral"
        if btc_gate.state == "trend_expansion" and (asset.coin == "BTC" or (btc_corr is not None and btc_corr >= 0.60)):
            r_lean = "long" if btc_gate.direction == "up" else "short" if btc_gate.direction == "down" else "neutral"
        pillars.append({
            "id": "btc_regime",
            "label": "Bitcoin regime",
            "value": f"{btc_gate.state.replace('_', ' ')} ({btc_gate.direction}){corr_txt}",
            "lean": r_lean,
            "evidence_tag": "market_context",
            "detail": btc_gate.text,
        })
    else:
        pillars.append({
            "id": "btc_regime",
            "label": "Bitcoin regime",
            "value": "unavailable",
            "lean": "unavailable",
            "evidence_tag": "market_context",
            "detail": "Bitcoin regime could not be classified.",
        })

    # 3. Funding Carry & 30d Crowding Z-Score
    apr = float(asset.funding_apr_simple)
    z = micro.funding_z if micro is not None else None
    spread = micro.cross_venue_spread_apr if micro is not None else None
    parts = [f"{apr * 100:+.0f}% APR"]
    if z is not None:
        parts.append(f"z {z:+.1f}")
    if spread is not None:
        parts.append(f"vs CEX {spread * 100:+.0f}%")
    if apr >= 0.15 or (z is not None and z >= 1.5):
        f_lean = "short"  # shorts get paid carry; longs are crowded/paying
        f_detail = "Longs pay funding; shorts receive carry tailwind."
    elif apr <= -0.05 or (z is not None and z <= -1.5):
        f_lean = "long"   # longs get paid carry; shorts are crowded/paying
        f_detail = "Shorts pay funding; longs receive carry tailwind."
    else:
        f_lean = "neutral"
        f_detail = "Funding sits near neutral interest-rate baseline."
    pillars.append({
        "id": "funding",
        "label": "Funding carry & crowding",
        "value": ", ".join(parts),
        "lean": f_lean,
        "evidence_tag": "structural_cost",
        "detail": f_detail,
    })

    # 4. OI Build & 24h Range Compression
    oi_chg = micro.oi_change_24h if micro is not None else None
    rng = micro.range_24h if micro is not None else None
    if oi_chg is not None or rng is not None:
        p4: List[str] = []
        if oi_chg is not None:
            p4.append(f"OI 24h {oi_chg * 100:+.1f}%")
        if rng is not None:
            p4.append(f"range {rng.ratio:.2f}x ATR")
        o_lean = "neutral"
        if oi_chg is not None and oi_chg >= 0.10 and rng is not None and rng.ratio < 1.5 and z is not None:
            if z >= 1.5:
                o_lean = "short"
            elif z <= -1.5:
                o_lean = "long"
        o_detail = (
            "Leverage building in a tight range; watch for squeeze volatility."
            if (oi_chg is not None and oi_chg >= 0.10 and rng is not None and rng.ratio < 1.5)
            else "Positioning change over the last 24 hours."
        )
        pillars.append({
            "id": "oi_range",
            "label": "OI & range compression",
            "value": ", ".join(p4),
            "lean": o_lean,
            "evidence_tag": "market_context",
            "detail": o_detail,
        })
    else:
        pillars.append({
            "id": "oi_range",
            "label": "OI & range compression",
            "value": "unavailable",
            "lean": "unavailable",
            "evidence_tag": "market_context",
            "detail": "24h OI or hourly range history is not cached for this coin.",
        })

    # 5. L2 Order Book Depth, Imbalance & Order-Count (n) Quality
    bk = micro.book if micro is not None else None
    if orderbook is not None and orderbook.get("available"):
        bands = orderbook.get("bands") or []
        by_b = {round(float(b["band_pct"]), 4): b for b in bands}
        b05 = by_b.get(0.005)
        b20 = by_b.get(0.02)
        imb05 = b05.get("imbalance") if isinstance(b05, Mapping) else None
        imb20 = b20.get("imbalance") if isinstance(b20, Mapping) else None
        sp_bps = orderbook.get("spread_bps")
        ob_sum = orderbook.get("summary") or {}
        n_struct = int(ob_sum.get("structural_walls_near") or 0)
        n_spoof = int(ob_sum.get("spoofable_walls_near") or 0)
        has_n = bool(orderbook.get("has_order_counts"))

        val_parts: List[str] = []
        if isinstance(imb05, (int, float)) and math.isfinite(imb05):
            val_parts.append(f"±0.5% {imb05 * 100:+.0f}%")
        if isinstance(imb20, (int, float)) and math.isfinite(imb20) and isinstance(b20, Mapping) and b20.get("covered"):
            val_parts.append(f"±2% {imb20 * 100:+.0f}%")
        if isinstance(sp_bps, (int, float)) and math.isfinite(sp_bps):
            val_parts.append(f"spread {sp_bps:.1f} bps")
        if has_n and isinstance(b05, Mapping) and b05.get("bid_orders_n") is not None and b05.get("ask_orders_n") is not None:
            val_parts.append(f"n {int(b05['bid_orders_n'])}/{int(b05['ask_orders_n'])}")

        ref_imb = float(imb20) if (isinstance(imb20, (int, float)) and math.isfinite(imb20) and isinstance(b20, Mapping) and b20.get("covered")) else (
            float(imb05) if isinstance(imb05, (int, float)) and math.isfinite(imb05) else None
        )
        # Strict spoof honesty: concentrated walls (n<=3) without structural confirmation stay neutral
        if n_spoof > 0 and n_struct == 0:
            b_lean = "neutral"
            b_detail = (
                f"Concentrated/spoofable wall(s) near spot ({n_spoof} with n≤3 orders); "
                "order-book lean treated as neutral."
            )
        elif ref_imb is None:
            b_lean = "neutral"
            b_detail = "Order book depth balanced or shallow."
        else:
            b_lean = "long" if ref_imb >= 0.15 else "short" if ref_imb <= -0.15 else "neutral"
            qual = (
                f"{n_struct} structural shelf(s) near spot."
                if n_struct > 0
                else (f"{n_spoof} concentrated wall(s) flagged." if n_spoof > 0 else "Balanced resting depth.")
            )
            b_detail = (
                f"Resting bids outweigh asks ({ref_imb * 100:+.0f}%). {qual}" if ref_imb > 0.05
                else f"Resting asks outweigh bids ({ref_imb * 100:+.0f}%). {qual}" if ref_imb < -0.05
                else f"Resting bid/ask depth roughly balanced. {qual}"
            )
        pillars.append({
            "id": "orderbook",
            "label": "Order book depth & walls",
            "value": ", ".join(val_parts) if val_parts else "balanced",
            "lean": b_lean,
            "evidence_tag": "structural_cost",
            "detail": b_detail,
        })
    elif bk is not None and bk.imbalance is not None:
        imb = float(bk.imbalance)
        b_lean = "long" if imb >= 0.15 else "short" if imb <= -0.15 else "neutral"
        sp_txt = f", spread {bk.spread_bps:.1f} bps" if bk.spread_bps is not None else ""
        pillars.append({
            "id": "orderbook",
            "label": "Order book top-5 lean",
            "value": f"imbalance {imb * 100:+.0f}%{sp_txt}",
            "lean": b_lean,
            "evidence_tag": "structural_cost",
            "detail": (
                "Bids outweigh asks on top 5 levels." if imb > 0.05
                else "Asks outweigh bids on top 5 levels." if imb < -0.05
                else "Top-5 bid and ask depth are balanced."
            ),
        })
    else:
        pillars.append({
            "id": "orderbook",
            "label": "Order book depth & walls",
            "value": "unavailable",
            "lean": "unavailable",
            "evidence_tag": "structural_cost",
            "detail": "Live L2 book could not be read.",
        })

    # 6. Options Skew, IV/RV & Prediction Market Gap
    opt_bits: List[str] = []
    opt_lean = "unavailable"
    opt_detail = "No live Deribit options or prediction-market contracts matched."
    if deribit_info.get("available"):
        opt_lean = "neutral"
        atm_iv = float(deribit_info["atm_iv"])
        skew = float(deribit_info["skew_25d"])
        opt_bits.append(f"IV {atm_iv * 100:.0f}%")
        if rv20 is not None and rv20 > 0.0:
            opt_bits.append(f"IV/RV {atm_iv / rv20:.2f}x")
        opt_bits.append(f"25d skew {skew * 100:+.1f}v")
        opt_detail = (
            "Puts trade richer than calls (downside protection bid)." if skew > 0.02
            else "Calls trade richer than puts (upside chase bid)." if skew < -0.02
            else "Put and call wings are roughly symmetric."
        )
    if divergence is not None:
        coin_gaps = [s for s in divergence.signals if s.underlying == asset.coin and s.direction_signal != "SUPPRESSED"]
        if coin_gaps:
            top_gap = max(coin_gaps, key=lambda s: s.abs_divergence_pts)
            opt_bits.append(f"pred gap {top_gap.divergence_pts:+.1f} pts")
            if opt_lean == "unavailable":
                opt_lean = "neutral"
    pillars.append({
        "id": "options_pred",
        "label": "Options skew & pred markets",
        "value": ", ".join(opt_bits) if opt_bits else "unavailable",
        "lean": opt_lean,
        "evidence_tag": "market_context",
        "detail": opt_detail,
    })

    if intermarket is not None:
        # 7. Cross-Asset US Equities Risk Regime (QQQ / SPY / VIX)
        eq = intermarket.get("equities") or {}
        if eq.get("available"):
            eq_regime = str(eq.get("regime") or "mixed")
            eq_lean = str(eq.get("lean") or "neutral")
            corr_val = eq.get("btc_qqq_corr_30d") if eq.get("benchmark") == "QQQ" else eq.get("btc_spy_corr_30d")
            decoupled = corr_val is not None and float(corr_val) < im.MIN_MEANINGFUL_CORR
            if decoupled:
                eq_lean = "neutral"
            eq_detail = (
                f"Equities {eq_regime.replace('_', '-')} ({eq.get('summary', '')}). "
                + ("BTC-equities 30d correlation is low; treated as neutral." if decoupled
                   else "Macro risk-asset context; unproven directional filter.")
            )
            pillars.append({
                "id": "equities_macro",
                "label": "Equities macro (QQQ / VIX)",
                "value": str(eq.get("summary") or eq_regime),
                "lean": eq_lean,
                "evidence_tag": "market_context",
                "detail": eq_detail,
            })
        else:
            pillars.append({
                "id": "equities_macro",
                "label": "Equities macro (QQQ / VIX)",
                "value": "unavailable",
                "lean": "unavailable",
                "evidence_tag": "market_context",
                "detail": str(eq.get("summary") or "US equities daily archive is missing or stale."),
            })

        # 8. Multi-Day Institutional Spot Flow (US ETF + Coinbase Basis vs. Perp)
        flow = intermarket.get("spot_flow") or {}
        if flow.get("available"):
            f_regime = str(flow.get("regime") or "mixed")
            f_lean_val = str(flow.get("lean") or "neutral")
            f_desc = {
                "spot_absorbing": "Spot ETF/Coinbase bid absorbing pessimistic perp positioning.",
                "spot_distributing": "Spot ETF/Coinbase outflows selling into crowded perp longs.",
                "spot_inflows": f"{im.spot_flow_label(flow)}, which supports bids.",
                "spot_outflows": f"{im.spot_flow_label(flow)}, which weighs on bids.",
                "mixed": "Spot flows and Coinbase basis are balanced or mixed.",
            }.get(f_regime, "Institutional spot flow snapshot.")
            pillars.append({
                "id": "spot_inst_flow",
                "label": "Institutional spot flow",
                "value": str(flow.get("summary") or f_regime),
                "lean": f_lean_val,
                "evidence_tag": "market_context",
                "detail": f"{f_desc} Context only; unproven directional edge.",
            })
        else:
            pillars.append({
                "id": "spot_inst_flow",
                "label": "Institutional spot flow",
                "value": "unavailable",
                "lean": "unavailable",
                "evidence_tag": "market_context",
                "detail": str(flow.get("summary") or "No ETF flow or Coinbase spot basis archive for this coin."),
            })

    counts = {
        "long": sum(1 for p in pillars if p["lean"] == "long"),
        "short": sum(1 for p in pillars if p["lean"] == "short"),
        "neutral": sum(1 for p in pillars if p["lean"] == "neutral"),
        "unavailable": sum(1 for p in pillars if p["lean"] == "unavailable"),
    }
    return {"pillars": pillars, "counts": counts}


# ── Inline Vehicle Comparison: Perp vs Long Option vs Debit Vertical ──────


def compare_vehicles_for_plan(
    plan: TradePlan,
    *,
    asset: PerpAssetContext,
    profile: CryptoProfile,
    chain_df: Optional[pd.DataFrame],
    surface: Optional[DeribitSurface],
    rv20: Optional[float],
    dvol: Optional[float],
    macro: Optional[MacroCatalystAssessment],
    view_drift_pct: float = 0.0,
    view_vol_mult: float = 1.0,
    fee_schedule: Optional[FeeSchedule] = None,
) -> Dict[str, Any]:
    """Compare risk-matched Hyperliquid Perp vs Long Deribit Option vs Deribit Debit Vertical Spread."""
    if chain_df is None or chain_df.empty or surface is None or not surface.slices:
        return {"available": False, "reason": "No Deribit options chain for this coin."}

    target_dte = max(7.0, plan.hold_hours / 24.0)
    opt = select_deribit_option_for_view(chain_df, plan.side, target_dte_days=target_dte, target_abs_delta=0.50)
    if opt is None:
        return {"available": False, "reason": "No liquid Deribit option near this horizon."}

    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(profile)
    risk_budget = max(10.0, plan.risk_usd)
    binary_risk = bool(macro.binary_catalyst_risk) if macro is not None else False

    comp: CryptoVehicleComparison = compare_perp_vs_option(
        coin=plan.coin,
        option_type=opt["option_type"],
        spot_px=plan.entry_px,
        strike_px=opt["strike_px"],
        dte_days=opt["dte_days"],
        option_iv=opt["option_iv"],
        hourly_funding_rate=plan.hourly_funding_rate,
        rv_annual=rv20,
        dvol_annual=dvol,
        forward_px=opt["forward_px"],
        option_premium_usd=opt["option_premium_usd"],
        option_delta=opt["option_delta"],
        risk_budget_usd=risk_budget,
        hold_hours=plan.hold_hours,
        stop_dist_frac=plan.stop_dist_frac,
        liq_buffer=profile.liq_safety_buffer,
        margin_table=asset.margin_table,
        asset_max_leverage=asset.max_leverage,
        fee_schedule=fees,
        order_mode=plan.order_mode,
        perp_slippage_rt_bps=(plan.entry_slip_frac + plan.exit_slip_frac) * 10_000.0,
        binary_catalyst_risk=binary_risk,
        oracle_px=plan.oracle_px,
    )

    # Evaluate option and debit vertical spread under Deribit market Q and view-tilted P at option expiry
    opt_t = float(opt["dte_days"]) / DAYS_PER_YEAR
    # Scale horizon drift proportionally to option DTE (capped so long DTE doesn't explode)
    hold_days = max(0.25, plan.hold_hours / 24.0)
    dte_scale = min(2.0, float(opt["dte_days"]) / hold_days)
    opt_view_drift = max(-0.80, math.expm1(math.log1p(max(-0.90, view_drift_pct)) * dte_scale))

    opt_ev_q = opt_ev_p = opt_pop_q = opt_pop_p = None
    spread_info: Optional[Dict[str, Any]] = None

    try:
        rnd_opt = surface.build_rnd_crosscheck(opt_t, target_strikes=[opt["strike_px"], plan.target_px or opt["strike_px"]])
        mkt_d: Density = rnd_opt["density"]
        view_d: Density = apply_view(mkt_d, opt_view_drift, view_vol_mult)

        is_call = opt["option_type"] == "call"
        k_long = float(opt["strike_px"])
        prem_unit = float(opt["option_premium_usd"])
        fee_unit = deribit_option_fee_usd(plan.entry_px, prem_unit)
        cost_unit = prem_unit + fee_unit
        qty_opt = risk_budget / cost_unit

        def _long_payoff(s_arr: np.ndarray) -> np.ndarray:
            return np.maximum(s_arr - k_long, 0.0) if is_call else np.maximum(k_long - s_arr, 0.0)

        opt_ev_q = (mkt_d.expected_payoff(_long_payoff) - cost_unit) * qty_opt
        opt_ev_p = (view_d.expected_payoff(_long_payoff) - cost_unit) * qty_opt
        opt_pop_q = mkt_d.prob_payoff_exceeds(_long_payoff, cost_unit)
        opt_pop_p = view_d.prob_payoff_exceeds(_long_payoff, cost_unit)

        # Build ATM-to-Target Debit Vertical Spread on the same expiry
        df = chain_df.copy()
        df = df[df["type"].astype(str).str.lower() == opt["option_type"]]
        df = df[(pd.to_numeric(df["dte"], errors="coerce") - float(opt["dte_days"])).abs() <= 0.25]
        tgt_strike = (
            plan.target_px
            if plan.target_px is not None
            else plan.entry_px * (1.10 if is_call else 0.90)
        )
        otm = df[pd.to_numeric(df["strike"], errors="coerce") > k_long] if is_call else df[
            pd.to_numeric(df["strike"], errors="coerce") < k_long
        ]
        if not otm.empty:
            short_row = otm.iloc[(pd.to_numeric(otm["strike"], errors="coerce") - tgt_strike).abs().argmin()]
            k_short = float(short_row["strike"])
            bid_p = float(short_row["bid_price"]) if ("bid_price" in short_row and pd.notna(short_row["bid_price"]) and float(short_row["bid_price"]) > 0.0) else 0.0
            mid_p = float(short_row["mid_price"]) if ("mid_price" in short_row and pd.notna(short_row["mid_price"]) and float(short_row["mid_price"]) > 0.0) else 0.0
            mark_p = float(short_row["mark_price"]) if ("mark_price" in short_row and pd.notna(short_row["mark_price"]) and float(short_row["mark_price"]) > 0.0) else 0.0
            short_prem = bid_p if (bid_p > 0.0 and (mark_p <= 0.0 or bid_p >= 0.75 * mark_p)) else (mid_p or mark_p)
            width = abs(k_short - k_long)
            net_debit = prem_unit - short_prem
            short_fee = deribit_option_fee_usd(plan.entry_px, short_prem) if short_prem > 0.0 else 0.0
            total_debit = net_debit + fee_unit + short_fee
            if short_prem > 0.0 and 0.0 < total_debit < width:
                qty_sp = risk_budget / total_debit
                be_sp = (k_long + total_debit) if is_call else (k_long - total_debit)

                def _spread_payoff(s_arr: np.ndarray) -> np.ndarray:
                    if is_call:
                        return np.maximum(s_arr - k_long, 0.0) - np.maximum(s_arr - k_short, 0.0)
                    return np.maximum(k_long - s_arr, 0.0) - np.maximum(k_short - s_arr, 0.0)

                spread_info = {
                    "label": f"{k_long:g}/{k_short:g} {'call' if is_call else 'put'} debit vertical",
                    "dte_days": float(opt["dte_days"]),
                    "long_strike": k_long,
                    "short_strike": k_short,
                    "contracts": qty_sp,
                    "max_loss_usd": risk_budget,
                    "max_gain_usd": (width - total_debit) * qty_sp,
                    "breakeven_px": be_sp,
                    "breakeven_move_frac": (1.0 if is_call else -1.0) * (be_sp - plan.entry_px) / plan.entry_px,
                    "ev_market_q_usd": (mkt_d.expected_payoff(_spread_payoff) - total_debit) * qty_sp,
                    "ev_view_p_usd": (view_d.expected_payoff(_spread_payoff) - total_debit) * qty_sp,
                    "pop_market_q": mkt_d.prob_payoff_exceeds(_spread_payoff, total_debit),
                    "pop_view_p": view_d.prob_payoff_exceeds(_spread_payoff, total_debit),
                }
    except Exception:
        pass

    return {
        "available": True,
        "verdict": comp.verdict,
        "verdict_reason": comp.verdict_reason,
        "vol_regime": comp.vol_regime,
        "iv_rv_ratio": comp.iv_rv_ratio,
        "binary_catalyst_risk": comp.binary_catalyst_risk,
        "perp": {
            "notional_usd": plan.notional_usd,
            "leverage": plan.leverage,
            "margin_usd": plan.margin_usd,
            "max_loss_at_stop_usd": plan.risk_usd,
            "liq_px": plan.liq_px,
            "liq_trap": plan.liq_trap,
            "breakeven_px": plan.breakeven_px,
            "breakeven_move_frac": plan.breakeven_move_frac,
            "carry_and_cost_usd": plan.total_friction_usd,
        },
        "long_option": {
            "label": f"{opt['strike_px']:g} {opt['option_type']} ({opt['dte_days']:.0f}d)",
            "strike": float(opt["strike_px"]),
            "dte_days": float(opt["dte_days"]),
            "iv": float(opt["option_iv"]),
            "contracts": comp.contracts,
            "instrument": opt.get("instrument_name") or "",
            "option_type": opt["option_type"],
            "delta": float(opt["option_delta"]),
            "forward_px": float(opt["forward_px"]),
            "premium_usd": float(opt["option_premium_usd"]),
            "bid_usd": float(opt.get("bid_price") or 0.0) or None,
            "ask_usd": float(opt.get("ask_price") or 0.0) or None,
            "max_loss_usd": comp.option_total_cost_usd,
            "theta_drag_hold_usd": comp.option_theta_drag_hold_usd,
            "vol_tax_usd": comp.vol_tax_usd,
            "breakeven_px": comp.option_breakeven_px,
            "breakeven_move_frac": comp.option_breakeven_move_frac,
            "ev_market_q_usd": opt_ev_q,
            "ev_view_p_usd": opt_ev_p,
            "pop_market_q": opt_pop_q,
            "pop_view_p": opt_pop_p,
        },
        "debit_spread": spread_info,
        "warnings": list(comp.warnings),
    }


# ── Portfolio BTC-Beta Shock Stress Test ──────────────────────────────────


@dataclass(frozen=True)
class BookPositionInput:
    """Normalized open position (paper desk or live wallet) for correlated BTC stress testing."""

    coin: str
    side: str                  # long / short / carry
    source: str                # "paper" / "wallet"
    qty: float
    mark_px: float
    margin_usd: float
    stop_px: Optional[float] = None
    liq_px: Optional[float] = None


def _shock_one_position(
    coin: str,
    side: str,
    qty: float,
    mark_px: float,
    margin_usd: float,
    stop_px: Optional[float],
    liq_px: Optional[float],
    btc_shock: float,
    source: str,
    betas: Mapping[str, Optional[float]],
) -> Tuple[float, Optional[Dict[str, str]], bool]:
    if side == "carry":
        # Delta-neutral carry has negligible directional PnL unless short perp liquidates
        beta = 1.0 if coin == "BTC" else betas.get(coin)
        if beta is None or mark_px <= 0.0:
            return 0.0, None, beta is None
        proj_px = mark_px * max(0.05, 1.0 + beta * btc_shock)
        if liq_px is not None and liq_px > 0.0 and proj_px >= liq_px:
            return -margin_usd, {"coin": coin, "source": source, "event": "carry_short_liq"}, False
        return 0.0, None, False

    beta = 1.0 if coin == "BTC" else betas.get(coin)
    if beta is None or mark_px <= 0.0 or qty <= 0.0:
        return 0.0, None, beta is None

    sign = 1.0 if side == "long" else -1.0
    move = max(-0.95, beta * btc_shock)
    proj_px = mark_px * (1.0 + move)
    event: Optional[Dict[str, str]] = None

    hit_liq = liq_px is not None and liq_px > 0.0 and (
        (side == "long" and proj_px <= liq_px) or (side == "short" and proj_px >= liq_px)
    )
    hit_stop = stop_px is not None and stop_px > 0.0 and (
        (side == "long" and proj_px <= stop_px) or (side == "short" and proj_px >= stop_px)
    )
    stop_before_liq = (
        hit_stop
        and stop_px is not None
        and (
            not hit_liq
            or liq_px is None
            or (side == "long" and stop_px > liq_px)
            or (side == "short" and stop_px < liq_px)
        )
    )

    if stop_before_liq and stop_px is not None:
        pnl = sign * qty * (stop_px - mark_px)
        event = {"coin": coin, "source": source, "event": "stop"}
    elif hit_liq:
        pnl = -abs(margin_usd)
        event = {"coin": coin, "source": source, "event": "liq"}
    else:
        pnl = sign * qty * (proj_px - mark_px)

    if liq_px is not None and liq_px > 0.0:
        pnl = max(pnl, -abs(margin_usd))
    return float(pnl), event, False


def _eval_btc_shock_row(
    plan: TradePlan,
    *,
    existing: Sequence[BookPositionInput],
    betas: Mapping[str, Optional[float]],
    btc_shock: float,
    eq: float,
    unmodeled: List[str],
) -> Dict[str, Any]:
    exist_pnl = 0.0
    events: List[Dict[str, str]] = []
    for pos in existing:
        p_usd, ev, missing = _shock_one_position(
            pos.coin, pos.side, pos.qty, pos.mark_px, pos.margin_usd, pos.stop_px, pos.liq_px, btc_shock, pos.source, betas
        )
        if missing and pos.coin not in unmodeled:
            unmodeled.append(pos.coin)
        exist_pnl += p_usd
        if ev is not None:
            events.append(ev)

    new_pnl, new_ev, new_missing = _shock_one_position(
        plan.coin, plan.side, plan.qty, plan.entry_px, plan.margin_usd, plan.stop_px, plan.liq_px, btc_shock, "proposed", betas
    )
    if new_missing and plan.coin not in unmodeled:
        unmodeled.append(plan.coin)
    if new_ev is not None:
        events.append(new_ev)

    comb = exist_pnl + new_pnl
    return {
        "btc_shock_pct": btc_shock,
        "existing_pnl_usd": exist_pnl,
        "new_trade_pnl_usd": new_pnl,
        "combined_pnl_usd": comb,
        "combined_equity_pct": comb / eq,
        "events": events,
    }


def portfolio_btc_stress(
    plan: TradePlan,
    *,
    existing: Sequence[BookPositionInput],
    betas: Mapping[str, Optional[float]],
    equity_usd: float,
) -> Dict[str, Any]:
    """Stress-test existing open positions + the proposed trade across correlated BTC shocks."""
    eq = max(1.0, float(equity_usd))
    unmodeled: List[str] = []
    rows = [
        _eval_btc_shock_row(plan, existing=existing, betas=betas, btc_shock=shock, eq=eq, unmodeled=unmodeled)
        for shock in BTC_SHOCK_GRID
    ]
    cand_beta = 1.0 if plan.coin == "BTC" else betas.get(plan.coin)
    return {
        "candidate_btc_beta": cand_beta,
        "existing_positions_count": len(existing),
        "unmodeled_coins": unmodeled,
        "shocks": rows,
    }


def portfolio_equity_stress(
    plan: TradePlan,
    *,
    existing: Sequence[BookPositionInput],
    betas: Mapping[str, Optional[float]],
    equity_usd: float,
    btc_equity_beta: Optional[float],
    benchmark: str = "QQQ",
    btc_equity_corr: Optional[float] = None,
) -> Dict[str, Any]:
    """Project US equity shocks (`QQQ`/`SPY`) through 30d BTC-to-equity beta into crypto stops and PnL."""
    if btc_equity_beta is None or not math.isfinite(btc_equity_beta) or btc_equity_beta <= 0.0:
        return {
            "available": False,
            "benchmark": benchmark,
            "btc_equity_beta": btc_equity_beta,
            "btc_equity_corr": btc_equity_corr,
            "existing_positions_count": len(existing),
            "unmodeled_coins": [],
            "shocks": [],
        }
    eq = max(1.0, float(equity_usd))
    unmodeled: List[str] = []
    rows: List[Dict[str, Any]] = []
    for eq_shock in EQUITY_SHOCK_GRID:
        implied_btc = max(-0.85, min(1.50, eq_shock * float(btc_equity_beta)))
        row = _eval_btc_shock_row(plan, existing=existing, betas=betas, btc_shock=implied_btc, eq=eq, unmodeled=unmodeled)
        row["equity_shock_pct"] = eq_shock
        row["implied_btc_shock_pct"] = round(implied_btc, 4)
        rows.append(row)
    return {
        "available": True,
        "benchmark": benchmark,
        "btc_equity_beta": round(float(btc_equity_beta), 3),
        "btc_equity_corr": round(float(btc_equity_corr), 3) if (btc_equity_corr is not None and math.isfinite(btc_equity_corr)) else None,
        "existing_positions_count": len(existing),
        "unmodeled_coins": unmodeled,
        "shocks": rows,
    }


# ── Single-Side Full Simulation & Mirror Orchestrator ─────────────────────


def _build_rail_distribution(
    plan: TradePlan,
    *,
    market_density: Optional[Density],
    view_density: Optional[Density],
    mc_base_px: Optional[np.ndarray],
    mc_view_px: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Generate aligned PDF points over the rail price range for SVG overlay."""
    pts: List[float] = [plan.entry_px, plan.stop_px]
    if plan.target_px is not None:
        pts.append(plan.target_px)
    if plan.liq_px is not None:
        cap = (
            plan.entry_px - 5.0 * abs(plan.entry_px - plan.stop_px)
            if plan.side == "long"
            else plan.entry_px + 5.0 * abs(plan.entry_px - plan.stop_px)
        )
        clamped_liq = max(cap, plan.liq_px) if plan.side == "long" else min(cap, plan.liq_px)
        pts.append(max(plan.entry_px * 0.05, clamped_liq))

    lo_base, hi_base = min(pts), max(pts)
    span = max(hi_base - lo_base, plan.entry_px * 0.06)
    lo = max(plan.entry_px * 0.05, lo_base - 0.25 * span)
    hi = hi_base + 0.25 * span
    grid = np.linspace(lo, hi, RAIL_PDF_POINTS)

    if market_density is not None and view_density is not None:
        source = "deribit_svi"
        m_pdf = np.interp(grid, market_density.K, market_density.pdf, left=0.0, right=0.0)
        v_pdf = np.interp(grid, view_density.K, view_density.pdf, left=0.0, right=0.0)
    elif mc_base_px is not None and mc_view_px is not None:
        source = "student_t_mc"
        m_pdf = _kde_pdf_curve(mc_base_px, grid)
        v_pdf = _kde_pdf_curve(mc_view_px, grid)
    else:
        return {"source": "unavailable", "points": []}

    peak = float(max(np.max(m_pdf), np.max(v_pdf), 1e-18))
    return {
        "source": source,
        "points": [
            {
                "px": float(grid[i]),
                "market": float(m_pdf[i] / peak),
                "view": float(v_pdf[i] / peak),
            }
            for i in range(len(grid))
        ],
    }


def _simulate_one_side(
    asset: PerpAssetContext,
    profile: CryptoProfile,
    *,
    side: str,
    stop_px: Optional[float],
    stop_pct: Optional[float],
    target_px: Optional[float],
    target_r: Optional[float],
    hold_hours: float,
    risk_pct: Optional[float],
    leverage: Optional[float],
    order_mode: Optional[str],
    view_drift_pct: float,
    view_vol_mult: float,
    daily: Optional[pd.DataFrame],
    hourly: Optional[pd.DataFrame],
    asof_ms: int,
    book: Optional[L2BookSnapshot],
    surface: Optional[DeribitSurface],
    atr14: Optional[float],
    rv20: Optional[float],
    df_t: float,
    equity_usd: float,
    open_risk_usd: float,
    daily_pnl_usd: float,
    fee_schedule: FeeSchedule,
) -> Tuple[TradePlan, Dict[str, Any], float, Dict[str, Any]]:
    plan = build_trade_plan(
        asset,
        profile,
        side=side,
        stop_px=stop_px,
        stop_pct=stop_pct,
        target_px=target_px,
        target_r=target_r,
        hold_hours=hold_hours,
        risk_pct=risk_pct,
        leverage=leverage,
        order_mode=order_mode,
        book=book,
        atr14=atr14,
        rv20=rv20,
        equity_usd=equity_usd,
        open_risk_usd=open_risk_usd,
        daily_pnl_usd=daily_pnl_usd,
        fee_schedule=fee_schedule,
    )

    # Model A: Empirical OHLC path replay
    empirical = empirical_barrier_replay(
        plan, daily=daily, hourly=hourly, asof_ms=asof_ms, current_rv20=rv20
    )

    # Model C: Deribit SVI RND + view tilt (also gives ATM IV when available)
    deribit, mkt_density, view_density = deribit_view_analysis(
        plan, surface, view_drift_pct=view_drift_pct, view_vol_mult=view_vol_mult
    )

    # Resolve base annualized volatility for Model B (RV20 preferred, fallback Deribit ATM IV, else 80% flagged)
    if rv20 is not None and math.isfinite(rv20) and rv20 > 0.0:
        sigma_base, sigma_source = float(rv20), "rv20"
    elif deribit.get("available") and deribit.get("atm_iv"):
        sigma_base, sigma_source = float(deribit["atm_iv"]), "deribit_atm_iv"
    else:
        sigma_base, sigma_source = 0.80, "fallback_80pct"

    sigma_view = max(0.05, sigma_base * max(0.25, min(3.0, float(view_vol_mult))))

    # Model B: Fat-tailed Student-t Monte Carlo (both zero-drift baseline & user view)
    shocks = _build_mc_shocks(coin=plan.coin, side=plan.side, hold_hours=plan.hold_hours, df_t=df_t)
    mc_base, r_base, px_base = _eval_mc_paths(
        plan, shocks, sigma_annual=sigma_base, drift_horizon_pct=0.0, return_arrays=True
    )
    mc_view, r_view, px_view = _eval_mc_paths(
        plan, shocks, sigma_annual=sigma_view, drift_horizon_pct=view_drift_pct, return_arrays=True
    )

    be_drift = solve_breakeven_drift(plan, shocks, sigma_annual=sigma_view)
    req_edge = build_required_edge(plan, be_drift)

    kelly_base = kelly_growth_curve(
        r_base, current_risk_pct=plan.risk_pct, seed=_stable_seed("kelly_base", plan.coin, plan.side)
    )
    kelly_view = kelly_growth_curve(
        r_view, current_risk_pct=plan.risk_pct, seed=_stable_seed("kelly_view", plan.coin, plan.side)
    )

    rail_dist = _build_rail_distribution(
        plan,
        market_density=mkt_density,
        view_density=view_density,
        mc_base_px=px_base,
        mc_view_px=px_view,
    )

    plan_dict: Dict[str, Any] = {
        "coin": plan.coin,
        "side": plan.side,
        "entry_px": plan.entry_px,
        "stop_px": plan.stop_px,
        "stop_dist_frac": plan.stop_dist_frac,
        "target_px": plan.target_px,
        "target_dist_frac": plan.target_dist_frac,
        "reward_risk_gross": plan.reward_risk_gross,
        "hold_hours": plan.hold_hours,
        "order_mode": plan.order_mode,
        "notional_usd": plan.notional_usd,
        "qty": plan.qty,
        "margin_usd": plan.margin_usd,
        "leverage": plan.leverage,
        "max_safe_leverage": plan.max_safe_leverage,
        "liq_px": plan.liq_px,
        "liq_dist_frac": plan.liq_dist_frac,
        "stop_to_liq_ratio": plan.stop_to_liq_ratio,
        "liq_trap": plan.liq_trap,
        "risk_usd": plan.risk_usd,
        "risk_pct": plan.risk_pct,
        "funding_apr_simple": plan.funding_apr_simple,
        "slippage_source": plan.slippage_source,
        "entry_slip_bps": plan.entry_slip_frac * 10_000.0,
        "exit_slip_bps": plan.exit_slip_frac * 10_000.0,
        "gates": list(plan.gates),
        "warnings": list(plan.warnings),
        "rail": plan.rail,
    }

    side_result: Dict[str, Any] = {
        "plan": plan_dict,
        "required_edge": req_edge,
        "models": {
            "empirical": empirical,
            "monte_carlo": {
                "sigma_source": sigma_source,
                "sigma_base": sigma_base,
                "sigma_view": sigma_view,
                "df_t": df_t,
                "zero_drift": mc_base,
                "user_view": mc_view,
            },
            "deribit": deribit,
        },
        "kelly": {
            "zero_drift": kelly_base,
            "user_view": kelly_view,
        },
        "rail_distribution": rail_dist,
    }
    return plan, side_result, sigma_view, deribit


def _mirror_summary(primary: Mapping[str, Any], mirror: Mapping[str, Any]) -> Dict[str, Any]:
    """Summarize exact structural differences between Long and Short at identical risk & distance."""
    p_plan, m_plan = primary["plan"], mirror["plan"]
    p_req, m_req = primary["required_edge"], mirror["required_edge"]
    p_mc = primary["models"]["monte_carlo"]["zero_drift"]
    m_mc = mirror["models"]["monte_carlo"]["zero_drift"]

    long_side = primary if p_plan["side"] == "long" else mirror
    short_side = mirror if p_plan["side"] == "long" else primary

    bullets: List[str] = []
    f_l = float(long_side["required_edge"]["funding_cost_usd"])
    f_s = float(short_side["required_edge"]["funding_cost_usd"])
    if abs(f_l - f_s) >= 0.50:
        cheaper = "Short" if f_s < f_l else "Long"
        bullets.append(
            f"Funding favors {cheaper} by ${abs(f_l - f_s):,.2f} over {p_plan['hold_hours']:.0f}h "
            f"(Long {'pays' if f_l >= 0 else 'earns'} ${abs(f_l):,.2f}, Short {'pays' if f_s >= 0 else 'earns'} ${abs(f_s):,.2f})."
        )
    lev_l = float(long_side["plan"]["max_safe_leverage"])
    lev_s = float(short_side["plan"]["max_safe_leverage"])
    if lev_l > lev_s + 0.05:
        bullets.append(
            f"Asymmetric margin math gives Long more liquidation room ({lev_l:.2f}x safe max vs {lev_s:.2f}x for Short)."
        )
    be_l = long_side["required_edge"]["breakeven_favorable_drift_pct"]
    be_s = short_side["required_edge"]["breakeven_favorable_drift_pct"]
    if be_l is not None and be_s is not None and abs(be_l - be_s) >= 0.001:
        easier = "Short" if be_s < be_l else "Long"
        bullets.append(
            f"Zero-EV hurdle is lower for {easier} ({min(be_l, be_s) * 100:+.2f}% favorable drift vs {max(be_l, be_s) * 100:+.2f}%)."
        )

    return {
        "primary_side": p_plan["side"],
        "mirror_side": m_plan["side"],
        "funding_advantage_usd": m_req["funding_cost_usd"] - p_req["funding_cost_usd"],
        "safe_leverage_diff": p_plan["max_safe_leverage"] - m_plan["max_safe_leverage"],
        "ev_zero_drift_diff_usd": p_mc["ev_usd"] - m_mc["ev_usd"],
        "p_target_zero_drift_diff": p_mc["p_target"] - m_mc["p_target"],
        "highlights": bullets,
    }


def simulate_trade_lab(
    *,
    asset: PerpAssetContext,
    profile: CryptoProfile,
    side: str = "long",
    compare_both: bool = True,
    stop_px: Optional[float] = None,
    stop_pct: Optional[float] = None,
    target_px: Optional[float] = None,
    target_r: Optional[float] = None,
    hold_hours: float = 72.0,
    risk_pct: Optional[float] = None,
    leverage: Optional[float] = None,
    order_mode: Optional[str] = None,
    view_drift_pct: float = 0.0,
    view_vol_mult: float = 1.0,
    daily: Optional[pd.DataFrame] = None,
    hourly: Optional[pd.DataFrame] = None,
    btc_daily: Optional[pd.DataFrame] = None,
    asof_ms: int,
    book: Optional[L2BookSnapshot] = None,
    fine_book: Optional[L2BookSnapshot] = None,
    macro_book: Optional[L2BookSnapshot] = None,
    recent_l2_snapshots: Sequence[Mapping[str, Any]] = (),
    micro: Optional[MicroFeatures] = None,
    btc_gate: Optional[BtcRegimeGate] = None,
    surface: Optional[DeribitSurface] = None,
    deribit_chain: Optional[pd.DataFrame] = None,
    dvol: Optional[float] = None,
    divergence: Optional[DivergenceScanReport] = None,
    macro: Optional[MacroCatalystAssessment] = None,
    equity_usd: Optional[float] = None,
    open_risk_usd: float = 0.0,
    daily_pnl_usd: float = 0.0,
    existing_positions: Sequence[BookPositionInput] = (),
    position_betas: Optional[Mapping[str, Optional[float]]] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    intermarket: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Complete Crypto Trade Lab analysis for one coin, with optional mirror-side comparison."""
    v_drift = float(view_drift_pct)
    v_vol = float(view_vol_mult)
    if not math.isfinite(v_drift) or v_drift <= -0.95 or v_drift > 5.0:
        raise ValueError("view_drift_pct must be between -0.95 (-95%) and 5.0 (+500%).")
    if not math.isfinite(v_vol) or v_vol < 0.2 or v_vol > 3.0:
        raise ValueError("view_vol_mult must be between 0.2 and 3.0.")

    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(profile)
    eq = float(equity_usd if equity_usd is not None and equity_usd > 0.0 else profile.bankroll_usd)

    done_daily = drop_incomplete_bars(daily, asof_ms) if daily is not None and not daily.empty else pd.DataFrame()
    closes = done_daily["close"].astype(float).tolist() if not done_daily.empty else []
    rv20 = realized_vol_annualized(closes, window=20)
    atr14 = compute_atr(done_daily, 14) if not done_daily.empty else None

    if len(closes) >= 21:
        log_rets = np.diff(np.log(np.maximum(np.asarray(closes, dtype=float), 1e-12)))
        df_t = fit_student_t_df(log_rets)
    else:
        df_t = 5.0

    # Primary side
    p_plan, primary, sigma_view, p_deribit = _simulate_one_side(
        asset,
        profile,
        side=side,
        stop_px=stop_px,
        stop_pct=stop_pct,
        target_px=target_px,
        target_r=target_r,
        hold_hours=hold_hours,
        risk_pct=risk_pct,
        leverage=leverage,
        order_mode=order_mode,
        view_drift_pct=view_drift_pct,
        view_vol_mult=view_vol_mult,
        daily=daily,
        hourly=hourly,
        asof_ms=asof_ms,
        book=book,
        surface=surface,
        atr14=atr14,
        rv20=rv20,
        df_t=df_t,
        equity_usd=eq,
        open_risk_usd=open_risk_usd,
        daily_pnl_usd=daily_pnl_usd,
        fee_schedule=fees,
    )

    # Optional Mirror opposite side (identical % stop distance, identical gross R target, mirrored view drift)
    mirror_res: Optional[Dict[str, Any]] = None
    mirror_sum: Optional[Dict[str, Any]] = None
    if compare_both:
        opp_side = "short" if p_plan.side == "long" else "long"
        opp_stop_pct = min(0.95, p_plan.stop_dist_frac) if opp_side == "long" else p_plan.stop_dist_frac
        opp_target_r = p_plan.reward_risk_gross
        # Mirror view drift around 0: if user assumes +5% move for long, compare short at -5% (or neutral 0 if 0)
        opp_drift = -float(view_drift_pct) if abs(view_drift_pct) > 1e-9 else 0.0
        _, mirror_res, _, _ = _simulate_one_side(
            asset,
            profile,
            side=opp_side,
            stop_px=None,
            stop_pct=opp_stop_pct,
            target_px=None,
            target_r=opp_target_r,
            hold_hours=hold_hours,
            risk_pct=risk_pct,
            leverage=leverage,
            order_mode=order_mode,
            view_drift_pct=opp_drift,
            view_vol_mult=view_vol_mult,
            daily=daily,
            hourly=hourly,
            asof_ms=asof_ms,
            book=book,
            surface=surface,
            atr14=atr14,
            rv20=rv20,
            df_t=df_t,
            equity_usd=eq,
            open_risk_usd=open_risk_usd,
            daily_pnl_usd=daily_pnl_usd,
            fee_schedule=fees,
        )
        mirror_sum = _mirror_summary(primary, mirror_res)

    # BTC correlation & beta
    if asset.coin == "BTC":
        cand_beta: Optional[float] = 1.0
        cand_corr: Optional[float] = 1.0
    else:
        cand_beta, cand_corr = estimate_btc_beta(daily, btc_daily, asof_ms=asof_ms)
        if cand_corr is None:
            cand_corr = btc_correlation(daily, btc_daily, asof_ms=asof_ms)

    betas: Dict[str, Optional[float]] = dict(position_betas or {})
    betas.setdefault(asset.coin, cand_beta)

    orderbook_analysis = analyze_order_book(
        fine_book if fine_book is not None else book,
        macro_book,
        side=p_plan.side,
        entry_px=p_plan.entry_px,
        stop_px=p_plan.stop_px,
        target_px=p_plan.target_px,
        liq_px=p_plan.liq_px,
        notional_usd=p_plan.notional_usd,
        recent_snapshots=recent_l2_snapshots,
        asof_ms=asof_ms,
    )

    compass = build_evidence_compass(
        asset,
        daily=daily,
        asof_ms=asof_ms,
        btc_gate=btc_gate,
        btc_corr=cand_corr,
        micro=micro,
        deribit_info=p_deribit,
        rv20=rv20,
        divergence=divergence,
        orderbook=orderbook_analysis,
        intermarket=intermarket,
    )

    frontier = survival_frontier(
        asset,
        profile,
        side=p_plan.side,
        entry_px=p_plan.entry_px,
        active_leverage=p_plan.leverage,
        sigma_annual=sigma_view,
        df_t=df_t,
        atr14=atr14,
        view_drift_pct=view_drift_pct,
        base_hold_hours=p_plan.hold_hours,
        fee_schedule=fees,
    )

    vehicles = compare_vehicles_for_plan(
        p_plan,
        asset=asset,
        profile=profile,
        chain_df=deribit_chain,
        surface=surface,
        rv20=rv20,
        dvol=dvol,
        macro=macro,
        view_drift_pct=view_drift_pct,
        view_vol_mult=view_vol_mult,
        fee_schedule=fees,
    )

    stress = portfolio_btc_stress(
        p_plan, existing=existing_positions, betas=betas, equity_usd=eq
    )

    eq_ctx = (intermarket or {}).get("equities") or {}
    flow_ctx = (intermarket or {}).get("spot_flow") or {}
    wick_warns = list((intermarket or {}).get("wick_warnings") or [])
    eq_bench = str(eq_ctx.get("benchmark") or "QQQ")
    eq_beta = eq_ctx.get("btc_qqq_beta_30d") if eq_bench == "QQQ" else eq_ctx.get("btc_spy_beta_30d")
    eq_corr = eq_ctx.get("btc_qqq_corr_30d") if eq_bench == "QQQ" else eq_ctx.get("btc_spy_corr_30d")
    equity_stress = portfolio_equity_stress(
        p_plan,
        existing=existing_positions,
        betas=betas,
        equity_usd=eq,
        btc_equity_beta=float(eq_beta) if eq_beta is not None else None,
        benchmark=eq_bench,
        btc_equity_corr=float(eq_corr) if eq_corr is not None else None,
    )

    call_checks: List[Dict[str, Any]] = []
    if intermarket is not None:
        eq_chk = im.check_equity_conflict(p_plan.side, eq_ctx)
        if eq_chk is not None:
            call_checks.append({"id": "equities_macro", **eq_chk})
        elif eq_ctx.get("available") and eq_ctx.get("stressed"):
            call_checks.append({
                "id": "equities_stress",
                "status": "warning",
                "severity": "warning",
                "text": f"US equities stress ({eq_ctx.get('summary', '')}) — cross-asset risk-off spillover elevated [CONTEXT].",
            })
        flow_chk = im.check_spot_flow_alignment(p_plan.side, flow_ctx)
        if flow_chk is not None:
            call_checks.append({"id": "spot_inst_flow", **flow_chk})
        for w in wick_warns:
            call_checks.append({"id": str(w.get("id") or "wick_risk"), "status": "warning", "severity": "warning", "text": str(w.get("text") or "")})
        if wick_warns and vehicles.get("available"):
            call_checks.append({
                "id": "wick_vehicle_hint",
                "status": "warning",
                "severity": "info",
                "text": "Elevated stop-wick risk flagged in local archive — compare the defined-risk Deribit option or a wider stop below [UNCHECKED].",
            })

    return {
        "coin": asset.coin,
        "asof_ms": int(asof_ms),
        "mark_px": float(asset.mark_px),
        "entry_px": p_plan.entry_px,
        "atr14": atr14,
        "atr_pct": (atr14 / asset.mark_px) if (atr14 is not None and asset.mark_px > 0.0) else None,
        "rv20": rv20,
        "df_t": df_t,
        "side": p_plan.side,
        "compare_both": bool(compare_both),
        "view": {"drift_pct": float(view_drift_pct), "vol_mult": float(view_vol_mult)},
        "primary": primary,
        "mirror": mirror_res,
        "mirror_summary": mirror_sum,
        "compass": compass,
        "call_checks": call_checks,
        "orderbook": orderbook_analysis,
        "survival_frontier": frontier,
        "vehicles": vehicles,
        "portfolio_stress": stress,
        "portfolio_equity_stress": equity_stress,
        "notes": [
            "Probabilities come from transparent models (history, fat-tailed paths, and option prices), not directional forecasts.",
            "Without a real edge, expected value is negative by fees, slippage, and any funding you pay.",
        ],
    }


__all__ = [
    "BTC_SHOCK_GRID",
    "BookPositionInput",
    "EQUITY_SHOCK_GRID",
    "FRONTIER_ATR_MULTS",
    "FRONTIER_HORIZONS_H",
    "KELLY_RISK_GRID",
    "MC_PATHS",
    "TradePlan",
    "build_evidence_compass",
    "build_trade_plan",
    "compare_vehicles_for_plan",
    "deribit_view_analysis",
    "empirical_barrier_replay",
    "estimate_btc_beta",
    "fit_student_t_df",
    "gbm_one_touch_shifted",
    "kelly_growth_curve",
    "portfolio_btc_stress",
    "portfolio_equity_stress",
    "simulate_trade_lab",
    "solve_breakeven_drift",
    "survival_frontier",
]
