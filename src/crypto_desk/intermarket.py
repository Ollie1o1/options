"""Cross-asset equities regime and multi-day institutional spot-vs-perp flow context for Crypto Desk.

100% pure analysis + read-only local archive loader (`data/crypto_crowding_archive.db`).
Zero network calls, zero TFSA-desk coupling, and zero changes to sizing or locked studies.
All signals here are descriptive `[CONTEXT]` / `market_context` — never directional forecasts.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import crowding_archive as ca
from src.crypto_desk import crowding_forward as cf
from src.crypto_desk.scanners import drop_incomplete_bars

MAX_EQUITY_STALE_DAYS: int = 5
CORR_WINDOW_DAYS: int = 30
MIN_CORR_OBS: int = 20
VIX_STRESS_LEVEL: float = 25.0
VIX_JUMP_5D: float = 5.0
QQQ_STRESS_5D: float = -0.035
EQ_TREND_14D: float = 0.015
MIN_MEANINGFUL_CORR: float = 0.30

ETF_5D_PERSISTENT_USD_M: float = 250.0
ETF_STREAK_MIN_DAYS: int = 3
ETF_STREAK_MIN_USD_M: float = 150.0
CB_PREM_5D_BPS: float = 8.0
PERP_CROWDED_LONG_FUNDING_ANN: float = 0.15
PERP_BASIS_BPS: float = 3.0
PERP_OI_CONTRACT_7D: float = -0.10
DERIBIT_BACKWARDATION_THRESHOLD: float = 0.03


def _finite(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _equity_series(rows: Sequence[Mapping[str, Any]], cutoff_iso: str) -> pd.Series:
    """Ascending daily close Series keyed by ISO date string strictly `<= cutoff_iso`."""
    by_date: Dict[str, float] = {}
    for row in rows:
        d = str(row.get("trade_date") or "").strip()
        px = _finite(row.get("close"))
        if d and d <= cutoff_iso and px is not None and px > 0.0:
            by_date[d] = px
    if not by_date:
        return pd.Series(dtype=float)
    ordered = sorted(by_date.items(), key=lambda kv: kv[0])
    return pd.Series([v for _, v in ordered], index=[k for k, _ in ordered], dtype=float)


def _btc_close_series(
    btc_daily: Optional[pd.DataFrame],
    *,
    asof_date: dt.date,
    asof_ms: Optional[int] = None,
) -> pd.Series:
    """Ascending daily BTC close Series keyed by UTC ISO date string."""
    if btc_daily is None or btc_daily.empty or "close" not in btc_daily.columns:
        return pd.Series(dtype=float)
    df = btc_daily
    if "open_time_ms" in df.columns:
        if asof_ms is not None:
            df = drop_incomplete_bars(df, asof_ms)
        if df.empty:
            return pd.Series(dtype=float)
        cutoff_iso = asof_date.isoformat()
        by_date: Dict[str, float] = {}
        for ts_raw, close_raw in zip(df["open_time_ms"], df["close"]):
            ts = _finite(ts_raw)
            px = _finite(close_raw)
            if ts is None or px is None or px <= 0.0:
                continue
            d = dt.datetime.fromtimestamp(ts / 1000.0, tz=dt.timezone.utc).date().isoformat()
            if d <= cutoff_iso:
                by_date[d] = px
        if not by_date:
            return pd.Series(dtype=float)
        ordered = sorted(by_date.items(), key=lambda kv: kv[0])
        return pd.Series([v for _, v in ordered], index=[k for k, _ in ordered], dtype=float)
    if "date" in df.columns:
        cutoff_iso = asof_date.isoformat()
        by_date = {}
        for d_raw, close_raw in zip(df["date"], df["close"]):
            d = str(d_raw)[:10]
            px = _finite(close_raw)
            if d and d <= cutoff_iso and px is not None and px > 0.0:
                by_date[d] = px
        if not by_date:
            return pd.Series(dtype=float)
        ordered = sorted(by_date.items(), key=lambda kv: kv[0])
        return pd.Series([v for _, v in ordered], index=[k for k, _ in ordered], dtype=float)
    return pd.Series(dtype=float)


def _aligned_corr_beta(
    btc_s: pd.Series,
    eq_s: pd.Series,
    *,
    window: int = CORR_WINDOW_DAYS,
    min_obs: int = MIN_CORR_OBS,
) -> Tuple[Optional[float], Optional[float], int]:
    """Rolling Pearson correlation and OLS beta of BTC on an equity series over common trading dates."""
    if btc_s.empty or eq_s.empty:
        return None, None, 0
    both = pd.concat([btc_s.rename("btc"), eq_s.rename("eq")], axis=1, join="inner").sort_index()
    if len(both) < min_obs + 1:
        return None, None, max(0, len(both) - 1)
    rets = both.pct_change().dropna().tail(window)
    n = len(rets)
    if n < min_obs:
        return None, None, n
    b = rets["btc"].to_numpy(dtype=float)
    e = rets["eq"].to_numpy(dtype=float)
    b_std = float(np.std(b, ddof=1))
    e_std = float(np.std(e, ddof=1))
    if not (math.isfinite(b_std) and math.isfinite(e_std) and b_std > 0.0 and e_std > 0.0):
        return None, None, n
    cov = float(np.cov(b, e, ddof=1)[0, 1])
    var_e = float(np.var(e, ddof=1))
    corr = cov / (b_std * e_std)
    beta = cov / var_e if var_e > 0.0 else None
    corr_out = round(float(corr), 3) if math.isfinite(corr) else None
    beta_out = round(float(beta), 3) if (beta is not None and math.isfinite(beta)) else None
    return corr_out, beta_out, n


def _trend_stats(s: pd.Series) -> Dict[str, Optional[float]]:
    if s.empty:
        return {"close": None, "ret_5d": None, "ret_14d": None, "vs_sma50": None}
    vals = s.to_numpy(dtype=float)
    last = float(vals[-1])
    ret_5d = round(last / float(vals[-6]) - 1.0, 4) if len(vals) >= 6 else None
    ret_14d = round(last / float(vals[-15]) - 1.0, 4) if len(vals) >= 15 else None
    sma50 = float(np.mean(vals[-50:])) if len(vals) >= 50 else None
    vs_sma50 = round(last / sma50 - 1.0, 4) if (sma50 is not None and sma50 > 0.0) else None
    return {"close": round(last, 4), "ret_5d": ret_5d, "ret_14d": ret_14d, "vs_sma50": vs_sma50}


def compute_equity_context(
    btc_daily: Optional[pd.DataFrame],
    *,
    asof_date: dt.date,
    asof_ms: Optional[int] = None,
    qqq_rows: Sequence[Mapping[str, Any]] = (),
    spy_rows: Sequence[Mapping[str, Any]] = (),
    vix_rows: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Compute US equities (QQQ/SPY/VIX) risk regime and rolling BTC linkage strictly up to `asof_date`."""
    cutoff = asof_date.isoformat()
    qqq_s = _equity_series(qqq_rows, cutoff)
    spy_s = _equity_series(spy_rows, cutoff)
    vix_s = _equity_series(vix_rows, cutoff)

    latest_dates = [str(s.index[-1]) for s in (qqq_s, spy_s, vix_s) if not s.empty]
    latest_date = max(latest_dates) if latest_dates else None
    stale_days = (asof_date - dt.date.fromisoformat(latest_date)).days if latest_date else None
    stale = bool(stale_days is None or stale_days > MAX_EQUITY_STALE_DAYS)

    if stale or (qqq_s.empty and spy_s.empty and vix_s.empty):
        return {
            "available": False,
            "stale": stale,
            "latest_date": latest_date,
            "stale_days": stale_days,
            "regime": "unavailable",
            "lean": "unavailable",
            "stressed": False,
            "benchmark": None,
            "qqq_close": None,
            "qqq_ret_5d": None,
            "qqq_ret_14d": None,
            "qqq_vs_sma50": None,
            "spy_close": None,
            "spy_ret_5d": None,
            "spy_ret_14d": None,
            "spy_vs_sma50": None,
            "vix_level": None,
            "vix_5d_chg": None,
            "vix_stress": False,
            "btc_qqq_corr_30d": None,
            "btc_qqq_beta_30d": None,
            "btc_spy_corr_30d": None,
            "btc_spy_beta_30d": None,
            "corr_obs": 0,
            "summary": "Equities macro archive is missing or stale.",
        }

    qqq = _trend_stats(qqq_s)
    spy = _trend_stats(spy_s)

    vix_level: Optional[float] = None
    vix_5d_chg: Optional[float] = None
    if not vix_s.empty:
        vix_vals = vix_s.to_numpy(dtype=float)
        vix_level = round(float(vix_vals[-1]), 2)
        if len(vix_vals) >= 6:
            vix_5d_chg = round(float(vix_vals[-1] - vix_vals[-6]), 2)
    vix_stress = bool(
        (vix_level is not None and vix_level >= VIX_STRESS_LEVEL)
        or (vix_5d_chg is not None and vix_5d_chg >= VIX_JUMP_5D)
    )

    btc_s = _btc_close_series(btc_daily, asof_date=asof_date, asof_ms=asof_ms)
    btc_qqq_corr, btc_qqq_beta, q_obs = _aligned_corr_beta(btc_s, qqq_s)
    btc_spy_corr, btc_spy_beta, s_obs = _aligned_corr_beta(btc_s, spy_s)

    bench = "QQQ" if qqq["close"] is not None else ("SPY" if spy["close"] is not None else None)
    b_stats = qqq if bench == "QQQ" else spy
    r5 = b_stats["ret_5d"]
    r14 = b_stats["ret_14d"]
    vs50 = b_stats["vs_sma50"]

    eq_drawdown = bool(r5 is not None and r5 <= QQQ_STRESS_5D)
    stressed = bool(vix_stress or eq_drawdown)

    risk_on = bool(
        r14 is not None
        and r14 >= EQ_TREND_14D
        and (vs50 is None or vs50 >= 0.0)
        and not stressed
    )
    risk_off = bool(
        (r14 is not None and r14 <= -EQ_TREND_14D and (vs50 is None or vs50 <= 0.0))
        or (stressed and r5 is not None and r5 <= -EQ_TREND_14D)
    )

    if risk_on and not risk_off:
        regime, lean_val = "risk_on", "long"
    elif risk_off and not risk_on:
        regime, lean_val = "risk_off", "short"
    else:
        regime, lean_val = "mixed", "neutral"

    parts: List[str] = []
    if bench and r14 is not None:
        parts.append(f"{bench} {r14 * 100:+.1f}% (14d)")
    elif bench and r5 is not None:
        parts.append(f"{bench} {r5 * 100:+.1f}% (5d)")
    if vix_level is not None:
        v_txt = f"VIX {vix_level:.1f}"
        if vix_5d_chg is not None and abs(vix_5d_chg) >= 1.0:
            v_txt += f" ({vix_5d_chg:+.1f} 5d)"
        parts.append(v_txt)
    ref_corr = btc_qqq_corr if bench == "QQQ" else btc_spy_corr
    if ref_corr is not None:
        parts.append(f"30d BTC corr {ref_corr:+.2f}")
    summary = ", ".join(parts) if parts else "Equities snapshot recorded."

    return {
        "available": True,
        "stale": False,
        "latest_date": latest_date,
        "stale_days": stale_days,
        "regime": regime,
        "lean": lean_val,
        "stressed": stressed,
        "benchmark": bench,
        "qqq_close": qqq["close"],
        "qqq_ret_5d": qqq["ret_5d"],
        "qqq_ret_14d": qqq["ret_14d"],
        "qqq_vs_sma50": qqq["vs_sma50"],
        "spy_close": spy["close"],
        "spy_ret_5d": spy["ret_5d"],
        "spy_ret_14d": spy["ret_14d"],
        "spy_vs_sma50": spy["vs_sma50"],
        "vix_level": vix_level,
        "vix_5d_chg": vix_5d_chg,
        "vix_stress": vix_stress,
        "btc_qqq_corr_30d": btc_qqq_corr,
        "btc_qqq_beta_30d": btc_qqq_beta,
        "btc_spy_corr_30d": btc_spy_corr,
        "btc_spy_beta_30d": btc_spy_beta,
        "corr_obs": q_obs if bench == "QQQ" else s_obs,
        "summary": summary,
    }


def check_equity_conflict(side: str, eq_ctx: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Evaluate whether a directional crypto `side` conflicts with or aligns with US equities context."""
    s = str(side).lower().strip()
    if s not in ("long", "short") or not eq_ctx.get("available"):
        return None
    regime = str(eq_ctx.get("regime") or "unavailable")
    if regime not in ("risk_on", "risk_off"):
        return None
    bench = str(eq_ctx.get("benchmark") or "QQQ")
    r14 = eq_ctx.get("qqq_ret_14d") if bench == "QQQ" else eq_ctx.get("spy_ret_14d")
    corr = eq_ctx.get("btc_qqq_corr_30d") if bench == "QQQ" else eq_ctx.get("btc_spy_corr_30d")
    vix = eq_ctx.get("vix_level")
    r_txt = f"{bench} {float(r14) * 100:+.1f}% over 14d" if r14 is not None else f"{bench} {regime.replace('_', '-')}"
    v_txt = f", VIX {float(vix):.1f}" if vix is not None else ""
    if corr is not None:
        c_val = float(corr)
        c_txt = f", 30d BTC corr {c_val:+.2f}" + (" (currently decoupled)" if c_val < MIN_MEANINGFUL_CORR else "")
    else:
        c_txt = ""

    conflict = (s == "short" and regime == "risk_on") or (s == "long" and regime == "risk_off")
    if conflict:
        if s == "short":
            txt = (
                f"Equities conflict: US equities are risk-on ({r_txt}{v_txt}{c_txt}) — "
                "crypto shorts face macro headwind if stocks keep grinding higher [CONTEXT]."
            )
        else:
            txt = (
                f"Equities conflict: US equities are risk-off ({r_txt}{v_txt}{c_txt}) — "
                "crypto longs face spillover downside if stocks keep selling off [CONTEXT]."
            )
        return {
            "status": "conflict",
            "severity": "warning",
            "regime": regime,
            "benchmark": bench,
            "corr_30d": corr,
            "text": txt,
        }

    # Alignment: only report as supportive context when correlation is not explicitly decoupled
    if corr is not None and float(corr) < MIN_MEANINGFUL_CORR:
        return None
    txt = f"US equities align {regime.replace('_', '-')} ({r_txt}{v_txt}{c_txt}) [CONTEXT]."
    return {
        "status": "aligned",
        "severity": "info",
        "regime": regime,
        "benchmark": bench,
        "corr_30d": corr,
        "text": txt,
    }


def _etf_flow_series(
    etf_rows: Sequence[Mapping[str, Any]],
    snap_history: Sequence[Mapping[str, Any]],
) -> List[Tuple[str, float]]:
    """Newest-first `(date, net_flow_usd_m)` list, preferring dedicated `etf_daily_flow` rows."""
    by_date: Dict[str, float] = {}
    for row in etf_rows:
        d = str(row.get("flow_date") or "").strip()
        v = _finite(row.get("net_flow_usd_m"))
        if d and v is not None:
            by_date[d] = round(v, 2)
    if not by_date:
        for row in snap_history:
            d = str(row.get("snap_date") or "").strip()
            v = _finite(row.get("etf_net_flow_usd_m"))
            if d and v is not None and d not in by_date:
                by_date[d] = round(v, 2)
    return sorted(by_date.items(), key=lambda kv: kv[0], reverse=True)


def _signed_streak(values_newest_first: Sequence[float]) -> int:
    if not values_newest_first:
        return 0
    first = values_newest_first[0]
    if first == 0.0:
        return 0
    sign = 1 if first > 0.0 else -1
    count = 0
    for v in values_newest_first:
        if (sign > 0 and v > 0.0) or (sign < 0 and v < 0.0):
            count += 1
        else:
            break
    return sign * count


def _fmt_usd_m(val: float) -> str:
    sign = "+" if val >= 0.0 else "-"
    a = abs(val)
    if a >= 1000.0:
        return f"{sign}${a / 1000.0:.2f}B"
    return f"{sign}${a:,.0f}M"


def compute_spot_flow_context(
    coin: str,
    *,
    snap_history: Sequence[Mapping[str, Any]] = (),
    etf_rows: Sequence[Mapping[str, Any]] = (),
    live_funding_ann: Optional[float] = None,
    live_mark_oracle_bps: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute multi-day institutional ETF flow + Coinbase premium vs. perp positioning regime."""
    c = coin.upper()
    etf_series = _etf_flow_series(etf_rows, snap_history)
    etf_latest_date = etf_series[0][0] if etf_series else None
    etf_latest = etf_series[0][1] if etf_series else None
    etf_5d_slice = [v for _, v in etf_series[:5]]
    etf_5d_days = len(etf_5d_slice)
    etf_5d_sum = round(float(sum(etf_5d_slice)), 2) if etf_5d_slice else None
    etf_streak = _signed_streak([v for _, v in etf_series])

    cb_vals = [
        v for r in snap_history[:5]
        if (v := _finite(r.get("coinbase_premium_bps"))) is not None
    ]
    cb_latest = round(cb_vals[0], 2) if cb_vals else None
    cb_5d_avg = round(float(np.mean(cb_vals)), 2) if cb_vals else None
    cb_days = len(cb_vals)

    latest_snap = snap_history[0] if snap_history else {}
    fund_ann = _finite(live_funding_ann)
    if fund_ann is None:
        fund_ann = _finite(latest_snap.get("hl_funding_ann"))
    basis_bps = _finite(live_mark_oracle_bps)
    if basis_bps is None:
        basis_bps = _finite(latest_snap.get("hl_mark_oracle_bps"))

    oi_7d_chg: Optional[float] = None
    if len(snap_history) >= 8:
        oi_now = _finite(snap_history[0].get("hl_oi_usd"))
        oi_prev = _finite(snap_history[7].get("hl_oi_usd"))
        if oi_now is not None and oi_prev is not None and oi_prev > 0.0:
            oi_7d_chg = round((oi_now - oi_prev) / oi_prev, 4)

    if etf_5d_sum is None and cb_5d_avg is None:
        return {
            "available": False,
            "coin": c,
            "regime": "unavailable",
            "lean": "unavailable",
            "etf_latest_date": None,
            "etf_latest_usd_m": None,
            "etf_5d_sum_usd_m": None,
            "etf_5d_days": 0,
            "etf_streak": 0,
            "cb_prem_latest_bps": None,
            "cb_prem_5d_avg_bps": None,
            "cb_prem_days": 0,
            "hl_funding_ann": fund_ann,
            "hl_mark_oracle_bps": basis_bps,
            "hl_oi_7d_chg": oi_7d_chg,
            "summary": f"No ETF flow or Coinbase spot basis archive for {c}.",
        }

    etf_bid = bool(
        (etf_5d_sum is not None and etf_5d_days >= 2 and etf_5d_sum >= ETF_5D_PERSISTENT_USD_M)
        or (etf_streak >= ETF_STREAK_MIN_DAYS and etf_5d_sum is not None and etf_5d_sum >= ETF_STREAK_MIN_USD_M)
    )
    etf_offer = bool(
        (etf_5d_sum is not None and etf_5d_days >= 2 and etf_5d_sum <= -ETF_5D_PERSISTENT_USD_M)
        or (etf_streak <= -ETF_STREAK_MIN_DAYS and etf_5d_sum is not None and etf_5d_sum <= -ETF_STREAK_MIN_USD_M)
    )
    cb_bid = bool(cb_5d_avg is not None and cb_5d_avg >= CB_PREM_5D_BPS)
    cb_offer = bool(cb_5d_avg is not None and cb_5d_avg <= -CB_PREM_5D_BPS)

    # Opposing spot signals cancel to mixed rather than forcing a side.
    spot_bid = bool((etf_bid or cb_bid) and not (etf_offer or cb_offer))
    spot_offer = bool((etf_offer or cb_offer) and not (etf_bid or cb_bid))

    perp_bearish = bool(
        (fund_ann is not None and fund_ann <= 0.0)
        or (basis_bps is not None and basis_bps <= -PERP_BASIS_BPS)
        or (oi_7d_chg is not None and oi_7d_chg <= PERP_OI_CONTRACT_7D)
    )
    perp_crowded_long = bool(
        (fund_ann is not None and fund_ann >= PERP_CROWDED_LONG_FUNDING_ANN)
        or (basis_bps is not None and basis_bps >= PERP_BASIS_BPS)
    )

    if spot_bid and perp_bearish:
        regime, lean_val = "spot_absorbing", "long"
    elif spot_offer and perp_crowded_long:
        regime, lean_val = "spot_distributing", "short"
    elif spot_bid:
        regime, lean_val = "spot_inflows", "long"
    elif spot_offer:
        regime, lean_val = "spot_outflows", "short"
    else:
        regime, lean_val = "mixed", "neutral"

    parts: List[str] = []
    if etf_5d_sum is not None:
        s_txt = f", {abs(etf_streak)}d streak" if abs(etf_streak) >= 2 else ""
        parts.append(f"{etf_5d_days}d ETF {_fmt_usd_m(etf_5d_sum)}{s_txt}")
    if cb_5d_avg is not None:
        parts.append(f"CB {cb_5d_avg:+.1f} bps ({cb_days}d avg)")
    if fund_ann is not None:
        parts.append(f"HL fund {fund_ann * 100:+.0f}%/yr")
    summary = ", ".join(parts)

    return {
        "available": True,
        "coin": c,
        "regime": regime,
        "lean": lean_val,
        "etf_latest_date": etf_latest_date,
        "etf_latest_usd_m": etf_latest,
        "etf_5d_sum_usd_m": etf_5d_sum,
        "etf_5d_days": etf_5d_days,
        "etf_streak": etf_streak,
        "cb_prem_latest_bps": cb_latest,
        "cb_prem_5d_avg_bps": cb_5d_avg,
        "cb_prem_days": cb_days,
        "hl_funding_ann": fund_ann,
        "hl_mark_oracle_bps": basis_bps,
        "hl_oi_7d_chg": oi_7d_chg,
        "summary": summary,
    }


def spot_flow_label(flow_ctx: Mapping[str, Any]) -> str:
    """The spot flow in words, naming what is buying or selling.

    US funds and the Coinbase price are two separate signs, and either one alone can set the regime. "Persistent spot
    outflows (5d ETF +$20M)" was the Coinbase discount speaking while the funds were taking money in.
    """
    regime = str(flow_ctx.get("regime") or "unavailable")
    etf, up = flow_ctx.get("etf_5d_sum_usd_m"), regime in ("spot_absorbing", "spot_inflows")
    funds_agree = etf is not None and (float(etf) > 0.0 if up else float(etf) < 0.0)
    if regime in ("spot_inflows", "spot_outflows") and not funds_agree:
        return "Coinbase pays more than other exchanges" if up else "Coinbase pays less than other exchanges"
    return {
        "spot_absorbing": "Spot absorbing perp selling (potential squeeze fuel)",
        "spot_distributing": "Spot distributing into crowded perp longs",
        "spot_inflows": "Persistent spot inflows",
        "spot_outflows": "Persistent spot outflows",
    }.get(regime, regime.replace("_", " "))


def check_spot_flow_alignment(side: str, flow_ctx: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Evaluate whether a directional crypto `side` aligns or conflicts with spot-vs-perp institutional flow."""
    s = str(side).lower().strip()
    if s not in ("long", "short") or not flow_ctx.get("available"):
        return None
    regime = str(flow_ctx.get("regime") or "unavailable")
    lean_val = str(flow_ctx.get("lean") or "unavailable")
    if lean_val not in ("long", "short"):
        return None
    summary = str(flow_ctx.get("summary") or "")
    label = spot_flow_label(flow_ctx)
    conflict = s != lean_val
    if conflict:
        txt = f"Spot flow conflict: {label} ({summary}) runs against a {s} [CONTEXT]."
        return {"status": "conflict", "severity": "warning", "regime": regime, "text": txt}
    txt = f"Spot flow aligns: {label} ({summary}) [CONTEXT]."
    return {"status": "aligned", "severity": "info", "regime": regime, "text": txt}


def _crowding_wick_warnings(snap_history: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Extract active wick/squeeze-volatility warnings from local crowding snapshots."""
    if not snap_history:
        return []
    latest = snap_history[0]
    prior = snap_history[1:]
    crowd = cf.classify_crowding(latest, prior)
    out: List[Dict[str, Any]] = []
    if crowd["crowded"]:
        why = ", ".join(crowd["reasons"]) or "elevated funding/OI"
        out.append({
            "id": "crypto_crowding",
            "severity": "warning",
            "text": f"Hyperliquid crowding elevated ({why}) — stop/liquidation wicks more likely [UNCHECKED].",
        })
    if crowd["thin_book"]:
        depth = _finite(latest.get("hl_depth_20_usd"))
        d_txt = f" (${depth:,.0f})" if depth is not None else ""
        out.append({
            "id": "thin_book",
            "severity": "warning",
            "text": f"Hyperliquid ±2% book depth{d_txt} is in its bottom 20% — tight perp stops face wick-sweep risk [UNCHECKED].",
        })
    slope = _finite(latest.get("deribit_term_slope"))
    if slope is not None and slope >= DERIBIT_BACKWARDATION_THRESHOLD:
        out.append({
            "id": "deribit_backwardation",
            "severity": "warning",
            "text": f"Deribit IV curve is inverted (7d IV +{slope * 100:.1f} vol pts over 30d) — near-term turbulence priced [UNCHECKED].",
        })
    return out


def load_intermarket_snapshot(
    coin: str,
    *,
    asof_date: dt.date,
    asof_ms: Optional[int] = None,
    btc_daily: Optional[pd.DataFrame] = None,
    archive_db: Optional[str] = None,
    live_funding_ann: Optional[float] = None,
    live_mark_oracle_bps: Optional[float] = None,
) -> Dict[str, Any]:
    """Read local crypto archive and assemble equities + institutional spot flow + wick-risk context."""
    c = coin.upper()
    snap_hist = ca.load_coin_history(c, db_path=archive_db, limit=90)
    etf_rows = ca.load_etf_flow_history(c, db_path=archive_db, limit=30)
    qqq_rows = ca.load_equity_macro_history("QQQ", db_path=archive_db, limit=120)
    spy_rows = ca.load_equity_macro_history("SPY", db_path=archive_db, limit=120)
    vix_rows = ca.load_equity_macro_history("VIX", db_path=archive_db, limit=120)

    eq_ctx = compute_equity_context(
        btc_daily,
        asof_date=asof_date,
        asof_ms=asof_ms,
        qqq_rows=qqq_rows,
        spy_rows=spy_rows,
        vix_rows=vix_rows,
    )
    flow_ctx = compute_spot_flow_context(
        c,
        snap_history=snap_hist,
        etf_rows=etf_rows,
        live_funding_ann=live_funding_ann,
        live_mark_oracle_bps=live_mark_oracle_bps,
    )
    wick_warnings = _crowding_wick_warnings(snap_hist)
    return {
        "asof": asof_date.isoformat(),
        "coin": c,
        "equities": eq_ctx,
        "spot_flow": flow_ctx,
        "wick_warnings": wick_warnings,
    }


__all__ = [
    "check_equity_conflict",
    "check_spot_flow_alignment",
    "compute_equity_context",
    "compute_spot_flow_context",
    "load_intermarket_snapshot",
]
