"""Personalized, quant-grade Chart & Surface Reads for the Options & TFSA Desk (`/desk`).

Pure, deterministic analytical briefs covering every key chart and visual surface:
1. Evidence Card Price Chart (`1M` / `3M` / `6M` / `1Y` / `MAX` adjusted close + SMA50/SMA200).
2. Options Chain Matrix (`Dealer GEX` + `IV Strike Smile` + `IV Term Structure` + VRP + Skew + Earnings).
3. Multi-Leg / Scanner 2D Price × IV Risk Surface Heatmap + Greek Dominance + Friction & Budget Audit.
4. Payoff & SVI Probability Sandbox (Market Density vs selected Vehicle Payoff + Target Sigma Stretch).
5. Relative Rotation Graph (Sector Leadership, Acceleration Tails & Core TFSA Alignment).
6. Ghost Race Equity Curve (VM_OUTLOOK+SGOV vs SPY vs Real Book + Heat & Sleeve Guard).

Discipline:
- Zero network calls, zero I/O, NaN-safe.
- Adjusted closes from `equity_ohlcv.db` are NEVER compared raw against option strikes.
- Missing or one-sided quotes remain unavailable; nothing is fabricated or interpolated.
- Every factor carries an explicit evidence/context badge so a pro quant sees empirical status at a glance.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from src.structure.chain_data import days_left
from src.utils import signed_usd

EQUITY_TIMEFRAMES: Tuple[Tuple[str, str, Optional[int]], ...] = (
    ("1M", "1M", 21),
    ("3M", "3M", 63),
    ("6M", "6M", 126),
    ("1Y", "1Y", 252),
    ("MAX", "MAX", None),
)


def _f(x: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        v = obj.get(key, default)
        return default if v is None else v
    v = getattr(obj, key, default)
    return default if v is None else v


def _px(x: float) -> str:
    return f"${x:,.2f}"


def _usd(x: float) -> str:
    sign = "-" if x < 0 else ""
    ax = abs(x)
    if ax >= 1e6:
        return f"{sign}${ax / 1e6:,.1f}M"
    if ax >= 1e4:
        return f"{sign}${ax / 1e3:,.1f}k"
    return f"{sign}${ax:,.0f}"


def _spct(x: float, d: int = 1) -> str:
    return f"{x:+.{d}f}%"


def _factor(
    name: str,
    metric: str,
    signal: str,
    weight: int,
    evidence: str,
    why: str,
) -> Dict[str, Any]:
    return {
        "name": name,
        "metric": metric,
        "signal": signal,
        "weight": max(1, min(3, int(weight))),
        "evidence": evidence,
        "why": why,
    }


# ── 1. Evidence Card Adjusted Price Chart (Multi-Timeframe) ──────────────────


def _equity_window_diag(
    dates: Sequence[str],
    closes: Sequence[Optional[float]],
    sma50: Sequence[Optional[float]],
    sma200: Sequence[Optional[float]],
    window_days: Optional[int],
) -> Dict[str, Any]:
    """Compute trend, drawdown, range location, and realized vol inside one chart window."""
    n = len(closes)
    start = 0 if (window_days is None or n <= window_days) else n - window_days
    valid_idx = [i for i in range(start, n) if _f(closes[i]) is not None and float(closes[i]) > 0]  # type: ignore[arg-type]
    if len(valid_idx) < 2:
        return {"available": False, "n_sessions": len(valid_idx)}

    vals = np.asarray([float(closes[i]) for i in valid_idx], dtype=float)  # type: ignore[arg-type]
    first_px = float(vals[0])
    last_px = float(vals[-1])
    last_i = valid_idx[-1]
    win_ret_pct = (last_px / first_px - 1.0) * 100.0 if first_px > 0 else 0.0
    hi = float(np.max(vals))
    lo = float(np.min(vals))
    span = hi - lo
    range_pos = (last_px - lo) / span if span > 0 else 0.5
    from_hi_pct = (last_px / hi - 1.0) * 100.0 if hi > 0 else 0.0

    # Max drawdown inside window
    run_max = np.maximum.accumulate(vals)
    dd = (vals / np.maximum(run_max, 1e-12) - 1.0) * 100.0
    max_dd_pct = float(np.min(dd))

    # Window annualized realized vol & 20d realized vol
    log_r = np.diff(np.log(vals))
    win_rv_pct = float(np.std(log_r, ddof=1) * math.sqrt(252.0) * 100.0) if len(log_r) >= 5 else None
    rv20_pct = float(np.std(log_r[-20:], ddof=1) * math.sqrt(252.0) * 100.0) if len(log_r) >= 15 else win_rv_pct
    vol_ratio = (rv20_pct / win_rv_pct) if (rv20_pct and win_rv_pct and win_rv_pct > 0) else None

    s50_last = _f(sma50[last_i]) if last_i < len(sma50) else None
    s200_last = _f(sma200[last_i]) if last_i < len(sma200) else None
    dist_s50 = ((last_px / s50_last - 1.0) * 100.0) if (s50_last and s50_last > 0) else None
    dist_s200 = ((last_px / s200_last - 1.0) * 100.0) if (s200_last and s200_last > 0) else None

    # 10-session SMA50 slope
    s50_prev = _f(sma50[valid_idx[max(0, len(valid_idx) - 11)]]) if len(valid_idx) >= 11 and valid_idx[max(0, len(valid_idx) - 11)] < len(sma50) else None
    s50_rising = (s50_last > s50_prev) if (s50_last is not None and s50_prev is not None) else None

    # Classify regime inside this window
    if s50_last is not None and s200_last is not None:
        if last_px > s50_last > s200_last:
            ma_state = "bull_stack"
            ma_label = "Bullish MA Stack (>50d >200d)"
        elif last_px < s50_last < s200_last:
            ma_state = "bear_stack"
            ma_label = "Bearish MA Stack (<50d <200d)"
        elif last_px > s200_last and last_px <= s50_last:
            ma_state = "pullback_in_uptrend"
            ma_label = "Pullback Below 50d (Above 200d)"
        elif last_px < s200_last and last_px >= s50_last:
            ma_state = "counter_rally"
            ma_label = "Counter-Rally Below 200d"
        else:
            ma_state = "mixed"
            ma_label = "Transitioning Averages"
    elif s50_last is not None:
        ma_state = "above_50" if last_px > s50_last else "below_50"
        ma_label = "Above 50d SMA" if last_px > s50_last else "Below 50d SMA"
    else:
        ma_state = "uptrend" if win_ret_pct >= 3.0 else "downtrend" if win_ret_pct <= -3.0 else "range"
        ma_label = "Window Uptrend" if win_ret_pct >= 3.0 else "Window Downtrend" if win_ret_pct <= -3.0 else "Window Range"

    return {
        "available": True,
        "n_sessions": len(vals),
        "start_date": str(dates[valid_idx[0]])[:10] if valid_idx[0] < len(dates) else "",
        "end_date": str(dates[last_i])[:10] if last_i < len(dates) else "",
        "last_adj_close": last_px,
        "win_ret_pct": round(win_ret_pct, 1),
        "range_hi": hi,
        "range_lo": lo,
        "range_pos": round(range_pos, 3),
        "from_hi_pct": round(from_hi_pct, 1),
        "max_dd_pct": round(max_dd_pct, 1),
        "win_rv_pct": round(win_rv_pct, 1) if win_rv_pct is not None else None,
        "rv20_pct": round(rv20_pct, 1) if rv20_pct is not None else None,
        "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
        "sma50": s50_last,
        "sma200": s200_last,
        "dist_s50_pct": round(dist_s50, 1) if dist_s50 is not None else None,
        "dist_s200_pct": round(dist_s200, 1) if dist_s200 is not None else None,
        "s50_rising": s50_rising,
        "ma_state": ma_state,
        "ma_label": ma_label,
    }


def build_equity_chart_read(
    ticker: str,
    price_history: Optional[Mapping[str, Any]],
    dossier: Optional[Mapping[str, Any]],
    *,
    window_key: str = "1Y",
    window_days: Optional[int] = 252,
    card: Optional[Mapping[str, Any]] = None,
    premortem: Optional[Mapping[str, Any]] = None,
    profile: Any = None,
    heat: Optional[Mapping[str, Any]] = None,
    timeframe_strip: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a personalized, timeframe-specific Chart Read for Tab 6 Evidence Card."""
    tk = str(ticker or "").upper().strip()
    dos = dossier or {}
    ph = price_history or {}
    dates = ph.get("dates") or []
    closes = ph.get("close") or []
    s50 = ph.get("sma50") or []
    s200 = ph.get("sma200") or []

    diag = _equity_window_diag(dates, closes, s50, s200, window_days)
    spot = _f(dos.get("spot"))
    atm_iv = _f(dos.get("atm_iv"))
    rv20 = _f(dos.get("rv_20_ann")) or diag.get("rv20_pct")
    iv_vs_rv = _f(dos.get("iv_vs_rv_ratio"))
    if iv_vs_rv is None and atm_iv is not None and rv20 and rv20 > 0:
        iv_vs_rv = atm_iv / rv20
    skew_vp = _f(dos.get("skew_25d_vp"))
    rsi2 = _f(dos.get("rsi_2"))
    mom_12_1 = _f(dos.get("mom_12_1_pct"))
    earn_days = _f(dos.get("days_to_earnings"))
    sector_posture = str(dos.get("sector_posture") or "").upper()
    risk_flags = list(dos.get("risk_flags") or [])
    kills = list((premortem or {}).get("kill_switches") or [])
    verdict = str((card or {}).get("verdict") or "")

    # User personalization
    acct = str(_get(profile, "account_type", "tfsa") or "tfsa").lower()
    tfsa_usd = float(_get(profile, "tfsa_usd", 5000.0) or 5000.0)
    risk_budget = float(_get(profile, "risk_budget_usd", 300.0) or 300.0)
    rem_heat = _f((heat or {}).get("remaining_heat_usd"))
    eff_risk = min(risk_budget, rem_heat) if rem_heat is not None else risk_budget
    max_single_notional = tfsa_usd * 0.20
    holdings = _get(profile, "core_holdings", {}) or {}
    held_shares = _f(holdings.get(tk)) if isinstance(holdings, Mapping) else None

    factors: List[Dict[str, Any]] = []
    if diag["available"]:
        pos_pct = int(round(diag["range_pos"] * 100))
        sig_ma = (
            "bullish" if diag["ma_state"] in ("bull_stack", "above_50", "uptrend")
            else "bearish" if diag["ma_state"] in ("bear_stack", "below_50", "downtrend")
            else "caution" if diag["ma_state"] == "counter_rally"
            else "info"
        )
        dist_bits = []
        if diag["dist_s50_pct"] is not None:
            dist_bits.append(f"{_spct(diag['dist_s50_pct'])} vs 50d")
        if diag["dist_s200_pct"] is not None:
            dist_bits.append(f"{_spct(diag['dist_s200_pct'])} vs 200d")
        factors.append(_factor(
            f"{window_key} Trend & MA Geometry",
            f"{diag['ma_label']} · {_spct(diag['win_ret_pct'])} ({pos_pct}% range)",
            sig_ma,
            3,
            "STRUCTURAL",
            f"Over {diag['n_sessions']} sessions ({diag['start_date']} to {diag['end_date']}), {tk} returned {_spct(diag['win_ret_pct'])} "
            f"with a {diag['max_dd_pct']:.1f}% max drawdown and sits {diag['from_hi_pct']:.1f}% off its {window_key} high"
            + (f" ({', '.join(dist_bits)})." if dist_bits else "."),
        ))
        if diag["vol_ratio"] is not None:
            vr = float(diag["vol_ratio"])
            factors.append(_factor(
                f"{window_key} Realized Vol Regime",
                f"RV20 {diag['rv20_pct']:.0f}% vs {window_key} RV {diag['win_rv_pct']:.0f}% ({vr:.2f}x)",
                "caution" if vr >= 1.30 else "pinning" if vr <= 0.78 else "neutral",
                2 if (vr >= 1.30 or vr <= 0.78) else 1,
                "STRUCTURAL",
                (
                    "Short-term realized volatility is expanding sharply vs the window baseline — widen share stops and reduce position size."
                    if vr >= 1.30 else
                    "Volatility is compressed vs the window baseline — coiling ranges often precede sharp breakouts."
                    if vr <= 0.78 else
                    "Realized volatility is in line with this window's baseline."
                ),
            ))

    if iv_vs_rv is not None and atm_iv is not None:
        rich = iv_vs_rv >= 1.25
        cheap = iv_vs_rv <= 0.95
        factors.append(_factor(
            "Options Vol vs Realized (VRP)",
            f"ATM IV {atm_iv:.0f}% · IV/RV {iv_vs_rv:.2f}x" + (f" · Skew {skew_vp:+.1f}vp" if skew_vp is not None else ""),
            "pinning" if rich else "info" if cheap else "neutral",
            3 if (rich or cheap) else 1,
            "UNCHECKED",
            (
                "Options are priced RICH vs realized volatility — buyers overpay for convexity; prefer shares, covered calls (TFSA), or defined-risk credit spreads (Taxable)."
                if rich else
                "Options are priced CHEAP vs realized volatility — defined-risk debit verticals or long options offer favorable convexity; avoid selling naked vol."
                if cheap else
                "Implied volatility sits near realized volatility — choose vehicle strictly by direction, horizon, and spread friction."
            ),
        ))

    if earn_days is not None and 0 <= earn_days <= 21:
        factors.append(_factor(
            "Earnings Event Gate",
            f"Earnings in {int(earn_days)}d",
            "caution",
            3,
            "STRUCTURAL",
            f"Binary earnings catalyst within {int(earn_days)} days introduces overnight gap and post-event IV crush risk — avoid short-dated directional options through the print.",
        ))

    if rsi2 is not None and (rsi2 <= 15 or rsi2 >= 90):
        factors.append(_factor(
            "Short-Term Stretch (RSI-2)",
            f"RSI(2) = {rsi2:.0f}",
            "bullish" if rsi2 <= 15 else "caution",
            2,
            "STRUCTURAL",
            (
                "Acute short-term oversold pullback — historically favorable entry timing only when primary 200d trend is intact."
                if rsi2 <= 15 else
                "Short-term overbought stretch — chasing here invites mean-reversion drawdown; wait for a 2–3 day pause."
            ),
        ))

    if sector_posture:
        factors.append(_factor(
            "Sector Tailwind",
            f"{dos.get('sector_etf') or 'Sector'} · {sector_posture}",
            "bullish" if sector_posture == "FAVOR" else "bearish" if sector_posture == "AVOID" else "neutral",
            2 if sector_posture in ("FAVOR", "AVOID") else 1,
            "STRUCTURAL",
            (
                "Underlying sector sits in a favored leadership posture."
                if sector_posture == "FAVOR" else
                "Underlying sector is in AVOID posture — high headwind for long stock or bullish option setups."
                if sector_posture == "AVOID" else
                "Sector posture is neutral."
            ),
        ))

    if kills or risk_flags:
        factors.append(_factor(
            "Pre-Mortem Risk Flags",
            f"{len(kills)} kill-switch · {len(risk_flags)} flag(s)",
            "caution",
            2,
            "STRUCTURAL",
            str(kills[0] if kills else ", ".join(risk_flags[:3])),
        ))

    factors.sort(key=lambda x: -x["weight"])

    # Determine Stance & Personalized Course of Action
    has_earn = earn_days is not None and 0 <= earn_days <= 14
    extended_up = bool(diag.get("dist_s50_pct") is not None and float(diag["dist_s50_pct"]) >= 12.0)
    if earn_days is not None and 0 <= earn_days <= 14:
        stance, tone = f"EVENT RISK · EARNINGS IN {int(earn_days)}D", "warn"
    elif not diag["available"]:
        stance, tone = "NO LOCAL PRICE HISTORY", "muted"
    elif diag["ma_state"] == "bull_stack" and extended_up:
        stance, tone = f"{window_key} UPTREND · EXTENDED ABOVE 50D", "warn"
    elif diag["ma_state"] == "bull_stack":
        stance, tone = f"{window_key} BULL STACK · TREND INTACT", "good"
    elif diag["ma_state"] == "pullback_in_uptrend":
        stance, tone = f"{window_key} PULLBACK · WATCH 50D RECLAIM", "info"
    elif diag["ma_state"] == "bear_stack":
        stance, tone = f"{window_key} DOWNTREND · DEFENSIVE", "bad"
    elif diag["ma_state"] == "counter_rally":
        stance, tone = f"{window_key} COUNTER-RALLY BELOW 200D", "warn"
    else:
        stance, tone = f"{window_key} MIXED STRUCTURE", "info"

    headline = (
        f"{tk} ({window_key}: {_spct(diag['win_ret_pct'])}) is in {diag['ma_label'].lower()} at {int(round(diag['range_pos']*100))}% "
        f"of its {window_key} range"
        + (f", with options priced {'rich' if iv_vs_rv >= 1.25 else 'cheap' if iv_vs_rv <= 0.95 else 'fair'} (IV/RV {iv_vs_rv:.2f}x)." if iv_vs_rv is not None else ".")
        if diag["available"] else
        f"Local OHLCV history is missing for {tk}; run Update prices to generate the {window_key} chart read."
    )

    what_you_see: List[str] = []
    if diag["available"]:
        what_you_see.append(
            f"Adjusted close tape ({window_key}): {_px(diag['range_lo'])}–{_px(diag['range_hi'])} range, "
            f"{diag['from_hi_pct']:.1f}% from high, max drawdown {diag['max_dd_pct']:.1f}%."
        )
        if diag["sma50"] is not None or diag["sma200"] is not None:
            ma_bits = []
            if diag["sma50"] is not None:
                ma_bits.append(f"SMA50 {_px(diag['sma50'])} ({_spct(diag['dist_s50_pct'] or 0.0)})")
            if diag["sma200"] is not None:
                ma_bits.append(f"SMA200 {_px(diag['sma200'])} ({_spct(diag['dist_s200_pct'] or 0.0)})")
            what_you_see.append("Moving averages: " + " · ".join(ma_bits) + (f" · 12-1m mom {_spct(mom_12_1)}" if mom_12_1 is not None else "") + ".")
    if atm_iv is not None:
        what_you_see.append(
            f"Options surface: ATM IV {atm_iv:.0f}% vs RV20 {(rv20 or 0):.0f}%"
            + (f" (IV/RV {iv_vs_rv:.2f}x)" if iv_vs_rv is not None else "")
            + (f" · 25Δ skew {skew_vp:+.1f}vp" if skew_vp is not None else "")
            + (f" · Earnings in {int(earn_days)}d" if earn_days is not None and earn_days >= 0 else "")
            + "."
        )
    if held_shares and held_shares > 0:
        what_you_see.append(f"Your TFSA core already holds {held_shares:g} shares of {tk} — treat new entries as adds or covered-call overlays.")

    # Vehicle + Action tailored to TFSA vs Taxable
    acct_lbl = "TFSA" if acct == "tfsa" else "Taxable"
    if earn_days is not None and 0 <= earn_days <= 14:
        primary = f"Wait until after earnings ({int(earn_days)}d) before opening directional options; if trading shares in your {acct_lbl}, cut size to half your {_usd(eff_risk)} risk budget."
    elif diag.get("ma_state") == "bear_stack" or sector_posture == "AVOID":
        primary = (
            f"Avoid new long share entries while {tk} trades below declining 50d/200d averages"
            + (". In TFSA, stay in cash/SGOV or use defined-risk long puts only if hedging." if acct == "tfsa" else "; bearish structures (debit put spreads / bear calls) fit better than catching knives.")
        )
    elif diag.get("ma_state") == "bull_stack" and extended_up:
        primary = (
            f"Trend is healthy but stretched ({_spct(diag['dist_s50_pct'] or 0.0)} above 50d) — wait for a pullback toward the 50d average rather than chasing. "
            + ("Rich IV favors selling covered calls if you hold 100sh." if (iv_vs_rv and iv_vs_rv >= 1.25 and acct == "tfsa") else "Test vehicle efficiency in the Payoff Sandbox before entry.")
        )
    elif diag.get("ma_state") in ("bull_stack", "pullback_in_uptrend"):
        if iv_vs_rv is not None and iv_vs_rv >= 1.25:
            primary = (
                f"Constructive trend + rich vol (IV/RV {iv_vs_rv:.2f}x): in your TFSA, favor Shares (cap {_usd(max_single_notional)}) or Covered Calls instead of overpaying for long options; in Taxable, inspect 60–120d wide Bull Put spreads in Options Hub."
                if acct == "tfsa" else
                f"Constructive trend + rich vol (IV/RV {iv_vs_rv:.2f}x): defined-risk Bull Put spreads (60–120d O1 rule) harvest elevated VRP cleanly within your {_usd(eff_risk)} risk budget."
            )
        elif iv_vs_rv is not None and iv_vs_rv <= 0.95:
            primary = f"Constructive trend + cheap vol (IV/RV {iv_vs_rv:.2f}x): options convexity is relatively inexpensive — compare Shares vs Long Call / Debit Vertical in the Sandbox (risk ≤ {_usd(eff_risk)})."
        else:
            primary = f"Constructive structure in {acct_lbl}: size shares up to {_usd(max_single_notional)} (20% cap) with stop risk ≤ {_usd(eff_risk)}, or compare vehicles in Payoff Sandbox."
    else:
        primary = f"No clean edge on the {window_key} chart ({verdict or 'mixed signals'}). Keep capital in { _get(profile, 'cash_etf', 'SGOV') } or inspect the Options Chain for mispriced vol."

    stop_hyg = (
        f"Cap trade risk at {_usd(eff_risk)} (20% single-name notional cap {_usd(max_single_notional)}); "
        "remember adjusted closes are for trend/drawdown analysis only — use live chain spot & strikes when pricing options."
    )
    inval = (
        f"A sustained daily close below SMA50 ({_px(diag['sma50'])}) weakens momentum; below SMA200 ({_px(diag['sma200'])}) flips the primary regime."
        if (diag.get("sma50") and diag.get("sma200")) else
        f"Breaking below the {window_key} low ({_px(diag['range_lo'])}) invalidates the current range." if diag["available"] else ""
    )

    personal_pills = [
        {"label": "Acct", "value": acct_lbl, "tone": "good" if acct == "tfsa" else ""},
        {"label": "Risk Cap", "value": _usd(eff_risk), "tone": "bad" if eff_risk <= 0 else ""},
        {"label": "20% Cap", "value": _usd(max_single_notional), "tone": ""},
    ]
    if spot and spot > 0 and eff_risk > 0:
        sh_est = min(max_single_notional / spot, eff_risk / max(spot * 0.07, 0.01))
        personal_pills.append({"label": "~7% Stop Size", "value": f"{sh_est:.1f} sh", "tone": ""})

    return {
        "ticker": tk,
        "interval": window_key,
        "interval_label": window_key,
        "stance": stance,
        "stance_tone": tone,
        "headline": headline,
        "what_you_see": what_you_see,
        "course_of_action": {
            "primary": primary,
            "stop_hygiene": stop_hyg,
            "target_focus": f"Check Payoff Sandbox to compare Shares vs Options EV over your exact horizon ({acct_lbl} rules applied).",
            "invalidation": inval,
        },
        "personal_pills": personal_pills,
        "factors": factors[:7],
        "timeframe_strip": timeframe_strip or [],
        "disclaimer": "Adjusted closes are split/dividend adjusted — never compare them raw against option strikes.",
    }


def build_equity_timeframe_reads(
    ticker: str,
    price_history: Optional[Mapping[str, Any]],
    dossier: Optional[Mapping[str, Any]],
    *,
    card: Optional[Mapping[str, Any]] = None,
    premortem: Optional[Mapping[str, Any]] = None,
    profile: Any = None,
    heat: Optional[Mapping[str, Any]] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Compute Evidence Card reads across `1M`, `3M`, `6M`, `1Y`, and `MAX` plus MTF strip."""
    ph = price_history or {}
    dates = ph.get("dates") or []
    closes = ph.get("close") or []
    s50 = ph.get("sma50") or []
    s200 = ph.get("sma200") or []
    strip: List[Dict[str, Any]] = []
    for key, label, days in EQUITY_TIMEFRAMES:
        d = _equity_window_diag(dates, closes, s50, s200, days)
        if not d["available"]:
            strip.append({"iv": key, "label": label, "tag": "n/a", "tone": "muted", "detail": "No data"})
        else:
            ret = float(d["win_ret_pct"])
            tone = "good" if ret >= 4.0 else "bad" if ret <= -4.0 else "info"
            strip.append({
                "iv": key,
                "label": label,
                "tag": _spct(ret, 1),
                "tone": tone,
                "detail": f"{d['ma_label']} · DD {d['max_dd_pct']:.1f}%",
            })
    reads: Dict[str, Dict[str, Any]] = {}
    for key, _lbl, days in EQUITY_TIMEFRAMES:
        reads[key] = build_equity_chart_read(
            ticker, price_history, dossier,
            window_key=key, window_days=days,
            card=card, premortem=premortem,
            profile=profile, heat=heat,
            timeframe_strip=strip,
        )
    return reads, strip


# ── 2. Options Chain Matrix Surface Read (GEX + IV Smile + Term Structure) ───


def build_chain_surface_read(
    chain: Mapping[str, Any],
    *,
    profile: Any = None,
) -> Dict[str, Any]:
    """Synthesize Dealer GEX, IV Strike Smile, Term Structure, VRP, Skew, Earnings & Spread Friction."""
    tk = str(chain.get("ticker") or "").upper()
    spot = float(_f(chain.get("spot"), 0.0) or 0.0)
    dte = int(_f(chain.get("dte"), 0) or 0)
    exp = str(chain.get("expiration") or "")[:10]
    atm_iv = _f(chain.get("atm_iv_pct"))
    rv20 = _f(chain.get("rv20_pct"))
    iv_vs_rv = _f(chain.get("iv_vs_rv"))
    if iv_vs_rv is None and atm_iv is not None and rv20 and rv20 > 0:
        iv_vs_rv = atm_iv / rv20
    skew = _f(chain.get("skew_25d_vp"))
    em_pct = _f(chain.get("expected_move_pct"))
    em_usd = _f(chain.get("expected_move_usd"))
    spread_pct = _f(chain.get("median_spread_pct"))
    net_gex = _f(chain.get("net_gex_m"))
    gex_regime = str(chain.get("gex_regime") or "UNKNOWN").upper()
    g_flip = _f(chain.get("gamma_flip"))
    c_wall = _f(chain.get("call_wall"))
    p_wall = _f(chain.get("put_wall"))
    earn_days = _f(chain.get("earnings_days"))
    term_pts = [
        (int(p[0]), float(p[1]))
        for p in (chain.get("term_points") or [])
        if isinstance(p, (list, tuple)) and len(p) >= 2 and _f(p[0]) is not None and _f(p[1]) is not None and float(p[1]) > 0
    ]

    acct = str(_get(profile, "account_type", "tfsa") or "tfsa").lower()
    acct_lbl = "TFSA" if acct == "tfsa" else "Taxable"
    risk_budget = float(_get(profile, "risk_budget_usd", 300.0) or 300.0)

    factors: List[Dict[str, Any]] = []

    # 1. Dealer GEX & Walls vs 1σ Expected Move
    is_pos_gex = (net_gex is not None and net_gex > 0) or "PIN" in gex_regime or "POS" in gex_regime
    is_neg_gex = (net_gex is not None and net_gex < 0) or "ACCEL" in gex_regime or "NEG" in gex_regime
    if net_gex is not None or c_wall or p_wall:
        wall_bits = []
        cw_dist = ((c_wall / spot - 1.0) * 100.0) if (c_wall and spot > 0) else None
        pw_dist = ((p_wall / spot - 1.0) * 100.0) if (p_wall and spot > 0) else None
        if p_wall is not None:
            wall_bits.append(f"Put Wall ${p_wall:g} ({_spct(pw_dist or 0.0)})")
        if c_wall is not None:
            wall_bits.append(f"Call Wall ${c_wall:g} ({_spct(cw_dist or 0.0)})")
        flip_bit = f" · Flip ${g_flip:g}" if g_flip is not None else ""
        if is_pos_gex:
            why_g = (
                f"Positive dealer gamma (+${abs(net_gex or 0):.1f}M) means market makers sell strength and buy dips, "
                f"dampening intraday swings between {' and '.join(wall_bits) if wall_bits else 'major OI strikes'}."
            )
            g_sig = "pinning"
            g_lbl = f"+GEX Pinning (+${abs(net_gex or 0):.1f}M)"
        elif is_neg_gex:
            why_g = (
                f"Negative dealer gamma (-${abs(net_gex or 0):.1f}M) means dealer hedging amplifies directional moves — "
                "avoid tight short-gamma strikes and expect wider tail excursions."
            )
            g_sig = "caution"
            g_lbl = f"-GEX Accelerating (-${abs(net_gex or 0):.1f}M)"
        else:
            why_g = f"Dealer GEX is near neutral ({', '.join(wall_bits) if wall_bits else 'no concentrated wall'})."
            g_sig = "neutral"
            g_lbl = f"Neutral GEX{flip_bit}"
        factors.append(_factor("Dealer GEX Profile", g_lbl + flip_bit, g_sig, 3, "UNCHECKED", why_g))

    # 2. VRP (IV vs RV20)
    vol_rich = iv_vs_rv is not None and iv_vs_rv >= 1.25
    vol_cheap = iv_vs_rv is not None and iv_vs_rv <= 0.95
    if atm_iv is not None:
        vrp_str = f"IV {atm_iv:.1f}% vs RV20 {rv20:.1f}% ({iv_vs_rv:.2f}x)" if (rv20 and iv_vs_rv) else f"ATM IV {atm_iv:.1f}%"
        why_v = (
            "Implied volatility trades at a clear premium to 20d realized vol — option buyers face stiff theta/VRP headwind; selling defined-risk premium or covered calls captures the spread."
            if vol_rich else
            "Implied volatility trades below 20d realized vol — convexity/gamma is relatively cheap; favor defined-risk debit spreads or long options and skip selling thin credit."
            if vol_cheap else
            f"ATM IV ({atm_iv:.1f}%) prices a ±{em_pct:.1f}% 1σ move over {dte}d, roughly in line with realized movement."
            if em_pct is not None else
            "ATM implied volatility is fairly priced against recent realized volatility."
        )
        factors.append(_factor(
            "Vol Pricing (IV vs RV20)",
            vrp_str,
            "pinning" if vol_rich else "info" if vol_cheap else "neutral",
            3 if (vol_rich or vol_cheap) else 2,
            "UNCHECKED",
            why_v,
        ))

    # 3. 25Δ Strike Smile / Skew
    if skew is not None:
        steep = skew >= 5.0
        inv_skew = skew <= 0.0
        factors.append(_factor(
            "IV Smile & 25Δ Skew",
            f"{skew:+.1f} vol pts (Put − Call)",
            "pinning" if steep else "caution" if inv_skew else "neutral",
            2 if (steep or inv_skew) else 1,
            "STRUCTURAL",
            (
                "Steep downside put skew means OTM crash protection carries inflated IV — selling OTM put spreads (Taxable) or rolling down put wings gets paid extra vol points."
                if steep else
                "Flat or inverted call skew shows upside call demand / squeeze pricing — be cautious capping upside cheaply with covered calls or bear call spreads."
                if inv_skew else
                "Moderate normal put skew across the smile."
            ),
        ))

    # 4. Term Structure Slope
    term_inv = False
    if len(term_pts) >= 2:
        front_d, front_iv = term_pts[0]
        back_d, back_iv = term_pts[-1]
        term_inv = front_iv > back_iv * 1.04
        slope_vp = back_iv - front_iv
        factors.append(_factor(
            "IV Term Structure",
            f"{'Backwardation' if term_inv else 'Contango'} ({front_d}d {front_iv:.0f}% → {back_d}d {back_iv:.0f}%)",
            "caution" if term_inv else "bullish",
            3 if term_inv else 2,
            "STRUCTURAL",
            (
                f"Front-month IV exceeds back-month by {abs(slope_vp):.1f} vol pts — the market is pricing an acute near-term event/stress; avoid unhedged front short-vol or consider calendars/waiting."
                if term_inv else
                f"Upward-sloping contango (+{slope_vp:.1f} vol pts) signals a calm vol curve where 35–90d structures enjoy orderly theta roll-down."
            ),
        ))

    # 5. Earnings Catalyst Check
    straddles_earn = earn_days is not None and 0 <= earn_days <= max(days_left(exp, dte), 1)
    if straddles_earn:
        factors.append(_factor(
            "Earnings Straddle Warning",
            f"Earnings in {int(earn_days or 0)}d (this expiry has {days_left(exp, dte)} days left)",
            "caution",
            3,
            "STRUCTURAL",
            f"This {exp} expiration sits AFTER earnings — expect elevated front IV now and a sharp IV crush plus gap risk through the announcement.",
        ))

    # 6. Bid-Ask Liquidity Friction
    wide_spread = spread_pct is not None and spread_pct >= 0.08
    if spread_pct is not None:
        factors.append(_factor(
            "Chain Liquidity & Spread",
            f"Median spread {spread_pct * 100:.1f}%",
            "caution" if wide_spread else "bullish",
            2 if wide_spread else 1,
            "STRUCTURAL",
            (
                "Wide bid-ask spreads will eat multi-leg edge if you cross the market — work patient mid-price limit orders or switch to a more liquid strike/expiration."
                if wide_spread else
                "Tight bid-ask spreads support clean multi-leg fills near mid."
            ),
        ))

    factors.sort(key=lambda x: -x["weight"])

    # Stance & Action
    if straddles_earn:
        stance, tone = f"EARNINGS EXPIRATION ({int(earn_days or 0)}D) · EVENT RISK", "warn"
    elif wide_spread and (spread_pct or 0) >= 0.15:
        stance, tone = "ILLIQUID SPREADS · EXECUTION DRAG", "bad"
    elif vol_rich and is_pos_gex:
        stance, tone = "RICH VOL + PINNING GEX · PREMIUM HARVEST", "good"
    elif vol_rich and is_neg_gex:
        stance, tone = "RICH VOL + NEGATIVE GEX · WIDE DEFINED RISK", "warn"
    elif vol_cheap and is_neg_gex:
        stance, tone = "CHEAP VOL + ACCEL GEX · CONVEXITY WINDOW", "info"
    elif vol_cheap:
        stance, tone = "CHEAP VOL · FAVOR DEBIT / CONVEXITY", "info"
    elif term_inv:
        stance, tone = "INVERTED TERM CURVE · NEAR-TERM STRESS", "warn"
    else:
        stance, tone = f"{dte}D BALANCED SURFACE", "info"

    em_txt = f" (±{em_pct:.1f}% / ±${em_usd:.2f} 1σ EM)" if (em_pct and em_usd) else (f" (±{em_pct:.1f}% 1σ EM)" if em_pct else "")
    headline = (
        f"{tk} {exp} ({dte} DTE) prices {atm_iv:.1f}% ATM IV{em_txt}"
        + (f" under {'+GEX pinning' if is_pos_gex else '-GEX accelerating' if is_neg_gex else 'neutral GEX'}" if net_gex is not None else "")
        + (f" with {'backwardated' if term_inv else 'contango'} term structure." if len(term_pts) >= 2 else ".")
        if atm_iv is not None else
        f"{tk} {exp} ({dte} DTE) options chain around {_px(spot)}."
    )

    what_you_see = []
    if c_wall or p_wall:
        what_you_see.append(
            f"Dealer walls frame {tk}: Put Wall ${p_wall:g} below, Call Wall ${c_wall:g} above"
            + (f", Gamma Flip at ${g_flip:g} (spot is {'above' if spot >= g_flip else 'below'} flip)." if g_flip else ".")
            if (p_wall and c_wall) else
            f"Key GEX anchor near ${(c_wall or p_wall):g}."
        )
    if atm_iv is not None:
        what_you_see.append(
            f"Smile & term: ATM IV {atm_iv:.1f}%"
            + (f" vs RV20 {rv20:.1f}% ({iv_vs_rv:.2f}x)" if (rv20 and iv_vs_rv) else "")
            + (f", 25Δ skew {skew:+.1f}vp" if skew is not None else "")
            + (f", {'inverted' if term_inv else 'contango'} curve." if len(term_pts) >= 2 else ".")
        )
    if em_usd and spot > 0:
        what_you_see.append(f"Market-implied 1σ range to {exp}: {_px(spot - em_usd)} – {_px(spot + em_usd)} (a market price, not a calibrated forecast).")

    # Personalized Course of Action
    if straddles_earn:
        primary = f"Do not sell tight short-dated wings across earnings ({int(earn_days or 0)}d). Either move to a post-earnings expiration, keep strict defined risk ≤ {_usd(risk_budget)}, or wait for IV crush."
    elif vol_rich:
        if acct == "tfsa":
            cw_hint = f" near the ${c_wall:g} Call Wall" if c_wall else ""
            primary = (
                f"Surface favors harvesting rich vol (IV/RV {iv_vs_rv:.2f}x), but credit spreads are TAXABLE-only. "
                f"In your TFSA, consider Shares + Covered Call{cw_hint} (if holding 100sh), or stage a paper Bull Put below ${p_wall:g} for a Taxable account."
                if p_wall else
                f"Surface favors harvesting rich vol (IV/RV {iv_vs_rv:.2f}x): in TFSA, avoid overpaying for naked long options — use Shares or Covered Calls, or evaluate Taxable spreads."
            )
        else:
            anchor = f" anchored below the ${p_wall:g} Put Wall" if p_wall else ""
            o1_note = " (aligns with 60–120d O1 wide-spread window)" if 55 <= dte <= 125 else f" (consider stepping out to 60–120 DTE for the tested O1 ETF spread window)"
            primary = f"Rich vol + steep skew favor defined-risk Bull Put spreads{anchor}{o1_note}, sized to max risk ≤ {_usd(risk_budget)}."
    elif vol_cheap:
        primary = f"Vol is cheap vs realized (IV/RV {iv_vs_rv:.2f}x) — favor defined-risk Debit Verticals or Long Options (TFSA legal) over selling thin credit, keeping max risk ≤ {_usd(risk_budget)}."
    else:
        primary = f"Balanced surface — click +B / -S on strikes around ±1σ ({_px(spot - (em_usd or 0))} / {_px(spot + (em_usd or 0))}) to stress-test a 1–4 leg 2D Price×IV heatmap before staging."

    return {
        "ticker": tk,
        "context_label": f"{dte}D CHAIN",
        "stance": stance,
        "stance_tone": tone,
        "headline": headline,
        "what_you_see": what_you_see,
        "course_of_action": {
            "primary": primary,
            "stop_hygiene": (
                f"Median spread is {spread_pct * 100:.1f}% — use limit orders inside mid, never market orders; cap max loss ≤ {_usd(risk_budget)}."
                if spread_pct is not None else
                f"Cap defined max risk at ≤ {_usd(risk_budget)} ({acct_lbl} rules enforced)."
            ),
            "target_focus": (
                f"Reference anchors: Put Wall ${p_wall:g} · Call Wall ${c_wall:g}" + (f" · Flip ${g_flip:g}" if g_flip else "")
                if (p_wall and c_wall) else
                "Use the T-shaped chain +B/-S buttons to build a structure and inspect its 2D Risk Surface."
            ),
            "invalidation": (
                f"Spot crossing the ${g_flip:g} Gamma Flip changes dealer hedging from {'pinning to accelerating' if is_pos_gex else 'accelerating to pinning'}."
                if g_flip else
                "Re-check surface if ATM IV or underlying spot shifts beyond ±1σ."
            ),
        },
        "personal_pills": [
            {"label": "Acct", "value": acct_lbl, "tone": "good" if acct == "tfsa" else ""},
            {"label": "Budget", "value": _usd(risk_budget), "tone": ""},
            {"label": "Spread", "value": f"{spread_pct * 100:.1f}%" if spread_pct is not None else "n/a", "tone": "warn" if wide_spread else "good"},
        ],
        "factors": factors[:6],
        "disclaimer": "GEX sign assumes dealers are short calls / long puts (unchecked). Market IV is a price, not a forecast.",
    }


# ── 3. Multi-Leg Position & 2D Price×IV Heatmap Read ─────────────────────────


def build_position_heatmap_read(
    analysis: Mapping[str, Any],
    *,
    profile: Any = None,
) -> Dict[str, Any]:
    """Diagnose Greek dominance, 2D Price×IV stress cells, friction, and account fit for staged/scanned legs."""
    tk = str(analysis.get("ticker") or "").upper()
    struct_name = str(analysis.get("structure_name") or "Custom Structure")
    spot = float(_f(analysis.get("spot"), 0.0) or 0.0)
    is_credit = bool(analysis.get("is_credit"))
    tfsa_ok = bool(analysis.get("tfsa_legal"))
    fric = float(_f(analysis.get("friction_pct"), 0.0) or 0.0)
    max_risk = float(_f(analysis.get("max_risk_usd"), 0.0) or 0.0)
    max_prof = _f(analysis.get("max_profit_usd"))
    dd = float(_f(analysis.get("delta_dollars"), 0.0) or 0.0)
    theta = float(_f(analysis.get("theta_per_day_usd"), 0.0) or 0.0)
    vega = float(_f(analysis.get("vega_per_1pct_usd"), 0.0) or 0.0)
    pop = float(_f(analysis.get("pop_mkt"), 0.5) or 0.5)
    bes = [float(b) for b in (analysis.get("breakevens") or []) if _f(b) is not None]
    ladder = analysis.get("ladder") or {}

    acct = str(_get(profile, "account_type", "tfsa") or "tfsa").lower()
    acct_lbl = "TFSA" if acct == "tfsa" else "Taxable"
    risk_budget = float(_get(profile, "risk_budget_usd", 300.0) or 300.0)

    # Scan 2D Price × IV grid directly for worst/best cells & pure IV sensitivity
    # The grid's axes are fractions (0.15 is a 15% move); every sentence below speaks in percent.
    p_shocks = [float(x) * 100.0 for x in (analysis.get("grid_price_shocks") or [])]
    iv_shocks = [float(x) * 100.0 for x in (analysis.get("grid_iv_shocks") or [])]
    grid = analysis.get("grid_pnl") or []
    worst_cell: Optional[Tuple[float, float, float]] = None  # (pnl, p_shk, iv_shk)
    best_cell: Optional[Tuple[float, float, float]] = None
    iv_up_at_0: Optional[float] = None
    iv_dn_at_0: Optional[float] = None
    if p_shocks and iv_shocks and grid:
        c0 = min(range(len(p_shocks)), key=lambda i: abs(p_shocks[i]))
        for ri, ivs in enumerate(iv_shocks):
            row = grid[ri] if ri < len(grid) else []
            for ci, ps in enumerate(p_shocks):
                if ci >= len(row):
                    continue
                val = _f(row[ci])
                if val is None:
                    continue
                if worst_cell is None or val < worst_cell[0]:
                    worst_cell = (val, ps, ivs)
                if best_cell is None or val > best_cell[0]:
                    best_cell = (val, ps, ivs)
            if c0 < len(row) and _f(row[c0]) is not None:
                if ivs > 0 and iv_up_at_0 is None:
                    iv_up_at_0 = float(row[c0])
                if ivs < 0:
                    iv_dn_at_0 = float(row[c0])

    # Greek dominance diagnosis
    abs_d_1pct = abs(dd) * 0.01  # $ move per 1% spot change
    abs_v_5pt = abs(vega) * 5.0  # $ move per 5% IV shift
    abs_th_5d = abs(theta) * 5.0 # $ carry over 5 days
    if abs_v_5pt > max(abs_d_1pct, abs_th_5d) * 1.15 and abs(vega) >= 2.0:
        driver = "Vega-dominant"
        driver_why = f"A ±5% IV shift moves P&L by ~{_usd(abs_v_5pt)} ({'hurts on vol spike' if vega < 0 else 'hurts on IV crush'}), dominating daily theta ({signed_usd(theta, 2)}/d)."
    elif abs_th_5d > abs_d_1pct * 1.25 and abs(theta) >= 1.0:
        driver = "Theta-harvest" if theta > 0 else "Theta-bleed"
        driver_why = (
            f"Positive time decay (+${theta:.2f}/day) is the primary P&L engine as long as {tk} stays inside breakevens."
            if theta > 0 else
            f"Negative time decay (${theta:.2f}/day) erodes ${_usd(abs_th_5d)} every 5 days — this structure needs a prompt directional move."
        )
    else:
        driver = "Directional Delta"
        driver_why = f"1% spot move swings P&L by ~${abs_d_1pct:.0f} (Δ$ {dd:+.0f}) — directional timing matters most here."

    tfsa_block = (acct == "tfsa" and not tfsa_ok)
    over_budget = max_risk > risk_budget * 1.01
    high_fric = fric >= 0.12
    legs_list = analysis.get("legs") or []
    is_multi_leg = len(legs_list) >= 2

    factors: List[Dict[str, Any]] = [
        _factor(
            "Primary Greek Driver",
            f"{driver} · Δ{signed_usd(dd)} · Θ{signed_usd(theta, 2)}/d · V{signed_usd(vega, 1)}",
            "bullish" if (theta > 0 and not high_fric) else "caution" if (theta < -5 or vega < -15) else "info",
            3,
            "STRUCTURAL",
            driver_why,
        ),
    ]
    if worst_cell is not None and best_cell is not None:
        w_px_pct = worst_cell[1] * 100.0 if abs(worst_cell[1]) <= 2.0 else worst_cell[1]
        w_iv_pct = worst_cell[2] * 100.0 if abs(worst_cell[2]) <= 2.0 else worst_cell[2]
        factors.append(_factor(
            "2D Heatmap Stress Range",
            f"Worst {signed_usd(worst_cell[0])} ({w_px_pct:+.0f}% px, {w_iv_pct:+.0f}% IV) · Best {signed_usd(best_cell[0])}",
            "caution" if abs(worst_cell[0]) > risk_budget else "info",
            3,
            "STRUCTURAL",
            f"Across the 2D Price×IV surface, your steepest drawdown occurs at {w_px_pct:+.0f}% spot with {w_iv_pct:+.0f}% IV shock"
            + (f"; flat-spot IV shock swings P&L from {signed_usd(iv_up_at_0)} (IV+) to {signed_usd(iv_dn_at_0)} (IV-)." if (iv_up_at_0 is not None and iv_dn_at_0 is not None) else "."),
        ))
    if bes and spot > 0:
        near_be = min(bes, key=lambda b: abs(b - spot))
        be_dist = (near_be / spot - 1.0) * 100.0
        factors.append(_factor(
            "Breakeven Cushion",
            f"${near_be:.2f} ({_spct(be_dist)}) · Mkt Δ-PoP {pop * 100:.0f}%",
            "bullish" if (is_credit and abs(be_dist) >= 5.0) else "caution" if (not is_credit and abs(be_dist) >= 6.0) else "neutral",
            2,
            "UNCHECKED",
            f"Nearest breakeven sits {_spct(be_dist)} from spot ({_px(spot)}); Mkt Δ-PoP ({pop * 100:.0f}%) is market-implied, not a calibrated forecast.",
        ))
    factors.append(_factor(
        "Execution Friction",
        f"{fric * 100:.1f}% of {'credit' if is_credit else 'debit'}",
        "caution" if high_fric else "bullish",
        3 if high_fric else 1,
        "STRUCTURAL",
        (
            "Spread friction exceeds 12% — crossing the bid/ask destroys expectancy; work Step 1 limit only and walk away if unfilled."
            if high_fric else
            "Bid-ask friction is contained under 12%."
        ),
    ))
    if tfsa_block or over_budget:
        issues = []
        if tfsa_block:
            issues.append("not TFSA-legal (requires Taxable margin)")
        if over_budget:
            issues.append(f"max risk {_usd(max_risk)} exceeds your {_usd(risk_budget)} budget")
        factors.append(_factor(
            "Account & Budget Gate",
            " · ".join(issues),
            "caution",
            3,
            "STRUCTURAL",
            "Adjust strike width, switch to a TFSA-legal vehicle, or keep this structure paper-only."
            if is_multi_leg else
            "Choose a lower-cost strike, switch to a defined-risk spread (Taxable), or keep this structure paper-only.",
        ))

    if tfsa_block:
        stance, tone = "TAXABLE ONLY · BLOCKED IN TFSA", "warn"
        primary = f"This {struct_name} cannot be traded in your TFSA. Stage in a Taxable account, log to Paper to study, or rebuild with TFSA-legal long options / covered call."
    elif high_fric and over_budget:
        stance, tone = "SKIP OR REBUILD · HIGH FRICTION + OVER BUDGET", "bad"
        fix_hint = "Narrow strikes" if is_multi_leg else "Pick a lower-cost strike"
        primary = f"Two red flags: friction ({fric * 100:.1f}%) is high and max risk ({_usd(max_risk)}) exceeds your {_usd(risk_budget)} budget. {fix_hint} or pick a tighter liquid expiry."
    elif high_fric:
        stance, tone = "WIDE SPREAD · STRICT LIMIT ONLY", "warn"
        primary = f"Friction eats {fric * 100:.1f}% of edge. Do not pay natural cross — rest at {ladder.get('step1_label') or 'mid'} and abort if unfilled."
    elif over_budget:
        if is_multi_leg:
            stance, tone = "OVER RISK BUDGET · NARROW WIDTH", "warn"
            primary = f"Max risk ({_usd(max_risk)}) is above your {_usd(risk_budget)} per-trade budget — tighten wing width or stay paper-only."
        else:
            stance, tone = "OVER RISK BUDGET · LOWER COST STRIKE", "warn"
            primary = f"Max risk ({_usd(max_risk)}) is above your {_usd(risk_budget)} per-trade budget — choose a cheaper strike, use a debit spread (Taxable), or stay paper-only."
    else:
        stance, tone = f"CLEAN {driver.upper()} STRUCTURE", "good"
        primary = f"Structure fits your {acct_lbl} & {_usd(risk_budget)} budget with clean {fric * 100:.1f}% friction. Enter patiently via the walk-away limit ladder."

    rr_txt = f" · Max Profit {_usd(max_prof)}" if max_prof is not None else ""
    headline = f"{tk} {struct_name} is {driver.lower()} ({'credit' if is_credit else 'debit'}, risk {_usd(max_risk)}{rr_txt}, friction {fric * 100:.1f}%)."
    w_px_txt = (worst_cell[1] * 100.0 if abs(worst_cell[1]) <= 2.0 else worst_cell[1]) if worst_cell else 0.0
    w_iv_txt = (worst_cell[2] * 100.0 if abs(worst_cell[2]) <= 2.0 else worst_cell[2]) if worst_cell else 0.0
    return {
        "ticker": tk,
        "context_label": "2D RISK SURFACE",
        "stance": stance,
        "stance_tone": tone,
        "headline": headline,
        "what_you_see": [
            f"Heatmap bounds: best {signed_usd(best_cell[0])} vs worst {signed_usd(worst_cell[0])} (at {w_px_txt:+.0f}% spot, {w_iv_txt:+.0f}% IV)." if (best_cell and worst_cell) else "2D grid shows instant P&L across simultaneous spot and IV shocks.",
            driver_why,
        ],
        "course_of_action": {
            "primary": primary,
            "stop_hygiene": str(ladder.get("abort_label") or f"Never cross beyond walk-away limit; max defined loss {_usd(max_risk)}."),
            "target_focus": str(ladder.get("step1_label") or "Work mid-price limit orders first."),
            "invalidation": f"Breakeven breached at {', '.join(_px(b) for b in bes)}." if bes else "",
        },
        "personal_pills": [
            {"label": "TFSA", "value": "OK" if tfsa_ok else "TAX ONLY", "tone": "good" if tfsa_ok else "warn"},
            {"label": "Risk", "value": f"{_usd(max_risk)} / {_usd(risk_budget)}", "tone": "bad" if over_budget else "good"},
            {"label": "Fric", "value": f"{fric * 100:.1f}%", "tone": "warn" if high_fric else "good"},
        ],
        "factors": factors,
        "disclaimer": "2D surface uses Black-Scholes shock repricing; market PoP is implied, not a forecast.",
    }


# ── 4. Payoff & SVI Probability Sandbox Read (Per Vehicle) ───────────────────


def build_sandbox_reads(
    express: Mapping[str, Any],
    *,
    profile: Any = None,
) -> List[Dict[str, Any]]:
    """Build a tailored Sandbox Chart Read for each candidate vehicle in `build_desk_express`."""
    tk = str(express.get("ticker") or "").upper()
    spot = float(_f(express.get("spot"), 100.0) or 100.0)
    iv_pct = float(_f(express.get("iv_pct"), 25.0) or 25.0)
    rnd_src = str(express.get("rnd_source") or "lognormal")
    view = express.get("view") or {}
    direction = str(view.get("direction") or "BULLISH").upper()
    tgt_move = float(_f(view.get("target_move_pct"), 0.0) or 0.0)
    days = int(_f(view.get("horizon_days"), 30) or 30)
    risk_budget = float(_f(view.get("risk_budget_usd"), _get(profile, "risk_budget_usd", 300.0)) or 300.0)
    acct = str(view.get("account_type") or _get(profile, "account_type", "tfsa")).lower()
    acct_lbl = "TFSA" if acct == "tfsa" else "Taxable"

    curve = express.get("curve") or {}
    prices = [float(p) for p in (curve.get("prices") or [])]
    pdf = [float(p) for p in (curve.get("pdf_norm") or [])]
    vp_all = curve.get("vehicle_payoffs") or []
    at_target = curve.get("pnl_at_target") or []
    tgt_px = float(_f(curve.get("target_price"), spot * (1.0 + tgt_move)) or spot)
    vehicles = express.get("vehicles") or []
    rec_veh = next((v for v in vehicles if v.get("recommended")), vehicles[0] if vehicles else None)

    # 1σ market-implied move over `days`
    sigma_move = (iv_pct / 100.0) * math.sqrt(max(days, 1) / 365.0)
    tgt_sigmas = abs(tgt_move) / sigma_move if sigma_move > 1e-6 else 0.0
    pdf_sum = sum(pdf) if pdf else 1.0

    reads: List[Dict[str, Any]] = []
    for idx, v in enumerate(vehicles):
        vname = str(v.get("vehicle") or "Vehicle")
        is_rec = bool(v.get("recommended"))
        tfsa_ok = bool(v.get("tfsa_legal"))
        risk_u = float(_f(v.get("capital_at_risk_usd"), 0.0) or 0.0)
        fric = float(_f(v.get("friction_pct_of_reward"), 0.0) or 0.0)
        ev_net = float(_f(v.get("ev_view_net_usd"), 0.0) or 0.0)
        pop_v = float(_f(v.get("pop_view"), 0.0) or 0.0)
        th_d = float(_f(v.get("theta_per_day_usd"), 0.0) or 0.0)
        dd = float(_f(v.get("delta_dollars"), 0.0) or 0.0)
        caution = str(v.get("caution") or "")

        pnl_arr = vp_all[idx] if idx < len(vp_all) else (curve.get("share_pnl") or [])
        profit_mass = (
            sum(pdf[i] for i in range(min(len(pdf), len(pnl_arr))) if float(pnl_arr[i]) > 0) / max(pdf_sum, 1e-9)
            if (pdf and pnl_arr) else pop_v
        )
        # P&L at user's target price: the exact figure when the builder sent one, else the nearest drawn point
        pnl_at_tgt: Optional[float] = _f(at_target[idx]) if idx < len(at_target) else None
        if pnl_at_tgt is None and prices and pnl_arr and len(prices) == len(pnl_arr):
            ti = min(range(len(prices)), key=lambda i: abs(prices[i] - tgt_px))
            pnl_at_tgt = float(pnl_arr[ti])

        own_shares = " from the sold call alone, your 100 shares not included" if vname == "Covered Call" else ""
        factors = [
            _factor(
                "Target vs Market 1σ Cone",
                f"Target {tgt_move * 100:+.0f}% ({_px(tgt_px)}) = {tgt_sigmas:.2f}σ of {days}d IV ({sigma_move * 100:.1f}%)",
                "caution" if tgt_sigmas >= 1.5 else "bullish" if tgt_sigmas <= 0.9 else "info",
                3,
                "UNCHECKED",
                (
                    f"Your {tgt_move * 100:+.0f}% target sits {tgt_sigmas:.1f} standard deviations out in the {rnd_src} tail — options need explosive convexity to overcome low probability."
                    if tgt_sigmas >= 1.5 else
                    f"Target sits inside the market's {days}d 1σ range (±{sigma_move * 100:.1f}%), where the blue probability density curve holds peak mass."
                ),
            ),
            _factor(
                "Curve Profit Mass vs View EV",
                f"Mkt Profit Zone {profit_mass * 100:.0f}% · View EV {signed_usd(ev_net)} · Win {pop_v * 100:.0f}%",
                "bullish" if ev_net > 0 else "bearish",
                3,
                "STRUCTURAL",
                f"Where the gold {vname} line sits above $0 covers ~{profit_mass * 100:.0f}% of the blue {rnd_src} density mass"
                + (f", paying {_usd(pnl_at_tgt)} if {tk} hits your {_px(tgt_px)} target." if pnl_at_tgt is not None else "."),
            ),
            _factor(
                "Friction & Carry Drag",
                f"Fric {fric:.1f}% · Θ {signed_usd(th_d, 2)}/day · Δ$ {dd:+.0f}",
                "caution" if (fric >= 12.0 or th_d <= -4.0) else "bullish",
                2,
                "STRUCTURAL",
                (
                    f"Bid-ask friction ({fric:.1f}%) and theta bleed ({signed_usd(th_d, 2)}/d) heavily tax this vehicle over {days}d."
                    if (fric >= 12.0 or th_d <= -4.0) else
                    f"Low friction ({fric:.1f}%) preserves payoff efficiency across your {days}d horizon."
                ),
            ),
        ]
        if caution:
            factors.append(_factor("Vehicle Caution", vname, "caution", 2, "STRUCTURAL", caution))

        if acct == "tfsa" and not tfsa_ok:
            stance, tone = "NOT TFSA-LEGAL · SWITCH VEHICLE", "warn"
            primary = f"{vname} requires a Taxable margin account. Pick a TFSA-legal row (like {rec_veh.get('vehicle') if rec_veh else 'Shares'}) instead."
        elif is_rec and ev_net > 0:
            stance, tone = f"TOP VEHICLE · {vname.upper()}", "good"
            primary = f"{vname} best fits your {direction.lower()} {tgt_move * 100:+.0f}% / {days}d thesis in {acct_lbl} with {_usd(risk_u)} at risk and {fric:.1f}% friction."
        elif ev_net <= 0:
            stance, tone = "NEGATIVE VIEW EV · DO NOT TRADE", "bad"
            primary = f"Even if your {tgt_move * 100:+.0f}% view is right, {vname} projects negative net EV ({signed_usd(ev_net)}) after friction/theta. Switch to {rec_veh.get('vehicle') if rec_veh else 'Shares'} or skip."
        else:
            stance, tone = f"RUNNER-UP · {vname.upper()}", "info"
            primary = f"{vname} works, but {rec_veh.get('vehicle') if rec_veh else 'the recommended row'} beats it on friction/risk-adjusted EV for this exact view."

        headline = (
            f"For {tk} {direction.lower()} to {_px(tgt_px)} in {days}d ({tgt_sigmas:.1f}σ), {vname} "
            + (f"yields {_usd(pnl_at_tgt)} at target " if pnl_at_tgt is not None else "")
            + f"with {signed_usd(ev_net)} view EV and {profit_mass * 100:.0f}% density in the green."
        )
        reads.append({
            "ticker": tk,
            "context_label": f"SANDBOX · {days}D",
            "stance": stance,
            "stance_tone": tone,
            "headline": headline,
            "what_you_see": [
                f"Blue bell curve = {rnd_src} market-implied terminal probability at {iv_pct:.1f}% IV (1σ = ±{sigma_move * 100:.1f}%).",
                f"Gold payoff line = {vname} horizon P&L{own_shares} (max risk {_usd(risk_u)}; green shading = profit zone covering ~{profit_mass * 100:.0f}% of market density).",
            ],
            "course_of_action": {
                "primary": primary,
                "stop_hygiene": f"Budget check: {_usd(risk_u)} risk vs your {_usd(risk_budget)} target budget ({acct_lbl}).",
                "target_focus": f"Copy the Walk-Away Ticket on the right and work limit fills only (friction {fric:.1f}%).",
                "invalidation": f"If {tk} does not move toward {_px(tgt_px)} inside {days}d, theta ({signed_usd(th_d, 2)}/d) erodes option vehicles." if th_d < -0.5 else "",
            },
            "personal_pills": [
                {"label": "Vehicle", "value": vname, "tone": "good" if is_rec else ""},
                {"label": "TFSA", "value": "OK" if tfsa_ok else "TAX", "tone": "good" if tfsa_ok else "warn"},
                {"label": "Target", "value": f"{tgt_sigmas:.1f}σ", "tone": "warn" if tgt_sigmas >= 1.5 else ""},
            ],
            "factors": factors,
            "disclaimer": "Market density (SVI/lognormal) reflects what options charge — not a directional forecast.",
        })
    return reads


# ── 5. Sectors & Relative Rotation Graph (RRG) Read ──────────────────────────


def build_rrg_read(
    sector_rows: Sequence[Mapping[str, Any]],
    *,
    regime_posture: Optional[str] = None,
) -> Dict[str, Any]:
    """Synthesize Tab 2 RRG quadrants, 5-week comet acceleration tails, and TFSA Core alignment."""
    leading: List[Dict[str, Any]] = []
    improving: List[Dict[str, Any]] = []
    weakening: List[Dict[str, Any]] = []
    lagging: List[Dict[str, Any]] = []
    core_rows: List[Dict[str, Any]] = []

    for r in sector_rows or []:
        x = _f(r.get("rs_63d_pct"))
        rs21 = _f(r.get("rs_21d_pct"))
        if x is None or rs21 is None:
            continue
        y = rs21 - x / 3.0
        wt = float(_f(r.get("weight"), 0.0) or 0.0)
        item: Dict[str, Any] = {
            "etf": str(r.get("etf") or ""),
            "name": str(r.get("name") or ""),
            "x": x,
            "y": y,
            "weight": wt,
            "posture": str(r.get("posture") or ""),
            "pct200": _f(r.get("pct_above_200d")),
        }
        if wt > 0:
            core_rows.append(item)
        if x >= 0 and y >= 0:
            leading.append(item)
        elif x < 0 and y >= 0:
            improving.append(item)
        elif x >= 0 and y < 0:
            weakening.append(item)
        else:
            lagging.append(item)

    total = len(leading) + len(improving) + len(weakening) + len(lagging)
    if total == 0:
        return {
            "context_label": "RRG MAP",
            "stance": "NO SECTOR DATA",
            "stance_tone": "muted",
            "headline": "Sector relative-strength history is empty — run Update prices to populate the RRG map.",
            "what_you_see": [],
            "course_of_action": {"primary": "Click Update prices to refresh sector ETF OHLCV history."},
            "factors": [],
            "disclaimer": "Relative strength vs SPY over 1m and 3m horizons.",
        }

    leading.sort(key=lambda r: -(r["x"] + r["y"]))
    improving.sort(key=lambda r: -r["y"])
    weakening.sort(key=lambda r: r["y"])
    lagging.sort(key=lambda r: r["x"] + r["y"])

    lead_names = [r["etf"] for r in leading[:4]]
    imp_names = [r["etf"] for r in improving[:3]]
    weak_names = [r["etf"] for r in weakening[:3]]
    lag_names = [r["etf"] for r in lagging[:3]]

    core_in_lead = [r for r in core_rows if r["x"] >= 0 and r["y"] >= 0]
    core_in_weak = [r for r in core_rows if r["y"] < 0]
    breadth_bull = len(leading) + len(improving)

    factors = [
        _factor(
            "Leading Quadrant (Top-Right)",
            f"{len(leading)}/{total}: {', '.join(lead_names) or 'None'}",
            "bullish" if leading else "caution",
            3,
            "STRUCTURAL",
            "Sectors outperforming SPY on 3m RS AND accelerating on 1m momentum — highest-probability hunting ground for long equity & bullish spreads.",
        ),
        _factor(
            "Improving Quadrant (Top-Left)",
            f"{len(improving)}/{total}: {', '.join(imp_names) or 'None'}",
            "info" if improving else "neutral",
            2,
            "STRUCTURAL",
            "Former laggards turning upward in relative momentum — early rotation candidates to watch for breakouts before they crowd.",
        ),
        _factor(
            "Weakening / Lagging Drag",
            f"{len(weakening)} Weak ({', '.join(weak_names) or '—'}) · {len(lagging)} Lag ({', '.join(lag_names) or '—'})",
            "caution" if (len(weakening) + len(lagging)) > breadth_bull else "neutral",
            2,
            "STRUCTURAL",
            "Avoid chasing fresh long breakouts in weakening tails losing momentum or lagging sectors underperforming SPY.",
        ),
    ]
    if core_rows:
        factors.append(_factor(
            "Your TFSA Core Alignment",
            f"{len(core_in_lead)}/{len(core_rows)} Core ETFs Leading" + (f" · {len(core_in_weak)} losing steam" if core_in_weak else ""),
            "bullish" if len(core_in_lead) >= len(core_in_weak) else "caution",
            3,
            "STRUCTURAL",
            "Core sleeves (" + ", ".join(f"{r['etf']} {r['weight']*100:.0f}%" for r in core_rows) + ") "
            + ("sit solidly in leadership." if len(core_in_lead) >= len(core_in_weak) else "have exposure rotating into weakening/lagging quadrants — monitor next monthly rebalance."),
        ))

    posture_u = str(regime_posture or "").upper()
    is_risk_off = posture_u == "RISK_OFF"
    core_etf_set = {r["etf"] for r in core_rows}
    non_core_fading = [e for e in (weak_names + lag_names[:2]) if e not in core_etf_set]
    core_cooling = [r["etf"] for r in core_in_weak]

    if is_risk_off:
        stance, tone = f"DEFENSIVE RELATIVE LEADERSHIP (RISK_OFF · {len(leading)} LEADING VS SPY)", "warn"
        primary = (
            f"Market regime is RISK_OFF — 'Leading' ({', '.join(lead_names) or 'none'}) only means relative strength vs a weak SPY. "
            "Stay in Core TFSA + SGOV defensive buffer and avoid chasing aggressive discretionary longs."
        )
    elif len(leading) >= 4:
        stance, tone = f"BROAD LEADERSHIP · {len(leading)} SECTORS LEADING", "good"
        primary = f"Focus new long setups inside Leading clusters ({', '.join(lead_names)}) and scan Improving names ({', '.join(imp_names) or 'none'}) for early rotation."
    elif len(leading) <= 1 and len(lagging) >= 4:
        stance, tone = "NARROW / DEFENSIVE ROTATION", "warn"
        primary = "Leadership is thin across sectors — stay selective, respect cash/SGOV buffer, and avoid broad beta chasing."
    else:
        stance, tone = "SELECTIVE SECTOR ROTATION", "info"
        primary = f"Concentrate ideas in Leading ({', '.join(lead_names) or 'none'}) and Improving ({', '.join(imp_names) or 'none'}) sectors; skip Lagging ({', '.join(lag_names) or 'none'})."

    what_you_see = [
        f"Top-right Leaders (★ = Core TFSA): {', '.join(lead_names) or 'none currently'}; comet tails show 5-week clockwise rotation.",
        f"Emerging rotation (Improving): {', '.join(imp_names) or 'none'} · Non-core Fading/Avoid: {', '.join(non_core_fading) or 'none'}.",
    ]
    if core_cooling:
        what_you_see.append(
            f"Core TFSA sleeve (12-1m horizon) cooling on 5-week RRG: {', '.join(core_cooling)} — follow monthly rebalance rules rather than whipsawing on weekly tails."
        )

    return {
        "context_label": "RRG MAP",
        "stance": stance,
        "stance_tone": tone,
        "headline": f"{len(leading)} sectors Lead ({', '.join(lead_names) or 'none'}), {len(improving)} Improve, {len(weakening)} Weaken, and {len(lagging)} Lag vs SPY.",
        "what_you_see": what_you_see,
        "course_of_action": {
            "primary": primary,
            "stop_hygiene": "Click any Leading/Improving ETF dot to inspect its multi-timeframe Evidence Card before entering single-stock names.",
            "target_focus": "Take profits or tighten stops when a sector's comet tail hooks downward into Weakening.",
        },
        "personal_pills": [
            {"label": "Leading", "value": str(len(leading)), "tone": "warn" if is_risk_off else ("good" if leading else "warn")},
            {"label": "Improving", "value": str(len(improving)), "tone": ""},
            {"label": "Core Aligned", "value": f"{len(core_in_lead)}/{len(core_rows)}" if core_rows else "Cash", "tone": "good" if core_in_lead else ""},
        ],
        "factors": factors,
        "disclaimer": "RRG plots 3m RS (X) against 1m-vs-3m acceleration (Y) relative to SPY.",
    }


# ── 6. Ghost Race & Book Equity Curve Read ───────────────────────────────────


def build_ghost_race_read(
    race: Optional[Mapping[str, Any]],
    *,
    heat: Optional[Mapping[str, Any]] = None,
    sleeve_guard: Optional[Mapping[str, Any]] = None,
    profile: Any = None,
) -> Dict[str, Any]:
    """Synthesize Tab 4 Ghost Race equity curve, portfolio heat, and Core Sleeve drawdown guard."""
    rc = race or {}
    vm_ret = _f(rc.get("vm_ret_pct"))
    spy_ret = _f(rc.get("spy_ret_at_vm_end_pct"), _f(rc.get("spy_ret_pct")))    # SPY over the sleeve's own dates
    real_ret = _f(rc.get("real_ret_pct"))
    cash_boost = _f(rc.get("vm_cash_only_boost_pct"), 0.0) or 0.0
    ht = heat or {}
    used_heat = _f(ht.get("total_heat_usd"), _f(ht.get("open_heat_usd"), 0.0)) or 0.0
    cap_heat = _f(ht.get("heat_cap_usd"), _f(ht.get("max_heat_usd"), 0.0)) or 0.0
    rem_heat = _f(ht.get("remaining_heat_usd"), max(0.0, cap_heat - used_heat)) or 0.0
    heat_pct = _f(ht.get("heat_pct"))
    if heat_pct is None:
        heat_pct = (used_heat / cap_heat * 100.0) if cap_heat > 0 else 0.0
    elif cap_heat > 0:
        heat_pct = (used_heat / cap_heat * 100.0)
    guard = sleeve_guard or {}
    guard_state = str(guard.get("state") or guard.get("status") or "NORMAL").upper()

    if vm_ret is None or spy_ret is None:
        return {
            "context_label": "EQUITY CURVE",
            "stance": "NO RACE HISTORY",
            "stance_tone": "muted",
            "headline": ("The sleeve's returns in this window are a locked forward read, so there is nothing to compare."
                         if (spy_ret is not None and rc.get("dates")) else
                         "Ghost Race curve needs local OHLCV history to compare VM_OUTLOOK+SGOV against SPY."),
            "what_you_see": [],
            "course_of_action": {"primary": "Run Update prices to generate the benchmark comparison."},
            "factors": [],
            "disclaimer": "Historical simulated sleeve vs SPY baseline; never shows locked forward study returns.",
        }

    spread = vm_ret - spy_ret
    # The sleeve's line stops before its locked forward read; both returns run to that same date
    through = f" to {str(rc['vm_through'])[:10]}" if rc.get("vm_through") else ""
    factors = [
        _factor(
            "Core Sleeve vs SPY Spread",
            f"VM+SGOV {_spct(vm_ret)} vs SPY {_spct(spy_ret)} ({_spct(spread)} active)",
            "bullish" if spread >= 0 else "caution",
            3,
            "STRUCTURAL",
            f"The Core TFSA sleeve (including +{cash_boost:.1f}% T-bill cash cushion) is {'outperforming' if spread >= 0 else 'trailing'} SPY by {abs(spread):.1f}% over this curve.",
        ),
        _factor(
            "Portfolio Heat Utilization",
            f"{_usd(used_heat)} / {_usd(cap_heat)} ({heat_pct:.0f}% used)",
            "caution" if heat_pct >= 80 else "bullish",
            3 if heat_pct >= 80 else 2,
            "STRUCTURAL",
            (
                f"Portfolio risk is running near your cap — only {_usd(rem_heat)} of fresh risk capacity remains."
                if heat_pct >= 80 else
                f"Comfortable risk headroom: {_usd(rem_heat)} remains available for new high-conviction setups."
            ),
        ),
        _factor(
            "Core Sleeve Drawdown Guard",
            guard_state,
            (
                "caution"
                if guard_state in ("REVIEW", "PAUSE", "STOP", "HALT")
                else ("info" if guard_state in ("WAITING", "UNAVAILABLE", "PENDING") else "bullish")
            ),
            2,
            "STRUCTURAL",
            (
                "Awaiting first session after stop-rule start — no drawdown stop is active yet (docs/CORE_SLEEVE_STOP_RULES.md)."
                if guard_state in ("WAITING", "UNAVAILABLE", "PENDING")
                else f"Automated sleeve stop-rule state is {guard_state} (governed by docs/CORE_SLEEVE_STOP_RULES.md)."
            ),
        ),
    ]
    if real_ret is not None:
        real_vs_spy = real_ret - (_f(rc.get("spy_ret_pct"), spy_ret) or 0.0)      # your book runs to the last session
        factors.append(_factor(
            "Your Real Book vs Benchmark",
            f"Real {_spct(real_ret)} ({_spct(real_vs_spy)} vs SPY)",
            "bullish" if real_vs_spy >= 0 else "caution",
            2,
            "STRUCTURAL",
            f"Your logged picks are {'beating' if real_vs_spy >= 0 else 'lagging'} SPY by {abs(real_vs_spy):.1f}% over the tracked period.",
        ))

    guard_triggered = guard_state in ("REVIEW", "PAUSE", "STOP", "HALT")
    guard_pending = guard_state in ("WAITING", "UNAVAILABLE", "PENDING")
    if heat_pct >= 85:
        stance, tone = "NEAR HEAT CAP · PROTECT CAPITAL", "warn"
        primary = f"Pause adding new discretionary risk until open heat drops below 70% ({_usd(rem_heat)} left); focus on managing active stops."
    elif guard_triggered:
        stance, tone = f"SLEEVE GUARD: {guard_state}", "warn"
        primary = f"Respect the {guard_state} drawdown stop rule on the Core TFSA sleeve before increasing equity exposure."
    elif spread >= 0:
        stance, tone = "CORE OUTPERFORMING · ROOM TO DEPLOY", "good"
        guard_note = " (Core sleeve stop guard is WAITING for its first session after rule start.)" if guard_pending else ""
        primary = f"Core + SGOV leads SPY by {_spct(spread)} with {_usd(rem_heat)} of open heat available for disciplined, evidence-backed setups.{guard_note}"
    else:
        stance, tone = "CORE TRAILING SPY · STAY DISCIPLINED", "info"
        primary = f"Core lags SPY by {abs(spread):.1f}% (often normal during high-beta narrow rallies when holding SGOV cash). Stick to rebalance cadence rather than abandoning risk rules."

    return {
        "context_label": "EQUITY CURVE",
        "stance": stance,
        "stance_tone": tone,
        "headline": f"VM_OUTLOOK+SGOV ({_spct(vm_ret)}) vs SPY ({_spct(spy_ret)}) = {_spct(spread)} spread{through} · Open heat {_usd(used_heat)}/{_usd(cap_heat)} · Guard {guard_state}.",
        "what_you_see": [
            f"Gold line (VM+SGOV) includes +{cash_boost:.1f}% T-bill yield cushion when defensive cash is held.",
            f"Your Real Book: {'not logged yet — log picks below to race the benchmark' if real_ret is None else _spct(real_ret) + ' over the same window'}.",
        ],
        "course_of_action": {
            "primary": primary,
            "stop_hygiene": f"Remaining risk capacity: {_usd(rem_heat)} (max single trade budget {_usd(float(_get(profile, 'risk_budget_usd', 300.0) or 300.0))}).",
            "target_focus": "Review monthly rebalance drift on Tab 1 rather than chasing short-term curve noise.",
        },
        "personal_pills": [
            {"label": "vs SPY", "value": _spct(spread), "tone": "good" if spread >= 0 else "warn"},
            {"label": "Heat Left", "value": _usd(rem_heat), "tone": "warn" if heat_pct >= 80 else "good"},
            {"label": "Guard", "value": guard_state, "tone": "warn" if guard_triggered else ("info" if guard_pending else "good")},
        ],
        "factors": factors,
        "disclaimer": "Benchmark curves are indexed to 100 from local OHLCV history.",
    }
