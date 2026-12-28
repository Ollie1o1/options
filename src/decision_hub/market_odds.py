"""Market-Implied Outcome Distribution (Equities) via SVI Risk-Neutral Density.

Pure, zero-I/O analytics layer over real two-sided option chains (`by_exp_calls`, `by_exp_puts`)
reusing `src.probability_lab.rnd` (Breeden-Litzenberger on SVI) and `src.probability_lab.structures`.

Strict honesty rules (docs/PICK_TRUST.md C4):
  - Never fabricates quotes or substitutes a flat-vol lognormal fallback as SVI.
  - Marks `available=True` ONLY when `source == "svi"` and `fit_quality >= 0.50` on real two-sided
    OTM quotes spanning both sides of spot.
  - Labels every output explicitly as market-implied (risk-neutral) pricing — what your thesis
    must beat, not a directional forecast.
"""
from __future__ import annotations

import datetime as dt
import math
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.probability_lab.rnd import Density, rnd_from_smile
from src.probability_lab.structures import Structure, evaluate as eval_structure
from src.structure.chain_data import days_left

HONEST_MARKET_ODDS_LABEL: str = (
    "Market-implied (risk-neutral) pricing — what your thesis must beat, not a directional forecast."
)
MIN_SVI_STRIKES: int = 5
MIN_SVI_SIDE_STRIKES: int = 2
MIN_SVI_FIT_QUALITY: float = 0.50
IV_RICH_RATIO: float = 1.20
IV_CHEAP_RATIO: float = 0.90
RISK_FREE_RATE: float = 0.045


def _finite(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _pick_25d_iv(
    contracts: Sequence[Mapping[str, Any]],
    *,
    spot: float,
    is_put: bool,
) -> Optional[float]:
    """Find the liquid two-sided OTM option closest to |delta|=0.25 (within ±0.12) and return its IV."""
    pool: List[Tuple[float, float]] = []
    for c in contracts:
        bid = _finite(c.get("bid"))
        ask = _finite(c.get("ask"))
        k = _finite(c.get("strike"))
        iv = _finite(c.get("iv"))
        dl = _finite(c.get("delta"))
        if (
            bid is None
            or ask is None
            or k is None
            or iv is None
            or dl is None
            or bid <= 0.0
            or ask < bid
            or not (0.02 <= iv <= 4.0)
        ):
            continue
        if is_put and k > spot * 1.01:
            continue
        if (not is_put) and k < spot * 0.99:
            continue
        dist = abs(abs(dl) - 0.25)
        if dist <= 0.12:
            pool.append((dist, iv))
    if not pool:
        return None
    pool.sort(key=lambda x: x[0])
    return float(pool[0][1])


def fit_expiry_svi_density(
    *,
    calls: Sequence[Mapping[str, Any]],
    puts: Sequence[Mapping[str, Any]],
    spot_px: float,
    dte: int,
    risk_free_rate: float = RISK_FREE_RATE,
) -> Dict[str, Any]:
    """Fit a strict Breeden-Litzenberger SVI RND on one expiration's two-sided OTM smile.

    Rejects flat-vol `lognormal_fallback` or low-quality fits (`fit_quality < 0.50`) so callers
    never mistake a synthetic fallback for real market-implied density.
    """
    if dte < 5:
        return {
            "available": False,
            "density": None,
            "source": "unavailable",
            "fit_quality": None,
            "strikes_used": 0,
            "reason": f"DTE {dte} < 5 days (too short for stable SVI density).",
        }
    if not (math.isfinite(spot_px) and spot_px > 0.0):
        return {
            "available": False,
            "density": None,
            "source": "unavailable",
            "fit_quality": None,
            "strikes_used": 0,
            "reason": "Spot price unavailable.",
        }

    smile_pts: Dict[float, List[float]] = {}
    for c in list(puts) + list(calls):
        bid = _finite(c.get("bid"))
        ask = _finite(c.get("ask"))
        k = _finite(c.get("strike"))
        iv = _finite(c.get("iv"))
        ot = str(c.get("type") or "").strip().lower()
        if (
            bid is None
            or ask is None
            or k is None
            or iv is None
            or bid <= 0.0
            or ask < bid
            or k <= 0.0
            or not (0.03 <= iv <= 3.5)
        ):
            continue
        if (ot == "put" and k <= spot_px * 1.02) or (ot == "call" and k >= spot_px * 0.98):
            smile_pts.setdefault(k, []).append(iv)

    ks = sorted(smile_pts.keys())
    n_below = sum(1 for k in ks if k < spot_px)
    n_above = sum(1 for k in ks if k > spot_px)
    if len(ks) < MIN_SVI_STRIKES or n_below < MIN_SVI_SIDE_STRIKES or n_above < MIN_SVI_SIDE_STRIKES:
        return {
            "available": False,
            "density": None,
            "source": "unavailable",
            "fit_quality": None,
            "strikes_used": len(ks),
            "reason": (
                f"Insufficient two-sided OTM smile quotes ({len(ks)} strikes; "
                f"{n_below} below / {n_above} above spot — need >= {MIN_SVI_STRIKES} spanning both wings)."
            ),
        }

    ivs = [float(median(smile_pts[k])) for k in ks]
    conf: Dict[str, Any] = {}
    try:
        dens = rnd_from_smile(ks, ivs, float(dte) / 365.0, float(spot_px), float(risk_free_rate), confidence_out=conf)
    except Exception as exc:  # noqa: BLE001 - never crash evaluation on malformed surface
        return {
            "available": False,
            "density": None,
            "source": "unavailable",
            "fit_quality": None,
            "strikes_used": len(ks),
            "reason": f"SVI fit error: {exc}",
        }

    src = str(conf.get("source") or "lognormal_fallback")
    fq = _finite(conf.get("fit_quality"))
    if src != "svi" or fq is None or fq < MIN_SVI_FIT_QUALITY:
        return {
            "available": False,
            "density": None,
            "source": src,
            "fit_quality": fq,
            "strikes_used": len(ks),
            "reason": (
                "SVI fit rejected (fell back to lognormal or fit quality < 0.50); "
                "refusing to display fabricated market-implied distribution."
            ),
        }

    if not (np.all(np.isfinite(dens.pdf)) and float(np.trapezoid(dens.pdf, dens.K)) > 0.0):
        return {
            "available": False,
            "density": None,
            "source": "unavailable",
            "fit_quality": fq,
            "strikes_used": len(ks),
            "reason": "Degenerate SVI density.",
        }

    return {
        "available": True,
        "density": dens,
        "source": "svi",
        "fit_quality": round(fq, 4),
        "strikes_used": len(ks),
        "reason": "",
    }


def fit_chain_svi_densities(
    *,
    by_exp_calls: Mapping[str, Sequence[Mapping[str, Any]]],
    by_exp_puts: Mapping[str, Sequence[Mapping[str, Any]]],
    spot_px: float,
    risk_free_rate: float = RISK_FREE_RATE,
) -> Dict[str, Dict[str, Any]]:
    """Fit SVI RND once per expiration so `market_odds` and `chain_ranker` share cached densities."""
    all_exps = sorted(set(by_exp_calls.keys()) | set(by_exp_puts.keys()))
    out: Dict[str, Dict[str, Any]] = {}
    for exp in all_exps:
        cs = list(by_exp_calls.get(exp) or ())
        ps = list(by_exp_puts.get(exp) or ())
        sample = cs[0] if cs else (ps[0] if ps else None)
        if sample is None:
            continue
        dte = int(sample.get("dte") or 0)
        fit = fit_expiry_svi_density(
            calls=cs, puts=ps, spot_px=spot_px, dte=dte, risk_free_rate=risk_free_rate
        )
        fit["dte"] = dte
        fit["expiration"] = exp
        out[exp] = fit
    return out


def summarize_expiry_surface(
    *,
    by_exp_calls: Mapping[str, Sequence[Mapping[str, Any]]],
    by_exp_puts: Mapping[str, Sequence[Mapping[str, Any]]],
    spot_px: float,
    earnings_days: Optional[int] = None,
    svi_fits: Optional[Mapping[str, Mapping[str, Any]]] = None,
    today: Optional[dt.date] = None,
) -> List[Dict[str, Any]]:
    """Compute per-expiry ATM IV, 25-delta skew, median spread, and earnings/event-inflation flags.

    `dte` counts from the day the quote was taken and prices it. `days_left` counts from `today`, as `earnings_days` does;
    only those two can be compared. Without `today` the quote is taken to be today's.
    """
    all_exps = sorted(set(by_exp_calls.keys()) | set(by_exp_puts.keys()))
    rows: List[Dict[str, Any]] = []
    for exp in all_exps:
        cs = list(by_exp_calls.get(exp) or ())
        ps = list(by_exp_puts.get(exp) or ())
        all_c = cs + ps
        if not all_c:
            continue
        dte = int(all_c[0].get("dte") or 0)
        left = int(days_left(exp, dte, today=today)) if today is not None else dte

        near_ivs: List[Tuple[float, float]] = []
        near_spreads: List[float] = []
        for c in all_c:
            k = _finite(c.get("strike"))
            iv = _finite(c.get("iv"))
            mid = _finite(c.get("mid"))
            sp_bps = _finite(c.get("spread_bps"))
            if k is None or spot_px <= 0.0:
                continue
            rel = abs(k - spot_px) / spot_px
            if rel <= 0.15:
                if iv is not None and 0.02 <= iv <= 4.0:
                    near_ivs.append((abs(k - spot_px), iv))
                if sp_bps is not None and mid is not None and mid > 0.05:
                    near_spreads.append(sp_bps)
        near_ivs.sort(key=lambda x: x[0])
        atm_iv: Optional[float] = float(median([v for _, v in near_ivs[:4]])) if near_ivs else None
        med_sp_bps: Optional[float] = round(float(median(near_spreads)), 1) if near_spreads else None

        p25_iv = _pick_25d_iv(ps, spot=spot_px, is_put=True)
        c25_iv = _pick_25d_iv(cs, spot=spot_px, is_put=False)
        skew_vp: Optional[float] = (
            round((p25_iv - c25_iv) * 100.0, 2) if (p25_iv is not None and c25_iv is not None) else None
        )

        fit_info = (svi_fits or {}).get(exp) or {}
        rows.append({
            "expiration": exp,
            "dte": dte,
            "days_left": left,
            "two_sided_count": len(all_c),
            "atm_iv": round(atm_iv, 4) if atm_iv is not None else None,
            "skew_25d_vp": skew_vp,
            "median_spread_bps": med_sp_bps,
            "svi_available": bool(fit_info.get("available")),
            "svi_fit_quality": fit_info.get("fit_quality"),
            "contains_earnings": bool(earnings_days is not None and 0 <= earnings_days <= left),
            "earnings_inflated": False,
            "inflation_reason": "",
        })

    rows.sort(key=lambda r: int(r["dte"]))

    # Back-term ATM IV reference (60-180 DTE, or longest available expirations) for kink detection
    back_ivs = [float(r["atm_iv"]) for r in rows if r["atm_iv"] is not None and 60 <= int(r["dte"]) <= 180]
    if not back_ivs:
        back_ivs = [float(r["atm_iv"]) for r in rows[-2:] if r["atm_iv"] is not None]
    ref_back_iv: Optional[float] = float(median(back_ivs)) if back_ivs else None

    for r in rows:
        dte, left = int(r["dte"]), int(r["days_left"])
        iv_here = _finite(r.get("atm_iv"))
        reasons: List[str] = []
        if earnings_days is not None and 0 <= earnings_days <= left <= earnings_days + 35:
            reasons.append(f"Earnings in {earnings_days} days, and this expiry has {left} days left")
        if (
            iv_here is not None
            and ref_back_iv is not None
            and ref_back_iv > 0.0
            and dte < 60
            and iv_here >= ref_back_iv * 1.15
            and (iv_here - ref_back_iv) >= 0.04
        ):
            diff_vp = (iv_here - ref_back_iv) * 100.0
            reasons.append(f"Front IV kink (+{diff_vp:.1f} vol pts above back term — likely event premium)")
        if reasons:
            r["earnings_inflated"] = True
            r["inflation_reason"] = "; ".join(reasons)
    return rows


def compute_vehicle_svi_breakeven_prob(
    density: Optional[Density],
    *,
    direction: str,
    vehicle: Mapping[str, Any],
    svi_spot: Optional[float] = None,
) -> Optional[float]:
    """Compute exact terminal SVI risk-neutral probability of profit for `vehicle` using `structures.py`."""
    if density is None:
        return None
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    sign = 1.0 if is_bull else -1.0
    kind = str(vehicle.get("vehicle_kind") or vehicle.get("id") or "").lower()
    ot = str(vehicle.get("opt_type") or ("call" if is_bull else "put")).strip().lower()

    if kind == "shares":
        # Anchor share breakeven move onto the chain's unadjusted `svi_spot` when provided so
        # split/dividend-adjusted OHLCV closes never bias the risk-neutral probability.
        be_move = _finite(vehicle.get("breakeven_move_frac"))
        if svi_spot is not None and math.isfinite(svi_spot) and svi_spot > 0.0 and be_move is not None:
            be: Optional[float] = svi_spot * (1.0 + sign * be_move)
        else:
            be = _finite(vehicle.get("breakeven_px"))
        if be is None or be <= 0.0:
            return None
        return float(density.prob_above(be) if is_bull else density.prob_below(be))

    rt_cost_1 = _finite(vehicle.get("one_contract_rt_cost_usd"))
    if kind in ("long_option", "long_option_90d"):
        k = _finite(vehicle.get("strike"))
        mid = _finite(vehicle.get("mid"))
        if k is None or mid is None:
            return None
        entry_sh = mid + ((rt_cost_1 / 100.0) if rt_cost_1 is not None else 0.0)
        st = Structure(name="long", legs=[(ot, k, 1)], entry_cost=entry_sh, strikes_label=f"{k:g}")
        return float(eval_structure(st, density)["pop"])

    if kind == "debit_vertical":
        kl = _finite(vehicle.get("long_strike"))
        ks = _finite(vehicle.get("short_strike"))
        mid = _finite(vehicle.get("mid"))
        if kl is None or ks is None or mid is None:
            return None
        entry_sh = mid + ((rt_cost_1 / 100.0) if rt_cost_1 is not None else 0.0)
        st = Structure(name="debit", legs=[(ot, kl, 1), (ot, ks, -1)], entry_cost=entry_sh, strikes_label=f"{kl:g}/{ks:g}")
        return float(eval_structure(st, density)["pop"])

    if kind in ("bull_put_spread", "credit_spread") or vehicle.get("is_credit"):
        ks = _finite(vehicle.get("short_strike"))
        kl = _finite(vehicle.get("long_strike"))
        cr = _finite(vehicle.get("entry_credit")) or _finite(vehicle.get("credit_mid"))
        if ks is None or kl is None or cr is None:
            return None
        # Credit spread: short ks (-1), long kl (+1). Entry cost is negative (net credit received after exit comm proxy).
        be = _finite(vehicle.get("breakeven_px"))
        if be is not None and be > 0.0:
            net_cr_sh = (ks - be) if ot == "put" else (be - ks)
        else:
            net_cr_sh = cr
        st = Structure(
            name="credit",
            legs=[(ot, ks, -1), (ot, kl, 1)],
            entry_cost=-max(0.0, net_cr_sh),
            strikes_label=f"{ks:g}/{kl:g}",
        )
        return float(eval_structure(st, density)["pop"])

    be = _finite(vehicle.get("breakeven_px"))
    if be is None or be <= 0.0:
        return None
    return float(density.prob_above(be) if is_bull else density.prob_below(be))


def analyze_equity_market_odds(
    *,
    symbol: str,
    spot_px: float,
    rv20: float,
    direction: str,
    horizon_days: float,
    stop_px: Optional[float],
    target_px: Optional[float],
    breakeven_px: Optional[float],
    by_exp_calls: Mapping[str, Sequence[Mapping[str, Any]]],
    by_exp_puts: Mapping[str, Sequence[Mapping[str, Any]]],
    earnings_days: Optional[int] = None,
    quote_source: str = "archived_chain",
    quote_as_of: Optional[str] = None,
    svi_fits: Optional[Mapping[str, Mapping[str, Any]]] = None,
    selected_vehicle: Optional[Mapping[str, Any]] = None,
    risk_free_rate: float = RISK_FREE_RATE,
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Build the full `/decide` Market-Implied Outcome Distribution payload from real option chains."""
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    fits = (
        dict(svi_fits)
        if svi_fits is not None
        else fit_chain_svi_densities(
            by_exp_calls=by_exp_calls,
            by_exp_puts=by_exp_puts,
            spot_px=spot_px,
            risk_free_rate=risk_free_rate,
        )
    )
    surface_rows = summarize_expiry_surface(
        by_exp_calls=by_exp_calls,
        by_exp_puts=by_exp_puts,
        spot_px=spot_px,
        earnings_days=earnings_days,
        svi_fits=fits,
        today=today,
    )
    inflated_exps = [str(r["expiration"]) for r in surface_rows if r.get("earnings_inflated")]

    # Choose the horizon-matched expiry that has a valid SVI fit
    min_target_dte = max(5, int(math.floor(horizon_days)))
    valid_rows = [r for r in surface_rows if r.get("svi_available")]
    ge_rows = [r for r in valid_rows if int(r["days_left"]) >= min_target_dte]
    chosen_row: Optional[Dict[str, Any]] = None
    horizon_note = ""
    if ge_rows:
        chosen_row = min(ge_rows, key=lambda r: (abs(int(r["days_left"]) - horizon_days), int(r["days_left"])))
        if abs(int(chosen_row["days_left"]) - horizon_days) > 7:
            horizon_note = (
                f"Nearest liquid listed expiry >= {horizon_days:.0f}d horizon is "
                f"{chosen_row['expiration']} ({chosen_row['days_left']} days left)."
            )
    elif valid_rows:
        chosen_row = min(valid_rows, key=lambda r: (abs(int(r["days_left"]) - horizon_days), -int(r["days_left"])))
        horizon_note = (
            f"No SVI-valid expiry >= {horizon_days:.0f}d; showing closest SVI expiry "
            f"{chosen_row['expiration']} ({chosen_row['days_left']} days left)."
        )

    # Term-structure summary across expiries
    term_read = "Option term structure unavailable."
    iv_rows = [r for r in surface_rows if r.get("atm_iv") is not None]
    if inflated_exps:
        first_inf = next(r for r in surface_rows if r.get("earnings_inflated"))
        term_read = (
            f"Event-inflated expiry detected: {first_inf['expiration']} ({first_inf['days_left']} days left) — "
            f"{first_inf['inflation_reason']}."
        )
    elif len(iv_rows) >= 2:
        front_iv = float(iv_rows[0]["atm_iv"])
        back_iv = float(iv_rows[-1]["atm_iv"])
        diff_vp = (front_iv - back_iv) * 100.0
        if diff_vp >= 2.5:
            term_read = (
                f"Backwardated term structure: front {iv_rows[0]['days_left']}-day IV ({front_iv * 100:.1f}%) "
                f"is {diff_vp:+.1f} vol pts above {iv_rows[-1]['days_left']} days ({back_iv * 100:.1f}%)."
            )
        elif diff_vp <= -2.5:
            term_read = (
                f"Normal contango term structure: front {iv_rows[0]['days_left']}-day IV ({front_iv * 100:.1f}%) "
                f"sits {abs(diff_vp):.1f} vol pts below {iv_rows[-1]['days_left']} days ({back_iv * 100:.1f}%)."
            )
        else:
            term_read = (
                f"Flat term structure across {iv_rows[0]['days_left']} to {iv_rows[-1]['days_left']} days "
                f"(~{front_iv * 100:.1f}%–{back_iv * 100:.1f}% ATM IV)."
            )
    elif len(iv_rows) == 1:
        term_read = f"Single expiry available: {iv_rows[0]['expiration']} ({iv_rows[0]['days_left']} days left, ATM IV {float(iv_rows[0]['atm_iv']) * 100:.1f}%)."

    if chosen_row is None:
        if not surface_rows:
            unavail = f"No real two-sided option quotes found for {symbol} (SVI density unavailable — never fabricated)."
        else:
            reasons = [str(fits[r["expiration"]].get("reason") or "") for r in surface_rows if r["expiration"] in fits]
            first_r = next((x for x in reasons if x), "Quotes do not support a stable SVI fit.")
            unavail = f"SVI risk-neutral density unavailable for {symbol}: {first_r}"
        return {
            "available": False,
            "unavailable_reason": unavail,
            "honest_label": HONEST_MARKET_ODDS_LABEL,
            "symbol": symbol,
            "direction": "bull" if is_bull else "bear",
            "spot_px": spot_px,
            "rv20": rv20,
            "quote_source": quote_source,
            "quote_as_of": quote_as_of,
            "target_expiration": None,
            "target_dte": None,
            "fit_quality": None,
            "smile_strikes_used": 0,
            "horizon_match_note": "",
            "mode_px": None,
            "median_px": None,
            "mean_px": None,
            "range_50": None,
            "cone_1sigma": None,
            "range_10_90": None,
            "logret_skew": None,
            "logret_kurtosis": None,
            "odds": {
                "p_breakeven": None,
                "p_target": None,
                "p_stop": None,
                "p_positive_move": None,
                "breakeven_px": breakeven_px,
                "target_px": target_px,
                "stop_px": stop_px,
                "odds_basis": "unavailable",
                "stop_note": "Unavailable without a valid SVI fit.",
            },
            "iv_surface": {
                "atm_iv": iv_rows[0]["atm_iv"] if iv_rows else None,
                "rv20": rv20,
                "iv_rv_ratio": (
                    round(float(iv_rows[0]["atm_iv"]) / rv20, 3)
                    if (iv_rows and iv_rows[0].get("atm_iv") is not None and rv20 > 0.0)
                    else None
                ),
                "iv_regime": "UNAVAILABLE",
                "skew_25d_vp": iv_rows[0]["skew_25d_vp"] if iv_rows else None,
                "skew_read": "Insufficient liquid 25Δ wings to read skew.",
                "term_structure_read": term_read,
                "earnings_days": earnings_days,
                "earnings_inflated_expirations": inflated_exps,
            },
            "expirations": surface_rows,
        }

    exp_key = str(chosen_row["expiration"])
    fit = fits[exp_key]
    dens: Density = fit["density"]

    mode_px = float(dens.K[int(np.argmax(dens.pdf))])
    median_px = float(dens.quantile(0.50))
    mean_px = float(dens.mean())
    p25 = float(dens.quantile(0.25))
    p75 = float(dens.quantile(0.75))
    p16 = float(dens.quantile(0.158655))
    p84 = float(dens.quantile(0.841345))
    p10 = float(dens.quantile(0.10))
    p90 = float(dens.quantile(0.90))
    moms = dens.moments("logret")
    lr_skew = _finite(moms.get("skewness"))
    lr_kurt = _finite(moms.get("kurtosis"))

    # Breakeven odds: prefer the selected contract's own expiry SVI density when available
    sel_exp = str(selected_vehicle.get("expiration") or "") if selected_vehicle else ""
    sel_fit = fits.get(sel_exp) if sel_exp else None
    be_dens: Density = sel_fit["density"] if (sel_fit and sel_fit.get("available")) else dens
    be_exp_used = sel_exp if (sel_fit and sel_fit.get("available")) else exp_key
    be_dte_used = int(sel_fit["dte"]) if (sel_fit and sel_fit.get("available")) else int(chosen_row["dte"])

    p_be: Optional[float] = None
    if selected_vehicle is not None:
        p_be = compute_vehicle_svi_breakeven_prob(
            be_dens, direction=direction, vehicle=selected_vehicle, svi_spot=spot_px
        )
    if p_be is None and breakeven_px is not None and breakeven_px > 0.0:
        p_be = float(be_dens.prob_above(breakeven_px) if is_bull else be_dens.prob_below(breakeven_px))

    p_tgt = (
        float(dens.prob_above(target_px) if is_bull else dens.prob_below(target_px))
        if (target_px is not None and target_px > 0.0)
        else None
    )
    p_stp = (
        float(dens.prob_below(stop_px) if is_bull else dens.prob_above(stop_px))
        if (stop_px is not None and stop_px > 0.0)
        else None
    )
    p_pos = float(dens.prob_above(spot_px) if is_bull else dens.prob_below(spot_px))

    # IV vs RV20 & 25-delta skew read
    atm_iv = _finite(chosen_row.get("atm_iv"))
    iv_rv = (atm_iv / rv20) if (atm_iv is not None and rv20 > 0.0) else None
    if iv_rv is None or atm_iv is None:
        iv_regime = "UNAVAILABLE"
        iv_read = "ATM IV unavailable for IV/RV comparison."
    elif iv_rv > IV_RICH_RATIO:
        iv_regime = "RICH"
        iv_read = (
            f"Options look RICH vs 20d realized vol ({atm_iv * 100:.1f}% IV vs {rv20 * 100:.1f}% RV20, "
            f"{iv_rv:.2f}x) — buying naked options pays elevated vega; spreads or shares cut vol drag."
        )
    elif iv_rv < IV_CHEAP_RATIO:
        iv_regime = "CHEAP"
        iv_read = (
            f"Options look CHEAP vs 20d realized vol ({atm_iv * 100:.1f}% IV vs {rv20 * 100:.1f}% RV20, "
            f"{iv_rv:.2f}x) — convexity is relatively inexpensive vs recent realized movement."
        )
    else:
        iv_regime = "FAIR"
        iv_read = (
            f"Options are FAIRLY priced vs 20d realized vol ({atm_iv * 100:.1f}% IV vs {rv20 * 100:.1f}% RV20, "
            f"{iv_rv:.2f}x)."
        )

    skew_vp = _finite(chosen_row.get("skew_25d_vp"))
    if skew_vp is None:
        skew_read = "25Δ call/put skew unavailable (missing delta or two-sided wing quotes)."
    elif skew_vp >= 5.0:
        skew_read = (
            f"Steep put skew ({skew_vp:+.1f} vol pts: 25Δ puts richer than 25Δ calls) — "
            "standalone puts are relatively expensive; bull put spreads sell richer skew."
        )
    elif skew_vp <= -2.0:
        skew_read = (
            f"Call skew inverted ({skew_vp:+.1f} vol pts: 25Δ calls richer than 25Δ puts) — "
            "upside calls are bid up; debit call verticals offset rich OTM call vol."
        )
    else:
        skew_read = f"Balanced call/put skew ({skew_vp:+.1f} vol pts between 25Δ puts and 25Δ calls)."

    return {
        "available": True,
        "unavailable_reason": "",
        "honest_label": HONEST_MARKET_ODDS_LABEL,
        "symbol": symbol,
        "direction": "bull" if is_bull else "bear",
        "spot_px": spot_px,
        "rv20": rv20,
        "quote_source": quote_source,
        "quote_as_of": quote_as_of,
        "target_expiration": exp_key,
        "target_dte": int(chosen_row["dte"]),
        "fit_quality": fit["fit_quality"],
        "smile_strikes_used": int(fit["strikes_used"]),
        "horizon_match_note": horizon_note,
        "mode_px": round(mode_px, 4),
        "median_px": round(median_px, 4),
        "mean_px": round(mean_px, 4),
        "range_50": [round(p25, 4), round(p75, 4)],
        "cone_1sigma": [round(p16, 4), round(p84, 4)],
        "range_10_90": [round(p10, 4), round(p90, 4)],
        "logret_skew": round(lr_skew, 3) if lr_skew is not None else None,
        "logret_kurtosis": round(lr_kurt, 3) if lr_kurt is not None else None,
        "odds": {
            "p_breakeven": round(p_be, 4) if p_be is not None else None,
            "breakeven_expiration": be_exp_used,
            "breakeven_dte": be_dte_used,
            "p_target": round(p_tgt, 4) if p_tgt is not None else None,
            "p_stop": round(p_stp, 4) if p_stp is not None else None,
            "p_positive_move": round(p_pos, 4),
            "breakeven_px": round(breakeven_px, 4) if breakeven_px is not None else None,
            "target_px": round(target_px, 4) if target_px is not None else None,
            "stop_px": round(stop_px, 4) if stop_px is not None else None,
            "odds_basis": "terminal_at_expiry",
            "stop_note": (
                f"Terminal risk-neutral finish beyond stop at {exp_key} expiry; "
                "intraday stop-out touches occur more often than terminal breach."
            ),
        },
        "iv_surface": {
            "atm_iv": atm_iv,
            "rv20": rv20,
            "iv_rv_ratio": round(iv_rv, 3) if iv_rv is not None else None,
            "iv_regime": iv_regime,
            "iv_read": iv_read,
            "skew_25d_vp": skew_vp,
            "skew_read": skew_read,
            "term_structure_read": term_read,
            "earnings_days": earnings_days,
            "earnings_inflated_expirations": inflated_exps,
        },
        "expirations": surface_rows,
    }


__all__ = [
    "HONEST_MARKET_ODDS_LABEL",
    "MIN_SVI_FIT_QUALITY",
    "MIN_SVI_STRIKES",
    "analyze_equity_market_odds",
    "compute_vehicle_svi_breakeven_prob",
    "fit_chain_svi_densities",
    "fit_expiry_svi_density",
    "summarize_expiry_surface",
]
