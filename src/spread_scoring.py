"""Spread / iron-condor enrichment.

Reuses the per-leg component scores already computed by ``_score_fetched_data``
and attaches them to each spread/condor row alongside spread-specific features
(``credit_to_width_ratio``, ``return_on_risk``, ``delta_neutral_score``, …).
A new ``quality_score`` is then computed from ``credit_spread_weights`` /
``iron_condor_weights`` so multi-leg structures get scored on their own merits
instead of an averaged single-leg score.

Output columns mirror the single-leg ``picks`` DataFrame (``pop_score``,
``ev_score``, ``entry_iv``, ``entry_delta``, …) so the auto-log path can
persist component scores without a separate code branch — the optimizer can
then learn ``credit_spread_weights`` from real ledger data.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Component scores carried through from the short leg.
_SHORT_LEG_SCORE_COLS = (
    "pop_score", "ev_score", "rr_score", "liquidity_score",
    "momentum_score", "iv_rank_score", "theta_score",
    "iv_advantage_score", "vrp_score", "iv_mispricing_score",
    "skew_align_score", "vega_risk_score", "term_structure_score",
    "catalyst_score", "em_realism_score", "gamma_theta_score",
    "gex_score", "gamma_magnitude_score", "gamma_pin_score",
    "iv_velocity_score", "max_pain_score", "oi_change_score",
    "option_rvol_score", "pcr_score", "sentiment_score_norm",
    "spread_score", "trader_pref_score",
    # The EV levels the verdict is taken on, in dollars per contract. Carried
    # alongside `ev_score` because that one is a within-scan rank and cannot
    # answer how large an edge was. Schema 21.
    "ev_per_contract", "ev_gross_per_contract", "ev_cost_per_contract",
    "ev_noise",
)

# yfinance column name → paper_trades schema column name
_GREEK_COL_MAP = {
    "impliedVolatility": "entry_iv",
    "delta": "entry_delta",
    "gamma": "entry_gamma",
    "vega":  "entry_vega",
    "theta": "entry_theta",
}

# `_weighted_score` renormalises over the features that carry a weight, so a
# component set to 0.0 is genuinely removed from the composite rather than
# quietly shrinking every other term. Two are set to zero here, both on
# measurement rather than taste, and both are DELETIONS of components that
# measured negative — not a re-fit. See docs/LEADING_INDICATORS_20260809.md §1
# and docs/CALIBRATION_JOURNAL.md 2026-08-09.

DEFAULT_SPREAD_WEIGHTS: Dict[str, float] = {
    "pop":            0.25,
    "credit_to_width": 0.20,
    # iv_rank: was 0.15. Component rank IC -0.1187 on the ledger's verticals,
    # and the same quantity in the allocation backtest inverts out of sample
    # (q_spread +7.88% in-sample 2022-24 -> -12.50% on the 2020-21 holdout,
    # ATTRIBUTION_20260808 §4f). 79% of the trades that lost 100% of capital
    # at risk carried IVR >= 70 — it selects INTO the crash it is supposed to
    # be paid for.
    "iv_rank":        0.00,
    "return_on_risk": 0.10,
    "liquidity":      0.10,
    "theta":          0.08,
    "spread":         0.05,
    "momentum":       0.04,
    "catalyst":       0.03,
}

DEFAULT_IRON_WEIGHTS: Dict[str, float] = {
    # pop: was 0.30, the largest single weight, at component rank IC -0.3115
    # (p 0.001). The mechanism is identified rather than inferred —
    # spearman(pop_score, net_credit) = -0.7197, so a high PoP IS a tiny
    # credit, and the top-PoP quartile collects $1.25 against a $4 width and
    # loses 37.8% at the median on a 26.7% win rate. Stable in 4/4 walk-forward
    # windows, and it gets WORSE (-0.3437) restated at the crossed credit.
    # CONDOR_COMPOSITE_20260807 §2-§4.
    #
    # Kept at 0.25 for the verticals above, where the same component measures
    # -0.0594 at p = 0.354. Deleting on that would be the small-sample tuning
    # this repo keeps getting burned by.
    "pop":             0.00,
    "credit_to_width": 0.20,
    "delta_neutral":   0.15,
    "iv_rank":         0.00,          # as above; -0.1079 on the ledger's condors
    "liquidity":       0.10,
    "theta":           0.08,
    "spread":          0.05,
}


def _lookup_leg(
    df_scored: pd.DataFrame,
    symbol: str,
    expiration,
    strike: float,
    opt_type: str,
) -> Optional[pd.Series]:
    candidates = df_scored[
        (df_scored["symbol"] == symbol)
        & (df_scored["expiration"] == expiration)
        & (df_scored["type"] == opt_type)
        & (np.isclose(df_scored["strike"].astype(float), float(strike)))
    ]
    if candidates.empty:
        return None
    return candidates.iloc[0]


def _short_leg_option_type(spread_row) -> str:
    typ = str(spread_row.get("type", "")).lower()
    return "put" if "put" in typ else "call"


def _safe_score(val) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(f):
        return None
    return f


def _weighted_score(row: dict, feature_to_col: Dict[str, str], weights: Dict[str, float]) -> Optional[float]:
    """Renormalize over only the features that have a non-null score."""
    weighted_sum = 0.0
    weight_total = 0.0
    for feature, weight in weights.items():
        col = feature_to_col.get(feature)
        if col is None:
            continue
        val = _safe_score(row.get(col))
        if val is None:
            continue
        weighted_sum += val * float(weight)
        weight_total += float(weight)
    if weight_total <= 0:
        return None
    return float(np.clip(weighted_sum / weight_total, 0.0, 1.0))


# EV levels that describe the STRUCTURE, not one of its legs.
_EV_LEVEL_COLS = ("ev_gross_per_contract", "ev_cost_per_contract",
                  "ev_per_contract", "ev_noise")


def _finite(value) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) or np.isinf(f) else f


def _bs_option_price(
    spot: float,
    strike: float,
    t_years: float,
    r: float,
    sigma: float,
    opt_type: str,
    q: float = 0.0,
) -> float:
    """Standard Black-Scholes European price (with continuous dividend yield `q`) for skew-shifted EV reporting."""
    from scipy.stats import norm

    if t_years <= 0 or sigma <= 0 or spot <= 0 or strike <= 0:
        return max(spot - strike, 0.0) if opt_type == "call" else max(strike - spot, 0.0)
    sqrt_t = float(np.sqrt(t_years))
    d1 = (float(np.log(spot / strike)) + (r - q + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    q_disc = float(np.exp(-q * t_years))
    disc = float(np.exp(-r * t_years))
    if opt_type == "call":
        return float(spot * q_disc * norm.cdf(d1) - strike * disc * norm.cdf(d2))
    return float(strike * disc * norm.cdf(-d2) - spot * q_disc * norm.cdf(-d1))


def compute_skew_shifted_spread_ev(
    sold: list,
    bought: list,
    *,
    spot: float,
    t_years: float,
    r: float,
    sigma_rv: float,
    sigma_atm: float,
    cost_per_contract: float,
    q: float = 0.0,
) -> Optional[Dict[str, float]]:
    """Compute spread EV preserving per-leg market skew via uniform shift `sigma_leg * (sigma_rv / sigma_atm)`.

    Fixes the flat-RV bias on steep index put skew (where pricing both short and long
    puts at a single flat realized vol underprices the OTM wing and makes index Bull Puts
    appear artificially negative-EV relative to single names).
    """
    if spot <= 0 or t_years <= 0 or sigma_rv <= 0 or sigma_atm <= 0:
        return None
    scale = float(sigma_rv) / float(sigma_atm)

    def _leg_fair_and_mkt(leg) -> Optional[tuple]:
        iv = _finite(leg.get("impliedVolatility") if leg is not None else None)
        if iv is None:
            iv = _finite(leg.get("entry_iv") if leg is not None else None)
        k = _finite(leg.get("strike") if leg is not None else None)
        mkt = _finite(leg.get("mid") if leg is not None else None)
        if mkt is None:
            mkt = _finite(leg.get("premium") if leg is not None else None)
        if mkt is None and leg is not None:
            b = _finite(leg.get("bid"))
            a = _finite(leg.get("ask"))
            if b is not None and a is not None and a >= b and a > 0:
                mkt = 0.5 * (b + a)
        if iv is None or iv <= 0 or k is None or k <= 0 or mkt is None:
            return None
        ot = str(leg.get("type", "put")).lower()
        ot = "call" if "call" in ot else "put"
        sigma_real = max(1e-4, iv * scale)
        fair = _bs_option_price(spot, k, t_years, r, sigma_real, ot, q=q)
        return (fair, mkt)

    gross_bought = 0.0
    gross_sold = 0.0
    for leg in bought:
        res = _leg_fair_and_mkt(leg)
        if res is None:
            return None
        gross_bought += (res[0] - res[1]) * 100.0
    for leg in sold:
        res = _leg_fair_and_mkt(leg)
        if res is None:
            return None
        gross_sold += (res[0] - res[1]) * 100.0

    gross = float(gross_bought - gross_sold)
    net = float(gross - float(cost_per_contract))
    return {
        "ev_skew_adj_gross_per_contract": gross,
        "ev_skew_adj_per_contract": net,
        "ev_skew_vol_scale": scale,
    }


def _atm_iv_lookup(df_scored: pd.DataFrame) -> Dict[tuple, float]:
    """Compute true ATM implied volatility per (symbol, expiration) from `df_scored`."""
    out: Dict[tuple, float] = {}
    if df_scored is None or df_scored.empty:
        return out
    if not {"symbol", "expiration", "strike", "impliedVolatility"}.issubset(df_scored.columns):
        return out
    spot_col = next((c for c in ("underlying", "underlying_price", "spot") if c in df_scored.columns), None)
    if spot_col is None:
        return out
    for (sym, exp), grp in df_scored.groupby(["symbol", "expiration"]):
        spots = pd.to_numeric(grp[spot_col], errors="coerce").dropna()
        if spots.empty:
            continue
        spot = float(spots.iloc[0])
        if not np.isfinite(spot) or spot <= 0:
            continue
        ivs = pd.to_numeric(grp["impliedVolatility"], errors="coerce")
        strikes = pd.to_numeric(grp["strike"], errors="coerce")
        valid = grp[(ivs > 0.01) & (ivs < 4.0) & strikes.notna()]
        if valid.empty:
            continue
        dist = (pd.to_numeric(valid["strike"], errors="coerce") - spot).abs()
        min_dist = float(dist.min())
        atm_rows = valid[dist <= min_dist + 1e-6]
        atm_iv = float(pd.to_numeric(atm_rows["impliedVolatility"], errors="coerce").median())
        if np.isfinite(atm_iv) and atm_iv > 0:
            out[(sym, exp)] = atm_iv
    return out


def _apply_structure_ev(
    row_out: dict,
    sold: list,
    bought: list,
    config: Optional[dict] = None,
    *,
    atm_iv: Optional[float] = None,
) -> None:
    """Overwrite the dollar EV levels with the multi-leg structure's own.

    The per-leg `ev_gross_per_contract` is the edge to a BUYER of that leg
    (Black-Scholes fair value on REALIZED vol, minus what the market charges,
    x100). You are long every leg in `bought` and short every leg in `sold`, so

        gross = sum(g for bought) - sum(g for sold)

    Costs never net: every leg is crossed to open AND to close, so they add.

    This exists because the caller copies `_SHORT_LEG_SCORE_COLS` off the short
    leg (verticals) or averages it across four legs (condors). That is right
    for the 0-1 component RANKS and wrong for dollars — a naked short option's
    EV is a different instrument's number, and the average of four legs' edges
    is nobody's. Observed live: QQQ 744/745 and 744/746, different widths and
    different max profits, both reported ev_per_contract 126.53 because both
    shared short strike 744; `EV/$risk` then printed +1.065 against a maximum
    reward of 0.587, an expected value nearly double the best possible outcome.

    Every level goes ABSENT if any leg is missing or non-finite. The single-leg
    path nulls its EV when the HV basis is missing rather than substituting
    zero, and a structure priced off a leg that refused to price is the same
    claim. NULL means not answerable; 0 would mean "answered, and the edge is
    nothing".
    """
    legs = list(sold) + list(bought)
    if not legs or any(leg is None for leg in legs):
        for col in _EV_LEVEL_COLS:
            row_out[col] = None
        return

    # The INSTRUMENT's edge, never the position-signed one: this function
    # applies the side itself. Falls back for frames written before the two
    # were separated.
    def _leg_gross(leg):
        v = _finite(leg.get("ev_gross_instrument_per_contract"))
        return v if v is not None else _finite(leg.get("ev_gross_per_contract"))

    gross_sold = [_leg_gross(leg) for leg in sold]
    gross_bought = [_leg_gross(leg) for leg in bought]
    costs = [_finite(leg.get("ev_cost_per_contract")) for leg in legs]
    if any(v is None for v in gross_sold + gross_bought + costs):
        for col in _EV_LEVEL_COLS:
            row_out[col] = None
        return

    gross = float(sum(gross_bought) - sum(gross_sold))
    cost = float(sum(costs))
    row_out["ev_gross_per_contract"] = gross
    row_out["ev_cost_per_contract"] = cost
    row_out["ev_per_contract"] = gross - cost

    # Staged SVI skew-shifted EV diagnostic (Phase 2C, config.auto_log.spread_ev_vol_model).
    # In 'report' mode, attaches ev_skew_adj_* alongside legacy flat EV without changing refusals.
    vol_model = str(((config or {}).get("auto_log") or {}).get("spread_ev_vol_model", "flat_rv")).lower()
    ref_leg = sold[0] if sold else bought[0]
    if vol_model in ("report", "svi_shifted"):
        spot = (
            _finite(row_out.get("underlying_price"))
            or _finite(row_out.get("underlying"))
            or _finite(ref_leg.get("underlying_price"))
            or _finite(ref_leg.get("underlying"))
            or _finite(ref_leg.get("spot"))
        )
        dte = _finite(row_out.get("dte")) or _finite(ref_leg.get("dte")) or _finite(ref_leg.get("days_to_expiration"))
        sigma_rv = (
            _finite(ref_leg.get("hv_basis"))
            or _finite(ref_leg.get("realized_vol"))
            or _finite(ref_leg.get("hv_20"))
        )
        if sigma_rv is None:
            try:
                from .trade_analysis import vol_basis_of
                sigma_rv = _finite(vol_basis_of(
                    ref_leg.get("hv_252d"),
                    ref_leg.get("hv_30d") or ref_leg.get("hv_ewma"),
                ))
            except Exception:
                sigma_rv = _finite(ref_leg.get("hv_30d")) or _finite(ref_leg.get("hv_252d")) or _finite(ref_leg.get("hv_ewma"))
        sigma_atm = (
            _finite(atm_iv)
            or _finite(row_out.get("atm_iv"))
            or _finite(ref_leg.get("atm_iv"))
            or _finite(ref_leg.get("impliedVolatility"))
        )
        r_rate = _finite(ref_leg.get("risk_free_rate")) or 0.045
        q_yield = _finite(row_out.get("dividend_yield")) or _finite(ref_leg.get("dividend_yield")) or 0.0
        if spot and dte and dte > 0 and sigma_rv and sigma_atm:
            skew_res = compute_skew_shifted_spread_ev(
                sold,
                bought,
                spot=spot,
                t_years=dte / 365.0,
                r=r_rate,
                sigma_rv=sigma_rv,
                sigma_atm=sigma_atm,
                cost_per_contract=cost,
                q=q_yield,
            )
            if skew_res is not None:
                row_out["ev_flat_per_contract"] = row_out["ev_per_contract"]
                row_out.update(skew_res)
                if vol_model == "svi_shifted":
                    row_out["ev_gross_per_contract"] = skew_res["ev_skew_adj_gross_per_contract"]
                    row_out["ev_per_contract"] = skew_res["ev_skew_adj_per_contract"]

    # One implementation of the error bar, fed the STRUCTURE's net vega & HV basis.
    # Net vega_dollar = sum(bought) - sum(sold), so spreads get their true net vega
    # exposure instead of falling back to 0.25 * cost (which understated uncertainty 10-40x).
    try:
        from .tearsheet.collect import ev_noise as _ev_noise

        def _leg_vega_dollar(leg) -> Optional[float]:
            vd = _finite(leg.get("vega_dollar"))
            if vd is not None:
                return vd
            v = _finite(leg.get("vega"))
            return (v * 100.0) if v is not None else None

        v_bought = [_leg_vega_dollar(leg) for leg in bought]
        v_sold = [_leg_vega_dollar(leg) for leg in sold]
        net_vega_dollar: Optional[float] = None
        if v_bought and v_sold and all(v is not None for v in v_bought + v_sold):
            net_vega_dollar = float(sum(v_bought) - sum(v_sold))  # type: ignore[arg-type]
        elif (v_bought or v_sold) and all(v is not None for v in v_bought + v_sold):
            net_vega_dollar = float(sum(v_bought) - sum(v_sold))  # type: ignore[arg-type]

        noise_payload: Dict[str, Any] = {
            "ev_cost_per_contract": cost,
            "iv_confidence": row_out.get("iv_confidence"),
            "hv_252d": row_out.get("hv_252d") if row_out.get("hv_252d") is not None else ref_leg.get("hv_252d"),
            "hv_30d": row_out.get("hv_30d") if row_out.get("hv_30d") is not None else ref_leg.get("hv_30d"),
            "hv_ewma": row_out.get("hv_ewma") if row_out.get("hv_ewma") is not None else ref_leg.get("hv_ewma"),
        }
        if net_vega_dollar is not None:
            noise_payload["vega_dollar"] = net_vega_dollar
            row_out["vega_dollar"] = net_vega_dollar
        row_out["ev_noise"] = _ev_noise(noise_payload)
    except Exception:
        row_out["ev_noise"] = None


def enrich_credit_spreads(
    spreads_df: pd.DataFrame,
    df_scored: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Attach short-leg component scores + spread-specific features to each row,
    recompute ``quality_score`` from ``credit_spread_weights``."""
    if spreads_df.empty:
        return spreads_df.copy()

    weights = config.get("credit_spread_weights", DEFAULT_SPREAD_WEIGHTS)
    atm_ivs = _atm_iv_lookup(df_scored)
    enriched_rows = []

    for _, spread in spreads_df.iterrows():
        row_out = spread.to_dict()
        opt_type = _short_leg_option_type(spread)
        short_leg = _lookup_leg(df_scored, spread["symbol"], spread["expiration"], spread["short_strike"], opt_type)
        long_leg = _lookup_leg(df_scored, spread["symbol"], spread["expiration"], spread["long_strike"], opt_type)

        if short_leg is None:
            enriched_rows.append(row_out)
            continue

        # Carry component scores from the short leg (the risk-bearing leg)
        for col in _SHORT_LEG_SCORE_COLS:
            if col in df_scored.columns:
                row_out[col] = short_leg.get(col)
        for src_col, dst_col in _GREEK_COL_MAP.items():
            if src_col in df_scored.columns:
                row_out[dst_col] = short_leg.get(src_col)

        # ...but the dollar EV levels are the SPREAD's, not the short leg's.
        _apply_structure_ev(
            row_out,
            sold=[short_leg],
            bought=[long_leg],
            config=config,
            atm_iv=atm_ivs.get((spread["symbol"], spread["expiration"])),
        )

        # Spread-specific structural features
        spread_width = abs(float(spread["short_strike"]) - float(spread["long_strike"]))
        net_credit = float(spread.get("net_credit", 0) or 0)
        max_profit = float(spread.get("max_profit", 0) or 0)
        max_loss = float(spread.get("max_loss", 0) or 0)
        row_out["spread_width"] = spread_width

        c2w = net_credit / spread_width if spread_width > 0 else 0.0
        row_out["credit_to_width_ratio"] = c2w
        # 0-1 normalize: 0.20 (filter floor) → 0.0, 0.50 → 1.0
        row_out["credit_to_width_score"] = float(np.clip((c2w - 0.20) / 0.30, 0.0, 1.0))

        ror = max_profit / max_loss if max_loss > 0 else 0.0
        row_out["return_on_risk_ratio"] = ror
        row_out["return_on_risk_score"] = float(np.clip((ror - 0.20) / 0.80, 0.0, 1.0))

        if long_leg is not None:
            short_prem = float(short_leg.get("premium") or 0)
            long_prem = float(long_leg.get("premium") or 0)
            if short_prem > 0:
                row_out["protection_cost_ratio"] = long_prem / short_prem

        # Recompute quality_score from credit_spread_weights
        feature_to_col = {
            "pop":            "pop_score",
            "credit_to_width": "credit_to_width_score",
            "iv_rank":        "iv_rank_score",
            "return_on_risk": "return_on_risk_score",
            "liquidity":      "liquidity_score",
            "theta":          "theta_score",
            "spread":         "spread_score",
            "momentum":       "momentum_score",
            "catalyst":       "catalyst_score",
        }
        new_score = _weighted_score(row_out, feature_to_col, weights)
        if new_score is not None:
            row_out["quality_score"] = new_score

        # Convenience for downstream code
        row_out["entry_price"] = net_credit

        enriched_rows.append(row_out)

    out = pd.DataFrame(enriched_rows)
    if "quality_score" in out.columns:
        out = out.sort_values("quality_score", ascending=False).reset_index(drop=True)
    return out


def enrich_iron_condors(
    condors_df: pd.DataFrame,
    df_scored: pd.DataFrame,
    config: dict,
) -> pd.DataFrame:
    """Average per-leg scores across all 4 legs; add condor-specific features."""
    if condors_df.empty:
        return condors_df.copy()

    weights = config.get("iron_condor_weights", DEFAULT_IRON_WEIGHTS)
    atm_ivs = _atm_iv_lookup(df_scored)
    enriched_rows = []

    for _, condor in condors_df.iterrows():
        row_out = condor.to_dict()
        sym = condor["symbol"]
        exp = condor["expiration"]

        sp = _lookup_leg(df_scored, sym, exp, condor["short_put_strike"], "put")
        lp = _lookup_leg(df_scored, sym, exp, condor["long_put_strike"], "put")
        sc = _lookup_leg(df_scored, sym, exp, condor["short_call_strike"], "call")
        lc = _lookup_leg(df_scored, sym, exp, condor["long_call_strike"], "call")
        legs = [leg for leg in (sp, lp, sc, lc) if leg is not None]
        if len(legs) < 4:
            enriched_rows.append(row_out)
            continue

        # Average each component across all 4 legs (the structure has 4-leg risk)
        for col in _SHORT_LEG_SCORE_COLS:
            if col not in df_scored.columns:
                continue
            vals = [_safe_score(leg.get(col)) for leg in legs]
            vals = [v for v in vals if v is not None]
            row_out[col] = float(np.mean(vals)) if vals else None

        # ...except the dollar EV levels, where a MEAN of four legs' edges is
        # nobody's edge. Netting gives the condor's own.
        _apply_structure_ev(
            row_out,
            sold=[sp, sc],
            bought=[lp, lc],
            config=config,
            atm_iv=atm_ivs.get((sym, exp)),
        )

        # Greeks taken from short-put leg (canonical entry leg).
        for src_col, dst_col in _GREEK_COL_MAP.items():
            if src_col in df_scored.columns:
                row_out[dst_col] = sp.get(src_col)

        # Condor-specific features
        put_width = float(condor["short_put_strike"]) - float(condor["long_put_strike"])
        call_width = float(condor["long_call_strike"]) - float(condor["short_call_strike"])
        spread_width = max(put_width, call_width, 0.01)
        total_credit = float(condor.get("total_credit", 0) or 0)
        net_delta = float(condor.get("net_delta", 0) or 0)

        row_out["spread_width"] = spread_width
        c2w = total_credit / spread_width if spread_width > 0 else 0.0
        row_out["credit_to_width_ratio"] = c2w
        # iron condor credit/width is naturally lower than vertical: 0.10 floor → 0, 0.30 → 1
        row_out["credit_to_width_score"] = float(np.clip((c2w - 0.10) / 0.20, 0.0, 1.0))

        # Delta neutrality: net_delta near 0 is good. abs(0.00) → 1.0; abs(max_net_d+) → 0.0
        # Use the same threshold as the filter so tuning max_net_delta updates scoring too.
        ic_cfg = config.get("iron_condor", {})
        max_net_d = float(ic_cfg.get("max_net_delta", 0.10))
        row_out["delta_neutral_score"] = float(np.clip(1.0 - abs(net_delta) / max(max_net_d, 1e-9), 0.0, 1.0))

        # Combined PoP: 1 - (P(put ITM) + P(call ITM)) approximated by short deltas.
        # Events are mutually exclusive for a properly structured condor (put < call strikes).
        # Use _safe_score to guard against NaN delta (nan is truthy so `nan or 0` != 0).
        sp_delta = abs(_safe_score(sp.get("delta")) or 0.0)
        sc_delta = abs(_safe_score(sc.get("delta")) or 0.0)
        pop_combined = max(0.0, 1.0 - (sp_delta + sc_delta))
        row_out["pop_score"] = float(np.clip(pop_combined, 0.0, 1.0))

        feature_to_col = {
            "pop":             "pop_score",
            "credit_to_width": "credit_to_width_score",
            "delta_neutral":   "delta_neutral_score",
            "iv_rank":         "iv_rank_score",
            "liquidity":       "liquidity_score",
            "theta":           "theta_score",
            "spread":          "spread_score",
        }
        new_score = _weighted_score(row_out, feature_to_col, weights)
        if new_score is not None:
            row_out["quality_score"] = new_score

        row_out["entry_price"] = total_credit
        enriched_rows.append(row_out)

    out = pd.DataFrame(enriched_rows)
    if "quality_score" in out.columns:
        out = out.sort_values("quality_score", ascending=False).reset_index(drop=True)
    return out
