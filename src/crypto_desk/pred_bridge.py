"""Phase 2 — Prediction Markets x Deribit RND Bridge + Macro Catalyst Throttle.

Bridges regulated & decentralized prediction markets (Kalshi + Polymarket) against
Deribit's BTC/ETH Black-76 option-implied Risk-Neutral Density (RND) and feeds a
live Macro Catalyst Throttle (`DEPLOY` / `HALF_SIZE` / `HEDGED_ONLY`) into Option B.

Core mathematical & market-microstructure invariants:
  1. Strict two-sided spread guard (`bid > 0` and `0 <= ask - bid <= 0.05`) on BOTH
     Kalshi and Polymarket CLOB books — never fabricates a midpoint from `last` or
     one-sided zero-bid quotes.
  2. Deribit OTM-only Black-76 (`S = F_T, r = 0`) SVI smile fitting per expiry with
     automatic `mark_iv` unit verification (decimal vs percent).
  3. Primary exact expiry probability via Black-76 first derivative:
       P_Q(S_T > K) = -dC_fwd/dK = N(d2) - (n(d2) / (2 * sqrt(w))) * (dw/dk)
     (zero grid truncation or 2nd-derivative discretization error), linearly
     interpolating total variance `w(k, T) = sigma^2(k, T) * T` across bracketing
     Deribit expiries and flagging short/long extrapolation honestly.
  4. Runtime cross-check against `src.probability_lab.rnd.rnd_from_smile(..., lo, hi)`
     sized to +-5 sigma, with explicit butterfly-arbitrage (`negative_mass_frac` &
     Gatheral `g(k)`) and `calendar_arbitrage` diagnostics.
  5. Exact GBM zero-drift log-barrier one-touch formula (`m = -0.5 * sigma^2`,
     exponent `2m/sigma^2 = -1`, multiplier `S / H`) for both upper (`H > S`) and
     lower (`H < S`) barriers, tagged `BARRIER_APPROX` with wider divergence
     threshold (`>= 10 pts` vs `>= 6 pts` for exact expiry contracts) and explicit
     risk-neutral `Q vs P` drift disclaimer.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm

from src.iv_surface import SVIParams, calendar_arbitrage, fit_svi_slice
from src.predmarkets import kalshi as _kalshi
from src.probability_lab.rnd import Density, rnd_from_smile
from src.utils import bs_call

# ── Constants ─────────────────────────────────────────────────────────────

DEFAULT_MAX_SPREAD: float = 0.05
EXACT_EXPIRY_DIVERGENCE_THRESHOLD_PTS: float = 6.0
BARRIER_DIVERGENCE_THRESHOLD_PTS: float = 10.0
MIN_DERIBIT_SLICE_DTE_DAYS: float = 0.5
MIN_ACTIONABLE_DTE_DAYS: float = 0.25
MIN_EXTRAPOLATED_SHORT_RATIO: float = 0.5
MAX_RND_CROSSCHECK_DIFF_PTS: float = 3.0
MAX_EXTRAPOLATED_LONG_RATIO: float = 1.25  # furthest usable expiry / longest listed Deribit expiry
CALENDAR_ARB_MAX_ABS_K: float = 0.35
CALENDAR_ARB_N_SIGMA: float = 3.0
DAYS_PER_YEAR: float = 365.0
MS_PER_YEAR: float = DAYS_PER_YEAR * 86_400_000.0
MS_PER_HOUR: float = 3_600_000.0

KALSHI_CRYPTO_SERIES: Tuple[str, ...] = _kalshi.CRYPTO_SERIES
KALSHI_MACRO_SERIES: Tuple[str, ...] = _kalshi.MACRO_SERIES

POLYMARKET_GAMMA_BASE: str = "https://gamma-api.polymarket.com"
POLYMARKET_CLOB_BASE: str = "https://clob.polymarket.com"
_USER_AGENT: str = "options-crypto-desk/1.0"

POLYMARKET_CRYPTO_TAGS: Tuple[str, ...] = ("crypto", "bitcoin", "ethereum")
POLYMARKET_CRYPTO_QUERIES: Tuple[str, ...] = ("Bitcoin", "Ethereum")
POLYMARKET_MACRO_TAGS: Tuple[str, ...] = ("economy", "fed", "macro")
POLYMARKET_MACRO_QUERIES: Tuple[str, ...] = ("FOMC", "Fed rate", "CPI", "SEC ETF")

RISK_NEUTRAL_Q_VS_P_NOTE: str = (
    "Deribit RND probabilities are risk-neutral (measure Q, zero forward drift / "
    "log-drift -0.5*sigma^2), whereas prediction markets reflect real-world beliefs "
    "(measure P, including expected drift & risk premia). On longer maturities and "
    "barrier contracts, Q vs P drift can explain part of any observed gap."
)

BARRIER_Q_VS_P_NOTE: str = (
    "BARRIER_APPROX: One-touch probability uses constant-vol risk-neutral GBM "
    "(m = -0.5*sigma^2, multiplier S/H) at barrier IV and omits jump risk, "
    "stochastic vol, and real-world P-measure drift. Treat gaps < 10 pts as noise."
)

VALID_EXPIRY_RULES: frozenset[str] = frozenset(
    {"EXPIRY_ABOVE", "EXPIRY_BELOW", "EXPIRY_RANGE"}
)
VALID_BARRIER_RULES: frozenset[str] = frozenset(
    {"ONE_TOUCH_UPPER", "ONE_TOUCH_LOWER"}
)

GetTransport = Callable[[str, Optional[Dict[str, Any]], Optional[Dict[str, str]], float], Any]
PostTransport = Callable[[str, Any, Optional[Dict[str, str]], float], Any]


# ── Pure Helpers ──────────────────────────────────────────────────────────

def _default_get(
    url: str,
    params: Optional[Dict[str, Any]],
    headers: Optional[Dict[str, str]],
    timeout: float,
) -> Any:
    hdrs = {"User-Agent": _USER_AGENT}
    if headers:
        hdrs.update(headers)
    resp = requests.get(url, params=params or {}, headers=hdrs, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _default_post(
    url: str,
    payload: Any,
    headers: Optional[Dict[str, str]],
    timeout: float,
) -> Any:
    hdrs = {"Content-Type": "application/json", "User-Agent": _USER_AGENT}
    if headers:
        hdrs.update(headers)
    resp = requests.post(url, json=payload, headers=hdrs, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def parse_iso_timestamp_ms(iso_str: Optional[str]) -> Optional[int]:
    """Parse an ISO-8601 UTC timestamp string into epoch milliseconds."""
    if not iso_str:
        return None
    raw = str(iso_str).strip()
    if not raw:
        return None
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        parsed = dt.datetime.fromisoformat(raw)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return int(parsed.timestamp() * 1000.0)
    except ValueError:
        return None


def _parse_json_list_field(raw: Any) -> List[Any]:
    """Parse Gamma API fields that may arrive as either JSON-encoded strings or lists."""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            decoded = json.loads(s)
            return decoded if isinstance(decoded, list) else []
        except ValueError:
            return []
    return []


# ── Exact GBM One-Touch Barrier Math (m = -0.5 * sigma^2) ─────────────────

def gbm_one_touch_upper(
    spot_px: float,
    barrier_px: float,
    sigma: float,
    T_years: float,
) -> float:
    """Exact risk-neutral GBM upper one-touch probability `P(max_{t<=T} S_t >= H)`.

    Under zero-drift GBM (`d ln S = m dt + sigma dW`, `m = -0.5 * sigma^2`):
      2m / sigma^2 = -1  =>  (H / S)^(2m / sigma^2) = S / H
      P_touch_upper = N(d2) + (S / H) * N(d1)
    where d1, d2 = (ln(S/H) +/- 0.5 * sigma^2 * T) / (sigma * sqrt(T)).
    Uses `norm.logcdf` to prevent `inf * 0` numerical overflow on extreme barriers.
    """
    s = float(spot_px)
    h = float(barrier_px)
    sig = float(sigma)
    t = float(T_years)
    if not (math.isfinite(s) and math.isfinite(h) and s > 0.0 and h > 0.0):
        raise ValueError(f"spot_px ({spot_px!r}) and barrier_px ({barrier_px!r}) must be positive finite")
    if h <= s:
        return 1.0
    if not math.isfinite(t) or t <= 0.0 or not math.isfinite(sig) or sig <= 0.0:
        return 0.0

    vol_t = sig * math.sqrt(t)
    if vol_t <= 1e-12:
        return 0.0
    ln_sh = math.log(s / h)  # strictly negative since s < h
    half_var = 0.5 * sig * sig * t
    d2 = (ln_sh - half_var) / vol_t
    d1 = (ln_sh + half_var) / vol_t

    term1 = float(norm.cdf(d2))
    log_term2 = ln_sh + float(norm.logcdf(d1))
    term2 = math.exp(log_term2) if log_term2 > -700.0 else 0.0
    return max(0.0, min(1.0, term1 + term2))


def gbm_one_touch_lower(
    spot_px: float,
    barrier_px: float,
    sigma: float,
    T_years: float,
) -> float:
    """Exact risk-neutral GBM lower one-touch probability `P(min_{t<=T} S_t <= H)`.

    Under zero-drift GBM (`d ln S = m dt + sigma dW`, `m = -0.5 * sigma^2`):
      2m / sigma^2 = -1  =>  (H / S)^(2m / sigma^2) = S / H
      P_touch_lower = N(-d2) + (S / H) * N(-d1)
    where d1, d2 = (ln(S/H) +/- 0.5 * sigma^2 * T) / (sigma * sqrt(T)).
    Uses `norm.logcdf` to prevent `inf * 0` overflow when `S / H` is very large.
    """
    s = float(spot_px)
    h = float(barrier_px)
    sig = float(sigma)
    t = float(T_years)
    if not (math.isfinite(s) and math.isfinite(h) and s > 0.0 and h > 0.0):
        raise ValueError(f"spot_px ({spot_px!r}) and barrier_px ({barrier_px!r}) must be positive finite")
    if h >= s:
        return 1.0
    if not math.isfinite(t) or t <= 0.0 or not math.isfinite(sig) or sig <= 0.0:
        return 0.0

    vol_t = sig * math.sqrt(t)
    if vol_t <= 1e-12:
        return 0.0
    ln_sh = math.log(s / h)  # strictly positive since s > h
    half_var = 0.5 * sig * sig * t
    d2 = (ln_sh - half_var) / vol_t
    d1 = (ln_sh + half_var) / vol_t

    term1 = float(norm.cdf(-d2))
    log_term2 = ln_sh + float(norm.logcdf(-d1))
    term2 = math.exp(log_term2) if log_term2 > -700.0 else 0.0
    return max(0.0, min(1.0, term1 + term2))


# ── Deribit Black-76 OTM Smile & RND Surface Engine ───────────────────────

def _gatheral_g(k: float, w: float, dw: float, d2w: float) -> float:
    """Gatheral's exact butterfly-arbitrage density factor `g(k)` (must be >= 0)."""
    w_safe = max(w, 1e-10)
    t1 = (1.0 - (k * dw) / (2.0 * w_safe)) ** 2
    t2 = 0.25 * (dw * dw) * (1.0 / w_safe + 0.25)
    return t1 - t2 + 0.5 * d2w


def _five_sigma_grid_bounds(
    F: float,
    atm_iv: float,
    T_years: float,
    *,
    target_strikes: Sequence[float] = (),
) -> Tuple[float, float, int]:
    """Compute `(lo, hi, grid_n)` spanning +-5 sigma around forward `F` (plus target strikes)."""
    sig_rt = max(1e-4, atm_iv * math.sqrt(max(T_years, 1e-6)))
    k_lo = -0.5 * (sig_rt * sig_rt) - 5.0 * sig_rt
    k_hi = -0.5 * (sig_rt * sig_rt) + 5.0 * sig_rt
    lo = max(0.01, min(0.40, math.exp(k_lo)))
    hi = min(12.0, max(2.50, math.exp(k_hi)))
    for strike in target_strikes:
        if strike > 0.0 and F > 0.0:
            ratio = strike / F
            if ratio < lo * 1.10:
                lo = max(0.005, ratio * 0.80)
            if ratio > hi * 0.90:
                hi = min(20.0, ratio * 1.25)
    step_target = max(0.002, min(0.01, 0.05 * sig_rt))
    grid_n = min(3000, max(500, int(math.ceil((hi - lo) / step_target))))
    return lo, hi, grid_n


def _compute_negative_mass_frac(
    F: float,
    T_years: float,
    lo: float,
    hi: float,
    grid_n: int,
    iv_fn: Callable[[np.ndarray], np.ndarray],
) -> float:
    """Measure negative probability mass fraction on raw unclipped `d^2 C_fwd / dK^2`."""
    K = np.linspace(lo * F, hi * F, max(50, int(grid_n)))
    k = np.log(K / F)
    ivs = np.clip(np.asarray(iv_fn(k), dtype=float), 1e-4, 5.0)
    C_fwd = np.asarray(bs_call(F, K, max(T_years, 1e-6), 0.0, ivs), dtype=float)
    d2 = np.gradient(np.gradient(C_fwd, K), K)
    d2 = np.where(np.isfinite(d2), d2, 0.0)
    neg_area = float(np.trapezoid(np.maximum(-d2, 0.0), K))
    abs_area = float(np.trapezoid(np.abs(d2), K))
    if abs_area <= 0.0:
        return 0.0
    return max(0.0, min(1.0, neg_area / abs_area))


@dataclass(frozen=True)
class DeribitExpirySlice:
    """Single Deribit expiry OTM-only Black-76 SVI smile slice."""

    currency: str
    expiration_ms: int
    T_years: float
    forward_px: float
    atm_iv: float
    svi_params: Optional[SVIParams]
    source: str                        # "svi" or "lognormal_fallback"
    fit_quality: float
    n_otm_strikes: int
    strikes: Tuple[float, ...]
    ivs: Tuple[float, ...]
    negative_mass_frac: float
    gatheral_g_min: float
    butterfly_arb_detected: bool

    def total_variance_and_derivs(self, k: float) -> Tuple[float, float, float]:
        """Return `(w(k), dw/dk, d2w/dk2)` at forward log-moneyness `k = ln(K / F)`."""
        if self.svi_params is not None:
            p = self.svi_params
            dk = float(k) - p.m
            rad = math.sqrt(dk * dk + p.sigma * p.sigma)
            w = max(1e-10, p.a + p.b * (p.rho * dk + rad))
            dw = p.b * (p.rho + dk / rad)
            d2w = p.b * (p.sigma * p.sigma) / (rad * rad * rad)
            return w, dw, d2w
        w_flat = max(1e-10, self.atm_iv * self.atm_iv * max(self.T_years, 1e-8))
        return w_flat, 0.0, 0.0

    def total_variance_array(self, k_arr: np.ndarray) -> np.ndarray:
        k_np = np.asarray(k_arr, dtype=float)
        if self.svi_params is not None:
            p = self.svi_params
            dk = k_np - p.m
            w = p.a + p.b * (p.rho * dk + np.sqrt(dk * dk + p.sigma * p.sigma))
            return np.maximum(w, 1e-10)
        return np.full_like(k_np, max(1e-10, self.atm_iv * self.atm_iv * max(self.T_years, 1e-8)))

    def iv_at_k(self, k: float) -> float:
        w, _, _ = self.total_variance_and_derivs(k)
        return math.sqrt(w / max(self.T_years, 1e-8))


@dataclass(frozen=True)
class DeribitSurface:
    """Multi-expiry Deribit Black-76 OTM SVI volatility surface."""

    currency: str
    asof_ms: int
    spot_px: Optional[float]
    slices: Tuple[DeribitExpirySlice, ...]
    calendar_arb_report: Dict[str, Any]
    calendar_arb_detected: bool

    def _bracket_slices(
        self, T_years: float
    ) -> Tuple[float, str, DeribitExpirySlice, Optional[DeribitExpirySlice], float]:
        """Locate bracketing slices & interpolate forward `F(T)` in log-space."""
        if not self.slices:
            raise ValueError(f"DeribitSurface({self.currency}) has no valid expiry slices")
        t = max(1e-7, float(T_years))
        tol = 1e-4  # ~52 minutes

        first = self.slices[0]
        last = self.slices[-1]

        # Exact or short extrapolation
        if t <= first.T_years + tol:
            if abs(t - first.T_years) <= tol:
                return first.forward_px, "EXACT_EXPIRY", first, None, 1.0
            ratio = t / max(first.T_years, 1e-8)
            if self.spot_px is not None and self.spot_px > 0.0:
                ln_f = math.log(self.spot_px) + ratio * (math.log(first.forward_px) - math.log(self.spot_px))
                fwd = math.exp(ln_f)
            else:
                fwd = first.forward_px
            return fwd, "EXTRAPOLATED_SHORT", first, None, ratio

        # Exact or long extrapolation
        if t >= last.T_years - tol:
            if abs(t - last.T_years) <= tol:
                return last.forward_px, "EXACT_EXPIRY", last, None, 1.0
            ratio = t / max(last.T_years, 1e-8)
            if len(self.slices) >= 2:
                prev = self.slices[-2]
                dt_tail = max(1e-6, last.T_years - prev.T_years)
                carry_rate = math.log(last.forward_px / prev.forward_px) / dt_tail
                carry_rate = max(-0.25, min(0.25, carry_rate))
                fwd = last.forward_px * math.exp(carry_rate * (t - last.T_years))
            elif self.spot_px is not None and self.spot_px > 0.0:
                carry_rate = math.log(last.forward_px / self.spot_px) / max(last.T_years, 1e-6)
                carry_rate = max(-0.25, min(0.25, carry_rate))
                fwd = last.forward_px * math.exp(carry_rate * (t - last.T_years))
            else:
                fwd = last.forward_px
            return fwd, "EXTRAPOLATED_LONG", last, None, ratio

        # Interior interpolation across bracketing expiries
        for s_lo, s_hi in zip(self.slices, self.slices[1:]):
            if s_lo.T_years <= t <= s_hi.T_years:
                if abs(t - s_lo.T_years) <= tol:
                    return s_lo.forward_px, "EXACT_EXPIRY", s_lo, None, 1.0
                if abs(t - s_hi.T_years) <= tol:
                    return s_hi.forward_px, "EXACT_EXPIRY", s_hi, None, 1.0
                alpha = (t - s_lo.T_years) / max(1e-9, s_hi.T_years - s_lo.T_years)
                ln_f = (1.0 - alpha) * math.log(s_lo.forward_px) + alpha * math.log(s_hi.forward_px)
                return math.exp(ln_f), "INTERPOLATED", s_lo, s_hi, alpha

        return last.forward_px, "EXTRAPOLATED_LONG", last, None, t / max(last.T_years, 1e-8)

    def interpolated_variance(
        self, T_years: float, K: float
    ) -> Tuple[float, float, float, float, float, str]:
        """Return `(F_T, w, dw_dk, d2w_dk2, iv_K, interpolation_mode)` at `(T_years, K)`."""
        t = max(1e-7, float(T_years))
        fwd, mode, s_lo, s_hi, weight = self._bracket_slices(t)
        k = math.log(max(float(K), 1e-12) / fwd)

        if s_hi is not None and mode == "INTERPOLATED":
            w1, dw1, d2w1 = s_lo.total_variance_and_derivs(k)
            w2, dw2, d2w2 = s_hi.total_variance_and_derivs(k)
            w = max(1e-10, (1.0 - weight) * w1 + weight * w2)
            dw = (1.0 - weight) * dw1 + weight * dw2
            d2w = (1.0 - weight) * d2w1 + weight * d2w2
        else:
            # Exact expiry (weight=1.0) or linear-in-T total variance scaling (constant IV in k)
            w0, dw0, d2w0 = s_lo.total_variance_and_derivs(k)
            scale = max(1e-8, weight)
            w = max(1e-10, w0 * scale)
            dw = dw0 * scale
            d2w = d2w0 * scale

        iv_k = math.sqrt(w / t)
        return fwd, w, dw, d2w, iv_k, mode

    def prob_above_exact(self, T_years: float, K: float) -> Tuple[float, Dict[str, Any]]:
        """Primary exact risk-neutral `P_Q(S_T > K) = -dC_fwd/dK` via Black-76 SVI curve.

        Formula (zero grid truncation, zero 2nd-derivative discretization error):
          P_Q(S_T > K) = N(d2) - (n(d2) / (2 * sqrt(w(k)))) * dw/dk
        """
        if float(K) <= 0.0:
            fwd = self.slices[0].forward_px if self.slices else 1.0
            return 1.0, {"forward_px": fwd, "iv": 0.0, "interpolation_mode": "EXACT_EXPIRY"}
        t = float(T_years)
        if t <= 1e-7:
            fwd = self.spot_px if (self.spot_px and self.spot_px > 0.0) else self.slices[0].forward_px
            return (1.0 if fwd > K else 0.0), {
                "forward_px": fwd,
                "iv": 0.0,
                "interpolation_mode": "EXTRAPOLATED_SHORT",
            }

        fwd, w, dw, d2w, iv_k, mode = self.interpolated_variance(t, K)
        sqrt_w = math.sqrt(max(w, 1e-12))
        if sqrt_w <= 1e-9:
            p = 1.0 if fwd > K else 0.0
        else:
            k = math.log(K / fwd)
            d2 = (-k - 0.5 * w) / sqrt_w
            raw_p = float(norm.cdf(d2)) - (float(norm.pdf(d2)) / (2.0 * sqrt_w)) * dw
            p = max(0.0, min(1.0, raw_p))
        g_val = _gatheral_g(math.log(K / fwd), w, dw, d2w)
        return p, {
            "forward_px": fwd,
            "w": w,
            "dw_dk": dw,
            "iv": iv_k,
            "gatheral_g": g_val,
            "interpolation_mode": mode,
        }

    def build_rnd_crosscheck(
        self,
        T_years: float,
        *,
        target_strikes: Sequence[float] = (),
    ) -> Dict[str, Any]:
        """Cross-check density via `rnd_from_smile(..., lo, hi)` sized to +-5 sigma (+ skewed wings)."""
        t = max(1e-6, float(T_years))
        fwd, mode, s_lo, s_hi, weight = self._bracket_slices(t)
        _, _, _, _, atm_iv, _ = self.interpolated_variance(t, fwd)
        lo, hi, grid_n = _five_sigma_grid_bounds(fwd, atm_iv, t, target_strikes=target_strikes)

        # Expand bounds if steep SVI wing skew leaves > 0.05% tail mass outside +-5*atm_sigma
        for _ in range(8):
            p_left_tail = 1.0 - self.prob_above_exact(t, lo * fwd)[0]
            if p_left_tail <= 5e-4 or lo <= 0.005:
                break
            lo = max(0.005, lo * 0.5)
        for _ in range(6):
            p_right_tail = self.prob_above_exact(t, hi * fwd)[0]
            if p_right_tail <= 5e-4 or hi >= 20.0:
                break
            hi = min(20.0, hi * 1.5)
        sig_rt = max(1e-4, atm_iv * math.sqrt(t))
        step_target = max(0.002, min(0.01, 0.05 * sig_rt))
        grid_n = min(3000, max(500, int(math.ceil((hi - lo) / step_target))))

        def _iv_vec(k_arr: np.ndarray) -> np.ndarray:
            if s_hi is not None and mode == "INTERPOLATED":
                w_arr = (1.0 - weight) * s_lo.total_variance_array(k_arr) + weight * s_hi.total_variance_array(k_arr)
            else:
                w_arr = s_lo.total_variance_array(k_arr) * max(1e-8, weight)
            return np.sqrt(np.maximum(w_arr, 1e-10) / t)

        neg_mass_frac = _compute_negative_mass_frac(fwd, t, lo, hi, grid_n, _iv_vec)

        # Evaluate Gatheral g(k) across +-5 sigma
        k_check = np.linspace(-5.0 * sig_rt, 5.0 * sig_rt, 121)
        g_min = math.inf
        for kv in k_check:
            k_f = float(kv)
            if s_hi is not None and mode == "INTERPOLATED":
                w1, dw1, d2w1 = s_lo.total_variance_and_derivs(k_f)
                w2, dw2, d2w2 = s_hi.total_variance_and_derivs(k_f)
                wv = max(1e-10, (1.0 - weight) * w1 + weight * w2)
                dwv = (1.0 - weight) * dw1 + weight * dw2
                d2wv = (1.0 - weight) * d2w1 + weight * d2w2
            else:
                w0, dw0, d2w0 = s_lo.total_variance_and_derivs(k_f)
                scale = max(1e-8, weight)
                wv = max(1e-10, w0 * scale)
                dwv = dw0 * scale
                d2wv = d2w0 * scale
            g_min = min(g_min, _gatheral_g(k_f, wv, dwv, d2wv))

        # Sample clean smile points across [-3.5*sigma, +3.5*sigma] for rnd_from_smile cross-check
        k_lo_samp = max(math.log(lo), -3.5 * sig_rt)
        k_hi_samp = min(math.log(hi), 3.5 * sig_rt)
        k_samp = np.linspace(k_lo_samp, k_hi_samp, 41)
        strikes_samp = fwd * np.exp(k_samp)
        ivs_samp = _iv_vec(k_samp)
        conf: Dict[str, Any] = {}
        density: Density = rnd_from_smile(
            strikes_samp, ivs_samp, t, fwd, 0.0,
            confidence_out=conf, lo=lo, hi=hi, grid_n=grid_n, check_mean=False,
        )
        return {
            "density": density,
            "forward_px": fwd,
            "atm_iv": atm_iv,
            "lo": lo,
            "hi": hi,
            "grid_n": grid_n,
            "negative_mass_frac": neg_mass_frac,
            "gatheral_g_min": g_min if math.isfinite(g_min) else 0.0,
            "butterfly_arb_detected": (neg_mass_frac > 0.01) or (g_min < -1e-4),
            "rnd_source": conf.get("source", "unknown"),
            "rnd_fit_quality": float(conf.get("fit_quality") or 0.0),
            "interpolation_mode": mode,
        }

    def local_calendar_arb_at(
        self,
        T_years: float,
        strikes: Sequence[float],
        *,
        tol: float = 1e-10,
    ) -> bool:
        """Check whether the specific bracketing slices for `(T_years, strikes)` violate monotonicity.

        Evaluates `w_lo(k) > w_hi(k) + tol` strictly on the slice pair(s) governing this
        contract and in a tight neighborhood around each contract strike's log-moneyness `k`,
        preventing far-wing or unrelated-expiry crossings from tainting clean contracts.
        """
        if len(self.slices) < 2 or not strikes:
            return False
        t = max(1e-7, float(T_years))
        fwd, mode, s_lo, s_hi, _ = self._bracket_slices(t)
        if fwd <= 0.0:
            return False

        pairs: List[Tuple[DeribitExpirySlice, DeribitExpirySlice]] = []
        if mode == "INTERPOLATED" and s_hi is not None:
            pairs.append((s_lo, s_hi))
        elif mode == "EXACT_EXPIRY":
            try:
                idx = self.slices.index(s_lo)
            except ValueError:
                idx = -1
            if idx > 0:
                pairs.append((self.slices[idx - 1], self.slices[idx]))
            if 0 <= idx < len(self.slices) - 1:
                pairs.append((self.slices[idx], self.slices[idx + 1]))
        elif mode == "EXTRAPOLATED_SHORT":
            pairs.append((self.slices[0], self.slices[1]))
        elif mode == "EXTRAPOLATED_LONG":
            pairs.append((self.slices[-2], self.slices[-1]))

        for a, b in pairs:
            sig_rt_lo = max(1e-3, a.atm_iv * math.sqrt(max(a.T_years, 1e-6)))
            half_win = min(0.05, 0.5 * sig_rt_lo)
            for strike in strikes:
                if strike <= 0.0:
                    continue
                k_target = math.log(float(strike) / fwd)
                k_eval = np.linspace(k_target - half_win, k_target + half_win, 5)
                w_a = a.total_variance_array(k_eval)
                w_b = b.total_variance_array(k_eval)
                if float(np.max(w_a - w_b)) > tol:
                    return True
        return False


def _evaluate_surface_calendar_arbitrage(
    slices: Sequence[DeribitExpirySlice],
    *,
    tol: float = 1e-12,
    max_abs_k: float = CALENDAR_ARB_MAX_ABS_K,
    n_sigma: float = CALENDAR_ARB_N_SIGMA,
) -> Dict[str, Any]:
    """Evaluate calendar arbitrage per adjacent slice pair on a realistic moneyness grid.

    For each adjacent pair `(s_lo, s_hi)` (including `lognormal_fallback` slices so
    surface diagnostics stay consistent with `local_calendar_arb_at`), bounds
    log-moneyness `k` by `+-min(max_abs_k, max(0.05, n_sigma * atm_iv_lo * sqrt(T_lo)))`
    instead of an unrealistic global `[-1.0, +1.0]` grid (which represents 25+ sigma
    wings on 2-day Deribit expiries).
    """
    valid_slices = [s for s in slices if s.T_years > 0.0]
    valid_slices.sort(key=lambda s: s.T_years)
    if len(valid_slices) < 2:
        return {"arbitrage_free": True, "n_violations": 0, "worst_drop": 0.0, "violations": []}

    violations: List[Dict[str, Any]] = []
    worst_drop = 0.0
    for s_lo, s_hi in zip(valid_slices, valid_slices[1:]):
        sig_rt_lo = max(1e-3, s_lo.atm_iv * math.sqrt(max(s_lo.T_years, 1e-6)))
        k_bound = min(float(max_abs_k), max(0.05, float(n_sigma) * sig_rt_lo))
        pair_grid = np.linspace(-k_bound, k_bound, 41)
        if s_lo.svi_params is not None and s_hi.svi_params is not None:
            rep = calendar_arbitrage([s_lo.svi_params, s_hi.svi_params], k_grid=pair_grid, tol=tol)
            if not bool(rep.get("arbitrage_free", True)):
                worst_drop = max(worst_drop, float(rep.get("worst_drop", 0.0)))
                for v in rep.get("violations") or []:
                    if isinstance(v, dict):
                        v_copy = dict(v)
                        v_copy["k_bound"] = k_bound
                        violations.append(v_copy)
        else:
            w_lo = s_lo.total_variance_array(pair_grid)
            w_hi = s_hi.total_variance_array(pair_grid)
            drops = w_lo - w_hi
            max_drop = float(np.max(drops)) if len(drops) > 0 else 0.0
            if max_drop > tol:
                worst_idx = int(np.argmax(drops))
                worst_drop = max(worst_drop, max_drop)
                violations.append(
                    {
                        "T_lo": s_lo.T_years,
                        "T_hi": s_hi.T_years,
                        "k": float(pair_grid[worst_idx]),
                        "w_lo": float(w_lo[worst_idx]),
                        "w_hi": float(w_hi[worst_idx]),
                        "drop": max_drop,
                        "k_bound": k_bound,
                        "fallback_involved": True,
                    }
                )

    return {
        "arbitrage_free": len(violations) == 0,
        "n_violations": len(violations),
        "worst_drop": worst_drop,
        "violations": violations,
    }


def _normalize_chain_iv_decimal(
    iv_series: pd.Series,
    *,
    iv_is_percent: Optional[bool] = None,
) -> pd.Series:
    """Normalize Deribit `mark_iv` to decimal units (`0.55` for 55% IV).

    `src.crypto.data_fetching.get_options_chain` already returns decimal IV;
    raw Deribit API payloads return percent (`55.0`). When `iv_is_percent` is
    None, auto-detects via `median(positive iv) > 5.0` (>500%).
    """
    vals = pd.to_numeric(iv_series, errors="coerce").astype(float)
    pos = vals[np.isfinite(vals) & (vals > 0.0)]
    if pos.empty:
        return vals
    is_pct = bool(iv_is_percent) if iv_is_percent is not None else (float(pos.median()) > 5.0)
    return (vals / 100.0) if is_pct else vals


def _extract_otm_smile(
    grp: pd.DataFrame,
    forward_px: float,
    *,
    atm_tol_frac: float = 0.001,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filter a single expiry DataFrame strictly to OTM-only options (avg ATM)."""
    by_strike: Dict[float, Dict[str, List[float]]] = {}
    for _, row in grp.iterrows():
        k = _opt_float(row.get("strike"))
        iv = _opt_float(row.get("mark_iv_dec"))
        opt_type = str(row.get("type") or "").strip().lower()
        if k is None or k <= 0.0 or iv is None or not (0.005 <= iv <= 5.0):
            continue
        if opt_type not in ("call", "put"):
            continue
        bucket = by_strike.setdefault(k, {"call": [], "put": []})
        bucket[opt_type].append(iv)

    strikes_out: List[float] = []
    ivs_out: List[float] = []
    for k in sorted(by_strike.keys()):
        rel = abs(k - forward_px) / forward_px
        calls = by_strike[k]["call"]
        puts = by_strike[k]["put"]
        chosen_iv: Optional[float] = None
        if rel <= atm_tol_frac:
            both = calls + puts
            if both:
                chosen_iv = sum(both) / float(len(both))
        elif k < forward_px:
            if puts:
                chosen_iv = sum(puts) / float(len(puts))
        else:
            if calls:
                chosen_iv = sum(calls) / float(len(calls))
        if chosen_iv is not None and chosen_iv > 0.0:
            strikes_out.append(k)
            ivs_out.append(chosen_iv)

    return np.asarray(strikes_out, dtype=float), np.asarray(ivs_out, dtype=float)


def build_deribit_surface(
    chain_df: pd.DataFrame,
    *,
    currency: str = "BTC",
    now_ms: Optional[int] = None,
    spot_px: Optional[float] = None,
    iv_is_percent: Optional[bool] = None,
    min_slice_dte_days: float = MIN_DERIBIT_SLICE_DTE_DAYS,
) -> DeribitSurface:
    """Build a Black-76 OTM-only SVI surface from a Deribit options chain DataFrame."""
    ccy = str(currency or "BTC").strip().upper()
    asof = int(now_ms if now_ms is not None else time.time() * 1000.0)
    if chain_df is None or chain_df.empty:
        return DeribitSurface(
            currency=ccy,
            asof_ms=asof,
            spot_px=spot_px,
            slices=(),
            calendar_arb_report={"arbitrage_free": True, "n_violations": 0, "worst_drop": 0.0, "violations": []},
            calendar_arb_detected=False,
        )

    df = chain_df.copy()
    if "mark_iv" not in df.columns or "strike" not in df.columns or "underlying_price" not in df.columns:
        raise ValueError("Deribit chain DataFrame requires columns: strike, underlying_price, mark_iv, type")

    df["mark_iv_dec"] = _normalize_chain_iv_decimal(df["mark_iv"], iv_is_percent=iv_is_percent)

    # Resolve canonical expiration_timestamp_ms (08:00 UTC on Deribit)
    if "expiration_timestamp_ms" in df.columns:
        df["_exp_ms"] = pd.to_numeric(df["expiration_timestamp_ms"], errors="coerce")
    elif "expiration" in df.columns:
        def _date_to_08utc_ms(v: Any) -> Optional[int]:
            if pd.isna(v):
                return None
            if isinstance(v, dt.datetime):
                d = v.astimezone(dt.timezone.utc) if v.tzinfo else v.replace(hour=8, tzinfo=dt.timezone.utc)
                return int(d.timestamp() * 1000.0)
            if isinstance(v, dt.date):
                d = dt.datetime(v.year, v.month, v.day, 8, 0, tzinfo=dt.timezone.utc)
                return int(d.timestamp() * 1000.0)
            try:
                parsed = dt.date.fromisoformat(str(v)[:10])
                d = dt.datetime(parsed.year, parsed.month, parsed.day, 8, 0, tzinfo=dt.timezone.utc)
                return int(d.timestamp() * 1000.0)
            except ValueError:
                return None
        df["_exp_ms"] = df["expiration"].map(_date_to_08utc_ms)
    elif "dte" in df.columns:
        df["_exp_ms"] = asof + (pd.to_numeric(df["dte"], errors="coerce") * 86_400_000.0).round()
    else:
        raise ValueError("Deribit chain DataFrame requires expiration_timestamp_ms, expiration, or dte")

    df = df.dropna(subset=["_exp_ms"])
    slices: List[DeribitExpirySlice] = []

    for exp_key, grp in df.groupby("_exp_ms"):
        exp_ms = int(round(float(exp_key)))
        if now_ms is not None:
            t_years = (exp_ms - asof) / MS_PER_YEAR
        elif "dte" in grp.columns:
            dte_med = _opt_float(pd.to_numeric(grp["dte"], errors="coerce").median())
            t_years = (dte_med / DAYS_PER_YEAR) if (dte_med is not None and dte_med > 0.0) else ((exp_ms - asof) / MS_PER_YEAR)
        else:
            t_years = (exp_ms - asof) / MS_PER_YEAR

        if t_years <= 1e-5:  # Skip expired / < 5 min slices
            continue

        und = pd.to_numeric(grp["underlying_price"], errors="coerce").dropna()
        und = und[und > 0.0]
        if und.empty:
            continue
        fwd = float(und.median())

        strikes_otm, ivs_otm = _extract_otm_smile(grp, fwd)
        if len(strikes_otm) < 2:
            continue

        atm_idx = int(np.argmin(np.abs(strikes_otm - fwd)))
        atm_iv = float(ivs_otm[atm_idx])

        svi_params = fit_svi_slice(strikes_otm, ivs_otm, t_years, fwd)
        if svi_params is not None:
            source = "svi"
            fit_quality = float(svi_params.fit_quality)
            atm_iv = float(svi_params.iv(np.array([0.0]))[0])
        else:
            source = "lognormal_fallback"
            fit_quality = 0.0

        # Butterfly arbitrage diagnostics on this slice
        lo, hi, grid_n = _five_sigma_grid_bounds(fwd, atm_iv, t_years)
        if svi_params is not None:
            p = svi_params
            def _slice_iv_fn(k_arr: np.ndarray, _p: SVIParams = p) -> np.ndarray:
                return _p.iv(k_arr)
            neg_mass = _compute_negative_mass_frac(fwd, t_years, lo, hi, grid_n, _slice_iv_fn)
            sig_rt = max(1e-4, atm_iv * math.sqrt(t_years))
            g_min = math.inf
            for kv in np.linspace(-5.0 * sig_rt, 5.0 * sig_rt, 121):
                dk = float(kv) - p.m
                rad = math.sqrt(dk * dk + p.sigma * p.sigma)
                wv = max(1e-10, p.a + p.b * (p.rho * dk + rad))
                dwv = p.b * (p.rho + dk / rad)
                d2wv = p.b * (p.sigma * p.sigma) / (rad * rad * rad)
                g_min = min(g_min, _gatheral_g(float(kv), wv, dwv, d2wv))
        else:
            neg_mass = 0.0
            g_min = 1.0

        slices.append(
            DeribitExpirySlice(
                currency=ccy,
                expiration_ms=exp_ms,
                T_years=t_years,
                forward_px=fwd,
                atm_iv=atm_iv,
                svi_params=svi_params,
                source=source,
                fit_quality=fit_quality,
                n_otm_strikes=len(strikes_otm),
                strikes=tuple(float(x) for x in strikes_otm),
                ivs=tuple(float(x) for x in ivs_otm),
                negative_mass_frac=neg_mass,
                gatheral_g_min=g_min if math.isfinite(g_min) else 0.0,
                butterfly_arb_detected=(neg_mass > 0.01) or (g_min < -1e-4),
            )
        )

    slices.sort(key=lambda s: s.T_years)
    # Exclude ultra-short expiring slices (< 0.5d) with stale/distorted IV when longer slices exist
    if float(min_slice_dte_days) > 0.0:
        longer_slices = [
            s for s in slices if (s.T_years * DAYS_PER_YEAR) >= float(min_slice_dte_days)
        ]
        if longer_slices:
            slices = longer_slices
    cal_report = _evaluate_surface_calendar_arbitrage(slices)
    return DeribitSurface(
        currency=ccy,
        asof_ms=asof,
        spot_px=spot_px,
        slices=tuple(slices),
        calendar_arb_report=cal_report,
        calendar_arb_detected=not bool(cal_report.get("arbitrage_free", True)),
    )


# ── Unified Prediction Market Model & Contract Rule Classifier ────────────

@dataclass(frozen=True)
class PredMarketContract:
    """Normalized prediction market quote across Kalshi & Polymarket."""

    venue: str                          # "kalshi" or "polymarket"
    market_id: str                      # Kalshi ticker or Polymarket conditionId/id
    series_or_tag: str
    category: str                       # "crypto" or "macro"
    title: str
    underlying: Optional[str]           # "BTC", "ETH", "SOL", or None
    yes_bid: Optional[float]
    yes_ask: Optional[float]
    spread: Optional[float]
    mid: Optional[float]                # Strict: None if bid <= 0 or spread > max_spread
    prev_mid: Optional[float]
    shift_24h: Optional[float]          # Signed probability delta (e.g. +0.12 = +12 pts)
    shift_source: str                   # "kalshi_prev_book", "gamma_1d_change", "none"
    volume_24h: Optional[float]
    open_interest: Optional[float]
    expiration_iso: Optional[str]
    expiration_ms: Optional[int]
    rule_type: str                      # EXPIRY_*, ONE_TOUCH_*, MACRO_BINARY, UNKNOWN
    strike_low: Optional[float]
    strike_high: Optional[float]
    rules_text: Optional[str] = None
    yes_token_id: Optional[str] = None
    max_spread_used: float = DEFAULT_MAX_SPREAD


_ASSET_RE: List[Tuple[str, re.Pattern[str]]] = [
    ("BTC", re.compile(r"\b(?:bitcoin|btc)\b", re.IGNORECASE)),
    ("ETH", re.compile(r"\b(?:ethereum|ether|eth)\b", re.IGNORECASE)),
    ("SOL", re.compile(r"\b(?:solana|sol)\b", re.IGNORECASE)),
]

_DOLLAR_NUM_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?")
_RANGE_RE = re.compile(
    r"(?:between\s+)?\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?\s*(?:and|to|-|–)\s*\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([kKmM])?",
    re.IGNORECASE,
)

_ONE_TOUCH_UPPER_RE = re.compile(
    r"\b(?:reach|hit|touch|all[- ]time high|ath|high of|highest|trade above .*? before|exceed .*? before|starting .*? before)\b",
    re.IGNORECASE,
)
_ONE_TOUCH_LOWER_RE = re.compile(
    r"\b(?:dip to|drop to|fall to|crash to|low of|lowest|fall below .*? before|drop below .*? before|below .*? at any time)\b",
    re.IGNORECASE,
)
_ONE_TOUCH_GENERIC_RE = re.compile(
    r"\b(?:at any time|starting .*? before|before\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|\d{4}))\b",
    re.IGNORECASE,
)
_ABOVE_RE = re.compile(r"\b(?:above|over|greater than|at least|exceed|higher than|>=?)\b", re.IGNORECASE)
_BELOW_RE = re.compile(r"\b(?:below|under|less than|at most|lower than|<=?)\b", re.IGNORECASE)


def _parse_dollar_token(num_str: str, suffix: Optional[str]) -> Optional[float]:
    try:
        val = float(num_str.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(val) or val <= 0.0:
        return None
    if suffix:
        s = suffix.lower()
        if s == "k":
            val *= 1_000.0
        elif s == "m":
            val *= 1_000_000.0
    return val


def detect_crypto_underlying(series_or_tag: str, title: str, rules_text: Optional[str] = None) -> Optional[str]:
    """Identify crypto underlying (`BTC`, `ETH`, `SOL`) from series ticker or market text."""
    ser = str(series_or_tag or "").strip().upper()
    if ser.startswith("KXBTC"):
        return "BTC"
    if ser.startswith("KXETH"):
        return "ETH"
    if ser.startswith("KXSOL"):
        return "SOL"
    combined = f"{title or ''} {rules_text or ''}"
    for ccy, pat in _ASSET_RE:
        if pat.search(combined):
            return ccy
    return None


def classify_crypto_contract(
    *,
    series_or_tag: str = "",
    title: str = "",
    rules_text: Optional[str] = None,
    strike_type: Optional[str] = None,
    floor_strike: Optional[float] = None,
    cap_strike: Optional[float] = None,
    ref_px: Optional[float] = None,
) -> Tuple[Optional[str], str, Optional[float], Optional[float]]:
    """Classify a crypto prediction market into `(underlying, rule_type, strike_low, strike_high)`.

    Distinguishes exact expiry contracts (`EXPIRY_ABOVE`, `EXPIRY_BELOW`, `EXPIRY_RANGE`)
    from one-touch barrier contracts (`ONE_TOUCH_UPPER`, `ONE_TOUCH_LOWER`) using
    Kalshi series prefixes, structured strike metadata, and explicit wording rules.
    """
    underlying = detect_crypto_underlying(series_or_tag, title, rules_text)
    ser = str(series_or_tag or "").strip().upper()
    text_title = str(title or "").strip()
    text_rules = str(rules_text or "").strip()
    combined = f"{text_title} {text_rules}".strip()

    # 1. Explicit Kalshi one-touch annual/period max/min series
    if ser.endswith("MAXY") or ser.endswith("MAXM") or ser.endswith("MAX"):
        strike = floor_strike if floor_strike is not None else cap_strike
        if strike is None:
            m = _DOLLAR_NUM_RE.search(combined)
            strike = _parse_dollar_token(m.group(1), m.group(2)) if m else None
        if strike is not None and strike > 0.0:
            return underlying, "ONE_TOUCH_UPPER", strike, None
        return underlying, "UNKNOWN", None, None

    if ser.endswith("MINY") or ser.endswith("MINM") or ser.endswith("MIN"):
        strike = cap_strike if cap_strike is not None else floor_strike
        if strike is None:
            m = _DOLLAR_NUM_RE.search(combined)
            strike = _parse_dollar_token(m.group(1), m.group(2)) if m else None
        if strike is not None and strike > 0.0:
            return underlying, "ONE_TOUCH_LOWER", None, strike
        return underlying, "UNKNOWN", None, None

    # 2. Detect textual one-touch barrier wording BEFORE falling back to expiry strike_type
    has_lower_touch = bool(_ONE_TOUCH_LOWER_RE.search(combined))
    has_upper_touch = bool(_ONE_TOUCH_UPPER_RE.search(combined))
    has_generic_touch = bool(_ONE_TOUCH_GENERIC_RE.search(combined))

    # Avoid mistaking CF Benchmarks 60-second expiry wording for one-touch
    is_cf_expiry_rules = "60-second" in combined.lower() or "cf benchmarks" in combined.lower()

    if (has_lower_touch or has_upper_touch or (has_generic_touch and not is_cf_expiry_rules)):
        # Extract strike from structured fields or text
        strike = floor_strike if floor_strike is not None else cap_strike
        if strike is None:
            m = _DOLLAR_NUM_RE.search(text_title) or _DOLLAR_NUM_RE.search(text_rules)
            strike = _parse_dollar_token(m.group(1), m.group(2)) if m else None
        if strike is not None and strike > 0.0:
            if has_lower_touch and not has_upper_touch:
                return underlying, "ONE_TOUCH_LOWER", None, strike
            if has_upper_touch and not has_lower_touch:
                # For ambiguous "hit $X" / "reach $X" / "touch $X", check ref_px if supplied
                if ref_px is not None and ref_px > 0.0 and strike < ref_px and not re.search(r"\b(high|ath|above|exceed)\b", combined, re.IGNORECASE):
                    return underlying, "ONE_TOUCH_LOWER", None, strike
                return underlying, "ONE_TOUCH_UPPER", strike, None
            # Generic one-touch wording
            st = str(strike_type or "").strip().lower()
            if st == "less" or _BELOW_RE.search(text_title):
                return underlying, "ONE_TOUCH_LOWER", None, strike
            if st == "greater" or _ABOVE_RE.search(text_title):
                return underlying, "ONE_TOUCH_UPPER", strike, None
            if ref_px is not None and ref_px > 0.0:
                return (
                    (underlying, "ONE_TOUCH_UPPER", strike, None)
                    if strike >= ref_px
                    else (underlying, "ONE_TOUCH_LOWER", None, strike)
                )
            return underlying, "ONE_TOUCH_UPPER", strike, None

    # 3. Structured Kalshi expiry strike metadata
    st = str(strike_type or "").strip().lower()
    if st == "between" and floor_strike is not None and cap_strike is not None:
        lo, hi = min(floor_strike, cap_strike), max(floor_strike, cap_strike)
        if lo > 0.0 and hi > lo:
            return underlying, "EXPIRY_RANGE", lo, hi
    if st == "greater" and floor_strike is not None and floor_strike > 0.0:
        return underlying, "EXPIRY_ABOVE", floor_strike, None
    if st == "less" and cap_strike is not None and cap_strike > 0.0:
        return underlying, "EXPIRY_BELOW", None, cap_strike
    if floor_strike is not None and cap_strike is not None and cap_strike > floor_strike > 0.0:
        return underlying, "EXPIRY_RANGE", floor_strike, cap_strike
    if floor_strike is not None and floor_strike > 0.0 and cap_strike is None:
        return underlying, "EXPIRY_ABOVE", floor_strike, None
    if cap_strike is not None and cap_strike > 0.0 and floor_strike is None:
        return underlying, "EXPIRY_BELOW", None, cap_strike

    # 4. Textual expiry range / above / below (Polymarket & unstructured Kalshi)
    rm = _RANGE_RE.search(text_title) or _RANGE_RE.search(text_rules)
    if rm:
        s1 = _parse_dollar_token(rm.group(1), rm.group(2))
        s2 = _parse_dollar_token(rm.group(3), rm.group(4))
        if s1 is not None and s2 is not None and s1 != s2:
            return underlying, "EXPIRY_RANGE", min(s1, s2), max(s1, s2)

    dm = _DOLLAR_NUM_RE.search(text_title)
    if dm:
        strike_val = _parse_dollar_token(dm.group(1), dm.group(2))
        if strike_val is not None and strike_val > 0.0:
            if _BELOW_RE.search(text_title) and not _ABOVE_RE.search(text_title):
                return underlying, "EXPIRY_BELOW", None, strike_val
            if _ABOVE_RE.search(text_title):
                return underlying, "EXPIRY_ABOVE", strike_val, None

    return underlying, "UNKNOWN", None, None


# ── Kalshi Fetcher (Zero-Key, Injectable Transport) ───────────────────────

def kalshi_quote_to_contract(
    quote: _kalshi.Quote,
    *,
    category: str = "crypto",
    max_spread: float = DEFAULT_MAX_SPREAD,
    ref_px: Optional[float] = None,
) -> PredMarketContract:
    """Convert an extended `src.predmarkets.kalshi.Quote` into a normalized contract."""
    exp_iso = quote.expected_expiration_time or quote.close_time
    exp_ms = parse_iso_timestamp_ms(exp_iso)
    mid = quote.mid(max_spread=max_spread)
    prev_m = quote.prev_mid(max_spread=max_spread)
    shift = quote.shift_24h(max_spread=max_spread)

    if category == "crypto":
        und, rule_type, s_lo, s_hi = classify_crypto_contract(
            series_or_tag=quote.series,
            title=quote.title or "",
            rules_text=quote.rules_primary,
            strike_type=quote.strike_type,
            floor_strike=quote.floor_strike,
            cap_strike=quote.cap_strike,
            ref_px=ref_px,
        )
    else:
        und = None
        rule_type = "MACRO_BINARY"
        s_lo = quote.floor_strike
        s_hi = quote.cap_strike

    return PredMarketContract(
        venue="kalshi",
        market_id=quote.ticker,
        series_or_tag=quote.series,
        category=category,
        title=str(quote.title or quote.ticker),
        underlying=und,
        yes_bid=quote.yes_bid,
        yes_ask=quote.yes_ask,
        spread=quote.spread,
        mid=mid,
        prev_mid=prev_m,
        shift_24h=shift,
        shift_source="kalshi_prev_book" if shift is not None else "none",
        volume_24h=quote.volume_24h,
        open_interest=quote.open_interest,
        expiration_iso=exp_iso,
        expiration_ms=exp_ms,
        rule_type=rule_type,
        strike_low=s_lo,
        strike_high=s_hi,
        rules_text=quote.rules_primary,
        max_spread_used=max_spread,
    )


def fetch_kalshi_markets(
    series_list: Sequence[str],
    *,
    category: str = "crypto",
    max_spread: float = DEFAULT_MAX_SPREAD,
    max_pages: int = 5,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
) -> List[PredMarketContract]:
    """Fetch open Kalshi markets across `series_list` with injectable HTTP transport."""
    getter = get_transport if get_transport is not None else _default_get
    contracts: List[PredMarketContract] = []
    seen: set[str] = set()

    for series in series_list:
        cursor: Optional[str] = None
        for _ in range(max(1, int(max_pages))):
            params: Dict[str, Any] = {
                "series_ticker": series,
                "limit": _kalshi.PAGE_LIMIT,
                "status": "open",
            }
            if cursor:
                params["cursor"] = cursor
            try:
                payload = getter(f"{_kalshi.BASE}/markets", params, None, timeout)
            except Exception:
                break
            if not isinstance(payload, dict):
                break
            for q in _kalshi.parse_markets(payload, series):
                if q.ticker in seen:
                    continue
                seen.add(q.ticker)
                contracts.append(
                    kalshi_quote_to_contract(q, category=category, max_spread=max_spread)
                )
            cursor = payload.get("cursor")
            if not cursor:
                break
    return contracts


# ── Polymarket Gamma + CLOB Fetcher (Targeted Discovery + Strict Spread) ──

def parse_clob_book_quote(
    book_payload: Any,
    *,
    max_spread: float = DEFAULT_MAX_SPREAD,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Extract `(yes_bid, yes_ask, spread, mid)` from a Polymarket CLOB orderbook.

    NEVER relies on array order (Polymarket CLOB can sort bids ascending / asks
    descending): explicitly takes `best_bid = max(bids)` and `best_ask = min(asks)`.
    Enforces strict `yes_bid > 0`, `yes_ask >= yes_bid`, and `spread <= max_spread`.
    """
    if not isinstance(book_payload, dict):
        return None, None, None, None

    raw_bids = book_payload.get("bids") or []
    raw_asks = book_payload.get("asks") or []

    bid_prices: List[float] = []
    for item in raw_bids:
        if isinstance(item, dict):
            px = _opt_float(item.get("price"))
            sz = _opt_float(item.get("size"))
            if px is not None and 0.0 <= px <= 1.0 and (sz is None or sz > 0.0):
                bid_prices.append(px)

    ask_prices: List[float] = []
    for item in raw_asks:
        if isinstance(item, dict):
            px = _opt_float(item.get("price"))
            sz = _opt_float(item.get("size"))
            if px is not None and 0.0 <= px <= 1.0 and (sz is None or sz > 0.0):
                ask_prices.append(px)

    best_bid = max(bid_prices) if bid_prices else None
    best_ask = min(ask_prices) if ask_prices else None
    if best_bid is None or best_ask is None:
        return best_bid, best_ask, None, None

    spread = best_ask - best_bid
    if best_bid <= 0.0 or spread < 0.0 or spread > max_spread + 1e-12:
        return best_bid, best_ask, spread, None
    return best_bid, best_ask, spread, 0.5 * (best_bid + best_ask)


def extract_yes_clob_token_id(market: Dict[str, Any]) -> Optional[str]:
    """Extract the YES outcome CLOB token_id from a Polymarket Gamma market dict."""
    token_ids = [str(t).strip() for t in _parse_json_list_field(market.get("clobTokenIds")) if str(t).strip()]
    if not token_ids:
        return None
    outcomes = [str(o).strip().lower() for o in _parse_json_list_field(market.get("outcomes"))]
    if outcomes and len(outcomes) == len(token_ids):
        for idx, name in enumerate(outcomes):
            if name == "yes":
                return token_ids[idx]
        # Non-Yes/No multi-label binary (e.g. Up/Down) — refuse to guess blindly
        return None
    if not outcomes and len(token_ids) == 2:
        return token_ids[0]
    return None


def _extract_gamma_markets_from_payload(payload: Any) -> List[Tuple[str, Dict[str, Any]]]:
    """Flatten Gamma `/events`, `/markets`, or `/public-search` payloads into `(event_slug, market_dict)`."""
    out: List[Tuple[str, Dict[str, Any]]] = []
    if isinstance(payload, list):
        for item in payload:
            if not isinstance(item, dict):
                continue
            nested = item.get("markets")
            if isinstance(nested, list):
                ev_slug = str(item.get("slug") or item.get("title") or "")
                for m in nested:
                    if isinstance(m, dict):
                        out.append((ev_slug, m))
            else:
                out.append((str(item.get("slug") or ""), item))
    elif isinstance(payload, dict):
        for ev in payload.get("events") or []:
            if isinstance(ev, dict) and isinstance(ev.get("markets"), list):
                ev_slug = str(ev.get("slug") or ev.get("title") or "")
                for m in ev["markets"]:
                    if isinstance(m, dict):
                        out.append((ev_slug, m))
        for m in payload.get("markets") or []:
            if isinstance(m, dict):
                out.append((str(m.get("slug") or ""), m))
    return out


def fetch_polymarket_markets(
    *,
    category: str = "crypto",
    tag_slugs: Optional[Sequence[str]] = None,
    search_queries: Optional[Sequence[str]] = None,
    max_spread: float = DEFAULT_MAX_SPREAD,
    max_markets: int = 80,
    get_transport: Optional[GetTransport] = None,
    post_transport: Optional[PostTransport] = None,
    timeout: float = 15.0,
) -> List[PredMarketContract]:
    """Discover targeted Polymarket crypto/macro markets via Gamma + live CLOB orderbooks.

    Queries targeted `/events?tag_slug=...&active=true&closed=false` and `/public-search?q=...`
    endpoints (avoiding global volume lists dominated by sports/politics), fetches
    real orderbooks from `clob.polymarket.com/books` (falling back to `/book?token_id=...`),
    and enforces strict `bid > 0` and `(ask - bid) <= max_spread`.
    """
    getter = get_transport if get_transport is not None else _default_get
    poster = post_transport if post_transport is not None else _default_post

    tags = tuple(tag_slugs) if tag_slugs is not None else (
        POLYMARKET_CRYPTO_TAGS if category == "crypto" else POLYMARKET_MACRO_TAGS
    )
    queries = tuple(search_queries) if search_queries is not None else (
        POLYMARKET_CRYPTO_QUERIES if category == "crypto" else POLYMARKET_MACRO_QUERIES
    )

    discovered: Dict[str, Tuple[str, Dict[str, Any], str]] = {}

    def _collect(pairs: List[Tuple[str, Dict[str, Any]]], source_tag: str) -> None:
        for ev_slug, m in pairs:
            if len(discovered) >= max(1, int(max_markets)):
                return
            if bool(m.get("closed", False)) or (m.get("active") is False):
                continue
            if m.get("enableOrderBook") is False:
                continue
            token_id = extract_yes_clob_token_id(m)
            if not token_id:
                continue
            mid_key = str(m.get("conditionId") or m.get("id") or token_id)
            if mid_key in discovered:
                continue
            discovered[mid_key] = (ev_slug or source_tag, m, token_id)

    for tag in tags:
        if len(discovered) >= max_markets:
            break
        try:
            raw = getter(
                f"{POLYMARKET_GAMMA_BASE}/events",
                {"tag_slug": tag, "active": "true", "closed": "false", "limit": 50},
                None,
                timeout,
            )
            _collect(_extract_gamma_markets_from_payload(raw), tag)
        except Exception:
            continue

    for q in queries:
        if len(discovered) >= max_markets:
            break
        try:
            raw = getter(
                f"{POLYMARKET_GAMMA_BASE}/public-search",
                {"q": q, "limit_per_type": 25},
                None,
                timeout,
            )
            _collect(_extract_gamma_markets_from_payload(raw), q)
        except Exception:
            continue

    if not discovered:
        return []

    # Fetch live CLOB orderbooks via batch POST /books, with per-token GET /book fallback
    token_ids = [entry[2] for entry in discovered.values()]
    books_by_token: Dict[str, Dict[str, Any]] = {}
    batch_size = 50
    for i in range(0, len(token_ids), batch_size):
        chunk = token_ids[i : i + batch_size]
        batch_ok = False
        try:
            raw_books = poster(
                f"{POLYMARKET_CLOB_BASE}/books",
                [{"token_id": tid} for tid in chunk],
                None,
                timeout,
            )
            if isinstance(raw_books, list):
                batch_ok = True
                for bk in raw_books:
                    if isinstance(bk, dict):
                        aid = str(bk.get("asset_id") or bk.get("token_id") or "").strip()
                        if aid:
                            books_by_token[aid] = bk
        except Exception:
            batch_ok = False

        if not batch_ok:
            for tid in chunk:
                try:
                    bk = getter(f"{POLYMARKET_CLOB_BASE}/book", {"token_id": tid}, None, timeout)
                    if isinstance(bk, dict):
                        books_by_token[tid] = bk
                except Exception:
                    continue

    contracts: List[PredMarketContract] = []
    for mid_key, (tag_label, m, token_id) in discovered.items():
        title = str(m.get("question") or m.get("title") or mid_key).strip()
        desc = str(m.get("description") or "").strip() or None
        exp_iso = m.get("endDate") or m.get("end_date_iso") or m.get("endDateIso")
        exp_ms = parse_iso_timestamp_ms(str(exp_iso) if exp_iso else None)
        bk = books_by_token.get(token_id)
        yes_bid, yes_ask, spread, mid = parse_clob_book_quote(bk, max_spread=max_spread)

        # Only expose Gamma 1-day change if the live CLOB book itself passes strict spread guard
        one_day = _opt_float(m.get("oneDayPriceChange"))
        if mid is not None and one_day is not None and -1.0 <= one_day <= 1.0:
            shift_24h: Optional[float] = one_day
            prev_mid: Optional[float] = max(0.0, min(1.0, mid - one_day))
            shift_src = "gamma_1d_change"
        else:
            shift_24h = None
            prev_mid = None
            shift_src = "none"

        if category == "crypto":
            und, rule_type, s_lo, s_hi = classify_crypto_contract(
                series_or_tag=tag_label,
                title=title,
                rules_text=desc,
            )
        else:
            und = None
            rule_type = "MACRO_BINARY"
            s_lo = None
            s_hi = None

        contracts.append(
            PredMarketContract(
                venue="polymarket",
                market_id=mid_key,
                series_or_tag=tag_label,
                category=category,
                title=title,
                underlying=und,
                yes_bid=yes_bid,
                yes_ask=yes_ask,
                spread=spread,
                mid=mid,
                prev_mid=prev_mid,
                shift_24h=shift_24h,
                shift_source=shift_src,
                volume_24h=_opt_float(m.get("volume24hr") or m.get("volume24hrClob")),
                open_interest=_opt_float(m.get("liquidityNum") or m.get("liquidity")),
                expiration_iso=str(exp_iso) if exp_iso else None,
                expiration_ms=exp_ms,
                rule_type=rule_type,
                strike_low=s_lo,
                strike_high=s_hi,
                rules_text=desc,
                yes_token_id=token_id,
                max_spread_used=max_spread,
            )
        )
    return contracts


# ── Cross-Market Divergence Scanner (PredMarket vs Deribit RND) ───────────

@dataclass(frozen=True)
class DivergenceSignal:
    """Single cross-market comparison between a prediction market and Deribit RND."""

    venue: str
    market_id: str
    series_or_tag: str
    title: str
    underlying: str
    rule_type: str
    strike_low: Optional[float]
    strike_high: Optional[float]
    expiration_iso: Optional[str]
    dte_days: float
    T_years: float
    yes_bid: float
    yes_ask: float
    spread: float
    p_pred: float
    p_deribit_rnd: float
    divergence_pts: float               # (p_pred - p_deribit_rnd) * 100
    abs_divergence_pts: float
    threshold_pts: float                # 6.0 exact expiry, 10.0 barrier approx
    actionable: bool
    direction_signal: str               # PRED_RICH_VS_DERIBIT / PRED_CHEAP_VS_DERIBIT / ALIGNED
    is_barrier_approx: bool
    interpolation_mode: str
    forward_px: float
    implied_vol_at_strike: float
    rnd_crosscheck_prob: Optional[float]
    rnd_crosscheck_diff_pts: Optional[float]
    negative_mass_frac: float
    calendar_arb_detected: bool
    tags: Tuple[str, ...]
    risk_neutral_note: str


@dataclass(frozen=True)
class DivergenceScanReport:
    """Summary of cross-market divergence scan across prediction market contracts."""

    asof_ms: int
    signals: Tuple[DivergenceSignal, ...]
    actionable_count: int
    skipped_wide_or_onesided: int
    skipped_unclassified: int
    skipped_unsupported_underlying: int
    skipped_expired: int
    surface_diagnostics: Dict[str, Dict[str, Any]]


def scan_pred_vs_deribit(
    contracts: Sequence[PredMarketContract],
    surfaces_by_currency: Dict[str, DeribitSurface],
    *,
    now_ms: Optional[int] = None,
    max_spread: float = DEFAULT_MAX_SPREAD,
    exact_threshold_pts: float = EXACT_EXPIRY_DIVERGENCE_THRESHOLD_PTS,
    barrier_threshold_pts: float = BARRIER_DIVERGENCE_THRESHOLD_PTS,
    min_actionable_dte_days: float = MIN_ACTIONABLE_DTE_DAYS,
    min_extrapolated_short_ratio: float = MIN_EXTRAPOLATED_SHORT_RATIO,
    max_rnd_crosscheck_diff_pts: float = MAX_RND_CROSSCHECK_DIFF_PTS,
) -> DivergenceScanReport:
    """Compare tight prediction-market probabilities against Deribit Black-76 RND."""
    asof = int(now_ms if now_ms is not None else time.time() * 1000.0)
    surf_map = {k.strip().upper(): v for k, v in surfaces_by_currency.items()}

    skipped_wide = 0
    skipped_unclassified = 0
    skipped_unsupported = 0
    skipped_expired = 0
    signals: List[DivergenceSignal] = []

    # Cache rnd_from_smile cross-check per (currency, 1-minute expiry bucket) to stay fast
    crosscheck_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for c in contracts:
        # 1. Strict two-sided spread guard re-verification
        if (
            c.yes_bid is None
            or c.yes_ask is None
            or c.yes_bid <= 0.0
            or (c.yes_ask - c.yes_bid) < 0.0
            or (c.yes_ask - c.yes_bid) > max_spread + 1e-12
            or c.mid is None
        ):
            skipped_wide += 1
            continue

        und = (c.underlying or "").strip().upper()
        if not und:
            skipped_unclassified += 1
            continue

        surface = surf_map.get(und)
        if surface is None or not surface.slices:
            skipped_unsupported += 1
            continue

        if c.expiration_ms is None:
            skipped_unclassified += 1
            continue
        dt_ms = c.expiration_ms - asof
        if dt_ms <= 60_000:  # Expired or < 1 minute left
            skipped_expired += 1
            continue
        t_years = dt_ms / MS_PER_YEAR
        dte_days = dt_ms / 86_400_000.0

        # Re-classify if rule was ambiguous without reference price
        rule_type = c.rule_type
        s_lo = c.strike_low
        s_hi = c.strike_high
        ref_spot = surface.spot_px if (surface.spot_px and surface.spot_px > 0.0) else surface.slices[0].forward_px
        if rule_type == "UNKNOWN":
            _, rule_type, s_lo, s_hi = classify_crypto_contract(
                series_or_tag=c.series_or_tag,
                title=c.title,
                rules_text=c.rules_text,
                ref_px=ref_spot,
            )

        if rule_type not in VALID_EXPIRY_RULES and rule_type not in VALID_BARRIER_RULES:
            skipped_unclassified += 1
            continue

        is_barrier = rule_type in VALID_BARRIER_RULES
        target_strikes = [x for x in (s_lo, s_hi) if x is not None and x > 0.0]
        if not target_strikes:
            skipped_unclassified += 1
            continue

        # Build / retrieve cached +-5 sigma RND cross-check for this exact minute-bucket expiry,
        # rebuilding if a later contract's strike lies outside the cached density grid bounds.
        exp_bucket = int(round(c.expiration_ms / 60_000.0))
        cache_key = (und, exp_bucket)
        xc = crosscheck_cache.get(cache_key)
        needs_rebuild = xc is None
        if xc is not None:
            xc_fwd = float(xc.get("forward_px") or 0.0)
            xc_lo_px = float(xc.get("lo") or 0.0) * xc_fwd
            xc_hi_px = float(xc.get("hi") or 0.0) * xc_fwd
            if any(st <= xc_lo_px * 1.02 or st >= xc_hi_px * 0.98 for st in target_strikes):
                needs_rebuild = True
        if needs_rebuild:
            prev_strikes = list(xc.get("_covered_strikes", [])) if xc is not None else []
            combined_strikes = prev_strikes + list(target_strikes)
            xc = surface.build_rnd_crosscheck(t_years, target_strikes=combined_strikes)
            xc["_covered_strikes"] = combined_strikes
            crosscheck_cache[cache_key] = xc
        assert xc is not None
        density: Density = xc["density"]

        rnd_xc_prob: Optional[float] = None
        if rule_type == "EXPIRY_ABOVE" and s_lo is not None:
            p_rnd, info = surface.prob_above_exact(t_years, s_lo)
            rnd_xc_prob = density.prob_above(s_lo)
        elif rule_type == "EXPIRY_BELOW" and s_hi is not None:
            p_above, info = surface.prob_above_exact(t_years, s_hi)
            p_rnd = max(0.0, min(1.0, 1.0 - p_above))
            rnd_xc_prob = density.prob_below(s_hi)
        elif rule_type == "EXPIRY_RANGE" and s_lo is not None and s_hi is not None:
            p_lo, info_lo = surface.prob_above_exact(t_years, s_lo)
            p_hi, _ = surface.prob_above_exact(t_years, s_hi)
            p_rnd = max(0.0, min(1.0, p_lo - p_hi))
            info = info_lo
            rnd_xc_prob = density.prob_between(s_lo, s_hi)
        elif rule_type == "ONE_TOUCH_UPPER" and s_lo is not None:
            fwd_b, _, _, _, iv_b, interp_mode = surface.interpolated_variance(t_years, s_lo)
            start_px = surface.spot_px if (surface.spot_px and surface.spot_px > 0.0) else fwd_b
            p_rnd = gbm_one_touch_upper(start_px, s_lo, iv_b, t_years)
            info = {"forward_px": fwd_b, "iv": iv_b, "interpolation_mode": interp_mode}
            rnd_xc_prob = None  # Density is terminal only, not path-dependent barrier
        elif rule_type == "ONE_TOUCH_LOWER" and s_hi is not None:
            fwd_b, _, _, _, iv_b, interp_mode = surface.interpolated_variance(t_years, s_hi)
            start_px = surface.spot_px if (surface.spot_px and surface.spot_px > 0.0) else fwd_b
            p_rnd = gbm_one_touch_lower(start_px, s_hi, iv_b, t_years)
            info = {"forward_px": fwd_b, "iv": iv_b, "interpolation_mode": interp_mode}
            rnd_xc_prob = None
        else:
            skipped_unclassified += 1
            continue

        p_pred = float(c.mid)
        div_pts = (p_pred - p_rnd) * 100.0
        abs_div_pts = abs(div_pts)
        threshold = barrier_threshold_pts if is_barrier else exact_threshold_pts

        interp_mode = str(info.get("interpolation_mode") or "EXACT_EXPIRY")
        neg_mass = float(xc["negative_mass_frac"])
        xc_diff_pts = (
            abs(p_rnd - rnd_xc_prob) * 100.0 if rnd_xc_prob is not None else None
        )
        local_cal_arb = surface.local_calendar_arb_at(t_years, target_strikes)

        # Hard suppression gates against ultra-short / deep-extrapolation / model-disagreement false positives
        too_short_dte = dte_days < float(min_actionable_dte_days)
        shortest_slice_t = surface.slices[0].T_years
        deep_short_extrap = (
            interp_mode == "EXTRAPOLATED_SHORT"
            and t_years < float(min_extrapolated_short_ratio) * shortest_slice_t
        )
        model_disagreement = (
            xc_diff_pts is not None and xc_diff_pts > float(max_rnd_crosscheck_diff_pts)
        )
        deep_long_extrap = t_years > MAX_EXTRAPOLATED_LONG_RATIO * surface.slices[-1].T_years
        suppressed = too_short_dte or deep_short_extrap or deep_long_extrap or model_disagreement
        actionable = (abs_div_pts >= threshold) and (not suppressed)

        if abs_div_pts < threshold:
            dir_sig = "ALIGNED"
        elif suppressed:
            dir_sig = "SUPPRESSED"
        elif div_pts > 0.0:
            dir_sig = "PRED_RICH_VS_DERIBIT"
        else:
            dir_sig = "PRED_CHEAP_VS_DERIBIT"

        tags: List[str] = []
        if is_barrier:
            tags.append("BARRIER_APPROX")
        if interp_mode in ("EXTRAPOLATED_SHORT", "EXTRAPOLATED_LONG"):
            tags.append(interp_mode)
        if too_short_dte:
            tags.append("ULTRA_SHORT_DTE")
        if deep_short_extrap:
            tags.append("DEEP_SHORT_EXTRAP")
        if deep_long_extrap:
            tags.append("DEEP_LONG_EXTRAP")
        if model_disagreement:
            tags.append("MODEL_DISAGREEMENT")
        if bool(xc["butterfly_arb_detected"]):
            tags.append("BUTTERFLY_ARB_WARN")
        if local_cal_arb:
            tags.append("CALENDAR_ARB_WARN")

        note = BARRIER_Q_VS_P_NOTE if is_barrier else RISK_NEUTRAL_Q_VS_P_NOTE

        signals.append(
            DivergenceSignal(
                venue=c.venue,
                market_id=c.market_id,
                series_or_tag=c.series_or_tag,
                title=c.title,
                underlying=und,
                rule_type=rule_type,
                strike_low=s_lo,
                strike_high=s_hi,
                expiration_iso=c.expiration_iso,
                dte_days=dte_days,
                T_years=t_years,
                yes_bid=float(c.yes_bid),
                yes_ask=float(c.yes_ask),
                spread=float(c.yes_ask - c.yes_bid),
                p_pred=p_pred,
                p_deribit_rnd=p_rnd,
                divergence_pts=div_pts,
                abs_divergence_pts=abs_div_pts,
                threshold_pts=threshold,
                actionable=actionable,
                direction_signal=dir_sig,
                is_barrier_approx=is_barrier,
                interpolation_mode=interp_mode,
                forward_px=float(info.get("forward_px") or ref_spot),
                implied_vol_at_strike=float(info.get("iv") or 0.0),
                rnd_crosscheck_prob=rnd_xc_prob,
                rnd_crosscheck_diff_pts=xc_diff_pts,
                negative_mass_frac=neg_mass,
                calendar_arb_detected=local_cal_arb,
                tags=tuple(tags),
                risk_neutral_note=note,
            )
        )

    signals.sort(key=lambda s: (s.actionable, s.abs_divergence_pts), reverse=True)

    surf_diag: Dict[str, Dict[str, Any]] = {}
    for ccy, surf in surf_map.items():
        surf_diag[ccy] = {
            "n_slices": len(surf.slices),
            "calendar_arb_detected": surf.calendar_arb_detected,
            "calendar_arb_violations": int(surf.calendar_arb_report.get("n_violations", 0)),
            "max_negative_mass_frac": max((s.negative_mass_frac for s in surf.slices), default=0.0),
            "any_butterfly_arb": any(s.butterfly_arb_detected for s in surf.slices),
        }

    return DivergenceScanReport(
        asof_ms=asof,
        signals=tuple(signals),
        actionable_count=sum(1 for s in signals if s.actionable),
        skipped_wide_or_onesided=skipped_wide,
        skipped_unclassified=skipped_unclassified,
        skipped_unsupported_underlying=skipped_unsupported,
        skipped_expired=skipped_expired,
        surface_diagnostics=surf_diag,
    )


# ── Macro Catalyst Throttle (BINARY_CATALYST_RISK + Option B Posture) ─────

@dataclass(frozen=True)
class MacroCatalystAlert:
    """Single tight-spread macro/regulatory prediction-market risk alert."""

    venue: str
    market_id: str
    series_or_tag: str
    title: str
    macro_theme: str                    # FOMC / CPI / LABOR_GDP / REGULATORY / MACRO
    mid: float
    spread: float
    shift_24h_pts: Optional[float]
    hours_to_expiry: Optional[float]
    trigger_reasons: Tuple[str, ...]
    severity: str                       # CRITICAL / ELEVATED / WATCH


@dataclass(frozen=True)
class MacroCatalystAssessment:
    """Option B top-bar macro risk throttle (`DEPLOY` / `HALF_SIZE` / `HEDGED_ONLY`)."""

    asof_ms: int
    posture: str                        # DEPLOY / HALF_SIZE / HEDGED_ONLY
    binary_catalyst_risk: bool
    leverage_multiplier: float          # 1.0 (DEPLOY) / 0.5 (HALF_SIZE) / 0.25 (HEDGED_ONLY)
    valid_macro_contracts: int
    skipped_wide_or_onesided: int
    max_abs_shift_24h_pts: Optional[float]
    nearest_contested_hours: Optional[float]
    alerts: Tuple[MacroCatalystAlert, ...]
    reasons: Tuple[str, ...]
    data_status: str                    # "LIVE" or "DEGRADED"


def _classify_macro_theme(series_or_tag: str, title: str) -> str:
    ser = str(series_or_tag or "").strip().upper()
    txt = f"{ser} {title or ''}".lower()
    if ser in ("KXFED", "KXFEDDECISION", "KXTERMINALRATE") or any(
        k in txt for k in ("fomc", "federal reserve", "fed funds", "fed rate", "rate cut", "rate hike", "powell")
    ):
        return "FOMC"
    if ser in ("KXCPI", "KXECONSTATCPIYOY") or any(k in txt for k in ("cpi", "inflation", "pce")):
        return "CPI"
    if any(k in txt for k in ("sec", "etf", "crypto bill", "stablecoin bill", "strategic bitcoin", "tariff", "ban")):
        return "REGULATORY"
    if ser in ("KXU3", "KXGDP", "KXRECSSNBER") or any(
        k in txt for k in ("unemployment", "payroll", "nfp", "gdp", "recession")
    ):
        return "LABOR_GDP"
    return "MACRO"


def assess_macro_catalyst_throttle(
    contracts: Sequence[PredMarketContract],
    *,
    now_ms: Optional[int] = None,
    max_spread: float = DEFAULT_MAX_SPREAD,
    imminent_window_hours: float = 48.0,
    critical_window_hours: float = 24.0,
    shock_half_size_pts: float = 8.0,
    shock_hedged_only_pts: float = 15.0,
    shock_window_days: float = 60.0,
    contested_low: float = 0.15,
    contested_high: float = 0.85,
) -> MacroCatalystAssessment:
    """Compute Option B top-bar macro posture (`DEPLOY` / `HALF_SIZE` / `HEDGED_ONLY`).

    Only trusts quotes passing the strict `bid > 0` and `spread <= max_spread` guard.
    Never lets wide or zero-bid quotes trigger false alarms. A 24h move counts only in a market that settles within
    `shock_window_days`: on 2026-12-25 a quote for October 2027 inflation moved 26 points on a holiday and read as a
    reason to stop trading, though it says nothing about the days a trade is held.
    """
    asof = int(now_ms if now_ms is not None else time.time() * 1000.0)
    valid_count = 0
    skipped_wide = 0
    max_abs_shift: Optional[float] = None
    nearest_contested_h: Optional[float] = None
    alerts: List[MacroCatalystAlert] = []

    has_critical_event = False
    has_elevated_event = False
    has_severe_shock = False
    has_elevated_shock = False

    for c in contracts:
        if (
            c.yes_bid is None
            or c.yes_ask is None
            or c.yes_bid <= 0.0
            or (c.yes_ask - c.yes_bid) < 0.0
            or (c.yes_ask - c.yes_bid) > max_spread + 1e-12
            or c.mid is None
        ):
            skipped_wide += 1
            continue

        valid_count += 1
        mid = float(c.mid)
        spread = float(c.yes_ask - c.yes_bid)
        shift_pts = (float(c.shift_24h) * 100.0) if c.shift_24h is not None else None
        hrs_to_exp: Optional[float] = None
        if c.expiration_ms is not None:
            dt_h = (c.expiration_ms - asof) / MS_PER_HOUR
            if dt_h > 0.0:
                hrs_to_exp = dt_h

        if hrs_to_exp is not None and hrs_to_exp > shock_window_days * 24.0:
            shift_pts = None
        if shift_pts is not None:
            abs_s = abs(shift_pts)
            max_abs_shift = abs_s if max_abs_shift is None else max(max_abs_shift, abs_s)

        is_contested = contested_low <= mid <= contested_high
        is_tight_contested = 0.20 <= mid <= 0.80
        if is_contested and hrs_to_exp is not None:
            nearest_contested_h = (
                hrs_to_exp if nearest_contested_h is None else min(nearest_contested_h, hrs_to_exp)
            )

        triggers: List[str] = []
        severity = "WATCH"
        if shift_pts is not None and abs(shift_pts) >= shock_hedged_only_pts:
            triggers.append(f"SEVERE_24H_SHOCK ({shift_pts:+.1f} pts)")
            severity = "CRITICAL"
            has_severe_shock = True
        elif shift_pts is not None and abs(shift_pts) >= shock_half_size_pts:
            triggers.append(f"ELEVATED_24H_SHOCK ({shift_pts:+.1f} pts)")
            severity = "ELEVATED"
            has_elevated_shock = True

        if hrs_to_exp is not None and hrs_to_exp <= critical_window_hours and is_tight_contested:
            triggers.append(f"IMMINENT_BINARY_24H ({hrs_to_exp:.1f}h, p={mid * 100.0:.0f}%)")
            severity = "CRITICAL"
            has_critical_event = True
        elif hrs_to_exp is not None and hrs_to_exp <= imminent_window_hours and is_contested:
            triggers.append(f"IMMINENT_BINARY_48H ({hrs_to_exp:.1f}h, p={mid * 100.0:.0f}%)")
            if severity != "CRITICAL":
                severity = "ELEVATED"
            has_elevated_event = True

        if triggers:
            alerts.append(
                MacroCatalystAlert(
                    venue=c.venue,
                    market_id=c.market_id,
                    series_or_tag=c.series_or_tag,
                    title=c.title,
                    macro_theme=_classify_macro_theme(c.series_or_tag, c.title),
                    mid=mid,
                    spread=spread,
                    shift_24h_pts=shift_pts,
                    hours_to_expiry=hrs_to_exp,
                    trigger_reasons=tuple(triggers),
                    severity=severity,
                )
            )

    sev_rank = {"CRITICAL": 2, "ELEVATED": 1, "WATCH": 0}
    alerts.sort(
        key=lambda a: (
            sev_rank.get(a.severity, 0),
            abs(a.shift_24h_pts) if a.shift_24h_pts is not None else 0.0,
            -(a.hours_to_expiry if a.hours_to_expiry is not None else 1e9),
        ),
        reverse=True,
    )

    reasons: List[str] = []
    if has_severe_shock or has_critical_event or (has_elevated_event and has_elevated_shock):
        posture = "HEDGED_ONLY"
        binary_risk = True
        lev_mult = 0.25
        if has_severe_shock and max_abs_shift is not None:
            reasons.append(
                f"Severe 24h macro repricing ({max_abs_shift:.1f} pts >= {shock_hedged_only_pts:.0f} pts)"
            )
        if has_critical_event and nearest_contested_h is not None:
            reasons.append(
                f"Contested macro binary resolves in {nearest_contested_h:.1f}h (<= {critical_window_hours:.0f}h)"
            )
        if has_elevated_event and has_elevated_shock and not (has_severe_shock or has_critical_event):
            reasons.append("Imminent macro binary combined with elevated 24h probability shock")
    elif has_elevated_shock or has_elevated_event:
        posture = "HALF_SIZE"
        binary_risk = True
        lev_mult = 0.50
        if has_elevated_shock and max_abs_shift is not None:
            reasons.append(
                f"Elevated 24h macro repricing ({max_abs_shift:.1f} pts >= {shock_half_size_pts:.0f} pts)"
            )
        if has_elevated_event and nearest_contested_h is not None:
            reasons.append(
                f"Contested macro binary approaching in {nearest_contested_h:.1f}h (<= {imminent_window_hours:.0f}h)"
            )
    elif valid_count == 0:
        # Fail closed: an unreadable macro calendar is unknown risk, not an all-clear
        posture = "HALF_SIZE"
        binary_risk = False
        lev_mult = 0.50
        reasons.append(
            "No tight-spread macro prediction quotes available; half size until the macro calendar can be read"
        )
    else:
        posture = "DEPLOY"
        binary_risk = False
        lev_mult = 1.0
        reasons.append("No imminent contested macro binary (<48h), and no >=8 pt 24h move in one settling within 60 days")

    data_status = "LIVE" if valid_count > 0 else "DEGRADED"
    return MacroCatalystAssessment(
        asof_ms=asof,
        posture=posture,
        binary_catalyst_risk=binary_risk,
        leverage_multiplier=lev_mult,
        valid_macro_contracts=valid_count,
        skipped_wide_or_onesided=skipped_wide,
        max_abs_shift_24h_pts=max_abs_shift,
        nearest_contested_hours=nearest_contested_h,
        alerts=tuple(alerts),
        reasons=tuple(reasons),
        data_status=data_status,
    )


__all__ = [
    "BARRIER_DIVERGENCE_THRESHOLD_PTS",
    "BARRIER_Q_VS_P_NOTE",
    "CALENDAR_ARB_MAX_ABS_K",
    "CALENDAR_ARB_N_SIGMA",
    "DEFAULT_MAX_SPREAD",
    "DeribitExpirySlice",
    "DeribitSurface",
    "DivergenceScanReport",
    "DivergenceSignal",
    "EXACT_EXPIRY_DIVERGENCE_THRESHOLD_PTS",
    "KALSHI_CRYPTO_SERIES",
    "KALSHI_MACRO_SERIES",
    "MAX_RND_CROSSCHECK_DIFF_PTS",
    "MIN_ACTIONABLE_DTE_DAYS",
    "MIN_DERIBIT_SLICE_DTE_DAYS",
    "MIN_EXTRAPOLATED_SHORT_RATIO",
    "MacroCatalystAlert",
    "MacroCatalystAssessment",
    "POLYMARKET_CLOB_BASE",
    "POLYMARKET_GAMMA_BASE",
    "PredMarketContract",
    "RISK_NEUTRAL_Q_VS_P_NOTE",
    "assess_macro_catalyst_throttle",
    "build_deribit_surface",
    "classify_crypto_contract",
    "detect_crypto_underlying",
    "extract_yes_clob_token_id",
    "fetch_kalshi_markets",
    "fetch_polymarket_markets",
    "gbm_one_touch_lower",
    "gbm_one_touch_upper",
    "kalshi_quote_to_contract",
    "parse_clob_book_quote",
    "parse_iso_timestamp_ms",
    "scan_pred_vs_deribit",
]
