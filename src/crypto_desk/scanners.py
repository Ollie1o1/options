"""Phase 3 — Live 4-Playbook Crypto Leverage & Carry Scanners (50–150 Hyperliquid Perps).

Implements the four Option B structural playbooks on 4h–Daily horizons (deliberately
avoiding 5m/15m scalping which failed 0/6 OOS windows in `docs/LEVERAGE_JOURNAL.md`):

  1. `scan_xsect_momentum`: Vol-managed cross-sectional momentum (`3d/7d/14d/30d / RV_20`
     + relative strength vs BTC), inverse-vol weighted, BTC regime-gated (`BULL`/`CHOP`/`BEAR`),
     with (a) Funding/OI Crowding Overlay (size throttle + tighter ATR stop — NEVER blind
     contrarian shorting of high funding) and (b) Weekend Momentum Window tag
     (Fri 21:00 UTC -> Sun 21:00 UTC).
  2. `scan_funding_carry`: Delta-neutral Long Spot + Short 1x-2x Hyperliquid Perp funding
     carry & spot-perp basis harvester with exact `k`-prefix unit scaling (`spot_px_for_perp`),
     `HL_NATIVE_SPOT` vs `CROSS_VENUE_SPOT (SPLIT_MARGIN_LIQ_RISK)` tagging, 7d stability,
     HL vs CEX funding spread, breakeven hours, and auto-exit trigger (`<= 0` or `< 4.5%` T-bill).
  3. `scan_oi_washout`: Post-flush OI washout & forced-liquidation cascade reversal
     requiring confirmed deleveraging (`dOI <= -10%` on contract `oi_base` or price-adjusted
     `oi_usd`), liquidation spike (Coinalyze or volume/wick proxy clearly tagged), funding
     reset `<= 0`, 1h/4h reclaim of structure, and tight stop below the liquidation wick.
  4. `scan_neg_funding_squeeze`: "Paid-to-Be-Long" negative-funding short squeeze
     (`price > 20d & 50d EMA`, positive RS vs BTC, funding `< -20% APR`, rising OI confirmation
     or explicit `OI_UNCONFIRMED_PROXY` tag when OI history is absent).

Every directional signal (`LeverageShout`) and carry structure (`CarryOpportunity`) is:
  - Priced net of Hyperliquid Maker ALO vs Taker fees, real L2 VWAP slippage (or clearly
    flagged conservative fallback estimate), and exact signed hourly funding carry.
  - Protected by exact tiered-MMR isolated liquidation safety (`LIQ_TRAP`, `ILLIQUID_BOOK`,
    portfolio heat, daily loss circuit breaker) and Macro Catalyst Throttle (`DEPLOY` /
    `HALF_SIZE` / `HEDGED_ONLY`).
  - Tagged with honest validation tier from `validation_scoreboard` (default `SPECULATIVE`,
    never inflated to `VALIDATED`; `DEAD` playbooks are hard-gated non-actionable).
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.crypto.regime import Regime, classify_btc
from src.crypto_desk.db import (
    DEFAULT_MARKET_DB_PATH,
    canonical_coin_key,
    latest_validation_scoreboard,
)
from src.crypto_desk.features import (
    CARRY_HURDLE_APR,
    CARRY_MAX_BREAKEVEN_HOURS,
    MicroFeatures,
    RangeStats,
    carry_is_persistent,
    skew_confirms,
    squeeze_side,
)
from src.crypto_desk.hyperliquid import (
    L2BookSnapshot,
    PerpAssetContext,
    PredictedFundingQuote,
    SpotAssetContext,
    match_spot_for_perp,
    perp_to_spot_multiplier,
    spot_px_for_perp,
)
from src.crypto_desk.pred_bridge import MacroCatalystAssessment
from src.crypto_desk.pricing import (
    CarryBreakevenBreakdown,
    DAYS_PER_YEAR,
    FeeSchedule,
    HL_MIN_NOTIONAL_USD,
    HOURS_PER_YEAR,
    LiquidityAssessment,
    NetEVBreakdown,
    PositionSizingPlan,
    compute_carry_breakeven,
    compute_net_ev,
    isolated_liquidation_price,
    realized_vol_annualized,
    size_perp_position,
)
from src.crypto_desk.profile import CryptoProfile

# ── Canonical Playbook IDs & Defaults ─────────────────────────────────────

PLAYBOOK_XSECT_MOMENTUM: str = "xsect_momentum"
PLAYBOOK_FUNDING_CARRY: str = "funding_carry"
PLAYBOOK_OI_WASHOUT: str = "oi_washout_reversal"
PLAYBOOK_NEG_FUNDING_SQUEEZE: str = "neg_funding_squeeze"
PLAYBOOK_OI_COMPRESSION: str = "oi_compression_squeeze"
PLAYBOOK_PERSISTENT_CARRY: str = "persistent_carry"

DEFAULT_SCANNER_MIN_DAY_VLM_USD: float = 10_000_000.0
DEFAULT_SCANNER_MIN_OI_USD: float = 5_000_000.0
DEFAULT_UNIVERSE_LIMIT: int = 150
DEFAULT_TBILL_HURDLE_APR: float = 0.045  # 4.5% annualized risk-free hurdle
DEFAULT_MIN_CARRY_FUNDING_APR: float = 0.25  # 25% APR minimum funding scan hurdle
DEFAULT_CARRY_EXPECTED_HOLD_DAYS: float = 14.0

# Holding periods shared with the walk-forward validator so live signals use the horizon that was tested
HORIZON_HOURS: Dict[str, float] = {
    PLAYBOOK_XSECT_MOMENTUM: 120.0,
    PLAYBOOK_OI_WASHOUT: 48.0,
    PLAYBOOK_NEG_FUNDING_SQUEEZE: 96.0,
    PLAYBOOK_OI_COMPRESSION: 72.0,
}
# Momentum is rebalanced on a clock and lets winners run; the two event playbooks take profit at target
EXIT_PLANS: Dict[str, Dict[str, Any]] = {
    PLAYBOOK_XSECT_MOMENTUM: {"take_profit": False, "time_exit_hours": HORIZON_HOURS[PLAYBOOK_XSECT_MOMENTUM]},
    PLAYBOOK_OI_WASHOUT: {"take_profit": True, "time_exit_hours": HORIZON_HOURS[PLAYBOOK_OI_WASHOUT]},
    PLAYBOOK_NEG_FUNDING_SQUEEZE: {
        "take_profit": True,
        "time_exit_hours": HORIZON_HOURS[PLAYBOOK_NEG_FUNDING_SQUEEZE],
    },
    PLAYBOOK_OI_COMPRESSION: {"take_profit": True, "time_exit_hours": HORIZON_HOURS[PLAYBOOK_OI_COMPRESSION]},
}
FUNDING_TAILWIND_HALF_LIFE_HOURS: float = 24.0

# OI-compression squeeze exits (docs/PREREG_CRYPTO_MICROSTRUCTURE_SCANNER.md)
SQUEEZE_STOP_ATR_BUFFER: float = 0.25        # beyond the 24h extreme on the crowd's side
SQUEEZE_MIN_STOP_ATR: float = 0.50
SQUEEZE_REWARD_RISK: float = 2.0
# Persistent carry posts as much leverage as keeps the short leg's liquidation at least this far away
CARRY_MIN_LIQ_DIST: float = 0.20
CARRY_LEVERAGE_STEPS: Tuple[float, ...] = (5.0, 4.0, 3.0, 2.0, 1.5, 1.0)
CARRY_TRIGGER_GATES: frozenset[str] = frozenset(
    {"FUNDING_DECAYING", "FUNDING_STABILITY_UNKNOWN", "SLOW_CARRY_BREAKEVEN", "RETURN_BELOW_HURDLE"}
)

# BTC regime gate
REGIME_TREND_RVOL_PCT: float = 0.60
REGIME_COMPRESSED_RVOL_PCT: float = 0.40
REGIME_TREND_SIGMA: float = 1.0
REGIME_TREND_DAYS: int = 14
FADE_PLAYBOOKS: frozenset[str] = frozenset({PLAYBOOK_OI_COMPRESSION, PLAYBOOK_OI_WASHOUT})
RANGE_PLAYBOOKS: frozenset[str] = frozenset(
    {PLAYBOOK_OI_COMPRESSION, PLAYBOOK_NEG_FUNDING_SQUEEZE, PLAYBOOK_FUNDING_CARRY, PLAYBOOK_PERSISTENT_CARRY}
)

_VALID_TIERS: frozenset[str] = frozenset({"VALIDATED", "LEAD", "SPECULATIVE", "DEAD"})


# ── Pure Helpers ──────────────────────────────────────────────────────────

def _normalize_validation_tier(raw: Optional[str]) -> str:
    s = str(raw or "").strip().upper()
    if s == "FAILED":
        return "DEAD"
    if s in _VALID_TIERS:
        return s
    return "SPECULATIVE"


def load_validation_tiers(
    *,
    db_path: Optional[str] = None,
    overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
    rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load latest honest validation status per playbook from SQLite (never inflates tiers).

    `rows` supplies scoreboard rows already read (see `evidence.desk_scoreboard`) instead of `db_path`.
    If `overrides` is passed, merges those entries on top of DB records (still normalizing
    status and preserving honest labels without ever inflating SPECULATIVE/LEAD to VALIDATED).
    """
    tiers: Dict[str, Dict[str, Any]] = {}
    if rows is not None or db_path is not None:
        try:
            for row in rows if rows is not None else latest_validation_scoreboard(db_path=str(db_path)):
                sid = str(row.get("strategy_id") or "").strip()
                if not sid:
                    continue
                status = _normalize_validation_tier(row.get("status"))
                oos_w = int(row.get("oos_windows") or 0)
                oos_p = int(row.get("oos_passing") or 0)
                net_sh = row.get("net_sharpe")
                notes = str(row.get("notes") or "").strip()
                sh_txt = f", net Sharpe {float(net_sh):.2f}" if net_sh is not None else ""
                summary = f"{status} ({oos_p}/{oos_w} OOS{sh_txt})"
                if notes:
                    summary = f"{summary} — {notes}"
                tiers[sid] = {
                    "status": status,
                    "note": summary,
                    "record": row,
                }
        except Exception:
            pass

    if overrides:
        for sid, info in overrides.items():
            status = _normalize_validation_tier(str(info.get("status") or ""))
            note = str(info.get("note") or info.get("notes") or f"{status} (scoreboard override)")
            tiers[str(sid)] = {
                "status": status,
                "note": note,
                "record": dict(info),
            }
    return tiers


def _resolve_playbook_validation(
    playbook_id: str,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]],
    *,
    force_cap_speculative: bool = False,
    cap_reason: str = "",
) -> Tuple[str, str]:
    """Return honest `(status, note)` for `playbook_id`, defaulting to SPECULATIVE."""
    entry = (validation_tiers or {}).get(playbook_id)
    if entry is None:
        status = "SPECULATIVE"
        note = "No walk-forward OOS scoreboard record yet — SPECULATIVE"
    else:
        status = _normalize_validation_tier(str(entry.get("status") or "SPECULATIVE"))
        note = str(entry.get("note") or status)
    if force_cap_speculative and status in ("VALIDATED", "LEAD"):
        status = "SPECULATIVE"
        note = f"Capped at SPECULATIVE ({cap_reason}) [prior: {note}]"
    return status, note


def is_weekend_momentum_window(ts_ms: int) -> bool:
    """Return True inside the `[Fri 21:00 UTC, Sun 21:00 UTC)` weekend retail-flow window."""
    dt_utc = dt.datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=dt.timezone.utc)
    wd = dt_utc.weekday()  # Mon=0 .. Fri=4, Sat=5, Sun=6
    if wd == 4:
        return dt_utc.hour >= 21
    if wd == 5:
        return True
    if wd == 6:
        return dt_utc.hour < 21
    return False


def _lookup_coin_map(
    mapping: Optional[Mapping[str, Any]],
    coin: str,
) -> Any:
    """Case-aware lookup preserving Hyperliquid `k`-prefixed coins (`kPEPE`, `kBONK`)."""
    if not mapping:
        return None
    if coin in mapping:
        return mapping[coin]
    canon = canonical_coin_key(coin)
    if canon in mapping:
        return mapping[canon]
    up = coin.upper()
    if up in mapping:
        return mapping[up]
    return None


def _normalize_candle_df(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Standardize candle DataFrame to UTC DatetimeIndex + lowercase OHLCV columns sorted ascending."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "open_time_ms"])
    out = df.copy()
    rename_map: Dict[str, str] = {}
    for col in out.columns:
        low = str(col).strip().lower()
        if low in ("open", "high", "low", "close", "volume", "open_time_ms", "close_time_ms"):
            rename_map[col] = low
    if rename_map:
        out = out.rename(columns=rename_map)

    if not isinstance(out.index, pd.DatetimeIndex):
        if "open_time_ms" in out.columns:
            out.index = pd.to_datetime(out["open_time_ms"], unit="ms", utc=True)
        elif "timestamp" in out.columns:
            out.index = pd.to_datetime(out["timestamp"], utc=True)
        else:
            try:
                out.index = pd.to_datetime(out.index, utc=True)
            except Exception:
                return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "open_time_ms"])
    elif out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")

    if "open_time_ms" not in out.columns:
        out["open_time_ms"] = (out.index.astype("int64") // 1_000_000).astype("int64")

    for col in ("open", "high", "low", "close", "volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        elif col == "volume":
            out[col] = 0.0
        elif col in ("open", "high", "low") and "close" in out.columns:
            out[col] = pd.to_numeric(out["close"], errors="coerce").astype(float)

    if "close" not in out.columns:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume", "open_time_ms"])

    out = out.dropna(subset=["close"])
    out = out[out["close"] > 0.0]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def _bar_spacing_hours(df: pd.DataFrame) -> float:
    """Estimate median spacing between consecutive bars in hours (defaults to 24.0)."""
    if len(df) < 2:
        return 24.0
    diffs = np.diff(df.index.astype("int64")) / 3_600_000_000_000.0
    pos = diffs[diffs > 0.0]
    if len(pos) == 0:
        return 24.0
    return float(np.median(pos))


def _truncate_df_asof(df: pd.DataFrame, asof_ms: Optional[int]) -> pd.DataFrame:
    """Strictly drop any rows whose timestamp exceeds `asof_ms` (zero lookahead)."""
    if asof_ms is None or df.empty:
        return df
    if "open_time_ms" in df.columns:
        ts = pd.to_numeric(df["open_time_ms"], errors="coerce")
        return df[ts <= int(asof_ms)]
    if "ts_ms" in df.columns:
        ts = pd.to_numeric(df["ts_ms"], errors="coerce")
        return df[ts <= int(asof_ms)]
    if isinstance(df.index, pd.DatetimeIndex):
        asof_dt = pd.Timestamp(int(asof_ms), unit="ms", tz="UTC")
        idx = df.index.tz_convert("UTC") if df.index.tz is not None else df.index.tz_localize("UTC")
        return df[idx <= asof_dt]
    return df


def drop_incomplete_bars(df: Optional[pd.DataFrame], asof_ms: int) -> pd.DataFrame:
    """Keep only bars whose full interval has elapsed by `asof_ms`."""
    norm = _normalize_candle_df(df)
    if norm.empty:
        return norm
    bar_ms = int(round(_bar_spacing_hours(norm) * 3_600_000.0))
    opens = pd.to_numeric(norm["open_time_ms"], errors="coerce")
    return norm[opens + bar_ms <= int(asof_ms)]


def credited_funding_hours(
    hold_hours: float,
    *,
    favourable: bool,
    half_life_hours: float = FUNDING_TAILWIND_HALF_LIFE_HOURS,
) -> float:
    """Hours of the current funding rate to count over a hold.

    Extreme funding mean-reverts, so income is credited on an exponential decay while a cost is
    charged for every hour. The asymmetry is deliberate: it can only understate a signal.
    """
    hrs = max(0.0, float(hold_hours))
    if not favourable or half_life_hours <= 0.0:
        return hrs
    return (half_life_hours / math.log(2.0)) * (1.0 - 2.0 ** (-hrs / half_life_hours))


def shrink_oos_edge_bps(mean_bps: float, se_bps: Optional[float]) -> float:
    """Positive-part James-Stein shrinkage of an out-of-sample mean toward zero by its standard error."""
    m = float(mean_bps)
    if m <= 0.0:
        return m
    if se_bps is None or not math.isfinite(float(se_bps)):
        return 0.75 * m
    return m * max(0.0, 1.0 - (float(se_bps) / m) ** 2)


def resample_candles_daily(
    df: Optional[pd.DataFrame],
    *,
    asof_ms: Optional[int] = None,
) -> pd.DataFrame:
    """Convert intraday (e.g. 1h/4h) or daily OHLCV candles cleanly into UTC daily bars."""
    norm = _truncate_df_asof(_normalize_candle_df(df), asof_ms)
    if norm.empty:
        return norm
    spacing_h = _bar_spacing_hours(norm)
    if spacing_h >= 20.0:
        return norm
    agg = norm.resample("1D").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
            "open_time_ms": "first",
        }
    )
    agg = agg.dropna(subset=["close"])
    return agg[agg["close"] > 0.0]


def resolve_btc_regime(
    btc_candles: Optional[pd.DataFrame],
    *,
    override: Optional[str] = None,
    asof_ms: Optional[int] = None,
) -> Tuple[str, Optional[Regime]]:
    """Classify BTC regime (`bull`/`chop`/`bear`/`unknown`) via `src.crypto.regime.classify_btc`."""
    if override is not None:
        ov = str(override).strip().lower()
        if ov in ("bull", "chop", "bear"):
            return ov, None
    daily = resample_candles_daily(btc_candles, asof_ms=asof_ms)
    if daily.empty or len(daily) < 200:
        return "unknown", None
    hist = pd.DataFrame({"Close": daily["close"].astype(float)}, index=daily.index)
    reg = classify_btc(hist)
    if reg is None:
        return "unknown", None
    return str(reg.label).lower(), reg


@dataclass(frozen=True)
class BtcRegimeGate:
    """What Bitcoin's trend and volatility allow. Built on `src.crypto.regime` (volatility percentile, 200-day trend)."""

    state: str                     # trend_expansion / compressed / neutral / unknown
    direction: str                 # up / down / flat
    label: str                     # bull / chop / bear / unknown
    rvol_pct: Optional[float] = None
    trend_sigma: Optional[float] = None      # 14-day return in units of its own 14-day standard deviation

    @property
    def text(self) -> str:
        if self.state == "unknown" or self.rvol_pct is None or self.trend_sigma is None:
            return "Bitcoin regime unknown"
        name = {"trend_expansion": f"Bitcoin trending {self.direction}", "compressed": "Bitcoin compressed"}.get(
            self.state, "Bitcoin has no short-term trend")
        return f"{name} (volatility percentile {self.rvol_pct * 100:.0f}, 14-day move {self.trend_sigma:+.1f} sd)"


def classify_btc_gate(regime: Optional[Regime], closes: Sequence[float]) -> BtcRegimeGate:
    """Regime gate from `classify_btc` plus the size of the 14-day move against its own volatility."""
    arr = np.asarray(closes, dtype=float)
    ret = _horizon_return(arr, REGIME_TREND_DAYS)
    if regime is None or ret is None or not regime.rvol_30d > 0.0:
        return BtcRegimeGate("unknown", "flat", "unknown")
    sigma = ret / (regime.rvol_30d * math.sqrt(REGIME_TREND_DAYS / DAYS_PER_YEAR))
    direction = "up" if sigma >= REGIME_TREND_SIGMA else "down" if sigma <= -REGIME_TREND_SIGMA else "flat"
    if regime.rvol_pct >= REGIME_TREND_RVOL_PCT and direction != "flat":
        state = "trend_expansion"
    elif regime.rvol_pct <= REGIME_COMPRESSED_RVOL_PCT and direction == "flat":
        state = "compressed"
    else:
        state = "neutral"
    return BtcRegimeGate(state, direction, str(regime.label).lower(), float(regime.rvol_pct), float(sigma))


def assess_btc_gate(btc_candles: Optional[pd.DataFrame], *, asof_ms: int) -> BtcRegimeGate:
    """Regime gate on completed daily bars only, so it cannot flicker with the bar still forming."""
    daily = resample_candles_daily(drop_incomplete_bars(btc_candles, asof_ms), asof_ms=asof_ms)
    if daily.empty:
        return BtcRegimeGate("unknown", "flat", "unknown")
    hist = pd.DataFrame({"Close": daily["close"].astype(float)}, index=daily.index)
    return classify_btc_gate(classify_btc(hist), daily["close"].to_numpy(dtype=float))


def regime_action(gate: BtcRegimeGate, playbook_id: str) -> str:
    """`suppress`, `prioritize` or `neutral` for one playbook.

    Fades are suppressed while Bitcoin is trending with expanding volatility. Carry and squeezes are prioritized
    while it is compressed. This marks a signal; it never removes one, because the registered forward sample of the
    four original playbooks logs every signal they emit.
    """
    if gate.state == "trend_expansion" and playbook_id in FADE_PLAYBOOKS:
        return "suppress"
    if gate.state == "compressed" and playbook_id in RANGE_PLAYBOOKS:
        return "prioritize"
    return "neutral"


def compute_atr(df: pd.DataFrame, period: int = 14) -> Optional[float]:
    """Compute standard True Range ATR over the last `period` bars."""
    norm = _normalize_candle_df(df)
    if len(norm) < max(2, period + 1):
        return None
    highs = norm["high"].to_numpy(dtype=float)
    lows = norm["low"].to_numpy(dtype=float)
    closes = norm["close"].to_numpy(dtype=float)
    prev_c = closes[:-1]
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(np.abs(highs[1:] - prev_c), np.abs(lows[1:] - prev_c)),
    )
    if len(tr) < period:
        return None
    val = float(np.mean(tr[-period:]))
    return val if (math.isfinite(val) and val > 0.0) else None


def compute_ema(values: Sequence[float], span: int) -> Optional[float]:
    """Compute standard exponential moving average (`alpha = 2 / (span + 1)`)."""
    arr = [float(v) for v in values if v is not None and math.isfinite(float(v)) and float(v) > 0.0]
    if len(arr) < max(2, int(span)):
        return None
    alpha = 2.0 / (float(span) + 1.0)
    ema = sum(arr[:span]) / float(span)
    for x in arr[span:]:
        ema = alpha * x + (1.0 - alpha) * ema
    return ema if math.isfinite(ema) else None


def _horizon_return(closes: np.ndarray, lookback_bars: int) -> Optional[float]:
    if len(closes) <= lookback_bars or lookback_bars <= 0:
        return None
    p_now = float(closes[-1])
    p_prev = float(closes[-(lookback_bars + 1)])
    if p_prev <= 0.0 or p_now <= 0.0:
        return None
    return (p_now - p_prev) / p_prev


def select_scanner_universe(
    assets: Mapping[str, PerpAssetContext],
    *,
    min_day_vlm_usd: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    min_oi_usd: float = DEFAULT_SCANNER_MIN_OI_USD,
    limit: int = DEFAULT_UNIVERSE_LIMIT,
    exclude_coins: Iterable[str] = (),
) -> List[PerpAssetContext]:
    """Filter active Hyperliquid perps to the liquid 50–150 coin universe.

    Preserves case-sensitive Hyperliquid `k`-prefixed coins (`kPEPE`, `kBONK`) verbatim
    and sorts descending by 24h notional volume (`day_ntl_vlm`).
    """
    excluded = {canonical_coin_key(c) for c in exclude_coins if str(c).strip()}
    eligible: List[PerpAssetContext] = []
    for asset in assets.values():
        if asset.is_delisted or not math.isfinite(asset.mark_px) or asset.mark_px <= 0.0:
            continue
        if canonical_coin_key(asset.coin) in excluded:
            continue
        if asset.day_ntl_vlm >= float(min_day_vlm_usd) and asset.open_interest_usd >= float(min_oi_usd):
            eligible.append(asset)
    eligible.sort(key=lambda a: a.day_ntl_vlm, reverse=True)
    return eligible[: max(1, int(limit))]


def estimate_conservative_slippage_bps(
    asset: PerpAssetContext,
    staged_notional_usd: float,
) -> Tuple[float, float, bool]:
    """Conservative one-way slippage fallback `(entry_bps, exit_bps, wide_impact)` when L2 book is absent.

    Uses Hyperliquid's `impactPxs` spread when available, floored by a liquidity-tier
    estimate from 24h dollar volume plus a size-to-volume impact surcharge so missing L2
    books NEVER silently default to 0 bps slippage.
    """
    vlm = max(0.0, float(asset.day_ntl_vlm))
    if vlm >= 500_000_000.0:
        tier_floor = 5.0
    elif vlm >= 100_000_000.0:
        tier_floor = 10.0
    elif vlm >= 50_000_000.0:
        tier_floor = 14.0
    elif vlm >= 10_000_000.0:
        tier_floor = 25.0
    else:
        tier_floor = 45.0

    # Size surcharge if staged notional is large relative to daily turnover
    size_surcharge = 0.0
    if vlm > 0.0:
        part = float(staged_notional_usd) / vlm
        if part > 0.001:
            size_surcharge = min(40.0, (part - 0.001) * 5_000.0)

    impact_half_bps = 0.0
    wide_impact = False
    ref_px = asset.mid_px if (asset.mid_px is not None and asset.mid_px > 0.0) else asset.mark_px
    if (
        asset.impact_bid_px is not None
        and asset.impact_ask_px is not None
        and asset.impact_bid_px > 0.0
        and asset.impact_ask_px >= asset.impact_bid_px
        and ref_px > 0.0
    ):
        impact_spread_bps = ((asset.impact_ask_px - asset.impact_bid_px) / ref_px) * 10_000.0
        impact_half_bps = 0.5 * impact_spread_bps
        wide_impact = impact_spread_bps > 60.0

    one_way = max(tier_floor, impact_half_bps) + size_surcharge
    return one_way, one_way, wide_impact


def _extract_oi_series(
    oi_entry: Any,
    candles: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.Series], str, bool, str]:
    """Extract a contract-level OI time series `(series_utc, source, is_proxy, basis_kind)`.

    CRITICAL QUANT INVARIANT:
      Prefers `oi_base` (number of contracts/tokens) over `oi_usd` so a -15% spot crash
      with ZERO liquidations does NOT mechanically fake a -15% OI washout!
      When only `oi_usd` is present (e.g. Coinalyze USD-converted OI), divides by aligned
      candle close price to recover contract-level OI (`oi_usd_price_adjusted`).
    """
    if oi_entry is None:
        return None, "unavailable", False, "none"

    source = "unknown"
    is_proxy = False
    if isinstance(oi_entry, dict):
        source = str(oi_entry.get("source") or "unknown")
        is_proxy = bool(oi_entry.get("is_proxy", False))
        df = oi_entry.get("df")
    elif isinstance(oi_entry, pd.DataFrame):
        df = oi_entry
        source = "dataframe"
    else:
        return None, "unavailable", False, "none"

    if not isinstance(df, pd.DataFrame) or df.empty:
        return None, source, is_proxy, "none"

    work = df.copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        if "ts_ms" in work.columns:
            work.index = pd.to_datetime(work["ts_ms"], unit="ms", utc=True)
        else:
            try:
                work.index = pd.to_datetime(work.index, utc=True)
            except Exception:
                return None, source, is_proxy, "none"
    elif work.index.tz is None:
        work.index = work.index.tz_localize("UTC")
    else:
        work.index = work.index.tz_convert("UTC")
    work = work[~work.index.duplicated(keep="last")].sort_index()

    oi_base = pd.to_numeric(work["oi_base"], errors="coerce") if "oi_base" in work.columns else pd.Series(dtype=float)
    oi_base_valid = oi_base.dropna()
    oi_base_valid = oi_base_valid[oi_base_valid > 0.0]
    if len(oi_base_valid) >= 2:
        return oi_base_valid.astype(float), source, is_proxy, "oi_base"

    oi_usd = pd.to_numeric(work["oi_usd"], errors="coerce") if "oi_usd" in work.columns else pd.Series(dtype=float)
    oi_usd_valid = oi_usd.dropna()
    oi_usd_valid = oi_usd_valid[oi_usd_valid > 0.0]
    if len(oi_usd_valid) < 2:
        return None, source, is_proxy, "none"

    # Attempt price adjustment to avoid confusing mark-to-market decline with deleveraging
    if "mark_px" in work.columns:
        mpx = pd.to_numeric(work["mark_px"], errors="coerce").reindex(oi_usd_valid.index)
        if mpx.notna().all() and (mpx > 0.0).all():
            return (oi_usd_valid / mpx).astype(float), source, is_proxy, "oi_usd_price_adjusted"

    norm_c = _normalize_candle_df(candles)
    if not norm_c.empty:
        aligned_px = norm_c["close"].reindex(oi_usd_valid.index, method="ffill")
        valid_mask = aligned_px.notna() & (aligned_px > 0.0)
        if int(valid_mask.sum()) >= 2:
            return (oi_usd_valid[valid_mask] / aligned_px[valid_mask]).astype(float), source, is_proxy, "oi_usd_price_adjusted"

    return oi_usd_valid.astype(float), source, is_proxy, "oi_usd_unadjusted"


def _compute_oi_change_window(
    oi_series: Optional[pd.Series],
    *,
    asof_ms: int,
    min_window_hours: float = 4.0,
    max_window_hours: float = 24.0,
    max_staleness_hours: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Compute `(best_drop_or_change_frac, latest_window_change_frac)` over `[min_h, max_h]` ending at `asof_ms`.

    Returns `(max_drawdown_oi_frac, end_to_end_oi_change_frac)` using only points `<= asof_ms`:
      - `max_drawdown_oi_frac`: `(latest_oi - peak_oi_in_window) / peak_oi_in_window` (negative on washout)
      - `end_to_end_oi_change_frac`: `(latest_oi - earliest_oi_in_window) / earliest_oi_in_window` (positive on buildup)

    Rejects stale OI series whose newest observation is older than `max_staleness_hours`
    (default `min(24.0, max(12.0, max_window_hours))`) relative to `asof_ms` so weeks-old
    snapshots can never trigger a live washout or rising-OI confirmation.
    """
    if oi_series is None or len(oi_series) < 2:
        return None
    asof_dt = pd.Timestamp(asof_ms, unit="ms", tz="UTC")
    hist = oi_series[oi_series.index <= asof_dt]
    if len(hist) < 2:
        return None
    latest_ts = hist.index[-1]
    stale_limit_h = (
        float(max_staleness_hours)
        if max_staleness_hours is not None
        else min(24.0, max(12.0, float(max_window_hours)))
    )
    if (asof_dt - latest_ts) > pd.Timedelta(hours=stale_limit_h):
        return None
    latest_val = float(hist.iloc[-1])
    if latest_val <= 0.0:
        return None
    start_bound = latest_ts - pd.Timedelta(hours=float(max_window_hours))
    end_bound = latest_ts - pd.Timedelta(hours=float(min_window_hours))
    win = hist[hist.index >= start_bound]
    if len(win) < 2:
        return None
    prior_candidates = win[win.index <= end_bound]
    if prior_candidates.empty:
        return None
    peak_prior = float(prior_candidates.max())
    earliest_prior = float(win.iloc[0])
    if peak_prior <= 0.0 or earliest_prior <= 0.0:
        return None
    drop_from_peak = (latest_val - peak_prior) / peak_prior
    end_to_end = (latest_val - earliest_prior) / earliest_prior
    return drop_from_peak, end_to_end


# ── Unified Output Dataclasses ────────────────────────────────────────────

@dataclass(frozen=True)
class LeverageShout:
    """Unified directional perp signal priced net of fees, L2 slippage, funding, and liq guardrails."""

    playbook_id: str
    playbook_name: str
    coin: str
    side: str                                # "long" or "short"
    horizon_hours: float
    asof_ms: int

    # Honest validation status (loaded from validation_scoreboard — NEVER inflated!)
    validation_status: str                   # VALIDATED / LEAD / SPECULATIVE / DEAD
    validation_note: str

    # Signal & Regime context
    signal_score: float
    btc_regime: str                          # bull / chop / bear / unknown
    macro_posture: str                       # DEPLOY / HALF_SIZE / HEDGED_ONLY
    macro_leverage_multiplier: float
    crowding_size_multiplier: float
    weekend_momentum_window: bool

    # Entry / Stop / Target / Vol
    entry_px: float
    stop_px: float
    target_px: float
    stop_dist_frac: float
    expected_move_frac: float
    atr_value: float
    atr_stop_mult: float
    rv_20_annual: Optional[float]
    inverse_vol_weight: Optional[float]

    # Exact pricing, slippage, funding, liquidation & guardrails
    order_mode: str                          # "maker_alo" or "taker"
    hourly_funding_rate: float
    funding_apr_simple: float
    slippage_source: str                     # "l2_book" or "conservative_fallback_estimate"
    entry_slippage_bps: float
    exit_slippage_bps: float
    liquidity_assessment: Optional[LiquidityAssessment]
    sizing_plan: PositionSizingPlan
    net_ev: NetEVBreakdown
    suggested_leverage: float
    max_safe_leverage: float
    liq_px: float
    liq_dist_frac: float
    liq_trap: bool
    illiquid_book: bool
    actionable: bool
    gates: Tuple[str, ...]
    tags: Tuple[str, ...]
    rationale: str
    metrics: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CarryOpportunity:
    """Delta-neutral Long Spot + Short 1x-2x Hyperliquid Perp funding carry structure."""

    playbook_id: str
    coin: str
    asof_ms: int
    spot_venue_tag: str                      # "HL_NATIVE_SPOT" or "CROSS_VENUE_SPOT (SPLIT_MARGIN_LIQ_RISK)"
    spot_pair: Optional[str]
    spot_unit_multiplier: float
    perp_px: float
    spot_px_scaled: Optional[float]
    spot_perp_basis_bps: float

    # Funding & yield metrics
    current_funding_hourly: float
    predicted_hl_funding_hourly: Optional[float]
    effective_funding_hourly: float
    gross_notional_apr: float
    annualized_net_yield: float              # Notional APR net of amortized RT costs
    gross_capital_adjusted_apr: float        # Gross return on total deployed capital (spot + perp margin)
    capital_adjusted_apr: float              # Net return on deployed capital after amortized RT costs
    perp_leverage: float
    notional_usd: float
    total_deployed_capital_usd: float
    perp_short_liq_px: Optional[float]
    perp_short_liq_dist_frac: Optional[float]

    # Stability & cross-venue comparison
    funding_7d_avg_apr: Optional[float]
    funding_7d_std_apr: Optional[float]
    funding_7d_positive_frac: Optional[float]
    funding_24h_72h_sustained: Optional[bool]
    funding_stability_score: Optional[float]
    hl_vs_cex_funding_spread_apr: Optional[float]
    cex_funding_apr_by_venue: Dict[str, float]

    # Breakeven & Auto-Exit Trigger
    order_mode: str
    expected_hold_days: float
    breakeven_hours: float
    basis_adjusted_breakeven_hours: float
    total_round_trip_cost_bps: float
    tbill_hurdle_apr: float
    auto_exit_triggered: bool
    auto_exit_reason: Optional[str]
    carry_breakdown: CarryBreakevenBreakdown
    slippage_source: str

    # Validation & gating
    validation_status: str
    validation_note: str
    actionable: bool
    gates: Tuple[str, ...]
    tags: Tuple[str, ...]
    rationale: str


@dataclass(frozen=True)
class DeskScanBundle:
    """Aggregated output of all 4 Option B Playbooks on a live market snapshot."""

    asof_ms: int
    universe_size: int
    btc_regime: str
    macro_posture: str
    weekend_momentum_window: bool
    xsect_momentum: Tuple[LeverageShout, ...]
    funding_carry: Tuple[CarryOpportunity, ...]
    oi_washout: Tuple[LeverageShout, ...]
    neg_funding_squeeze: Tuple[LeverageShout, ...]
    oi_compression: Tuple[LeverageShout, ...] = ()
    persistent_carry: Tuple[CarryOpportunity, ...] = ()
    btc_gate: BtcRegimeGate = BtcRegimeGate("unknown", "flat", "unknown")
    features: Dict[str, MicroFeatures] = field(default_factory=dict)

    @property
    def directional(self) -> Tuple[LeverageShout, ...]:
        return (*self.xsect_momentum, *self.oi_washout, *self.neg_funding_squeeze, *self.oi_compression)

    @property
    def carry(self) -> Tuple[CarryOpportunity, ...]:
        return (*self.funding_carry, *self.persistent_carry)


# ── Unified Directional Shout Builder (Pricing + Risk Guardrails) ─────────

def _build_leverage_shout(
    *,
    playbook_id: str,
    playbook_name: str,
    asset: PerpAssetContext,
    side: str,
    horizon_hours: float,
    asof_ms: int,
    signal_score: float,
    btc_regime: str,
    entry_px: float,
    stop_px: float,
    target_px: float,
    atr_value: float,
    atr_stop_mult: float,
    rv_20_annual: Optional[float],
    assumed_win_rate: float,
    profile: CryptoProfile,
    fee_schedule: FeeSchedule,
    macro_assessment: Optional[MacroCatalystAssessment],
    max_prior_expected_move_frac: float = 0.0125,
    crowding_size_multiplier: float = 1.0,
    regime_size_multiplier: float = 1.0,
    inverse_vol_weight: Optional[float] = None,
    l2_book: Optional[L2BookSnapshot] = None,
    requested_leverage: Optional[float] = None,
    open_portfolio_risk_usd: float = 0.0,
    daily_pnl_usd: float = 0.0,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    force_cap_speculative: bool = False,
    cap_reason: str = "",
    extra_tags: Sequence[str] = (),
    rationale: str = "",
    metrics: Optional[Dict[str, Any]] = None,
) -> LeverageShout:
    """Price, size, and liquidation-gate a directional perp signal honestly."""
    side_sign = 1 if side == "long" else -1
    stop_dist_frac = abs(entry_px - stop_px) / entry_px
    target_dist_frac = max(0.0, float(side_sign) * (target_px - entry_px) / entry_px)
    rr_ratio = target_dist_frac / stop_dist_frac if stop_dist_frac > 0.0 else 0.0

    # Calibrate expected_move_frac honestly from empirical OOS gross price edge whenever
    # scoreboard details exist (>= 10 OOS trades); otherwise fall back to a realistic
    # bounded prior (capped so high funding drag / wide slippage honestly trips NEGATIVE_NET_EV).
    p_win = max(0.25, min(0.55, float(assumed_win_rate)))
    raw_prior_move = p_win * target_dist_frac - (1.0 - p_win) * stop_dist_frac
    expected_move_frac = min(float(max_prior_expected_move_frac), raw_prior_move)
    ev_source = "conservative_prior"
    oos_gross_price_bps: Optional[float] = None

    tier_entry = (validation_tiers or {}).get(playbook_id)
    tier_rec = tier_entry.get("record") if isinstance(tier_entry, Mapping) else None
    if isinstance(tier_rec, Mapping):
        raw_details = tier_rec.get("details")
        details_map: Mapping[str, Any] = raw_details if isinstance(raw_details, Mapping) else tier_rec
        n_oos_trades = int(details_map.get("total_trades") or 0)
        raw_price_bps = details_map.get("avg_gross_price_bps")
        if raw_price_bps is None and details_map.get("avg_gross_bps") is not None:
            raw_price_bps = float(details_map["avg_gross_bps"]) - float(details_map.get("avg_funding_bps") or 0.0)
        if raw_price_bps is not None and n_oos_trades >= 10:
            oos_gross_price_bps = float(raw_price_bps)
            raw_se = details_map.get("se_gross_price_bps")
            shrunk_bps = shrink_oos_edge_bps(
                oos_gross_price_bps, float(raw_se) if raw_se is not None else None
            )
            expected_move_frac = shrunk_bps / 10_000.0
            ev_source = "oos_scoreboard"

    macro_posture = macro_assessment.posture if macro_assessment is not None else "DEPLOY"
    macro_mult = float(macro_assessment.leverage_multiplier) if macro_assessment is not None else 1.0
    crowd_mult = max(0.25, min(1.0, float(crowding_size_multiplier)))
    reg_mult = max(0.25, min(1.0, float(regime_size_multiplier)))
    combined_mult = max(0.10, min(1.0, macro_mult * crowd_mult * reg_mult))

    eff_risk_pct = max(0.10, profile.risk_per_trade_pct * combined_mult)
    eff_target_vol = max(0.05, profile.target_annual_vol * combined_mult)
    eff_default_iso_lev = max(1.0, min(profile.max_leverage_cap, 3.0 * combined_mult))

    # First-pass sizing to estimate notional for L2 liquidity audit
    initial_plan = size_perp_position(
        side=side,
        entry_px=entry_px,
        bankroll_usd=profile.bankroll_usd,
        stop_px=stop_px,
        rv_annual=rv_20_annual,
        risk_per_trade_pct=eff_risk_pct,
        target_annual_vol=eff_target_vol,
        requested_leverage=requested_leverage,
        default_isolated_leverage=eff_default_iso_lev,
        margin_table=asset.margin_table,
        asset_max_leverage=asset.max_leverage,
        user_leverage_cap=profile.max_leverage_cap,
        liq_buffer=profile.liq_safety_buffer,
        fee_schedule=fee_schedule,
        order_mode=profile.default_order_mode,
        open_portfolio_risk_usd=open_portfolio_risk_usd,
        max_portfolio_heat_pct=profile.max_portfolio_heat_pct,
        daily_pnl_usd=daily_pnl_usd,
        daily_loss_limit_pct=profile.daily_loss_limit_pct,
    )
    eval_notional = max(initial_plan.notional_usd, HL_MIN_NOTIONAL_USD)

    tags: List[str] = list(extra_tags)
    extra_gates: List[str] = []
    liq_assess: Optional[LiquidityAssessment] = None
    illiquid_book = False

    if l2_book is not None:
        liq_assess = l2_book.assess_liquidity(side, eval_notional)
        slippage_source = "l2_book"
        e_slip = liq_assess.entry_fill.slippage_from_mid_bps
        x_slip = liq_assess.exit_fill.slippage_from_mid_bps
        fallback_e, fallback_x, _ = estimate_conservative_slippage_bps(asset, eval_notional)
        entry_slip_bps = float(e_slip) if e_slip is not None else fallback_e
        exit_slip_bps = float(x_slip) if x_slip is not None else fallback_x
        illiquid_book = bool(liq_assess.illiquid_book)
    else:
        entry_slip_bps, exit_slip_bps, wide_impact = estimate_conservative_slippage_bps(asset, eval_notional)
        slippage_source = "conservative_fallback_estimate"
        tags.append("ESTIMATED_SLIPPAGE_NO_L2")
        if wide_impact:
            extra_gates.append("WIDE_IMPACT_SPREAD")

    # Final sizing pass incorporating real L2 assessment (exit stop-slippage + ILLIQUID_BOOK gate)
    sizing_plan = size_perp_position(
        side=side,
        entry_px=entry_px,
        bankroll_usd=profile.bankroll_usd,
        stop_px=stop_px,
        rv_annual=rv_20_annual,
        risk_per_trade_pct=eff_risk_pct,
        target_annual_vol=eff_target_vol,
        requested_leverage=requested_leverage,
        default_isolated_leverage=eff_default_iso_lev,
        margin_table=asset.margin_table,
        asset_max_leverage=asset.max_leverage,
        user_leverage_cap=profile.max_leverage_cap,
        liq_buffer=profile.liq_safety_buffer,
        fee_schedule=fee_schedule,
        order_mode=profile.default_order_mode,
        liquidity=liq_assess,
        open_portfolio_risk_usd=open_portfolio_risk_usd,
        max_portfolio_heat_pct=profile.max_portfolio_heat_pct,
        daily_pnl_usd=daily_pnl_usd,
        daily_loss_limit_pct=profile.daily_loss_limit_pct,
    )
    final_notional = max(sizing_plan.notional_usd, HL_MIN_NOTIONAL_USD)

    funding_is_tailwind = float(side_sign) * asset.funding_hourly < 0.0
    funding_hours = credited_funding_hours(horizon_hours, favourable=funding_is_tailwind)
    net_ev = compute_net_ev(
        side=side,
        notional_usd=final_notional,
        expected_move_frac=expected_move_frac,
        hold_hours=funding_hours,
        hourly_funding_rate=asset.funding_hourly,
        entry_slippage_bps=entry_slip_bps,
        exit_slippage_bps=exit_slip_bps,
        fee_schedule=fee_schedule,
        stop_exit_prob=1.0 - p_win,
        entry_px=entry_px,
        oracle_px=asset.oracle_px,
    )

    val_status, val_note = _resolve_playbook_validation(
        playbook_id,
        validation_tiers,
        force_cap_speculative=force_cap_speculative,
        cap_reason=cap_reason,
    )

    gates: List[str] = list(sizing_plan.gates) + extra_gates
    if val_status == "DEAD":
        gates.append("STRATEGY_DEAD")
    if macro_posture == "HEDGED_ONLY":
        gates.append("MACRO_HEDGED_ONLY")
        tags.append("MACRO_HEDGED_ONLY")
    elif macro_posture == "HALF_SIZE":
        tags.append("MACRO_HALF_SIZE")

    mode_positive_ev = (
        net_ev.positive_ev_maker
        if profile.default_order_mode == "maker_alo"
        else net_ev.positive_ev_taker
    )
    if not mode_positive_ev:
        gates.append("NEGATIVE_NET_EV")

    if btc_regime == "unknown":
        tags.append("BTC_REGIME_UNKNOWN")

    if ev_source == "oos_scoreboard":
        tags.append("EV_CALIBRATED_FROM_OOS")
    else:
        tags.append("UNVALIDATED_EV_PRIOR")

    weekend_flag = is_weekend_momentum_window(asof_ms)
    if weekend_flag:
        tags.append("WEEKEND_MOMENTUM_WINDOW")

    # Deduplicate gates/tags preserving order
    dedup_gates = tuple(dict.fromkeys(gates))
    dedup_tags = tuple(dict.fromkeys(tags))

    out_metrics = dict(metrics or {})
    out_metrics.update(
        {
            "assumed_win_rate": p_win,
            "ev_calibration_source": ev_source,
            "exit_plan": dict(EXIT_PLANS.get(playbook_id, {"take_profit": True, "time_exit_hours": horizon_hours})),
            "funding_hours_credited": funding_hours,
            "funding_is_tailwind": funding_is_tailwind,
            "oos_gross_price_bps": oos_gross_price_bps,
            "reward_risk_ratio": rr_ratio,
            "target_dist_frac": target_dist_frac,
            "combined_throttle_mult": combined_mult,
            "day_ntl_vlm": asset.day_ntl_vlm,
            "open_interest_usd": asset.open_interest_usd,
        }
    )

    return LeverageShout(
        playbook_id=playbook_id,
        playbook_name=playbook_name,
        coin=asset.coin,
        side=side,
        horizon_hours=float(horizon_hours),
        asof_ms=int(asof_ms),
        validation_status=val_status,
        validation_note=val_note,
        signal_score=float(signal_score),
        btc_regime=btc_regime,
        macro_posture=macro_posture,
        macro_leverage_multiplier=macro_mult,
        crowding_size_multiplier=crowd_mult,
        weekend_momentum_window=weekend_flag,
        entry_px=float(entry_px),
        stop_px=float(stop_px),
        target_px=float(target_px),
        stop_dist_frac=float(stop_dist_frac),
        expected_move_frac=float(expected_move_frac),
        atr_value=float(atr_value),
        atr_stop_mult=float(atr_stop_mult),
        rv_20_annual=rv_20_annual,
        inverse_vol_weight=inverse_vol_weight,
        order_mode=profile.default_order_mode,
        hourly_funding_rate=float(asset.funding_hourly),
        funding_apr_simple=float(asset.funding_apr_simple),
        slippage_source=slippage_source,
        entry_slippage_bps=float(entry_slip_bps),
        exit_slippage_bps=float(exit_slip_bps),
        liquidity_assessment=liq_assess,
        sizing_plan=sizing_plan,
        net_ev=net_ev,
        suggested_leverage=float(sizing_plan.suggested_leverage),
        max_safe_leverage=float(sizing_plan.max_safe_leverage),
        liq_px=float(sizing_plan.liq_estimate.liq_px),
        liq_dist_frac=float(sizing_plan.liq_estimate.liq_dist_frac),
        liq_trap=bool(sizing_plan.liq_trap),
        illiquid_book=illiquid_book,
        actionable=len(dedup_gates) == 0,
        gates=dedup_gates,
        tags=dedup_tags,
        rationale=rationale,
        metrics=out_metrics,
    )


# ── Playbook 1: Vol-Managed Cross-Sectional Momentum (50-150 Perps) ───────

def _crowding_overlay(
    side: str,
    funding_apr: float,
    oi_change_24h: Optional[float],
    base_atr_mult: float,
) -> Tuple[float, float, Tuple[str, ...]]:
    """Empirical crowding overlay: size throttle + tighter ATR stop (NEVER blind contrarian shorting).

    Applies when directional positioning is crowded in the SAME direction as the trade:
      - Long with extreme positive funding (`>= 50%` elevated / `>= 100%` extreme) or elevated
        funding (`>= 30%`) + OI surge (`>= +20%`).
      - Short with extreme negative funding (`<= -50%` elevated / `<= -100%` extreme) or
        negative funding (`<= -30%`) + OI surge (`>= +20%`).
    """
    same_dir_apr = funding_apr if side == "long" else -funding_apr
    oi_surge = oi_change_24h is not None and oi_change_24h >= 0.20

    if same_dir_apr >= 1.00 or (same_dir_apr >= 0.60 and oi_surge):
        return (
            0.50,
            max(1.25, base_atr_mult * 0.65),
            ("EXTREME_CROWDING_THROTTLE", "CROWDING_TIGHT_ATR_STOP"),
        )
    if same_dir_apr >= 0.50 or (same_dir_apr >= 0.30 and oi_surge):
        return (
            0.65,
            max(1.40, base_atr_mult * 0.78),
            ("ELEVATED_CROWDING_THROTTLE", "CROWDING_TIGHT_ATR_STOP"),
        )
    return 1.0, base_atr_mult, ()


def scan_xsect_momentum(
    assets: Mapping[str, PerpAssetContext],
    candles_by_coin: Mapping[str, pd.DataFrame],
    *,
    profile: Optional[CryptoProfile] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    btc_candles: Optional[pd.DataFrame] = None,
    btc_regime_override: Optional[str] = None,
    macro_assessment: Optional[MacroCatalystAssessment] = None,
    oi_history_by_coin: Optional[Mapping[str, Any]] = None,
    l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    db_path: Optional[str] = None,
    asof_ms: Optional[int] = None,
    min_day_vlm_usd: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    min_oi_usd: float = DEFAULT_SCANNER_MIN_OI_USD,
    universe_limit: int = DEFAULT_UNIVERSE_LIMIT,
    top_decile_frac: float = 0.10,
    allow_shorts_in_bull: bool = False,
    horizon_hours: float = HORIZON_HOURS[PLAYBOOK_XSECT_MOMENTUM],
    base_atr_mult: float = 2.5,
    reward_risk_mult: float = 2.2,
    requested_leverage: Optional[float] = None,
    open_portfolio_risk_usd: float = 0.0,
    daily_pnl_usd: float = 0.0,
) -> List[LeverageShout]:
    """Playbook 1: Vol-managed multi-horizon cross-sectional momentum across 50-150 HL perps."""
    prof = (profile if profile is not None else CryptoProfile()).validate()
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(prof)
    now_ms = int(asof_ms if asof_ms is not None else time.time() * 1000.0)
    tiers = (
        dict(validation_tiers)
        if validation_tiers is not None
        else (load_validation_tiers(db_path=db_path) if db_path is not None else {})
    )

    universe = select_scanner_universe(
        assets,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        limit=universe_limit,
    )
    if not universe:
        return []

    btc_raw = btc_candles if btc_candles is not None else _lookup_coin_map(candles_by_coin, "BTC")
    btc_daily = resample_candles_daily(btc_raw, asof_ms=now_ms)
    btc_regime, _ = resolve_btc_regime(btc_daily, override=btc_regime_override, asof_ms=now_ms)

    btc_rets: Dict[int, float] = {}
    if not btc_daily.empty:
        btc_closes = btc_daily["close"].to_numpy(dtype=float)
        for d in (3, 7, 14, 30):
            r = _horizon_return(btc_closes, d)
            if r is not None:
                btc_rets[d] = r

    horizon_weights: Tuple[Tuple[int, float], ...] = ((3, 0.15), (7, 0.30), (14, 0.30), (30, 0.25))
    scored: List[Dict[str, Any]] = []

    for asset in universe:
        raw_df = _lookup_coin_map(candles_by_coin, asset.coin)
        daily = resample_candles_daily(raw_df, asof_ms=now_ms)
        if len(daily) < 21:
            continue
        closes = daily["close"].to_numpy(dtype=float)
        rv_20 = realized_vol_annualized(closes, window=20, periods_per_year=DAYS_PER_YEAR)
        atr = compute_atr(daily, period=14)
        if rv_20 is None or atr is None or atr <= 0.0:
            continue

        denom_vol = max(rv_20, 0.15)
        w_sum = 0.0
        mom_acc = 0.0
        rs_w_sum = 0.0
        rs_acc = 0.0
        rets_map: Dict[str, Optional[float]] = {}

        for d, w in horizon_weights:
            r = _horizon_return(closes, d)
            rets_map[f"ret_{d}d"] = r
            if r is not None:
                mom_acc += w * r
                w_sum += w
                if d in btc_rets:
                    rs_acc += w * (r - btc_rets[d])
                    rs_w_sum += w
        if w_sum <= 0.0:
            continue

        raw_mom = mom_acc / w_sum
        risk_adj_mom = raw_mom / denom_vol
        rs_vs_btc: Optional[float] = (rs_acc / rs_w_sum) if rs_w_sum > 0.0 else None
        rs_risk_adj = (rs_vs_btc / denom_vol) if rs_vs_btc is not None else None
        composite = (
            (0.70 * risk_adj_mom + 0.30 * rs_risk_adj)
            if rs_risk_adj is not None
            else risk_adj_mom
        )

        scored.append(
            {
                "asset": asset,
                "daily": daily,
                "entry_px": float(asset.mark_px),
                "rv_20": float(rv_20),
                "atr": float(atr),
                "raw_mom": raw_mom,
                "risk_adj_mom": risk_adj_mom,
                "rs_vs_btc": rs_vs_btc,
                "composite": composite,
                "rets": rets_map,
                "partial_30d": rets_map.get("ret_30d") is None,
            }
        )

    if not scored:
        return []

    scored.sort(key=lambda r: float(r["composite"]), reverse=True)
    n_scored = len(scored)
    n_leg = max(1, int(round(n_scored * max(0.02, min(0.40, float(top_decile_frac))))))

    # Avoid overlap between top and bottom legs on tiny universes
    if n_scored == 1:
        long_cands = [scored[0]] if scored[0]["composite"] > 0.0 else []
        short_cands = [scored[0]] if (scored[0]["composite"] < 0.0 and btc_regime != "bull") else []
    else:
        n_leg = min(n_leg, n_scored // 2)
        long_cands = [c for c in scored[:n_leg] if float(c["composite"]) > 0.0 and float(c["risk_adj_mom"]) > 0.0]
        if btc_regime == "bull" and not allow_shorts_in_bull:
            short_cands = []
        else:
            short_cands = [
                c
                for c in reversed(scored[-n_leg:])
                if float(c["composite"]) < 0.0 and float(c["risk_adj_mom"]) < 0.0
            ]

    def _inv_vol_weights(cands: List[Dict[str, Any]]) -> Dict[str, float]:
        if not cands:
            return {}
        raw_w = {str(c["asset"].coin): 1.0 / max(float(c["rv_20"]), 0.15) for c in cands}
        tot = sum(raw_w.values())
        return {k: (v / tot if tot > 0.0 else 1.0 / len(cands)) for k, v in raw_w.items()}

    long_weights = _inv_vol_weights(long_cands)
    short_weights = _inv_vol_weights(short_cands)

    shouts: List[LeverageShout] = []
    for side, cands, weights in (
        ("long", long_cands, long_weights),
        ("short", short_cands, short_weights),
    ):
        for rank_idx, item in enumerate(cands, start=1):
            cand_asset: PerpAssetContext = item["asset"]
            entry_px = float(item["entry_px"])
            atr = float(item["atr"])
            rv_20 = float(item["rv_20"])
            comp = float(item["composite"])

            # Optional 24h OI surge check for crowding overlay
            oi_entry = _lookup_coin_map(oi_history_by_coin, cand_asset.coin)
            oi_ser, _, _, _ = _extract_oi_series(oi_entry, item["daily"])
            oi_chg = _compute_oi_change_window(oi_ser, asof_ms=now_ms, min_window_hours=4.0, max_window_hours=24.0)
            oi_24h_delta = oi_chg[1] if oi_chg is not None else None

            crowd_mult, eff_atr_mult, crowd_tags = _crowding_overlay(
                side, cand_asset.funding_apr_simple, oi_24h_delta, base_atr_mult
            )

            reg_mult = 1.0
            extra_tags: List[str] = list(crowd_tags)
            if side == "long" and btc_regime == "bear":
                reg_mult = 0.50
                extra_tags.append("BEAR_REGIME_LONG_THROTTLE")
            if item["partial_30d"]:
                extra_tags.append("PARTIAL_30D_HISTORY")

            stop_dist_raw = min(0.25, max(0.02, (eff_atr_mult * atr) / entry_px))
            s_sign = 1 if side == "long" else -1
            stop_px = entry_px * (1.0 - s_sign * stop_dist_raw)
            target_px = entry_px * (1.0 + s_sign * (reward_risk_mult * stop_dist_raw))

            # Conservative unvalidated prior (+0.10R..+0.17R, capped at +125 bps in _build_leverage_shout
            # when no OOS scoreboard exists, so punishing funding or wide slippage trips NEGATIVE_NET_EV)
            strength_adj = min(0.02, max(0.0, abs(comp) * 0.02))
            p_win_prior = 0.345 + strength_adj

            l2_book = _lookup_coin_map(l2_books, cand_asset.coin)
            rs_txt = (
                f", RS vs BTC {item['rs_vs_btc'] * 100.0:+.1f}%"
                if item["rs_vs_btc"] is not None
                else ""
            )
            crowd_txt = (
                f" | Crowding throttle {crowd_mult:.2f}x + tight {eff_atr_mult:.2f}x ATR stop"
                if crowd_mult < 1.0
                else ""
            )
            rationale = (
                f"Rank #{rank_idx}/{n_scored} {side.upper()} vol-managed momentum "
                f"(score {comp:+.2f}, RV20 {rv_20 * 100.0:.0f}%{rs_txt}, BTC regime {btc_regime.upper()})"
                f"{crowd_txt}"
            )

            shout = _build_leverage_shout(
                playbook_id=PLAYBOOK_XSECT_MOMENTUM,
                playbook_name="Vol-Managed Cross-Sectional Momentum",
                asset=cand_asset,
                side=side,
                horizon_hours=horizon_hours,
                asof_ms=now_ms,
                signal_score=comp,
                btc_regime=btc_regime,
                entry_px=entry_px,
                stop_px=stop_px,
                target_px=target_px,
                atr_value=atr,
                atr_stop_mult=eff_atr_mult,
                rv_20_annual=rv_20,
                assumed_win_rate=p_win_prior,
                profile=prof,
                fee_schedule=fees,
                macro_assessment=macro_assessment,
                crowding_size_multiplier=crowd_mult,
                regime_size_multiplier=reg_mult,
                inverse_vol_weight=weights.get(cand_asset.coin),
                l2_book=l2_book,
                requested_leverage=requested_leverage,
                open_portfolio_risk_usd=open_portfolio_risk_usd,
                daily_pnl_usd=daily_pnl_usd,
                validation_tiers=tiers,
                extra_tags=extra_tags,
                rationale=rationale,
                metrics={
                    **item["rets"],
                    "risk_adj_momentum": item["risk_adj_mom"],
                    "rs_vs_btc": item["rs_vs_btc"],
                    "cross_sectional_rank": rank_idx,
                    "universe_scored": n_scored,
                    "oi_24h_delta": oi_24h_delta,
                },
            )
            shouts.append(shout)

    shouts.sort(key=lambda s: (s.actionable, abs(s.signal_score)), reverse=True)
    return shouts


# ── Playbook 2: Delta-Neutral Funding Carry & Spot-Perp Basis Harvester ───

def _analyze_funding_history_stability(
    funding_df: Optional[pd.DataFrame],
    *,
    asof_ms: int,
    min_funding_apr: float,
) -> Dict[str, Any]:
    """Compute 7d avg APR, std APR, positive fraction, 24h/72h persistence, and stability score."""
    empty: Dict[str, Any] = {
        "avg_7d_apr": None,
        "std_7d_apr": None,
        "pos_frac_7d": None,
        "avg_24h_apr": None,
        "avg_72h_apr": None,
        "sustained_24h_72h": None,
        "stability_score": None,
        "points_7d": 0,
    }
    if funding_df is None or funding_df.empty or "funding_rate" not in funding_df.columns:
        return empty
    work = funding_df.copy()
    if "time_ms" in work.columns:
        ts_ms = pd.to_numeric(work["time_ms"], errors="coerce")
    elif isinstance(work.index, pd.DatetimeIndex):
        idx = work.index.tz_convert("UTC") if work.index.tz is not None else work.index.tz_localize("UTC")
        ts_ms = pd.Series(idx.astype("int64") // 1_000_000, index=work.index)
    else:
        return empty

    rates = pd.to_numeric(work["funding_rate"], errors="coerce")
    iv_h = (
        pd.to_numeric(work["interval_hours"], errors="coerce").fillna(1.0)
        if "interval_hours" in work.columns
        else pd.Series(1.0, index=work.index)
    )
    valid = ts_ms.notna() & rates.notna() & (iv_h > 0.0) & (ts_ms <= asof_ms)
    if not valid.any():
        return empty

    hourly = (rates[valid] / iv_h[valid]).astype(float)
    ts_v = ts_ms[valid].astype("int64")

    w_7d = hourly[ts_v >= asof_ms - 7 * 86_400_000]
    if len(w_7d) < 6:
        return empty

    apr_7d = w_7d * HOURS_PER_YEAR
    avg_7d = float(apr_7d.mean())
    std_7d = float(apr_7d.std(ddof=1)) if len(apr_7d) >= 2 else 0.0
    pos_frac = float((w_7d > 0.0).mean())

    w_24h = hourly[ts_v >= asof_ms - 86_400_000]
    w_72h = hourly[ts_v >= asof_ms - 3 * 86_400_000]
    avg_24h = float(w_24h.mean() * HOURS_PER_YEAR) if len(w_24h) >= 4 else None
    avg_72h = float(w_72h.mean() * HOURS_PER_YEAR) if len(w_72h) >= 12 else None
    sustained: Optional[bool] = None
    if avg_24h is not None and avg_72h is not None:
        sustained = (avg_24h >= min_funding_apr) and (avg_72h >= min_funding_apr)
    elif avg_24h is not None:
        sustained = avg_24h >= min_funding_apr

    cv = std_7d / max(abs(avg_7d), 0.10)
    stability = max(0.0, min(1.0, pos_frac * (1.0 / (1.0 + cv)))) if avg_7d > 0.0 else 0.0

    return {
        "avg_7d_apr": avg_7d,
        "std_7d_apr": std_7d,
        "pos_frac_7d": pos_frac,
        "avg_24h_apr": avg_24h,
        "avg_72h_apr": avg_72h,
        "sustained_24h_72h": sustained,
        "stability_score": stability,
        "points_7d": int(len(w_7d)),
    }


def scan_funding_carry(
    assets: Mapping[str, PerpAssetContext],
    spot_contexts: Sequence[SpotAssetContext],
    *,
    predicted_fundings: Optional[Mapping[str, Mapping[str, PredictedFundingQuote]]] = None,
    funding_history_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    kraken_tickers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    spot_l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    profile: Optional[CryptoProfile] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    db_path: Optional[str] = None,
    asof_ms: Optional[int] = None,
    min_day_vlm_usd: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    min_oi_usd: float = DEFAULT_SCANNER_MIN_OI_USD,
    universe_limit: int = DEFAULT_UNIVERSE_LIMIT,
    min_funding_apr: float = DEFAULT_MIN_CARRY_FUNDING_APR,
    tbill_hurdle_apr: float = DEFAULT_TBILL_HURDLE_APR,
    perp_leverage: float = 2.0,
    notional_usd: Optional[float] = None,
    expected_hold_days: float = DEFAULT_CARRY_EXPECTED_HOLD_DAYS,
    min_hl_spot_day_vlm_usd: float = 100_000.0,
    max_breakeven_hours: float = 168.0,
    playbook_id: str = PLAYBOOK_FUNDING_CARRY,
    max_perp_leverage: float = 2.0,
) -> List[CarryOpportunity]:
    """Playbook 2: Delta-Neutral Long Spot + Short 1x-2x HL Perp Funding Carry Harvester."""
    prof = (profile if profile is not None else CryptoProfile()).validate()
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(prof)
    now_ms = int(asof_ms if asof_ms is not None else time.time() * 1000.0)
    tiers = (
        dict(validation_tiers)
        if validation_tiers is not None
        else (load_validation_tiers(db_path=db_path) if db_path is not None else {})
    )
    plev = max(1.0, min(float(max_perp_leverage), float(perp_leverage)))
    ntl = float(notional_usd) if notional_usd is not None else min(
        prof.default_staged_notional_usd, prof.bankroll_usd / (1.0 + 1.0 / plev)
    )
    ntl = max(HL_MIN_NOTIONAL_USD, ntl)
    hold_days = max(1.0, float(expected_hold_days))

    universe = select_scanner_universe(
        assets,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        limit=universe_limit,
    )
    if not universe:
        return []

    val_status, val_note = _resolve_playbook_validation(playbook_id, tiers)
    opportunities: List[CarryOpportunity] = []

    for asset in universe:
        pred_map = _lookup_coin_map(predicted_fundings, asset.coin) or {}
        hl_pred_q: Optional[PredictedFundingQuote] = pred_map.get("HlPerp")
        pred_hl_hr: Optional[float] = hl_pred_q.funding_rate_hourly if hl_pred_q is not None else None

        hist_df = _lookup_coin_map(funding_history_by_coin, asset.coin)
        stab = _analyze_funding_history_stability(
            hist_df, asof_ms=now_ms, min_funding_apr=min_funding_apr
        )

        cur_apr = asset.funding_apr_simple
        pred_apr = (pred_hl_hr * HOURS_PER_YEAR) if pred_hl_hr is not None else None
        avg_7d_apr = stab["avg_7d_apr"]

        # Surface coins meeting high-funding hurdle on current, predicted, or 7d avg
        # (so sudden predicted negative flips still show up with auto_exit_triggered=True!)
        peak_signal_apr = max(
            cur_apr,
            pred_apr if pred_apr is not None else -math.inf,
            avg_7d_apr if avg_7d_apr is not None else -math.inf,
        )
        if peak_signal_apr < float(min_funding_apr):
            continue

        # Conservative effective hourly funding: never hide a negative predicted flip!
        if pred_hl_hr is not None:
            if pred_hl_hr <= 0.0:
                eff_hr = pred_hl_hr
            else:
                eff_hr = min(asset.funding_hourly, pred_hl_hr) if asset.funding_hourly > 0.0 else pred_hl_hr
        else:
            eff_hr = asset.funding_hourly

        # Cross-venue CEX funding comparison
        cex_aprs: Dict[str, float] = {}
        for v_name, q in pred_map.items():
            if v_name != "HlPerp" and isinstance(q, PredictedFundingQuote):
                cex_aprs[v_name] = float(q.apr_simple)
        kr_entry = _lookup_coin_map(kraken_tickers, asset.coin)
        if isinstance(kr_entry, Mapping) and kr_entry.get("funding_rate_hourly") is not None:
            cex_aprs["Kraken"] = float(kr_entry["funding_rate_hourly"]) * HOURS_PER_YEAR

        hl_ref_apr = pred_apr if pred_apr is not None else cur_apr
        hl_vs_cex_spread: Optional[float] = (
            hl_ref_apr - (sum(cex_aprs.values()) / float(len(cex_aprs)))
            if cex_aprs
            else None
        )

        # Match Hyperliquid Native Spot vs Cross-Venue DEX Spot (preserving k-prefix scaling!)
        matched_spot = match_spot_for_perp(asset.coin, spot_contexts, perp_px=asset.mark_px)
        tags: List[str] = []
        gates: List[str] = []

        if matched_spot is not None:
            spot_venue_tag = "HL_NATIVE_SPOT"
            venue_mode = "hl_spot"
            spot_pair: Optional[str] = matched_spot.display_pair
            spot_mult = perp_to_spot_multiplier(asset.coin, matched_spot)
            spot_px_raw: Optional[float] = (
                matched_spot.mark_px
                if matched_spot.mark_px > 0.0
                else matched_spot.mid_px
            )
            scaled_val = spot_px_for_perp(asset.coin, matched_spot)
            spot_px_scaled: Optional[float] = scaled_val if scaled_val > 0.0 else None
            tags.append("HL_NATIVE_SPOT")
            if spot_mult != 1.0:
                tags.append(f"K_PREFIX_SCALED_{int(round(spot_mult))}X")
            if matched_spot.day_ntl_vlm < float(min_hl_spot_day_vlm_usd):
                tags.append("THIN_HL_SPOT")
                gates.append("THIN_HL_SPOT")
        else:
            spot_venue_tag = "CROSS_VENUE_SPOT (SPLIT_MARGIN_LIQ_RISK)"
            venue_mode = "dex_spot"
            spot_pair = None
            spot_mult = 1.0
            spot_px_raw = None
            spot_px_scaled = None
            tags.append("CROSS_VENUE_SPOT")
            tags.append("SPLIT_MARGIN_LIQ_RISK")
            tags.append("CROSS_VENUE_BASIS_UNOBSERVED")

        # Slippage: real L2 books when supplied, else conservative fallback estimate clearly tagged
        perp_book = _lookup_coin_map(l2_books, asset.coin)
        spot_book: Optional[L2BookSnapshot] = None
        if spot_l2_books and matched_spot is not None:
            spot_book = (
                spot_l2_books.get(matched_spot.pair_name)
                or spot_l2_books.get(matched_spot.display_pair)
                or spot_l2_books.get(matched_spot.base_token)
                or _lookup_coin_map(spot_l2_books, asset.coin)
            )
        illiquid_book = False
        if perp_book is not None:
            p_liq = perp_book.assess_liquidity("short", ntl)
            if p_liq.illiquid_book:
                illiquid_book = True
                gates.append("ILLIQUID_PERP_BOOK")
            perp_slip_rt = (
                float(p_liq.round_trip_slippage_bps)
                if p_liq.round_trip_slippage_bps is not None
                else sum(estimate_conservative_slippage_bps(asset, ntl)[:2])
            )
            slip_src = "l2_book"
        else:
            fe, fx, wide_imp = estimate_conservative_slippage_bps(asset, ntl)
            perp_slip_rt = fe + fx
            slip_src = "conservative_fallback_estimate"
            tags.append("ESTIMATED_SLIPPAGE_NO_L2")
            if wide_imp:
                gates.append("WIDE_IMPACT_SPREAD")

        if spot_book is not None:
            s_liq = spot_book.assess_liquidity("long", ntl)
            if s_liq.illiquid_book:
                illiquid_book = True
                gates.append("ILLIQUID_SPOT_BOOK")
            spot_slip_rt = (
                float(s_liq.round_trip_slippage_bps)
                if s_liq.round_trip_slippage_bps is not None
                else 25.0
            )
        elif venue_mode == "hl_spot":
            spot_slip_rt = 20.0 if (matched_spot and matched_spot.day_ntl_vlm >= 1_000_000.0) else 35.0
        else:
            spot_slip_rt = 30.0  # Conservative Phantom/Jupiter DEX swap slippage proxy

        carry_bd = compute_carry_breakeven(
            notional_usd=ntl,
            hourly_funding_rate=eff_hr,
            venue_mode=venue_mode,
            order_mode=prof.default_order_mode,
            perp_slippage_rt_bps=perp_slip_rt,
            spot_slippage_rt_bps=spot_slip_rt,
            perp_px=asset.mark_px,
            spot_px=spot_px_raw,
            spot_unit_multiplier=spot_mult,
            perp_leverage=plev,
            margin_table=asset.margin_table,
            asset_max_leverage=asset.max_leverage,
            fee_schedule=fees,
            max_breakeven_hours=max_breakeven_hours,
            oracle_px=asset.oracle_px,
        )

        # Annualized net yields (amortizing RT fees + slippage over expected_hold_days)
        gross_notional_apr = eff_hr * HOURS_PER_YEAR
        gross_cap_apr = carry_bd.capital_adjusted_apr_simple
        amort_cost_apr = (carry_bd.total_round_trip_cost_bps / 10_000.0) * (DAYS_PER_YEAR / hold_days)
        cap_eff = ntl / carry_bd.total_deployed_capital_usd
        net_notional_apr = gross_notional_apr - amort_cost_apr
        net_cap_apr = gross_cap_apr - (amort_cost_apr * cap_eff)

        # Auto-Exit Trigger (predicted flips <= 0 OR net capital-adjusted yield < T-bill hurdle)
        auto_exit = False
        auto_exit_reason: Optional[str] = None
        if pred_hl_hr is not None and pred_hl_hr <= 0.0:
            auto_exit = True
            auto_exit_reason = (
                f"Predicted HL funding flipped non-positive ({pred_hl_hr * HOURS_PER_YEAR * 100.0:+.1f}% APR) — unwind carry"
            )
        elif eff_hr <= 0.0:
            auto_exit = True
            auto_exit_reason = f"Effective HL funding non-positive ({eff_hr * HOURS_PER_YEAR * 100.0:+.1f}% APR) — unwind carry"
        elif net_cap_apr < float(tbill_hurdle_apr):
            auto_exit = True
            auto_exit_reason = (
                f"Net capital-adjusted yield ({net_cap_apr * 100.0:.1f}%) below "
                f"{tbill_hurdle_apr * 100.0:.1f}% T-bill hurdle"
            )

        if auto_exit:
            gates.append("AUTO_EXIT_TRIGGERED")
            tags.append("AUTO_EXIT_TRIGGERED")
        if not carry_bd.viable:
            gates.extend(carry_bd.reasons)
        if val_status == "DEAD":
            gates.append("STRATEGY_DEAD")
        if stab["sustained_24h_72h"] is False:
            tags.append("FUNDING_NOT_SUSTAINED_24H_72H")
            gates.append("FUNDING_NOT_SUSTAINED_24H_72H")
        elif stab["sustained_24h_72h"] is True:
            tags.append("FUNDING_SUSTAINED_24H_72H")
        if stab["points_7d"] == 0:
            tags.append("NO_7D_FUNDING_HISTORY")

        dedup_gates = tuple(dict.fromkeys(gates))
        dedup_tags = tuple(dict.fromkeys(tags))
        actionable = (len(dedup_gates) == 0) and (not illiquid_book) and (not auto_exit)

        basis_bps = carry_bd.basis_frac * 10_000.0
        be_txt = f"{carry_bd.breakeven_hours:.1f}h" if math.isfinite(carry_bd.breakeven_hours) else "inf"
        rationale = (
            f"{asset.coin} {spot_venue_tag} | Eff APR {gross_notional_apr * 100.0:+.1f}% "
            f"(Net Cap-Adj {net_cap_apr * 100.0:+.1f}% @ {plev:.1f}x short perp) | "
            f"Basis {basis_bps:+.1f} bps | BE {be_txt}"
            + (f" | EXIT: {auto_exit_reason}" if auto_exit_reason else "")
        )

        opportunities.append(
            CarryOpportunity(
                playbook_id=playbook_id,
                coin=asset.coin,
                asof_ms=now_ms,
                spot_venue_tag=spot_venue_tag,
                spot_pair=spot_pair,
                spot_unit_multiplier=spot_mult,
                perp_px=float(asset.mark_px),
                spot_px_scaled=spot_px_scaled,
                spot_perp_basis_bps=basis_bps,
                current_funding_hourly=float(asset.funding_hourly),
                predicted_hl_funding_hourly=pred_hl_hr,
                effective_funding_hourly=float(eff_hr),
                gross_notional_apr=float(gross_notional_apr),
                annualized_net_yield=float(net_notional_apr),
                gross_capital_adjusted_apr=float(gross_cap_apr),
                capital_adjusted_apr=float(net_cap_apr),
                perp_leverage=plev,
                notional_usd=ntl,
                total_deployed_capital_usd=float(carry_bd.total_deployed_capital_usd),
                perp_short_liq_px=carry_bd.perp_short_liq_px,
                perp_short_liq_dist_frac=carry_bd.perp_short_liq_dist_frac,
                funding_7d_avg_apr=stab["avg_7d_apr"],
                funding_7d_std_apr=stab["std_7d_apr"],
                funding_7d_positive_frac=stab["pos_frac_7d"],
                funding_24h_72h_sustained=stab["sustained_24h_72h"],
                funding_stability_score=stab["stability_score"],
                hl_vs_cex_funding_spread_apr=hl_vs_cex_spread,
                cex_funding_apr_by_venue=cex_aprs,
                order_mode=prof.default_order_mode,
                expected_hold_days=hold_days,
                breakeven_hours=float(carry_bd.breakeven_hours),
                basis_adjusted_breakeven_hours=float(carry_bd.basis_adjusted_breakeven_hours),
                total_round_trip_cost_bps=float(carry_bd.total_round_trip_cost_bps),
                tbill_hurdle_apr=float(tbill_hurdle_apr),
                auto_exit_triggered=auto_exit,
                auto_exit_reason=auto_exit_reason,
                carry_breakdown=carry_bd,
                slippage_source=slip_src,
                validation_status=val_status,
                validation_note=val_note,
                actionable=actionable,
                gates=dedup_gates,
                tags=dedup_tags,
                rationale=rationale,
            )
        )

    opportunities.sort(
        key=lambda o: (o.actionable, o.spot_venue_tag == "HL_NATIVE_SPOT", o.capital_adjusted_apr),
        reverse=True,
    )
    return opportunities


# ── Playbook 3: OI Washout & Forced-Liquidation Cascade Reversal ──────────

def scan_oi_washout(
    assets: Mapping[str, PerpAssetContext],
    candles_by_coin: Mapping[str, pd.DataFrame],
    oi_history_by_coin: Mapping[str, Any],
    *,
    liquidations_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    profile: Optional[CryptoProfile] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    btc_candles: Optional[pd.DataFrame] = None,
    btc_regime_override: Optional[str] = None,
    macro_assessment: Optional[MacroCatalystAssessment] = None,
    l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    db_path: Optional[str] = None,
    asof_ms: Optional[int] = None,
    min_day_vlm_usd: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    min_oi_usd: float = DEFAULT_SCANNER_MIN_OI_USD,
    universe_limit: int = DEFAULT_UNIVERSE_LIMIT,
    min_oi_drop_frac: float = -0.10,
    max_funding_hourly_reset: float = 0.0,
    wick_stop_buffer_frac: float = 0.005,
    horizon_hours: float = HORIZON_HOURS[PLAYBOOK_OI_WASHOUT],
    reward_risk_mult: float = 2.0,
    requested_leverage: Optional[float] = None,
    open_portfolio_risk_usd: float = 0.0,
    daily_pnl_usd: float = 0.0,
) -> List[LeverageShout]:
    """Playbook 3: Post-flush OI washout & forced-liquidation cascade reversal (LONG only)."""
    prof = (profile if profile is not None else CryptoProfile()).validate()
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(prof)
    now_ms = int(asof_ms if asof_ms is not None else time.time() * 1000.0)
    tiers = (
        dict(validation_tiers)
        if validation_tiers is not None
        else (load_validation_tiers(db_path=db_path) if db_path is not None else {})
    )

    universe = select_scanner_universe(
        assets,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        limit=universe_limit,
    )
    if not universe:
        return []

    btc_raw = btc_candles if btc_candles is not None else _lookup_coin_map(candles_by_coin, "BTC")
    btc_regime, _ = resolve_btc_regime(btc_raw, override=btc_regime_override, asof_ms=now_ms)

    shouts: List[LeverageShout] = []

    for asset in universe:
        # 1. Funding reset check (must have reset to <= 0)
        if asset.funding_hourly > float(max_funding_hourly_reset) + 1e-12:
            continue

        # A "reclaim" is a closed candle; the bar still forming is only the live mark price
        raw_df = drop_incomplete_bars(_lookup_coin_map(candles_by_coin, asset.coin), now_ms)
        if len(raw_df) < 12:
            continue

        # 2. Confirmed OI deleveraging (dOI <= -10% in 4h-24h)
        oi_entry = _lookup_coin_map(oi_history_by_coin, asset.coin)
        oi_ser, oi_source, oi_is_proxy, oi_basis = _extract_oi_series(oi_entry, raw_df)
        oi_chg = _compute_oi_change_window(
            oi_ser, asof_ms=now_ms, min_window_hours=4.0, max_window_hours=24.0
        )
        if oi_chg is None:
            continue
        oi_drop_frac = oi_chg[0]
        if oi_drop_frac > float(min_oi_drop_frac):
            continue

        # Recent 24h candle window for flush low, volume/wick exhaustion & 1h/4h reclaim check
        spacing_h = _bar_spacing_hours(raw_df)
        bars_24h = max(3, int(round(24.0 / max(spacing_h, 0.25))))
        recent_len = min(len(raw_df), bars_24h + 1)
        recent_start_pos = len(raw_df) - recent_len
        recent = raw_df.iloc[recent_start_pos:]
        if len(recent) < 3:
            continue

        # Identify flush bar (lowest low in the recent 24h window excluding the very latest if reclaim happened)
        washout_window = recent.iloc[:-1]
        flush_pos = int(np.argmin(washout_window["low"].to_numpy(dtype=float)))
        flush_abs_pos = recent_start_pos + flush_pos
        flush_bar = washout_window.iloc[flush_pos]
        washout_low = float(flush_bar["low"])
        washout_high = float(flush_bar["high"])
        washout_open = float(flush_bar["open"])
        washout_close = float(flush_bar["close"])
        washout_vol = float(flush_bar["volume"])

        latest_bar = recent.iloc[-1]
        prev_bar = recent.iloc[-2]
        entry_px = float(asset.mark_px)

        # Must have had a real price flush (drawdown from recent 24h high >= 4%)
        recent_high = float(recent["high"].max())
        if recent_high <= 0.0:
            continue
        flush_drawdown = (washout_low - recent_high) / recent_high
        if flush_drawdown > -0.04:
            continue

        # 3. Liquidation spike: Coinalyze direct confirmation OR volume/wick exhaustion proxy
        extra_tags: List[str] = []
        if spacing_h >= 12.0:
            extra_tags.append("DAILY_BAR_RECLAIM_FALLBACK")
        if oi_is_proxy:
            extra_tags.append("OI_CROSS_VENUE_PROXY")
        if oi_basis == "oi_usd_price_adjusted":
            extra_tags.append("OI_USD_PRICE_ADJUSTED")
        elif oi_basis == "oi_usd_unadjusted":
            extra_tags.append("OI_USD_UNADJUSTED")

        liq_confirmed = False
        liq_spike_ratio: Optional[float] = None
        liq_df = _lookup_coin_map(liquidations_by_coin, asset.coin)
        if isinstance(liq_df, pd.DataFrame) and not liq_df.empty and "long_liqs" in liq_df.columns:
            liq_work = _truncate_df_asof(liq_df, now_ms)
            l_series = pd.to_numeric(liq_work["long_liqs"], errors="coerce")
            valid_l = l_series.notna()
            liq_work = liq_work[valid_l]
            l_vals = l_series[valid_l]
            if len(l_vals) >= 4:
                has_ts = "ts_ms" in liq_work.columns or isinstance(liq_work.index, pd.DatetimeIndex)
                if has_ts:
                    if "ts_ms" in liq_work.columns:
                        l_ts = pd.to_numeric(liq_work["ts_ms"], errors="coerce")
                    else:
                        idx_l = (
                            liq_work.index.tz_convert("UTC")
                            if liq_work.index.tz is not None
                            else liq_work.index.tz_localize("UTC")
                        )
                        l_ts = pd.Series(idx_l.astype("int64") // 1_000_000, index=liq_work.index)
                    cut_24h = int(now_ms) - 86_400_000
                    rec_mask = l_ts >= cut_24h
                    base_mask = l_ts < cut_24h
                    recent_slice = l_vals[rec_mask]
                    base_slice = l_vals[base_mask]
                    if not recent_slice.empty:
                        recent_liq = float(recent_slice.max())
                        baseline_liq = float(base_slice.median()) if not base_slice.empty else float(l_vals.median())
                    else:
                        recent_liq = 0.0
                        baseline_liq = 0.0
                else:
                    n_rec = max(1, min(len(l_vals) - 1, bars_24h))
                    recent_liq = float(l_vals.tail(n_rec).max())
                    baseline_liq = float(l_vals.iloc[:-n_rec].median()) if len(l_vals) > n_rec else float(l_vals.median())
                if baseline_liq > 0.0:
                    liq_spike_ratio = recent_liq / baseline_liq
                if (liq_spike_ratio is not None and liq_spike_ratio >= 2.5) or (
                    asset.open_interest_usd > 0.0 and recent_liq >= 0.005 * asset.open_interest_usd
                ):
                    liq_confirmed = True
                    extra_tags.append("COINALYZE_LIQ_CONFIRMED")

        # Fallback: Volume + lower-wick exhaustion proxy (strictly pre-flush volume baseline!)
        vol_hist = raw_df["volume"].iloc[max(0, flush_abs_pos - 24) : flush_abs_pos]
        avg_vol = float(vol_hist.mean()) if not vol_hist.empty else 0.0
        vol_ratio = (washout_vol / avg_vol) if avg_vol > 0.0 else 0.0
        bar_range = max(washout_high - washout_low, 1e-12)
        lower_wick_ratio = (min(washout_open, washout_close) - washout_low) / bar_range

        if not liq_confirmed:
            if vol_ratio >= 2.0 and lower_wick_ratio >= 0.30:
                liq_confirmed = True
                extra_tags.append("LIQ_PROXY_VOLUME_WICK")
            else:
                continue

        # 4. 1h/4h reclaim of structure: both candle close AND live mark price must hold above reclaim_level
        reclaim_level = washout_low + 0.35 * bar_range
        latest_close = float(latest_bar["close"])
        prev_close = float(prev_bar["close"])
        if not (latest_close > reclaim_level and latest_close > prev_close and entry_px > reclaim_level):
            continue

        # 5. Tight invalidation strictly below the liquidation wick
        stop_px = washout_low * (1.0 - max(0.001, float(wick_stop_buffer_frac)))
        if stop_px >= entry_px:
            continue
        stop_dist_frac = (entry_px - stop_px) / entry_px
        if stop_dist_frac > 0.22:
            # Wick too deep for tight post-flush invalidation
            continue

        atr = compute_atr(raw_df, period=14) or (entry_px * stop_dist_frac)
        daily = resample_candles_daily(raw_df, asof_ms=now_ms)
        rv_20 = realized_vol_annualized(daily["close"].to_numpy(dtype=float), window=20) if len(daily) >= 21 else None
        target_px = entry_px * (1.0 + reward_risk_mult * stop_dist_frac)

        # Signal score combines OI flush magnitude + exhaustion volume + funding reset strength
        score = abs(oi_drop_frac) * 5.0 + min(3.0, vol_ratio * 0.5) + max(0.0, -asset.funding_apr_simple)
        p_win_prior = 0.37  # Conservative 2:1 R:R mean-reversion prior (+0.11R, capped at +110 bps unvalidated)

        l2_book = _lookup_coin_map(l2_books, asset.coin)
        rationale = (
            f"OI washout {oi_drop_frac * 100.0:.1f}% ({oi_source}/{oi_basis}), "
            f"flush {flush_drawdown * 100.0:.1f}%, funding reset {asset.funding_apr_simple * 100.0:+.1f}% APR, "
            f"structure reclaimed above ${reclaim_level:,.4f}; stop below wick ${stop_px:,.4f}"
        )

        shout = _build_leverage_shout(
            playbook_id=PLAYBOOK_OI_WASHOUT,
            playbook_name="OI Washout & Liquidation Cascade Reversal",
            asset=asset,
            side="long",
            horizon_hours=horizon_hours,
            asof_ms=now_ms,
            signal_score=score,
            btc_regime=btc_regime,
            entry_px=entry_px,
            stop_px=stop_px,
            target_px=target_px,
            atr_value=float(atr),
            atr_stop_mult=(entry_px - stop_px) / max(float(atr), 1e-12),
            rv_20_annual=rv_20,
            assumed_win_rate=p_win_prior,
            max_prior_expected_move_frac=0.0110,
            profile=prof,
            fee_schedule=fees,
            macro_assessment=macro_assessment,
            l2_book=l2_book,
            requested_leverage=requested_leverage,
            open_portfolio_risk_usd=open_portfolio_risk_usd,
            daily_pnl_usd=daily_pnl_usd,
            validation_tiers=tiers,
            force_cap_speculative=oi_is_proxy and ("COINALYZE_LIQ_CONFIRMED" not in extra_tags),
            cap_reason="cross-venue OI proxy + volume/wick proxy",
            extra_tags=extra_tags,
            rationale=rationale,
            metrics={
                "oi_drop_frac": oi_drop_frac,
                "oi_source": oi_source,
                "oi_is_proxy": oi_is_proxy,
                "oi_basis": oi_basis,
                "flush_drawdown_frac": flush_drawdown,
                "washout_low": washout_low,
                "reclaim_level": reclaim_level,
                "vol_ratio": vol_ratio,
                "lower_wick_ratio": lower_wick_ratio,
                "liq_spike_ratio": liq_spike_ratio,
            },
        )
        shouts.append(shout)

    shouts.sort(key=lambda s: (s.actionable, s.signal_score), reverse=True)
    return shouts


# ── Playbook 4: Negative-Funding Short Squeeze ("Paid-to-Be-Long") ────────

def scan_neg_funding_squeeze(
    assets: Mapping[str, PerpAssetContext],
    candles_by_coin: Mapping[str, pd.DataFrame],
    *,
    oi_history_by_coin: Optional[Mapping[str, Any]] = None,
    btc_candles: Optional[pd.DataFrame] = None,
    btc_regime_override: Optional[str] = None,
    profile: Optional[CryptoProfile] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    macro_assessment: Optional[MacroCatalystAssessment] = None,
    l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    db_path: Optional[str] = None,
    asof_ms: Optional[int] = None,
    min_day_vlm_usd: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    min_oi_usd: float = DEFAULT_SCANNER_MIN_OI_USD,
    universe_limit: int = DEFAULT_UNIVERSE_LIMIT,
    max_funding_apr: float = -0.20,          # Deeply negative: <= -20% APR
    min_oi_rise_frac: float = 0.03,          # +3% rising OI over 24h-72h when OI available
    allow_unconfirmed_oi: bool = True,
    horizon_hours: float = HORIZON_HOURS[PLAYBOOK_NEG_FUNDING_SQUEEZE],
    atr_stop_mult: float = 2.0,
    reward_risk_mult: float = 2.2,
    requested_leverage: Optional[float] = None,
    open_portfolio_risk_usd: float = 0.0,
    daily_pnl_usd: float = 0.0,
) -> List[LeverageShout]:
    """Playbook 4: Negative-Funding Short Squeeze ('Paid-to-Be-Long' Momentum)."""
    prof = (profile if profile is not None else CryptoProfile()).validate()
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(prof)
    now_ms = int(asof_ms if asof_ms is not None else time.time() * 1000.0)
    tiers = (
        dict(validation_tiers)
        if validation_tiers is not None
        else (load_validation_tiers(db_path=db_path) if db_path is not None else {})
    )

    universe = select_scanner_universe(
        assets,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        limit=universe_limit,
    )
    if not universe:
        return []

    btc_raw = btc_candles if btc_candles is not None else _lookup_coin_map(candles_by_coin, "BTC")
    btc_daily = resample_candles_daily(btc_raw, asof_ms=now_ms)
    btc_regime, _ = resolve_btc_regime(btc_daily, override=btc_regime_override, asof_ms=now_ms)

    btc_ret_7d: Optional[float] = None
    btc_ret_14d: Optional[float] = None
    if not btc_daily.empty:
        bc = btc_daily["close"].to_numpy(dtype=float)
        btc_ret_7d = _horizon_return(bc, 7)
        btc_ret_14d = _horizon_return(bc, 14)

    shouts: List[LeverageShout] = []

    for asset in universe:
        # 1. Deeply negative funding (<= -20% APR -> shorts paying longs every hour)
        if asset.funding_apr_simple > float(max_funding_apr):
            continue

        raw_df = _lookup_coin_map(candles_by_coin, asset.coin)
        daily = resample_candles_daily(raw_df, asof_ms=now_ms)
        if len(daily) < 50:
            continue

        closes = daily["close"].to_numpy(dtype=float)
        ema_20 = compute_ema(closes, 20)
        ema_50 = compute_ema(closes, 50)
        atr = compute_atr(daily, period=14)
        rv_20 = realized_vol_annualized(closes, window=20, periods_per_year=DAYS_PER_YEAR)
        if ema_20 is None or ema_50 is None or atr is None:
            continue

        # 2. Structural uptrend: price > 20d EMA AND price > 50d EMA
        entry_px = float(asset.mark_px)
        if not (entry_px > ema_20 and entry_px > ema_50):
            continue

        # 3. Strong Relative Strength vs BTC
        r7 = _horizon_return(closes, 7)
        r14 = _horizon_return(closes, 14)
        rs_vs_btc: Optional[float] = None
        if r7 is not None and btc_ret_7d is not None:
            rs7 = r7 - btc_ret_7d
            rs14 = (r14 - btc_ret_14d) if (r14 is not None and btc_ret_14d is not None) else rs7
            rs_vs_btc = 0.5 * (rs7 + rs14)
            if rs_vs_btc <= 0.0:
                continue

        # 4. Rising Open Interest confirmation vs explicit OI_UNCONFIRMED_PROXY
        extra_tags: List[str] = ["PAID_TO_BE_LONG"]
        oi_entry = _lookup_coin_map(oi_history_by_coin, asset.coin)
        oi_ser, oi_source, oi_is_proxy, oi_basis = _extract_oi_series(oi_entry, daily)
        oi_chg = _compute_oi_change_window(
            oi_ser, asof_ms=now_ms, min_window_hours=12.0, max_window_hours=72.0
        )

        oi_delta_frac: Optional[float] = None
        oi_unconfirmed = False
        size_mult = 1.0
        if oi_chg is not None:
            oi_delta_frac = oi_chg[1]
            if oi_delta_frac < float(min_oi_rise_frac):
                # OI is flat or falling -> shorts already covering, skip!
                continue
            extra_tags.append("OI_RISING_CONFIRMED")
            if oi_is_proxy:
                extra_tags.append("OI_CROSS_VENUE_PROXY")
        else:
            if not allow_unconfirmed_oi:
                continue
            oi_unconfirmed = True
            size_mult = 0.75
            extra_tags.append("OI_UNCONFIRMED_PROXY")

        stop_dist_frac = min(0.22, max(0.025, (atr_stop_mult * atr) / entry_px))
        stop_px = entry_px * (1.0 - stop_dist_frac)
        target_px = entry_px * (1.0 + reward_risk_mult * stop_dist_frac)

        # Signal score rewards deeper negative funding, stronger RS vs BTC, and rising OI
        neg_fund_mag = abs(asset.funding_apr_simple)
        score = (
            neg_fund_mag * 2.0
            + (max(0.0, rs_vs_btc) * 3.0 if rs_vs_btc is not None else 0.0)
            + (max(0.0, oi_delta_frac) * 2.0 if oi_delta_frac is not None else 0.0)
        )
        p_win_prior = 0.35  # Conservative trend+squeeze prior (+0.12R, capped at +110 bps; carry tailwind added by compute_net_ev!)

        l2_book = _lookup_coin_map(l2_books, asset.coin)
        oi_txt = (
            f"OI +{oi_delta_frac * 100.0:.1f}% ({oi_source})"
            if oi_delta_frac is not None
            else "OI unconfirmed (proxy throttle 0.75x)"
        )
        rs_txt = f", RS vs BTC {rs_vs_btc * 100.0:+.1f}%" if rs_vs_btc is not None else ""
        rationale = (
            f"Paid-to-be-long squeeze: funding {asset.funding_apr_simple * 100.0:+.1f}% APR, "
            f"price > EMA20 (${ema_20:,.4f}) & EMA50 (${ema_50:,.4f}){rs_txt}, {oi_txt}"
        )

        shout = _build_leverage_shout(
            playbook_id=PLAYBOOK_NEG_FUNDING_SQUEEZE,
            playbook_name="Negative-Funding Short Squeeze",
            asset=asset,
            side="long",
            horizon_hours=horizon_hours,
            asof_ms=now_ms,
            signal_score=score,
            btc_regime=btc_regime,
            entry_px=entry_px,
            stop_px=stop_px,
            target_px=target_px,
            atr_value=float(atr),
            atr_stop_mult=atr_stop_mult,
            rv_20_annual=rv_20,
            assumed_win_rate=p_win_prior,
            max_prior_expected_move_frac=0.0110,
            profile=prof,
            fee_schedule=fees,
            macro_assessment=macro_assessment,
            crowding_size_multiplier=size_mult,
            l2_book=l2_book,
            requested_leverage=requested_leverage,
            open_portfolio_risk_usd=open_portfolio_risk_usd,
            daily_pnl_usd=daily_pnl_usd,
            validation_tiers=tiers,
            force_cap_speculative=oi_unconfirmed,
            cap_reason="OI_UNCONFIRMED_PROXY",
            extra_tags=extra_tags,
            rationale=rationale,
            metrics={
                "ema_20": ema_20,
                "ema_50": ema_50,
                "rs_vs_btc": rs_vs_btc,
                "oi_delta_frac": oi_delta_frac,
                "oi_source": oi_source,
                "oi_basis": oi_basis,
                "oi_unconfirmed": oi_unconfirmed,
            },
        )
        shouts.append(shout)

    shouts.sort(key=lambda s: (s.actionable, s.signal_score), reverse=True)
    return shouts


# ── Playbook 5: OI-Compression Squeeze (fade the crowd before the range breaks) ─

def squeeze_levels(side: str, entry_px: float, rng: RangeStats, atr: float) -> Tuple[float, float]:
    """Registered `(stop, target)`: the stop sits beyond the 24h extreme on the crowd's side, the target at 2R."""
    sign = 1.0 if side == "long" else -1.0
    extreme = rng.low if side == "long" else rng.high
    dist = max(SQUEEZE_MIN_STOP_ATR * atr, sign * (entry_px - extreme) + SQUEEZE_STOP_ATR_BUFFER * atr)
    return entry_px - sign * dist, entry_px + sign * SQUEEZE_REWARD_RISK * dist


def scan_oi_compression_squeeze(
    assets: Mapping[str, PerpAssetContext],
    features: Mapping[str, MicroFeatures],
    candles_by_coin: Mapping[str, pd.DataFrame],
    *,
    btc_gate: BtcRegimeGate,
    profile: Optional[CryptoProfile] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    macro_assessment: Optional[MacroCatalystAssessment] = None,
    l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    asof_ms: Optional[int] = None,
    min_day_vlm_usd: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    min_oi_usd: float = DEFAULT_SCANNER_MIN_OI_USD,
    universe_limit: int = DEFAULT_UNIVERSE_LIMIT,
    requested_leverage: Optional[float] = None,
) -> List[LeverageShout]:
    """Leverage building against extreme funding inside a tight range: trade the side the crowd is not on.

    Book skew and the Bitcoin regime become gates rather than filters, so a near miss is visible with its reason.
    The price edge is taken as zero until a registered test measures one.
    """
    prof = (profile if profile is not None else CryptoProfile()).validate()
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(prof)
    now_ms = int(asof_ms if asof_ms is not None else time.time() * 1000.0)
    out: List[LeverageShout] = []
    for asset in select_scanner_universe(
        assets, min_day_vlm_usd=min_day_vlm_usd, min_oi_usd=min_oi_usd, limit=universe_limit
    ):
        f = _lookup_coin_map(features, asset.coin)
        if f is None or f.funding is None or f.range_24h is None:
            continue
        side = squeeze_side(
            z=f.funding_z, funding_hourly=f.funding_hourly, oi_change_24h=f.oi_change_24h, range_atr=f.range_24h.ratio
        )
        if side is None:
            continue
        entry = float(asset.mark_px)
        atr = f.range_24h.atr_frac * entry
        stop, target = squeeze_levels(side, entry, f.range_24h, atr)
        if stop <= 0.0 or target <= 0.0:
            continue
        gates: List[str] = []
        imbalance = f.book.imbalance if f.book is not None else None
        confirmed = skew_confirms(side, imbalance)
        if confirmed is None:
            gates.append("SKEW_UNKNOWN")
        elif not confirmed:
            gates.append("SKEW_NOT_CONFIRMED")
        action = regime_action(btc_gate, PLAYBOOK_OI_COMPRESSION)
        if action == "suppress":
            gates.append("BTC_TREND_EXPANSION")
        daily = resample_candles_daily(_lookup_coin_map(candles_by_coin, asset.coin), asof_ms=now_ms)
        rv = realized_vol_annualized(daily["close"].to_numpy(dtype=float), window=20) if len(daily) >= 21 else None
        crowd = "longs" if side == "short" else "shorts"
        shout = _build_leverage_shout(
            playbook_id=PLAYBOOK_OI_COMPRESSION,
            playbook_name="OI-Compression Squeeze",
            asset=asset, side=side, horizon_hours=HORIZON_HOURS[PLAYBOOK_OI_COMPRESSION], asof_ms=now_ms,
            signal_score=abs(f.funding.z) * max(0.0, float(f.compression or 0.0)), btc_regime=btc_gate.label,
            entry_px=entry, stop_px=stop, target_px=target, atr_value=atr,
            atr_stop_mult=abs(entry - stop) / atr, rv_20_annual=rv, assumed_win_rate=0.35,
            max_prior_expected_move_frac=0.0, profile=prof, fee_schedule=fees, macro_assessment=macro_assessment,
            l2_book=_lookup_coin_map(l2_books, asset.coin), requested_leverage=requested_leverage,
            validation_tiers=validation_tiers,
            extra_tags=[t for t, on in (
                ("OI_CROSS_VENUE_PROXY", f.oi_is_proxy), ("SKEW_CONFIRMED", confirmed is True),
                ("REGIME_PRIORITY", action == "prioritize")) if on],
            rationale=(
                f"Crowded {crowd}: funding {f.funding.z:+.1f} sd from its 30-day mean, open interest "
                f"{float(f.oi_change_24h or 0.0) * 100.0:+.0f}% in 24h inside a {f.range_24h.ratio:.1f} ATR range"
            ),
            metrics={
                "funding_z_30d": f.funding.z, "oi_change_24h": f.oi_change_24h, "range_atr": f.range_24h.ratio,
                "range_high": f.range_24h.high, "range_low": f.range_24h.low, "book_imbalance": imbalance,
                "oi_source": f.oi_source, "oi_is_proxy": f.oi_is_proxy, "btc_gate": btc_gate.state,
            },
        )
        all_gates = tuple(dict.fromkeys([*shout.gates, *gates]))
        out.append(dataclasses.replace(shout, gates=all_gates, actionable=not all_gates))
    out.sort(key=lambda s: (s.actionable, s.signal_score), reverse=True)
    return out


# ── Playbook 6: Persistent Carry ──────────────────────────────────────────

def carry_leverage(asset: PerpAssetContext, notional_usd: float, *, cap: float, fees: FeeSchedule) -> float:
    """Highest step of leverage the venue and the user allow that keeps the short leg's liquidation 20% away."""
    for lev in CARRY_LEVERAGE_STEPS:
        if lev > cap + 1e-9:
            continue
        liq = isolated_liquidation_price(
            asset.mark_px, "short", lev, notional_usd=notional_usd, margin_table=asset.margin_table,
            max_leverage=asset.max_leverage, taker_close_fee=fees.effective_perp_taker,
        )
        if lev <= liq.tier_max_leverage and not liq.immediately_liquidatable and liq.liq_dist_frac >= CARRY_MIN_LIQ_DIST:
            return lev
    return 1.0


def scan_persistent_carry(
    assets: Mapping[str, PerpAssetContext],
    spot_contexts: Sequence[SpotAssetContext],
    features: Mapping[str, MicroFeatures],
    *,
    predicted_fundings: Optional[Mapping[str, Mapping[str, PredictedFundingQuote]]] = None,
    funding_history_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    kraken_tickers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    spot_l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    profile: Optional[CryptoProfile] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    asof_ms: Optional[int] = None,
    min_day_vlm_usd: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    min_oi_usd: float = DEFAULT_SCANNER_MIN_OI_USD,
    universe_limit: int = DEFAULT_UNIVERSE_LIMIT,
    hurdle_apr: float = CARRY_HURDLE_APR,
) -> List[CarryOpportunity]:
    """Delta-neutral carry whose funding is holding up, repays its costs inside 36 hours and clears the hurdle.

    Priced by `scan_funding_carry`, with perp leverage chosen per coin from its own margin table. Return is on all
    posted capital (spot leg plus perp margin), net of round-trip costs. A coin that misses one condition keeps the
    gate that says which.
    """
    prof = (profile if profile is not None else CryptoProfile()).validate()
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(prof)
    now_ms = int(asof_ms if asof_ms is not None else time.time() * 1000.0)
    out: List[CarryOpportunity] = []
    for asset in select_scanner_universe(
        assets, min_day_vlm_usd=min_day_vlm_usd, min_oi_usd=min_oi_usd, limit=universe_limit
    ):
        f = _lookup_coin_map(features, asset.coin)
        if f is None:
            continue
        lev = carry_leverage(asset, prof.default_staged_notional_usd, cap=prof.max_leverage_cap, fees=fees)
        notional = min(prof.default_staged_notional_usd, prof.bankroll_usd / (1.0 + 1.0 / lev))
        rows = scan_funding_carry(
            {asset.coin: asset}, spot_contexts, predicted_fundings=predicted_fundings,
            funding_history_by_coin=funding_history_by_coin, kraken_tickers=kraken_tickers, l2_books=l2_books,
            spot_l2_books=spot_l2_books, profile=prof, fee_schedule=fees, validation_tiers=validation_tiers or {},
            asof_ms=now_ms, min_day_vlm_usd=0.0, min_oi_usd=0.0, tbill_hurdle_apr=hurdle_apr, perp_leverage=lev,
            max_perp_leverage=max(CARRY_LEVERAGE_STEPS), notional_usd=notional, playbook_id=PLAYBOOK_PERSISTENT_CARRY,
        )
        for o in rows:
            gates = list(o.gates)
            ratios = [r for r in (f.predicted_ratio, f.funding_ratio) if r is not None]
            if f.predicted_ratio is None or f.funding_ratio is None:
                gates.append("FUNDING_STABILITY_UNKNOWN")
            if ratios and not all(carry_is_persistent(r) for r in ratios):
                gates.append("FUNDING_DECAYING")
            if not o.breakeven_hours <= CARRY_MAX_BREAKEVEN_HOURS:
                gates.append("SLOW_CARRY_BREAKEVEN")
            if not o.capital_adjusted_apr > hurdle_apr:
                gates.append("RETURN_BELOW_HURDLE")
            all_gates = tuple(dict.fromkeys(gates))
            out.append(dataclasses.replace(o, gates=all_gates, actionable=o.actionable and not all_gates))
    out.sort(key=lambda o: (o.actionable, o.spot_venue_tag == "HL_NATIVE_SPOT", o.capital_adjusted_apr), reverse=True)
    return out


def carry_triggered(o: CarryOpportunity) -> bool:
    """The registered persistent-carry rule fired: no condition of the rule itself is missed."""
    return not (CARRY_TRIGGER_GATES & set(o.gates)) and not o.auto_exit_triggered


# ── Unified Playbook Orchestrator ─────────────────────────────────────────

def run_all_playbooks(
    *,
    assets: Mapping[str, PerpAssetContext],
    spot_contexts: Sequence[SpotAssetContext],
    candles_by_coin: Mapping[str, pd.DataFrame],
    intraday_candles_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    predicted_fundings: Optional[Mapping[str, Mapping[str, PredictedFundingQuote]]] = None,
    funding_history_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    oi_history_by_coin: Optional[Mapping[str, Any]] = None,
    liquidations_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    kraken_tickers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    spot_l2_books: Optional[Mapping[str, L2BookSnapshot]] = None,
    btc_candles: Optional[pd.DataFrame] = None,
    btc_regime_override: Optional[str] = None,
    macro_assessment: Optional[MacroCatalystAssessment] = None,
    profile: Optional[CryptoProfile] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    validation_tiers: Optional[Mapping[str, Mapping[str, Any]]] = None,
    db_path: Optional[str] = DEFAULT_MARKET_DB_PATH,
    asof_ms: Optional[int] = None,
    min_day_vlm_usd: Optional[float] = None,
    min_oi_usd: Optional[float] = None,
    universe_limit: int = DEFAULT_UNIVERSE_LIMIT,
    features_by_coin: Optional[Mapping[str, MicroFeatures]] = None,
) -> DeskScanBundle:
    """Run every Option B playbook consistently against one market snapshot.

    The OI-compression squeeze and persistent carry need `features_by_coin` and are skipped without it.

    Liquidity floors default to the profile (`min_24h_volume_usd` / `min_oi_usd`).
    """
    profile = (profile if profile is not None else CryptoProfile()).validate()
    min_day_vlm_usd = profile.min_24h_volume_usd if min_day_vlm_usd is None else float(min_day_vlm_usd)
    min_oi_usd = profile.min_oi_usd if min_oi_usd is None else float(min_oi_usd)
    now_ms = int(asof_ms if asof_ms is not None else time.time() * 1000.0)
    tiers = (
        dict(validation_tiers)
        if validation_tiers is not None
        else load_validation_tiers(db_path=db_path)
    )
    universe = select_scanner_universe(
        assets,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        limit=universe_limit,
    )
    btc_raw = btc_candles if btc_candles is not None else _lookup_coin_map(candles_by_coin, "BTC")
    btc_regime, _ = resolve_btc_regime(btc_raw, override=btc_regime_override, asof_ms=now_ms)
    washout_candles = intraday_candles_by_coin if intraday_candles_by_coin is not None else candles_by_coin

    p1 = scan_xsect_momentum(
        assets,
        candles_by_coin,
        profile=profile,
        fee_schedule=fee_schedule,
        btc_candles=btc_raw,
        btc_regime_override=btc_regime_override,
        macro_assessment=macro_assessment,
        oi_history_by_coin=oi_history_by_coin,
        l2_books=l2_books,
        validation_tiers=tiers,
        asof_ms=now_ms,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        universe_limit=universe_limit,
    )
    p2 = scan_funding_carry(
        assets,
        spot_contexts,
        predicted_fundings=predicted_fundings,
        funding_history_by_coin=funding_history_by_coin,
        kraken_tickers=kraken_tickers,
        l2_books=l2_books,
        spot_l2_books=spot_l2_books,
        profile=profile,
        fee_schedule=fee_schedule,
        validation_tiers=tiers,
        asof_ms=now_ms,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        universe_limit=universe_limit,
    )
    p3 = scan_oi_washout(
        assets,
        washout_candles,
        oi_history_by_coin or {},
        liquidations_by_coin=liquidations_by_coin,
        profile=profile,
        fee_schedule=fee_schedule,
        btc_candles=btc_raw,
        btc_regime_override=btc_regime_override,
        macro_assessment=macro_assessment,
        l2_books=l2_books,
        validation_tiers=tiers,
        asof_ms=now_ms,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        universe_limit=universe_limit,
    )
    p4 = scan_neg_funding_squeeze(
        assets,
        candles_by_coin,
        oi_history_by_coin=oi_history_by_coin,
        btc_candles=btc_raw,
        btc_regime_override=btc_regime_override,
        profile=profile,
        fee_schedule=fee_schedule,
        macro_assessment=macro_assessment,
        l2_books=l2_books,
        validation_tiers=tiers,
        asof_ms=now_ms,
        min_day_vlm_usd=min_day_vlm_usd,
        min_oi_usd=min_oi_usd,
        universe_limit=universe_limit,
    )

    gate = assess_btc_gate(btc_raw, asof_ms=now_ms)
    p5: List[LeverageShout] = []
    p6: List[CarryOpportunity] = []
    if features_by_coin is not None:
        p5 = scan_oi_compression_squeeze(
            assets,
            features_by_coin,
            candles_by_coin,
            btc_gate=gate,
            profile=profile,
            fee_schedule=fee_schedule,
            macro_assessment=macro_assessment,
            l2_books=l2_books,
            validation_tiers=tiers,
            asof_ms=now_ms,
            min_day_vlm_usd=min_day_vlm_usd,
            min_oi_usd=min_oi_usd,
            universe_limit=universe_limit,
        )
        p6 = scan_persistent_carry(
            assets,
            spot_contexts,
            features_by_coin,
            predicted_fundings=predicted_fundings,
            funding_history_by_coin=funding_history_by_coin,
            kraken_tickers=kraken_tickers,
            l2_books=l2_books,
            spot_l2_books=spot_l2_books,
            profile=profile,
            fee_schedule=fee_schedule,
            validation_tiers=tiers,
            asof_ms=now_ms,
            min_day_vlm_usd=min_day_vlm_usd,
            min_oi_usd=min_oi_usd,
            universe_limit=universe_limit,
        )

    return DeskScanBundle(
        asof_ms=now_ms,
        universe_size=len(universe),
        btc_regime=btc_regime,
        macro_posture=macro_assessment.posture if macro_assessment is not None else "DEPLOY",
        weekend_momentum_window=is_weekend_momentum_window(now_ms),
        xsect_momentum=tuple(p1),
        funding_carry=tuple(p2),
        oi_washout=tuple(p3),
        neg_funding_squeeze=tuple(p4),
        oi_compression=tuple(p5),
        persistent_carry=tuple(p6),
        btc_gate=gate,
        features=dict(features_by_coin or {}),
    )


__all__ = [
    "BtcRegimeGate",
    "CARRY_TRIGGER_GATES",
    "CarryOpportunity",
    "EXIT_PLANS",
    "HORIZON_HOURS",
    "DEFAULT_CARRY_EXPECTED_HOLD_DAYS",
    "DEFAULT_MIN_CARRY_FUNDING_APR",
    "DEFAULT_SCANNER_MIN_DAY_VLM_USD",
    "DEFAULT_SCANNER_MIN_OI_USD",
    "DEFAULT_TBILL_HURDLE_APR",
    "DEFAULT_UNIVERSE_LIMIT",
    "DeskScanBundle",
    "LeverageShout",
    "PLAYBOOK_FUNDING_CARRY",
    "PLAYBOOK_NEG_FUNDING_SQUEEZE",
    "PLAYBOOK_OI_COMPRESSION",
    "PLAYBOOK_OI_WASHOUT",
    "PLAYBOOK_PERSISTENT_CARRY",
    "PLAYBOOK_XSECT_MOMENTUM",
    "assess_btc_gate",
    "carry_leverage",
    "carry_triggered",
    "classify_btc_gate",
    "compute_atr",
    "compute_ema",
    "credited_funding_hours",
    "drop_incomplete_bars",
    "shrink_oos_edge_bps",
    "estimate_conservative_slippage_bps",
    "is_weekend_momentum_window",
    "load_validation_tiers",
    "regime_action",
    "resample_candles_daily",
    "resolve_btc_regime",
    "run_all_playbooks",
    "scan_funding_carry",
    "scan_neg_funding_squeeze",
    "scan_oi_compression_squeeze",
    "scan_oi_washout",
    "scan_persistent_carry",
    "scan_xsect_momentum",
    "select_scanner_universe",
    "squeeze_levels",
]
