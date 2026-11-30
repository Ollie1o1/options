"""Phase 3 — Walk-Forward OOS Backtester & Honest Validation Scoreboard.

Evaluates every Option B playbook (`xsect_momentum`, `funding_carry`,
`oi_washout_reversal`, `neg_funding_squeeze`) with strict zero-lookahead discipline:

  1. Rolling train / embargo / test walk-forward windows (non-overlapping OOS blocks).
  2. Strictly causal point-in-time 14-day average daily dollar-volume liquidity filter
     computed from historical candles (`close * volume`) using ONLY bars `<= t`.
  3. Causal execution: signal observed at bar `t` close -> entered at bar `t + 1` open,
     with conservative intrabar stop-loss precedence on held bars.
     Parameters are fixed in advance: nothing is fitted on the train slice, which only supplies
     indicator warm-up, so the "walk-forward" windows are consecutive untouched test blocks.
  4. Exact signed hourly funding accrual over `(entry_ts_ms, exit_ts_ms]` — NEVER
     omitted (longs pay positive funding / earn negative; shorts earn positive / pay negative).
  5. Dual execution accounting:
       - Hyperliquid Maker ALO fees (3.0 bps RT perp / 11.0 bps RT spot+perp carry,
         upgraded to taker exit + exit slippage whenever stopped out on a stop-loss).
       - Hyperliquid Taker fees (9.0 bps RT perp / 23.0 bps RT spot+perp carry) +
         causal liquidity-tiered L2 slippage proxy.
       - 2x Cost Stress-Test pass (doubling ALL fees + slippage).
  6. Honest 4-tier classification (`VALIDATED` / `LEAD` / `SPECULATIVE` / `DEAD`):
       - Permanent `SURVIVORSHIP_CAVEAT` capping backtest-only runs on the surviving
         Hyperliquid universe at `LEAD` until forward paper validation confirms edge.
       - Proxy-only OI backtests (lacking real OI history) capped at `SPECULATIVE`.
       - Negative-EV or inconsistent OOS strategies honestly classified as `DEAD`.
  7. Persists and reads scoreboard records via `data/crypto_market.db` (`validation_scoreboard`).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.db import (
    DEFAULT_MARKET_DB_PATH,
    canonical_coin_key,
    latest_validation_scoreboard,
    record_validation_result,
)
from src.crypto_desk.pricing import (
    DAYS_PER_YEAR,
    FeeSchedule,
    HOURS_PER_YEAR,
    isolated_liquidation_price,
)
from src.crypto_desk.scanners import (
    DEFAULT_MIN_CARRY_FUNDING_APR,
    DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    DEFAULT_TBILL_HURDLE_APR,
    HORIZON_HOURS,
    PLAYBOOK_FUNDING_CARRY,
    PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_WASHOUT,
    PLAYBOOK_XSECT_MOMENTUM,
    _bar_spacing_hours,
    _extract_oi_series,
    _lookup_coin_map,
    _normalize_candle_df,
    is_weekend_momentum_window,
)

SUPPORTED_PLAYBOOKS: frozenset[str] = frozenset(
    {
        PLAYBOOK_XSECT_MOMENTUM,
        PLAYBOOK_FUNDING_CARRY,
        PLAYBOOK_OI_WASHOUT,
        PLAYBOOK_NEG_FUNDING_SQUEEZE,
    }
)


# ── Cost & Slippage Proxy Model ───────────────────────────────────────────

@dataclass(frozen=True)
class BacktestCostModel:
    """Hyperliquid Maker ALO vs Taker fee & causal L2 slippage proxy model."""

    fee_schedule: FeeSchedule = field(default_factory=FeeSchedule)
    spot_slippage_one_way_bps: float = 15.0
    maker_stop_uses_taker_exit: bool = True

    def perp_one_way_slippage_bps(self, adv_14d_usd: float) -> float:
        """Causal one-way L2 slippage proxy (bps) from trailing 14d avg daily dollar volume."""
        adv = max(0.0, float(adv_14d_usd))
        if adv >= 500_000_000.0:
            return 3.0
        if adv >= 100_000_000.0:
            return 7.0
        if adv >= 25_000_000.0:
            return 12.0
        if adv >= 10_000_000.0:
            return 20.0
        return 35.0

    def directional_costs(
        self,
        adv_14d_usd: float,
        *,
        exited_via_stop: bool = False,
    ) -> Tuple[float, float]:
        """Return `(maker_cost_frac, taker_cost_frac)` round-trip cost fractions on notional."""
        slip_ow = self.perp_one_way_slippage_bps(adv_14d_usd) / 10_000.0
        if exited_via_stop and self.maker_stop_uses_taker_exit:
            # Passive ALO entry, realistic market/taker stop-loss exit + exit slippage
            maker_cost = (
                self.fee_schedule.effective_perp_maker
                + self.fee_schedule.effective_perp_taker
                + slip_ow
            )
        else:
            maker_cost = self.fee_schedule.perp_round_trip("maker_alo")
        taker_cost = self.fee_schedule.perp_round_trip("taker") + 2.0 * slip_ow
        return maker_cost, taker_cost

    def carry_costs(
        self,
        adv_14d_usd: float,
        *,
        hl_native_spot: bool = True,
    ) -> Tuple[float, float]:
        """Return `(maker_cost_frac, taker_cost_frac)` round-trip costs for Spot + Perp carry."""
        perp_slip_rt = 2.0 * (self.perp_one_way_slippage_bps(adv_14d_usd) / 10_000.0)
        spot_slip_rt = 2.0 * (max(0.0, float(self.spot_slippage_one_way_bps)) / 10_000.0)
        if hl_native_spot:
            maker_cost = (
                self.fee_schedule.perp_round_trip("maker_alo")
                + self.fee_schedule.spot_round_trip("maker_alo")
            )
            taker_cost = (
                self.fee_schedule.perp_round_trip("taker")
                + self.fee_schedule.spot_round_trip("taker")
                + perp_slip_rt
                + spot_slip_rt
            )
        else:
            dex_rt = 2.0 * self.fee_schedule.dex_swap_fee_one_way
            maker_cost = self.fee_schedule.perp_round_trip("maker_alo") + dex_rt + spot_slip_rt
            taker_cost = (
                self.fee_schedule.perp_round_trip("taker") + dex_rt + perp_slip_rt + spot_slip_rt
            )
        return maker_cost, taker_cost


# ── Output Dataclasses ────────────────────────────────────────────────────

@dataclass(frozen=True)
class SimulatedTrade:
    """Single walk-forward OOS trade with exact funding accrual and dual Maker/Taker costs."""

    playbook_id: str
    window_idx: int
    coin: str
    side: str                                # "long", "short", or "carry"
    signal_ts_ms: int
    entry_ts_ms: int
    exit_ts_ms: int
    entry_px: float
    exit_px: float
    exit_reason: str
    weight: float
    adv_14d_usd: float
    gross_price_ret: float
    funding_pnl_ret: float
    funding_prints_used: int
    funding_missing: bool
    gross_total_ret: float
    maker_cost_ret: float
    taker_cost_ret: float
    maker_net_ret: float
    taker_net_ret: float
    maker_stress2x_net_ret: float
    taker_stress2x_net_ret: float
    capital_efficiency: float = 1.0
    is_weekend_entry: bool = False
    entry_idx: int = -1
    exit_idx: int = -1
    exit_at_open: bool = False


@dataclass(frozen=True)
class WalkForwardWindowResult:
    """Out-of-sample metrics for one rolling walk-forward test window."""

    window_idx: int
    train_start_ms: int
    train_end_ms: int
    test_start_ms: int
    test_end_ms: int
    embargo_bars: int
    n_trades: int
    avg_universe_size: float
    gross_return_pct: float
    maker_net_return_pct: float
    taker_net_return_pct: float
    maker_stress2x_return_pct: float
    taker_stress2x_return_pct: float
    gross_sharpe: float
    maker_net_sharpe: float
    taker_net_sharpe: float
    maker_stress2x_sharpe: float
    taker_stress2x_sharpe: float
    maker_max_drawdown_pct: float
    taker_max_drawdown_pct: float
    maker_win_rate: float
    avg_gross_bps: float
    avg_funding_bps: float
    avg_maker_net_bps: float
    avg_taker_net_bps: float
    avg_maker_stress2x_bps: float
    avg_taker_stress2x_bps: float
    passing_maker: bool
    passing_taker: bool
    passing_stress2x_maker: bool


@dataclass(frozen=True)
class WalkForwardReport:
    """Aggregated walk-forward OOS validation report and honest tier verdict."""

    strategy_id: str
    horizon: str
    universe_size: int
    total_coins_supplied: int
    oos_windows: int
    oos_passing_maker: int
    oos_passing_taker: int
    oos_passing_stress2x_maker: int
    total_trades: int
    gross_sharpe: float
    net_sharpe_maker: float
    net_sharpe_taker: float
    stress2x_sharpe_maker: float
    stress2x_sharpe_taker: float
    max_drawdown_pct_maker: float
    max_drawdown_pct_taker: float
    win_rate_maker: float
    win_rate_taker: float
    avg_gross_bps: float
    avg_funding_bps: float
    avg_net_bps_maker: float
    avg_net_bps_taker: float
    avg_stress2x_bps_maker: float
    avg_stress2x_bps_taker: float
    status: str                              # VALIDATED / LEAD / SPECULATIVE / DEAD
    survivorship_caveat: bool
    uses_proxy_only_oi: bool
    caveats: Tuple[str, ...]
    notes: str
    windows: Tuple[WalkForwardWindowResult, ...]
    trades: Tuple[SimulatedTrade, ...]
    weekend_vs_weekday: Dict[str, Any] = field(default_factory=dict)
    avg_gross_price_bps: float = 0.0
    funding_missing_frac: float = 0.0
    se_gross_price_bps: Optional[float] = None   # clustered by entry bar
    net_tstat_maker: float = 0.0
    net_tstat_taker: float = 0.0
    oos_days: int = 0


# ── Causal Data Alignment, Funding Accrual & Window Slicing ───────────────

@dataclass
class _FundingIndex:
    ts_ms: np.ndarray        # int64 sorted ascending
    rates: np.ndarray        # float64 per-print funding rate
    hourly: np.ndarray       # float64 hourly-normalized rate
    premium: Optional[np.ndarray] = None  # float64 perp premium over oracle (NaN where unavailable)

    def premium_at(self, ts_ms: int) -> Optional[float]:
        """Latest observed premium at or before `ts_ms` (within 6h), else None."""
        if self.premium is None or len(self.ts_ms) == 0:
            return None
        i = int(np.searchsorted(self.ts_ms, int(ts_ms), side="right")) - 1
        if i < 0 or int(ts_ms) - int(self.ts_ms[i]) > 6 * 3_600_000:
            return None
        val = float(self.premium[i])
        return val if math.isfinite(val) else None


def _build_funding_index(df: Optional[pd.DataFrame]) -> Optional[_FundingIndex]:
    if df is None or df.empty or "funding_rate" not in df.columns:
        return None
    work = df.copy()
    if "time_ms" in work.columns:
        ts = pd.to_numeric(work["time_ms"], errors="coerce")
    elif isinstance(work.index, pd.DatetimeIndex):
        idx = work.index.tz_convert("UTC") if work.index.tz is not None else work.index.tz_localize("UTC")
        ts = pd.Series(idx.astype("int64") // 1_000_000, index=work.index)
    else:
        return None
    rates = pd.to_numeric(work["funding_rate"], errors="coerce")
    iv_h = (
        pd.to_numeric(work["interval_hours"], errors="coerce").fillna(1.0)
        if "interval_hours" in work.columns
        else pd.Series(1.0, index=work.index)
    )
    prem = (
        pd.to_numeric(work["premium"], errors="coerce")
        if "premium" in work.columns
        else pd.Series(np.nan, index=work.index)
    )
    valid = ts.notna() & rates.notna() & (iv_h > 0.0)
    if not valid.any():
        return None
    clean = pd.DataFrame(
        {
            "ts_ms": ts[valid].astype("int64"),
            "rate": rates[valid].astype(float),
            "hourly": (rates[valid] / iv_h[valid]).astype(float),
            "premium": prem[valid].astype(float),
        }
    )
    clean = clean.drop_duplicates(subset=["ts_ms"], keep="last").sort_values("ts_ms")
    return _FundingIndex(
        ts_ms=clean["ts_ms"].to_numpy(dtype=np.int64),
        rates=clean["rate"].to_numpy(dtype=float),
        hourly=clean["hourly"].to_numpy(dtype=float),
        premium=clean["premium"].to_numpy(dtype=float) if clean["premium"].notna().any() else None,
    )


def carry_basis_pnl(funding_idx: Optional[_FundingIndex], entry_ts_ms: int, exit_ts_ms: int) -> float:
    """Price PnL of long spot / short perp: basis at entry minus basis at exit (0 when unobserved)."""
    if funding_idx is None:
        return 0.0
    p0 = funding_idx.premium_at(entry_ts_ms)
    p1 = funding_idx.premium_at(exit_ts_ms)
    return (p0 - p1) if (p0 is not None and p1 is not None) else 0.0


def accrue_funding_between(
    funding_idx: Optional[_FundingIndex],
    entry_ts_ms: int,
    exit_ts_ms: int,
    side: str,
) -> Tuple[float, int]:
    """Compute exact signed funding PnL fraction over `(entry_ts_ms, exit_ts_ms]`.

    Sign convention (Hyperliquid protocol):
      - `funding_rate > 0`: longs PAY shorts.
      - `side == "long"` (`+1`): `funding_pnl = -sum(rates)` (positive funding hurts longs, negative pays longs).
      - `side in ("short", "carry")` (`-1`): `funding_pnl = +sum(rates)` (positive funding pays shorts).
    """
    if funding_idx is None or len(funding_idx.ts_ms) == 0 or exit_ts_ms <= entry_ts_ms:
        return 0.0, 0
    lo = int(np.searchsorted(funding_idx.ts_ms, int(entry_ts_ms), side="right"))
    hi = int(np.searchsorted(funding_idx.ts_ms, int(exit_ts_ms), side="right"))
    if hi <= lo:
        return 0.0, 0
    raw_sum = float(np.sum(funding_idx.rates[lo:hi]))
    count = hi - lo
    s_norm = str(side).strip().lower()
    if s_norm == "long":
        return -raw_sum, count
    if s_norm in ("short", "carry"):
        return +raw_sum, count
    raise ValueError(f"Unsupported side {side!r} for funding accrual")


def trailing_funding_apr(
    funding_idx: Optional[_FundingIndex],
    asof_ts_ms: int,
    lookback_hours: float = 24.0,
) -> Optional[float]:
    """Strictly causal mean annualized funding APR over `(asof_ts_ms - lookback_hours, asof_ts_ms]`."""
    if funding_idx is None or len(funding_idx.ts_ms) == 0:
        return None
    start_ms = int(asof_ts_ms - round(float(lookback_hours) * 3_600_000.0))
    lo = int(np.searchsorted(funding_idx.ts_ms, start_ms, side="right"))
    hi = int(np.searchsorted(funding_idx.ts_ms, int(asof_ts_ms), side="right"))
    if hi <= lo:
        return None
    return float(np.mean(funding_idx.hourly[lo:hi])) * HOURS_PER_YEAR


def compute_causal_adv_14d(
    candle_df: pd.DataFrame,
    *,
    bars_per_day: float = 1.0,
) -> pd.Series:
    """Point-in-time trailing 14-day average daily dollar volume (`close * volume`), ZERO lookahead."""
    win = max(1, int(round(14.0 * max(bars_per_day, 0.1))))
    dollar_vlm = candle_df["close"].astype(float) * candle_df["volume"].astype(float)
    return (dollar_vlm.rolling(win, min_periods=win).sum() / 14.0).astype(float)


def generate_walk_forward_windows(
    n_bars: int,
    *,
    train_bars: int,
    test_bars: int,
    embargo_bars: int,
    step_bars: Optional[int] = None,
) -> List[Tuple[int, int, int, int]]:
    """Generate rolling `(train_start, train_end, test_start, test_end)` index tuples with embargo."""
    if train_bars < 1 or test_bars < 1:
        raise ValueError("train_bars and test_bars must be >= 1")
    emb = max(1, int(embargo_bars))
    step = int(step_bars) if (step_bars is not None and int(step_bars) >= 1) else int(test_bars)

    windows: List[Tuple[int, int, int, int]] = []
    tr_start = 0
    while True:
        tr_end = tr_start + int(train_bars)
        te_start = tr_end + emb
        te_end = te_start + int(test_bars)
        if te_end > int(n_bars):
            break
        windows.append((tr_start, tr_end, te_start, te_end))
        tr_start += step
    return windows


# ── Panel Preparation (Pre-Computed Strictly Causal Arrays) ───────────────

@dataclass
class _CoinPanel:
    coin: str
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    adv_14d: np.ndarray
    atr_14: np.ndarray
    rv_20: np.ndarray
    ema_20: np.ndarray
    ema_50: np.ndarray
    funding_idx: Optional[_FundingIndex]
    oi_vals: Optional[np.ndarray]       # Aligned to master timeline via strictly causal ffill


def _causal_ema_array(close: np.ndarray, span: int) -> np.ndarray:
    n = len(close)
    out: np.ndarray = np.full(n, np.nan, dtype=float)
    alpha = 2.0 / (float(span) + 1.0)
    valid_buf: List[float] = []
    ema_val = math.nan
    for i in range(n):
        c = float(close[i])
        if not math.isfinite(c) or c <= 0.0:
            continue
        if math.isnan(ema_val):
            valid_buf.append(c)
            if len(valid_buf) == span:
                ema_val = sum(valid_buf) / float(span)
                out[i] = ema_val
        else:
            ema_val = alpha * c + (1.0 - alpha) * ema_val
            out[i] = ema_val
    return out


def _build_aligned_panel(
    candles_by_coin: Mapping[str, pd.DataFrame],
    funding_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    oi_by_coin: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, float, Dict[str, _CoinPanel], bool]:
    """Align per-coin candles/funding/OI onto a common UTC timeline using strictly causal transforms.

    Returns `(master_ts_ms, spacing_hours, panels_by_coin, has_real_oi)`.
    """
    norm_candles: Dict[str, pd.DataFrame] = {}
    spacings: List[float] = []
    all_ts: set[int] = set()

    for raw_coin, raw_df in candles_by_coin.items():
        coin = canonical_coin_key(raw_coin)
        cdf = _normalize_candle_df(raw_df)
        if len(cdf) < 5:
            continue
        norm_candles[coin] = cdf
        spacings.append(_bar_spacing_hours(cdf))
        all_ts.update(int(x) for x in cdf["open_time_ms"].to_numpy(dtype=np.int64))

    if not norm_candles or not all_ts:
        return np.array([], dtype=np.int64), 24.0, {}, False

    master_ts = np.array(sorted(all_ts), dtype=np.int64)
    master_idx = pd.to_datetime(master_ts, unit="ms", utc=True)
    spacing_h = float(np.median(spacings)) if spacings else 24.0
    bar_ms_panel = int(round(spacing_h * 3_600_000.0))
    # Clamp each bar's causal OI cutoff strictly before the next bar's open timestamp
    oi_cut_ms = master_ts + max(0, bar_ms_panel - 1)
    if len(master_ts) >= 2:
        oi_cut_ms[:-1] = np.minimum(oi_cut_ms[:-1], master_ts[1:] - 1)
    master_oi_idx = pd.to_datetime(oi_cut_ms, unit="ms", utc=True)
    bars_per_day = max(0.1, 24.0 / max(spacing_h, 0.25))
    periods_per_year = DAYS_PER_YEAR * bars_per_day

    win_adv = max(1, int(round(14.0 * bars_per_day)))
    win_rv = max(5, int(round(20.0 * bars_per_day)))
    win_atr = max(5, int(round(14.0 * bars_per_day)))
    span_20 = max(5, int(round(20.0 * bars_per_day)))
    span_50 = max(10, int(round(50.0 * bars_per_day)))

    panels: Dict[str, _CoinPanel] = {}
    has_real_oi = False

    for coin, cdf in norm_candles.items():
        # Compute strictly causal per-coin rolling metrics BEFORE reindexing to master grid
        adv_s = compute_causal_adv_14d(cdf, bars_per_day=bars_per_day)

        h_arr = cdf["high"].to_numpy(dtype=float)
        l_arr = cdf["low"].to_numpy(dtype=float)
        c_arr = cdf["close"].to_numpy(dtype=float)
        prev_c = np.concatenate([[np.nan], c_arr[:-1]])
        tr = np.maximum(h_arr - l_arr, np.maximum(np.abs(h_arr - prev_c), np.abs(l_arr - prev_c)))
        # Scale bar-level ATR to daily-equivalent range on intraday (e.g. 4h) bars so swing
        # stop distances match daily backtests and live scanners consistently
        atr_scale = math.sqrt(bars_per_day) if bars_per_day > 1.0 else 1.0
        atr_s = pd.Series(tr, index=cdf.index).rolling(win_atr, min_periods=win_atr).mean() * atr_scale

        log_r = pd.Series(np.log(c_arr), index=cdf.index).diff()
        rv_s = log_r.rolling(win_rv, min_periods=win_rv).std(ddof=1) * math.sqrt(periods_per_year)

        ema20_s = pd.Series(_causal_ema_array(c_arr, span_20), index=cdf.index)
        ema50_s = pd.Series(_causal_ema_array(c_arr, span_50), index=cdf.index)

        # Reindex cleanly without backfilling (zero lookahead!)
        re = cdf[["open", "high", "low", "close", "volume"]].reindex(master_idx)
        adv_re = adv_s.reindex(master_idx).to_numpy(dtype=float)
        atr_re = atr_s.reindex(master_idx).to_numpy(dtype=float)
        rv_re = rv_s.reindex(master_idx).to_numpy(dtype=float)
        e20_re = ema20_s.reindex(master_idx).to_numpy(dtype=float)
        e50_re = ema50_s.reindex(master_idx).to_numpy(dtype=float)

        f_df = _lookup_coin_map(funding_by_coin, coin)
        f_idx = _build_funding_index(f_df)

        oi_vals: Optional[np.ndarray] = None
        if oi_by_coin is not None:
            oi_entry = _lookup_coin_map(oi_by_coin, coin)
            oi_ser, _, _, _ = _extract_oi_series(oi_entry, cdf)
            if oi_ser is not None and len(oi_ser) >= 4:
                has_real_oi = True
                # Strictly causal forward-fill up to 1ms before next bar open (zero lookahead!)
                oi_re = oi_ser.reindex(master_oi_idx, method="ffill")
                oi_vals = oi_re.to_numpy(dtype=float)

        panels[coin] = _CoinPanel(
            coin=coin,
            open=re["open"].to_numpy(dtype=float),
            high=re["high"].to_numpy(dtype=float),
            low=re["low"].to_numpy(dtype=float),
            close=re["close"].to_numpy(dtype=float),
            volume=re["volume"].to_numpy(dtype=float),
            adv_14d=adv_re,
            atr_14=atr_re,
            rv_20=rv_re,
            ema_20=e20_re,
            ema_50=e50_re,
            funding_idx=f_idx,
            oi_vals=oi_vals,
        )

    return master_ts, spacing_h, panels, has_real_oi


def _causal_btc_regime_at(
    btc_panel: Optional[_CoinPanel],
    t_idx: int,
    bars_per_day: float,
) -> str:
    """Strictly causal BTC regime at bar `t_idx` (200d MA + 30d RVOL percentile vs 1yr)."""
    if btc_panel is None:
        return "unknown"
    win_200 = max(20, int(round(200.0 * bars_per_day)))
    win_30 = max(10, int(round(30.0 * bars_per_day)))
    if t_idx + 1 < win_200:
        return "unknown"
    c_slice = btc_panel.close[max(0, t_idx + 1 - int(round(365.0 * bars_per_day))) : t_idx + 1]
    c_clean = c_slice[np.isfinite(c_slice) & (c_slice > 0.0)]
    if len(c_clean) < win_200:
        return "unknown"
    spot = float(c_clean[-1])
    ma_200 = float(np.mean(c_clean[-win_200:]))
    above = spot > ma_200
    lr = np.diff(np.log(c_clean))
    if len(lr) < win_30 + 10:
        return "bull" if above else "bear"
    periods_per_year = DAYS_PER_YEAR * bars_per_day
    rvol_series = (
        pd.Series(lr).rolling(win_30, min_periods=win_30).std(ddof=1).dropna().to_numpy(dtype=float)
        * math.sqrt(periods_per_year)
    )
    if len(rvol_series) == 0:
        return "unknown"
    cur_rvol = float(rvol_series[-1])
    pct = float(np.mean(rvol_series < cur_rvol))
    if above and pct < 0.60:
        return "bull"
    if (not above) or pct > 0.80:
        return "bear"
    return "chop"


def _simulate_held_trade(
    *,
    playbook_id: str,
    window_idx: int,
    panel: _CoinPanel,
    master_ts: np.ndarray,
    bar_ms: int,
    signal_idx: int,
    entry_idx: int,
    max_exit_idx: int,
    side: str,
    weight: float,
    stop_px: Optional[float],
    target_px: Optional[float],
    adv_14d_usd: float,
    cost_model: BacktestCostModel,
    default_exit_reason: str = "time_stop",
) -> Optional[SimulatedTrade]:
    """Execute a causal trade entering at `open[entry_idx]` with conservative stop-first intrabar fill."""
    if entry_idx >= len(master_ts) or entry_idx > max_exit_idx:
        return None
    entry_px = float(panel.open[entry_idx])
    if not math.isfinite(entry_px) or entry_px <= 0.0:
        return None

    side_sign = 1 if side == "long" else -1
    exit_idx = min(max_exit_idx, len(master_ts) - 1)
    exit_px = float(panel.close[exit_idx])
    exit_reason = default_exit_reason
    exit_at_open = False
    exited_intrabar = False

    # Walk bars [entry_idx .. max_exit_idx] for conservative intrabar stop/target fills
    for j in range(entry_idx, exit_idx + 1):
        bar_h = float(panel.high[j])
        bar_l = float(panel.low[j])
        bar_o = float(panel.open[j])
        if not (math.isfinite(bar_h) and math.isfinite(bar_l) and bar_h > 0.0 and bar_l > 0.0):
            continue
        stop_hit = False
        target_hit = False
        if stop_px is not None:
            stop_hit = (bar_l <= stop_px) if side_sign == 1 else (bar_h >= stop_px)
        if target_px is not None:
            target_hit = (bar_h >= target_px) if side_sign == 1 else (bar_l <= target_px)

        if stop_hit:
            # Conservative worst-case fill: stop takes precedence if both hit in same bar;
            # gap-through open fills at worse open price with ZERO phantom post-stop funding.
            exit_idx = j
            if side_sign == 1:
                if stop_px is not None and math.isfinite(bar_o) and bar_o <= stop_px:
                    exit_px = bar_o
                    exit_at_open = j > entry_idx
                else:
                    exit_px = float(stop_px) if stop_px is not None else bar_l
            else:
                if stop_px is not None and math.isfinite(bar_o) and bar_o >= stop_px:
                    exit_px = bar_o
                    exit_at_open = j > entry_idx
                else:
                    exit_px = float(stop_px) if stop_px is not None else bar_h
            exit_reason = "stop_loss"
            exited_intrabar = not exit_at_open
            break
        if target_hit:
            exit_idx = j
            exit_px = float(target_px) if target_px is not None else float(panel.close[j])
            exit_reason = "take_profit"
            exited_intrabar = True
            break

    # If the scheduled exit bar is missing/delisted (NaN), close at the last valid bar >= entry_idx
    # rather than silently dropping the trade and creating survivorship bias!
    if not math.isfinite(exit_px) or exit_px <= 0.0:
        found_valid = False
        for k in range(exit_idx - 1, entry_idx - 1, -1):
            c_k = float(panel.close[k])
            if math.isfinite(c_k) and c_k > 0.0:
                exit_idx = k
                exit_px = c_k
                exit_reason = "last_valid_bar"
                found_valid = True
                break
        if not found_valid:
            return None

    entry_ts_ms = int(master_ts[entry_idx])
    if exit_at_open:
        exit_ts_ms = int(master_ts[exit_idx])
    elif exited_intrabar:
        exit_ts_ms = int(master_ts[exit_idx]) + (int(bar_ms) // 2)
    else:
        exit_ts_ms = int(master_ts[exit_idx]) + int(bar_ms)
    gross_price_ret = float(side_sign) * ((exit_px - entry_px) / entry_px)

    fund_pnl, fund_cnt = accrue_funding_between(panel.funding_idx, entry_ts_ms, exit_ts_ms, side)
    gross_total = gross_price_ret + fund_pnl
    maker_cost, taker_cost = cost_model.directional_costs(
        adv_14d_usd, exited_via_stop=(exit_reason == "stop_loss")
    )

    return SimulatedTrade(
        playbook_id=playbook_id,
        window_idx=window_idx,
        coin=panel.coin,
        side=side,
        signal_ts_ms=int(master_ts[signal_idx]),
        entry_ts_ms=entry_ts_ms,
        exit_ts_ms=exit_ts_ms,
        entry_px=entry_px,
        exit_px=exit_px,
        exit_reason=exit_reason,
        weight=float(weight),
        adv_14d_usd=float(adv_14d_usd),
        gross_price_ret=gross_price_ret,
        funding_pnl_ret=fund_pnl,
        funding_prints_used=fund_cnt,
        funding_missing=(fund_cnt == 0),
        gross_total_ret=gross_total,
        maker_cost_ret=maker_cost,
        taker_cost_ret=taker_cost,
        maker_net_ret=gross_total - maker_cost,
        taker_net_ret=gross_total - taker_cost,
        maker_stress2x_net_ret=gross_total - 2.0 * maker_cost,
        taker_stress2x_net_ret=gross_total - 2.0 * taker_cost,
        capital_efficiency=1.0,
        is_weekend_entry=is_weekend_momentum_window(entry_ts_ms),
        entry_idx=entry_idx,
        exit_idx=exit_idx,
        exit_at_open=exit_at_open,
    )


# ── Portfolio Calendar-Series Metrics (True Bar-by-Bar Mark-to-Market) ────

def _calendar_portfolio_metrics(
    trades: Sequence[SimulatedTrade],
    window_ts_ms: np.ndarray,
    spacing_hours: float,
    *,
    panels: Optional[Mapping[str, _CoinPanel]] = None,
    master_ts: Optional[np.ndarray] = None,
    bar_ms: Optional[int] = None,
) -> Dict[str, float]:
    """Compute honest daily mark-to-market Sharpe & Max DD without return-smearing distortion.

    When `panels` and `master_ts` are provided (standard walk-forward backtest path),
    every held position is marked to market bar-by-bar from actual OHLCV closes +
    exact daily funding prints (`accrue_funding_between`), booking entry/exit costs
    on actual entry/exit days. This preserves true daily volatility and intrahold
    drawdowns instead of artificially inflating Sharpe by `sqrt(hold_days)`.
    """
    n_bars = len(window_ts_ms)
    if n_bars < 2 or not trades:
        return {
            "gross_return_pct": 0.0,
            "maker_net_return_pct": 0.0,
            "taker_net_return_pct": 0.0,
            "maker_stress2x_return_pct": 0.0,
            "taker_stress2x_return_pct": 0.0,
            "gross_sharpe": 0.0,
            "maker_net_sharpe": 0.0,
            "taker_net_sharpe": 0.0,
            "maker_stress2x_sharpe": 0.0,
            "taker_stress2x_sharpe": 0.0,
            "maker_max_drawdown_pct": 0.0,
            "taker_max_drawdown_pct": 0.0,
            "n_days": 0.0,
        }

    # Aggregate onto daily UTC calendar buckets (covering full trade exit timestamps on non-midnight bars)
    start_day = int(window_ts_ms[0] // 86_400_000)
    end_day = max(
        int(window_ts_ms[-1] // 86_400_000),
        max(int(max(tr.entry_ts_ms, tr.exit_ts_ms - 1) // 86_400_000) for tr in trades),
    )
    n_days = max(2, end_day - start_day + 1)
    eff_bar_ms = int(bar_ms) if bar_ms is not None else int(round(spacing_hours * 3_600_000.0))

    streams: Dict[str, np.ndarray] = {
        "gross": np.zeros(n_days, dtype=float),
        "maker": np.zeros(n_days, dtype=float),
        "taker": np.zeros(n_days, dtype=float),
        "maker_2x": np.zeros(n_days, dtype=float),
        "taker_2x": np.zeros(n_days, dtype=float),
    }

    def _add_gross(day_i: int, delta_scaled: float) -> None:
        streams["gross"][day_i] += delta_scaled
        streams["maker"][day_i] += delta_scaled
        streams["taker"][day_i] += delta_scaled
        streams["maker_2x"][day_i] += delta_scaled
        streams["taker_2x"][day_i] += delta_scaled

    def _book_costs(d_entry: int, d_exit: int, tr: SimulatedTrade, scale: float) -> None:
        # Half round-trip cost on entry day, half on exit day (full RT if same day)
        for day_i in (d_entry, d_exit):
            half = 0.5 * scale
            streams["maker"][day_i] -= tr.maker_cost_ret * half
            streams["taker"][day_i] -= tr.taker_cost_ret * half
            streams["maker_2x"][day_i] -= (2.0 * tr.maker_cost_ret) * half
            streams["taker_2x"][day_i] -= (2.0 * tr.taker_cost_ret) * half

    for tr in trades:
        scale = float(tr.weight) * float(tr.capital_efficiency)
        d_entry = max(0, min(n_days - 1, int(tr.entry_ts_ms // 86_400_000) - start_day))
        d_exit_raw = int(max(tr.entry_ts_ms, tr.exit_ts_ms - 1) // 86_400_000) - start_day
        d_exit = max(d_entry, min(n_days - 1, d_exit_raw))

        panel = panels.get(tr.coin) if panels is not None else None
        can_mtm_dir = (
            tr.side in ("long", "short")
            and panel is not None
            and master_ts is not None
            and 0 <= tr.entry_idx <= tr.exit_idx < len(master_ts)
            and tr.entry_px > 0.0
        )

        if can_mtm_dir and panel is not None and master_ts is not None:
            side_sign = 1.0 if tr.side == "long" else -1.0
            p_prev = float(tr.entry_px)
            if tr.exit_at_open and tr.exit_idx > tr.entry_idx:
                for j in range(tr.entry_idx, tr.exit_idx):
                    c_j = float(panel.close[j])
                    end_px = c_j if (math.isfinite(c_j) and c_j > 0.0) else p_prev
                    bar_p_pnl = side_sign * (end_px - p_prev) / float(tr.entry_px)
                    t0 = int(master_ts[j])
                    t1_raw = int(master_ts[j + 1]) if j + 1 < len(master_ts) else (t0 + eff_bar_ms)
                    t1 = min(int(tr.exit_ts_ms), t1_raw)
                    bar_f_pnl, _ = accrue_funding_between(panel.funding_idx, t0, t1, tr.side)
                    day_j = max(0, min(n_days - 1, int(t0 // 86_400_000) - start_day))
                    _add_gross(day_j, (bar_p_pnl + bar_f_pnl) * scale)
                    p_prev = end_px
                # Gap-through stop loss booked on exit bar's open day
                gap_pnl = side_sign * (float(tr.exit_px) - p_prev) / float(tr.entry_px)
                day_ex = max(0, min(n_days - 1, int(master_ts[tr.exit_idx] // 86_400_000) - start_day))
                _add_gross(day_ex, gap_pnl * scale)
                _book_costs(d_entry, day_ex, tr, scale)
            else:
                for j in range(tr.entry_idx, tr.exit_idx + 1):
                    if j == tr.exit_idx:
                        end_px = float(tr.exit_px)
                        t0 = int(master_ts[j])
                        t1 = int(tr.exit_ts_ms)
                    else:
                        c_j = float(panel.close[j])
                        end_px = c_j if (math.isfinite(c_j) and c_j > 0.0) else p_prev
                        t0 = int(master_ts[j])
                        t1 = int(master_ts[j + 1]) if j + 1 < len(master_ts) else (t0 + eff_bar_ms)
                    bar_p_pnl = side_sign * (end_px - p_prev) / float(tr.entry_px)
                    bar_f_pnl, _ = accrue_funding_between(panel.funding_idx, t0, t1, tr.side)
                    day_j = max(0, min(n_days - 1, int(t0 // 86_400_000) - start_day))
                    _add_gross(day_j, (bar_p_pnl + bar_f_pnl) * scale)
                    p_prev = end_px
                day_ex = max(0, min(n_days - 1, int(master_ts[tr.exit_idx] // 86_400_000) - start_day))
                _book_costs(d_entry, day_ex, tr, scale)
        elif tr.side == "carry" and panel is not None and panel.funding_idx is not None:
            # Exact daily funding accrual for delta-neutral carry (no artificial smoothing!)
            for day_i in range(d_entry, d_exit + 1):
                day_lo_ms = (start_day + day_i) * 86_400_000
                day_hi_ms = day_lo_ms + 86_400_000
                seg_lo = max(int(tr.entry_ts_ms), day_lo_ms)
                seg_hi = min(int(tr.exit_ts_ms), day_hi_ms)
                if seg_hi > seg_lo:
                    day_f_pnl, _ = accrue_funding_between(panel.funding_idx, seg_lo, seg_hi, "carry")
                    day_b_pnl = carry_basis_pnl(panel.funding_idx, seg_lo, seg_hi)
                    _add_gross(day_i, (day_f_pnl + day_b_pnl) * scale)
            _book_costs(d_entry, d_exit, tr, scale)
        else:
            # Standalone fallback without panels: book closed-trade PnL on exit day (no artificial smoothing!)
            _add_gross(d_exit, tr.gross_total_ret * scale)
            _book_costs(d_entry, d_exit, tr, scale)

    def _stats(r: np.ndarray) -> Tuple[float, float, float]:
        clipped = np.clip(r, -0.99, 10.0)
        eq = np.cumprod(1.0 + clipped)
        tot_ret_pct = float((eq[-1] - 1.0) * 100.0)
        peaks = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        dds = (peaks - eq) / np.maximum(peaks, 1e-12)
        max_dd_pct = float(np.max(dds) * 100.0) if len(dds) > 0 else 0.0
        sd = float(np.std(clipped, ddof=1)) if len(clipped) >= 2 else 0.0
        mean_r = float(np.mean(clipped))
        if sd > 1e-12:
            sharpe = (mean_r / sd) * math.sqrt(DAYS_PER_YEAR)
        elif mean_r > 1e-12:
            sharpe = 10.0
        elif mean_r < -1e-12:
            sharpe = -10.0
        else:
            sharpe = 0.0
        return tot_ret_pct, sharpe, max_dd_pct

    g_ret, g_sh, _ = _stats(streams["gross"])
    m_ret, m_sh, m_dd = _stats(streams["maker"])
    t_ret, t_sh, t_dd = _stats(streams["taker"])
    m2_ret, m2_sh, _ = _stats(streams["maker_2x"])
    t2_ret, t2_sh, _ = _stats(streams["taker_2x"])

    return {
        "gross_return_pct": g_ret,
        "maker_net_return_pct": m_ret,
        "taker_net_return_pct": t_ret,
        "maker_stress2x_return_pct": m2_ret,
        "taker_stress2x_return_pct": t2_ret,
        "gross_sharpe": g_sh,
        "maker_net_sharpe": m_sh,
        "taker_net_sharpe": t_sh,
        "maker_stress2x_sharpe": m2_sh,
        "taker_stress2x_sharpe": t2_sh,
        "maker_max_drawdown_pct": m_dd,
        "taker_max_drawdown_pct": t_dd,
        "n_days": float(n_days),
    }


# ── Per-Playbook OOS Window Simulators ────────────────────────────────────

def _run_xsect_momentum_window(
    window_idx: int,
    te_start: int,
    te_end: int,
    master_ts: np.ndarray,
    spacing_h: float,
    panels: Dict[str, _CoinPanel],
    *,
    btc_coin: str,
    min_daily_dollar_vlm: float,
    cost_model: BacktestCostModel,
    rebalance_days: float = HORIZON_HOURS[PLAYBOOK_XSECT_MOMENTUM] / 24.0,
    top_decile_frac: float = 0.10,
    base_atr_mult: float = 2.5,
) -> Tuple[List[SimulatedTrade], float]:
    bars_per_day = max(0.1, 24.0 / max(spacing_h, 0.25))
    bar_ms = int(round(spacing_h * 3_600_000.0))
    reb_bars = max(1, int(round(rebalance_days * bars_per_day)))
    btc_panel = panels.get(canonical_coin_key(btc_coin))

    lookbacks = (
        (max(1, int(round(3.0 * bars_per_day))), 0.15),
        (max(2, int(round(7.0 * bars_per_day))), 0.30),
        (max(3, int(round(14.0 * bars_per_day))), 0.30),
        (max(5, int(round(30.0 * bars_per_day))), 0.25),
    )

    trades: List[SimulatedTrade] = []
    uni_counts: List[int] = []

    t = te_start
    while t < te_end - 1:
        # Causal BTC returns & regime at bar t
        btc_regime = _causal_btc_regime_at(btc_panel, t, bars_per_day)
        btc_rets: Dict[int, float] = {}
        if btc_panel is not None and math.isfinite(btc_panel.close[t]) and btc_panel.close[t] > 0.0:
            for lb, _ in lookbacks:
                if t >= lb and math.isfinite(btc_panel.close[t - lb]) and btc_panel.close[t - lb] > 0.0:
                    btc_rets[lb] = (btc_panel.close[t] - btc_panel.close[t - lb]) / btc_panel.close[t - lb]

        scored: List[Tuple[str, float, float, float, float, float]] = []
        eligible_n = 0
        for coin, p in panels.items():
            c_now = float(p.close[t])
            adv = float(p.adv_14d[t])
            rv = float(p.rv_20[t])
            atr = float(p.atr_14[t])
            if not (
                math.isfinite(c_now)
                and c_now > 0.0
                and math.isfinite(adv)
                and adv >= float(min_daily_dollar_vlm)
            ):
                continue
            eligible_n += 1
            if not (math.isfinite(rv) and rv > 0.0 and math.isfinite(atr) and atr > 0.0):
                continue

            denom_v = max(rv, 0.15)
            w_sum = 0.0
            mom_acc = 0.0
            rs_w = 0.0
            rs_acc = 0.0
            for lb, w in lookbacks:
                if t >= lb and math.isfinite(p.close[t - lb]) and p.close[t - lb] > 0.0:
                    r = (c_now - p.close[t - lb]) / p.close[t - lb]
                    mom_acc += w * r
                    w_sum += w
                    if lb in btc_rets:
                        rs_acc += w * (r - btc_rets[lb])
                        rs_w += w
            if w_sum <= 0.0:
                continue
            rmom = (mom_acc / w_sum) / denom_v
            rs = ((rs_acc / rs_w) / denom_v) if rs_w > 0.0 else None
            comp = (0.70 * rmom + 0.30 * rs) if rs is not None else rmom
            scored.append((coin, comp, rmom, rv, atr, adv))

        uni_counts.append(eligible_n)
        if not scored:
            t += reb_bars
            continue

        scored.sort(key=lambda x: x[1], reverse=True)
        n_s = len(scored)
        n_leg = max(1, int(round(n_s * top_decile_frac)))
        if n_s >= 2:
            n_leg = min(n_leg, n_s // 2)
            long_cands = [x for x in scored[:n_leg] if x[1] > 0.0 and x[2] > 0.0]
            short_cands = (
                []
                if btc_regime == "bull"
                else [x for x in reversed(scored[-n_leg:]) if x[1] < 0.0 and x[2] < 0.0]
            )
        else:
            long_cands = [scored[0]] if scored[0][1] > 0.0 else []
            short_cands = [scored[0]] if (scored[0][1] < 0.0 and btc_regime != "bull") else []

        active_legs = (1 if long_cands else 0) + (1 if short_cands else 0)
        if active_legs == 0:
            t += reb_bars
            continue
        leg_budget = 1.0 / float(active_legs)
        entry_idx = t + 1
        max_exit = min(te_end - 1, entry_idx + reb_bars - 1)
        if entry_idx > max_exit:
            break

        for side, cands in (("long", long_cands), ("short", short_cands)):
            if not cands:
                continue
            inv_vols = [1.0 / max(c[3], 0.15) for c in cands]
            tot_iv = sum(inv_vols)
            for (coin, _, _, _, atr, adv), iv_w in zip(cands, inv_vols):
                p = panels[coin]
                base_w = leg_budget * (iv_w / tot_iv if tot_iv > 0.0 else 1.0 / len(cands))
                # Causal funding + OI crowding overlay (size throttle + tighter stop, never flip!)
                sig_close_ms = min(int(master_ts[entry_idx]), int(master_ts[t]) + bar_ms)
                f_apr_24h = trailing_funding_apr(p.funding_idx, sig_close_ms, lookback_hours=24.0) or 0.0
                same_dir_apr = f_apr_24h if side == "long" else -f_apr_24h
                oi_surge = False
                lb_oi_24h = max(1, int(round(bars_per_day)))
                if p.oi_vals is not None and t >= lb_oi_24h:
                    oi_now = float(p.oi_vals[t])
                    oi_prev = float(p.oi_vals[t - lb_oi_24h])
                    if math.isfinite(oi_now) and math.isfinite(oi_prev) and oi_prev > 0.0:
                        oi_surge = ((oi_now - oi_prev) / oi_prev) >= 0.20
                if same_dir_apr >= 1.00 or (same_dir_apr >= 0.60 and oi_surge):
                    crowd_mult, eff_atr = 0.50, max(1.25, base_atr_mult * 0.65)
                elif same_dir_apr >= 0.50 or (same_dir_apr >= 0.30 and oi_surge):
                    crowd_mult, eff_atr = 0.65, max(1.40, base_atr_mult * 0.78)
                else:
                    crowd_mult, eff_atr = 1.0, base_atr_mult

                reg_mult = 0.50 if (side == "long" and btc_regime == "bear") else 1.0
                w_final = base_w * crowd_mult * reg_mult

                entry_o = float(p.open[entry_idx])
                if not math.isfinite(entry_o) or entry_o <= 0.0:
                    continue
                stop_dist = min(0.25, max(0.02, (eff_atr * atr) / entry_o))
                stop_px = entry_o * (1.0 - stop_dist) if side == "long" else entry_o * (1.0 + stop_dist)

                tr = _simulate_held_trade(
                    playbook_id=PLAYBOOK_XSECT_MOMENTUM,
                    window_idx=window_idx,
                    panel=p,
                    master_ts=master_ts,
                    bar_ms=bar_ms,
                    signal_idx=t,
                    entry_idx=entry_idx,
                    max_exit_idx=max_exit,
                    side=side,
                    weight=w_final,
                    stop_px=stop_px,
                    target_px=None,
                    adv_14d_usd=adv,
                    cost_model=cost_model,
                    default_exit_reason="rebalance",
                )
                if tr is not None:
                    trades.append(tr)
        t += reb_bars

    avg_u = float(np.mean(uni_counts)) if uni_counts else 0.0
    return trades, avg_u


def _run_funding_carry_window(
    window_idx: int,
    te_start: int,
    te_end: int,
    master_ts: np.ndarray,
    spacing_h: float,
    panels: Dict[str, _CoinPanel],
    *,
    min_daily_dollar_vlm: float,
    cost_model: BacktestCostModel,
    min_entry_apr: float = DEFAULT_MIN_CARRY_FUNDING_APR,
    exit_hurdle_apr: float = DEFAULT_TBILL_HURDLE_APR,
    perp_leverage: float = 2.0,
    max_hold_days: float = 21.0,
    max_concurrent: int = 5,
    hl_spot_coins: Optional[Iterable[str]] = None,
) -> Tuple[List[SimulatedTrade], float]:
    """Delta-neutral Long Spot + Short Perp carry walk-forward OOS simulation.

    Only coins in `hl_spot_coins` are charged Hyperliquid spot fees; every other coin pays the
    cross-venue DEX swap cost, because most perps have no Hyperliquid spot pair to hedge with.
    Price PnL is the change in perp premium over oracle between entry and exit.

    Accrues ACTUAL hourly funding prints strictly over `(entry_ts_ms, exit_ts_ms]`
    and auto-exits when causal trailing 24h funding falls `<= 0` or `< T-bill hurdle`.
    """
    bars_per_day = max(0.1, 24.0 / max(spacing_h, 0.25))
    bar_ms = int(round(spacing_h * 3_600_000.0))
    max_hold_bars = max(1, int(round(max_hold_days * bars_per_day)))
    plev_clamped = max(1.0, min(2.0, float(perp_leverage)))
    cap_eff = 1.0 / (1.0 + 1.0 / plev_clamped)
    # Forced margin-rebalance unwind threshold at 75% of short perp liquidation distance
    short_liq_dist = isolated_liquidation_price(
        100.0,
        "short",
        plev_clamped,
        notional_usd=10_000.0,
        max_leverage=20,
        taker_close_fee=cost_model.fee_schedule.effective_perp_taker,
    ).liq_dist_frac
    rebalance_pump_mult = 1.0 + 0.75 * max(0.10, short_liq_dist)

    native_coins = {canonical_coin_key(c) for c in (hl_spot_coins or ())}
    trades: List[SimulatedTrade] = []
    uni_counts: List[int] = []
    # Active positions: coin -> (signal_idx, entry_idx, entry_adv, entry_px)
    open_pos: Dict[str, Tuple[int, int, float, float]] = {}

    for t in range(te_start, te_end - 1):
        ts_now = min(int(master_ts[t + 1]), int(master_ts[t]) + bar_ms)
        # 1. Check exits on currently open carry positions (strictly causal trailing 24h funding + short margin safety)
        to_close: List[Tuple[str, str]] = []
        for coin, (sig_i, ent_i, ent_adv, ent_px) in open_pos.items():
            p = panels[coin]
            f_24h = trailing_funding_apr(p.funding_idx, ts_now, lookback_hours=24.0)
            held_bars = t - ent_i + 1
            bar_hi = float(p.high[t]) if t >= ent_i else ent_px
            if math.isfinite(bar_hi) and bar_hi >= ent_px * rebalance_pump_mult:
                to_close.append((coin, "margin_rebalance_unwind"))
            elif f_24h is None or f_24h <= 0.0 or (f_24h * cap_eff) < float(exit_hurdle_apr):
                to_close.append((coin, "funding_exit"))
            elif held_bars >= max_hold_bars or t == te_end - 2:
                to_close.append((coin, "time_stop"))

        for coin, reason in to_close:
            sig_i, ent_i, ent_adv, entry_px = open_pos.pop(coin)
            p = panels[coin]
            entry_ts_ms = int(master_ts[ent_i])
            exit_idx = min(te_end - 1, t + 1)
            exit_ts_ms = int(master_ts[exit_idx])
            exit_px = float(p.open[exit_idx]) if math.isfinite(p.open[exit_idx]) else float(p.close[exit_idx])
            if not (math.isfinite(entry_px) and entry_px > 0.0 and math.isfinite(exit_px) and exit_px > 0.0):
                continue
            fund_pnl, fund_cnt = accrue_funding_between(p.funding_idx, entry_ts_ms, exit_ts_ms, "carry")
            basis_pnl = carry_basis_pnl(p.funding_idx, entry_ts_ms, exit_ts_ms)
            gross_pnl = fund_pnl + basis_pnl
            maker_cost, taker_cost = cost_model.carry_costs(ent_adv, hl_native_spot=coin in native_coins)
            if reason == "margin_rebalance_unwind":
                # Urgent margin unwind crosses both books on exit (half maker entry + half taker exit)
                maker_cost = 0.5 * maker_cost + 0.5 * taker_cost
            w = 1.0 / float(max(1, max_concurrent))
            trades.append(
                SimulatedTrade(
                    playbook_id=PLAYBOOK_FUNDING_CARRY,
                    window_idx=window_idx,
                    coin=coin,
                    side="carry",
                    signal_ts_ms=int(master_ts[sig_i]),
                    entry_ts_ms=entry_ts_ms,
                    exit_ts_ms=exit_ts_ms,
                    entry_px=entry_px,
                    exit_px=exit_px,
                    exit_reason=reason,
                    weight=w,
                    adv_14d_usd=ent_adv,
                    gross_price_ret=basis_pnl,
                    funding_pnl_ret=fund_pnl,
                    funding_prints_used=fund_cnt,
                    funding_missing=(fund_cnt == 0),
                    gross_total_ret=gross_pnl,
                    maker_cost_ret=maker_cost,
                    taker_cost_ret=taker_cost,
                    maker_net_ret=gross_pnl - maker_cost,
                    taker_net_ret=gross_pnl - taker_cost,
                    maker_stress2x_net_ret=gross_pnl - 2.0 * maker_cost,
                    taker_stress2x_net_ret=gross_pnl - 2.0 * taker_cost,
                    capital_efficiency=cap_eff,
                    is_weekend_entry=is_weekend_momentum_window(entry_ts_ms),
                    entry_idx=ent_i,
                    exit_idx=exit_idx,
                    exit_at_open=True,
                )
            )

        # 2. Scan new entries at bar t if slots open and at least 2 bars left in window
        eligible_n = 0
        candidates: List[Tuple[str, float, float]] = []
        for coin, p in panels.items():
            adv = float(p.adv_14d[t])
            c_now = float(p.close[t])
            if not (math.isfinite(c_now) and c_now > 0.0 and math.isfinite(adv) and adv >= float(min_daily_dollar_vlm)):
                continue
            eligible_n += 1
            if coin in open_pos or p.funding_idx is None:
                continue
            f_24h = trailing_funding_apr(p.funding_idx, ts_now, lookback_hours=24.0)
            f_72h = trailing_funding_apr(p.funding_idx, ts_now, lookback_hours=72.0)
            if f_24h is None or f_24h < float(min_entry_apr):
                continue
            if f_72h is not None and f_72h < float(min_entry_apr):
                continue
            candidates.append((coin, f_24h, adv))
        uni_counts.append(eligible_n)

        if t < te_end - 2 and len(open_pos) < max_concurrent and candidates:
            candidates.sort(key=lambda x: x[1], reverse=True)
            for coin, _, adv in candidates:
                if len(open_pos) >= max_concurrent:
                    break
                ent_o = float(panels[coin].open[t + 1])
                if math.isfinite(ent_o) and ent_o > 0.0:
                    open_pos[coin] = (t, t + 1, adv, ent_o)

    # Flush any remaining open positions cleanly at te_end - 1
    for coin, (sig_i, ent_i, ent_adv, entry_px) in list(open_pos.items()):
        p = panels[coin]
        entry_ts_ms = int(master_ts[ent_i])
        exit_idx = te_end - 1
        exit_ts_ms = int(master_ts[exit_idx]) + bar_ms
        exit_px = float(p.close[exit_idx])
        if not (math.isfinite(entry_px) and entry_px > 0.0 and math.isfinite(exit_px) and exit_px > 0.0):
            continue
        fund_pnl, fund_cnt = accrue_funding_between(p.funding_idx, entry_ts_ms, exit_ts_ms, "carry")
        basis_pnl = carry_basis_pnl(p.funding_idx, entry_ts_ms, exit_ts_ms)
        gross_pnl = fund_pnl + basis_pnl
        maker_cost, taker_cost = cost_model.carry_costs(ent_adv, hl_native_spot=coin in native_coins)
        w = 1.0 / float(max(1, max_concurrent))
        trades.append(
            SimulatedTrade(
                playbook_id=PLAYBOOK_FUNDING_CARRY,
                window_idx=window_idx,
                coin=coin,
                side="carry",
                signal_ts_ms=int(master_ts[sig_i]),
                entry_ts_ms=entry_ts_ms,
                exit_ts_ms=exit_ts_ms,
                entry_px=entry_px,
                exit_px=exit_px,
                exit_reason="window_end",
                weight=w,
                adv_14d_usd=ent_adv,
                gross_price_ret=basis_pnl,
                funding_pnl_ret=fund_pnl,
                funding_prints_used=fund_cnt,
                funding_missing=(fund_cnt == 0),
                gross_total_ret=gross_pnl,
                maker_cost_ret=maker_cost,
                taker_cost_ret=taker_cost,
                maker_net_ret=gross_pnl - maker_cost,
                taker_net_ret=gross_pnl - taker_cost,
                maker_stress2x_net_ret=gross_pnl - 2.0 * maker_cost,
                taker_stress2x_net_ret=gross_pnl - 2.0 * taker_cost,
                capital_efficiency=cap_eff,
                is_weekend_entry=is_weekend_momentum_window(entry_ts_ms),
                entry_idx=ent_i,
                exit_idx=exit_idx,
                exit_at_open=False,
            )
        )

    avg_u = float(np.mean(uni_counts)) if uni_counts else 0.0
    return trades, avg_u


def _run_oi_washout_window(
    window_idx: int,
    te_start: int,
    te_end: int,
    master_ts: np.ndarray,
    spacing_h: float,
    panels: Dict[str, _CoinPanel],
    *,
    min_daily_dollar_vlm: float,
    cost_model: BacktestCostModel,
    has_real_oi: bool,
    min_oi_drop_frac: float = -0.10,
    hold_days: float = HORIZON_HOURS[PLAYBOOK_OI_WASHOUT] / 24.0,
    reward_risk_mult: float = 2.0,
    max_concurrent: int = 4,
) -> Tuple[List[SimulatedTrade], float]:
    bars_per_day = max(0.1, 24.0 / max(spacing_h, 0.25))
    bar_ms = int(round(spacing_h * 3_600_000.0))
    lb_24h = max(2, int(round(bars_per_day)))
    hold_bars = max(1, int(round(hold_days * bars_per_day)))

    trades: List[SimulatedTrade] = []
    uni_counts: List[int] = []
    cooldown_until: Dict[str, int] = {}
    # Strictly enforce max_concurrent across ALL coins (prevents 5x-10x gross exposure on market-wide flushes!)
    active_exits: List[int] = []
    cap_conc = max(1, int(max_concurrent))

    for t in range(te_start, te_end - 1):
        if t < lb_24h + 2:
            continue
        entry_idx = t + 1
        active_exits = [ex for ex in active_exits if ex >= entry_idx]
        ts_now = min(int(master_ts[entry_idx]), int(master_ts[t]) + bar_ms)
        eligible_n = 0
        bar_candidates: List[Tuple[float, str, _CoinPanel, float, float, float]] = []

        for coin, p in panels.items():
            c_now = float(p.close[t])
            adv = float(p.adv_14d[t])
            if not (math.isfinite(c_now) and c_now > 0.0 and math.isfinite(adv) and adv >= float(min_daily_dollar_vlm)):
                continue
            eligible_n += 1
            if cooldown_until.get(coin, -1) > t:
                continue

            # 1. Funding reset <= 0 (causal trailing mean)
            f_apr = trailing_funding_apr(p.funding_idx, ts_now, lookback_hours=max(4.0, spacing_h))
            if f_apr is not None and f_apr > 0.0:
                continue

            # 2. OI washout check (real contract OI if available, else volume/wick proxy flagged SPECULATIVE)
            oi_drop = 0.0
            if has_real_oi:
                if p.oi_vals is None or not math.isfinite(p.oi_vals[t]) or p.oi_vals[t] <= 0.0:
                    continue
                oi_win = p.oi_vals[max(0, t - lb_24h) : t]
                oi_valid = oi_win[np.isfinite(oi_win) & (oi_win > 0.0)]
                if len(oi_valid) == 0:
                    continue
                oi_drop = (float(p.oi_vals[t]) - float(np.max(oi_valid))) / float(np.max(oi_valid))
                if oi_drop > float(min_oi_drop_frac):
                    continue

            # 3. Flush bar (previous 24h window excluding bar t) + volume/wick exhaustion + reclaim on bar t
            flush_lows = p.low[t - lb_24h : t]
            flush_highs = p.high[t - lb_24h : t]
            if not (np.all(np.isfinite(flush_lows)) and np.all(np.isfinite(flush_highs))):
                continue
            rel_idx = int(np.argmin(flush_lows))
            f_idx = (t - lb_24h) + rel_idx
            w_low = float(p.low[f_idx])
            w_high = float(p.high[f_idx])
            w_open = float(p.open[f_idx])
            w_close = float(p.close[f_idx])
            w_vol = float(p.volume[f_idx])
            recent_hi = float(np.max(p.high[t - lb_24h : t + 1]))
            if recent_hi <= 0.0 or (w_low - recent_hi) / recent_hi > -0.04:
                continue

            vol_base_slice = p.volume[max(0, f_idx - 20) : f_idx]
            vol_base = float(np.nanmean(vol_base_slice)) if len(vol_base_slice) >= 5 else 0.0
            vol_ratio = (w_vol / vol_base) if vol_base > 0.0 else 0.0
            bar_rng = max(w_high - w_low, 1e-12)
            wick_ratio = (min(w_open, w_close) - w_low) / bar_rng
            if vol_ratio < 2.0 or wick_ratio < 0.30:
                continue

            # Reclaim confirmation on bar t
            reclaim_lvl = w_low + 0.35 * bar_rng
            prev_c = float(p.close[t - 1])
            if not (math.isfinite(prev_c) and c_now > reclaim_lvl and c_now > prev_c):
                continue

            entry_o = float(p.open[entry_idx])
            if not math.isfinite(entry_o) or entry_o <= w_low:
                continue
            stop_px = w_low * 0.995
            stop_dist = (entry_o - stop_px) / entry_o
            if stop_dist <= 0.005 or stop_dist > 0.22:
                continue
            target_px = entry_o * (1.0 + reward_risk_mult * stop_dist)

            score = abs(oi_drop) * 5.0 + min(3.0, vol_ratio * 0.5) + max(0.0, -(f_apr or 0.0))
            bar_candidates.append((score, coin, p, adv, stop_px, target_px))

        uni_counts.append(eligible_n)
        slots = cap_conc - len(active_exits)
        if slots <= 0 or not bar_candidates:
            continue
        bar_candidates.sort(key=lambda x: (x[0], x[3]), reverse=True)
        for _, coin, p, adv, stop_px, target_px in bar_candidates[:slots]:
            tr = _simulate_held_trade(
                playbook_id=PLAYBOOK_OI_WASHOUT,
                window_idx=window_idx,
                panel=p,
                master_ts=master_ts,
                bar_ms=bar_ms,
                signal_idx=t,
                entry_idx=entry_idx,
                max_exit_idx=min(te_end - 1, entry_idx + hold_bars - 1),
                side="long",
                weight=1.0 / float(cap_conc),
                stop_px=stop_px,
                target_px=target_px,
                adv_14d_usd=adv,
                cost_model=cost_model,
                default_exit_reason="time_stop",
            )
            if tr is not None:
                trades.append(tr)
                eff_ex = tr.exit_idx if tr.exit_idx >= entry_idx else min(te_end - 1, entry_idx + hold_bars - 1)
                active_exits.append(eff_ex)
                cooldown_until[coin] = min(te_end, entry_idx + hold_bars)

    avg_u = float(np.mean(uni_counts)) if uni_counts else 0.0
    return trades, avg_u


def _run_neg_funding_squeeze_window(
    window_idx: int,
    te_start: int,
    te_end: int,
    master_ts: np.ndarray,
    spacing_h: float,
    panels: Dict[str, _CoinPanel],
    *,
    btc_coin: str,
    min_daily_dollar_vlm: float,
    cost_model: BacktestCostModel,
    has_real_oi: bool,
    max_funding_apr: float = -0.20,
    min_oi_rise_frac: float = 0.03,
    hold_days: float = HORIZON_HOURS[PLAYBOOK_NEG_FUNDING_SQUEEZE] / 24.0,
    atr_stop_mult: float = 2.0,
    reward_risk_mult: float = 2.2,
    max_concurrent: int = 4,
) -> Tuple[List[SimulatedTrade], float]:
    bars_per_day = max(0.1, 24.0 / max(spacing_h, 0.25))
    bar_ms = int(round(spacing_h * 3_600_000.0))
    lb_7d = max(2, int(round(7.0 * bars_per_day)))
    lb_oi = max(2, int(round(2.0 * bars_per_day)))
    hold_bars = max(1, int(round(hold_days * bars_per_day)))
    btc_panel = panels.get(canonical_coin_key(btc_coin))

    trades: List[SimulatedTrade] = []
    uni_counts: List[int] = []
    cooldown_until: Dict[str, int] = {}
    # Strictly enforce max_concurrent across ALL coins (gross portfolio weight <= 1.0)
    active_exits: List[int] = []
    cap_conc = max(1, int(max_concurrent))

    for t in range(te_start, te_end - 1):
        if t < lb_7d:
            continue
        entry_idx = t + 1
        active_exits = [ex for ex in active_exits if ex >= entry_idx]
        ts_now = min(int(master_ts[entry_idx]), int(master_ts[t]) + bar_ms)
        btc_r7: Optional[float] = None
        if (
            btc_panel is not None
            and math.isfinite(btc_panel.close[t])
            and math.isfinite(btc_panel.close[t - lb_7d])
            and btc_panel.close[t - lb_7d] > 0.0
        ):
            btc_r7 = (btc_panel.close[t] - btc_panel.close[t - lb_7d]) / btc_panel.close[t - lb_7d]

        eligible_n = 0
        bar_candidates: List[Tuple[float, str, _CoinPanel, float, float, float]] = []
        for coin, p in panels.items():
            c_now = float(p.close[t])
            adv = float(p.adv_14d[t])
            if not (math.isfinite(c_now) and c_now > 0.0 and math.isfinite(adv) and adv >= float(min_daily_dollar_vlm)):
                continue
            eligible_n += 1
            if cooldown_until.get(coin, -1) > t:
                continue

            e20 = float(p.ema_20[t])
            e50 = float(p.ema_50[t])
            atr = float(p.atr_14[t])
            if not (math.isfinite(e20) and math.isfinite(e50) and math.isfinite(atr) and atr > 0.0):
                continue
            if not (c_now > e20 and c_now > e50):
                continue

            # Positive RS vs BTC
            rs_val = 0.0
            if btc_r7 is not None and math.isfinite(p.close[t - lb_7d]) and p.close[t - lb_7d] > 0.0:
                r7 = (c_now - p.close[t - lb_7d]) / p.close[t - lb_7d]
                rs_val = r7 - btc_r7
                if rs_val <= 0.0:
                    continue

            # Deeply negative funding (<= -20% APR)
            f_apr = trailing_funding_apr(p.funding_idx, ts_now, lookback_hours=24.0)
            if f_apr is None or f_apr > float(max_funding_apr):
                continue

            # Rising OI confirmation when real OI exists
            oi_rise = 0.0
            if has_real_oi:
                if p.oi_vals is None or t < lb_oi:
                    continue
                oi_now = float(p.oi_vals[t])
                oi_prev = float(p.oi_vals[t - lb_oi])
                if not (math.isfinite(oi_now) and math.isfinite(oi_prev) and oi_prev > 0.0):
                    continue
                oi_rise = (oi_now - oi_prev) / oi_prev
                if oi_rise < float(min_oi_rise_frac):
                    continue

            entry_o = float(p.open[entry_idx])
            if not math.isfinite(entry_o) or entry_o <= 0.0:
                continue
            stop_dist = min(0.22, max(0.025, (atr_stop_mult * atr) / entry_o))
            stop_px = entry_o * (1.0 - stop_dist)
            target_px = entry_o * (1.0 + reward_risk_mult * stop_dist)

            score = abs(f_apr) * 2.0 + max(0.0, rs_val) * 3.0 + max(0.0, oi_rise) * 2.0
            bar_candidates.append((score, coin, p, adv, stop_px, target_px))

        uni_counts.append(eligible_n)
        slots = cap_conc - len(active_exits)
        if slots <= 0 or not bar_candidates:
            continue
        bar_candidates.sort(key=lambda x: (x[0], x[3]), reverse=True)
        for _, coin, p, adv, stop_px, target_px in bar_candidates[:slots]:
            tr = _simulate_held_trade(
                playbook_id=PLAYBOOK_NEG_FUNDING_SQUEEZE,
                window_idx=window_idx,
                panel=p,
                master_ts=master_ts,
                bar_ms=bar_ms,
                signal_idx=t,
                entry_idx=entry_idx,
                max_exit_idx=min(te_end - 1, entry_idx + hold_bars - 1),
                side="long",
                weight=1.0 / float(cap_conc),
                stop_px=stop_px,
                target_px=target_px,
                adv_14d_usd=adv,
                cost_model=cost_model,
                default_exit_reason="time_stop",
            )
            if tr is not None:
                trades.append(tr)
                eff_ex = tr.exit_idx if tr.exit_idx >= entry_idx else min(te_end - 1, entry_idx + hold_bars - 1)
                active_exits.append(eff_ex)
                cooldown_until[coin] = min(te_end, entry_idx + hold_bars)

    avg_u = float(np.mean(uni_counts)) if uni_counts else 0.0
    return trades, avg_u


LEAD_MIN_TSTAT: float = 1.645  # one-sided 5% on the daily OOS net return series

# ── Honest Validation Tier Assignment ─────────────────────────────────────

def assign_validation_tier(
    *,
    oos_windows: int,
    oos_passing_maker: int,
    net_sharpe_maker: float,
    avg_net_bps_maker: float,
    stress2x_sharpe_maker: float,
    avg_stress2x_bps_maker: float,
    max_drawdown_pct_maker: float,
    total_trades: int,
    oos_passing_stress2x_maker: Optional[int] = None,
    avg_net_bps_taker: Optional[float] = None,
    net_tstat_maker: Optional[float] = None,
    funding_missing_frac: float = 0.0,
    survivorship_caveat: bool = True,
    forward_paper_confirmed: bool = False,
    uses_proxy_only_oi: bool = False,
) -> Tuple[str, Tuple[str, ...], str]:
    """Assign honest validation tier (`VALIDATED` / `LEAD` / `SPECULATIVE` / `DEAD`).

    Hard honesty invariants:
      - Negative-EV or sub-50% OOS window pass rate -> `DEAD`.
      - Missing actual hourly funding history (`funding_missing_frac > 0.20`) -> capped at `SPECULATIVE`.
      - Proxy-only OI backtests without real OI history -> capped at `SPECULATIVE`.
      - Backtest-only runs on surviving HL universe (`survivorship_caveat=True` or
        `forward_paper_confirmed=False`) are permanently capped at `LEAD` (NEVER `VALIDATED`).
      - An edge that exists only if every resting order fills (`avg_net_bps_taker <= 0`) or whose daily
        OOS series has one-sided t < 1.645 cannot reach `LEAD`.
      - Strategies that fail the 2x cost stress test (overall OR <50% OOS windows) cannot reach `LEAD`.
    """
    caveats: List[str] = []
    if survivorship_caveat:
        caveats.append("SURVIVORSHIP_CAVEAT")
    if uses_proxy_only_oi:
        caveats.append("PROXY_ONLY_OI_NO_REAL_HISTORY")
    missing_funding = float(funding_missing_frac) > 0.20
    if missing_funding:
        caveats.append("MISSING_FUNDING_HISTORY")

    if oos_windows < 2 or total_trades < 5:
        caveats.append("INSUFFICIENT_OOS_SAMPLE")
        return (
            "SPECULATIVE",
            tuple(caveats),
            f"Insufficient OOS sample ({oos_windows} windows, {total_trades} trades) — SPECULATIVE",
        )

    pass_rate = float(oos_passing_maker) / float(oos_windows)
    stress2x_pass_rate = (
        float(oos_passing_stress2x_maker) / float(oos_windows)
        if oos_passing_stress2x_maker is not None
        else 1.0
    )

    # Honest DEAD verdict on negative-EV / inconsistent / ruinous strategies
    if (
        avg_net_bps_maker <= 0.0
        or net_sharpe_maker <= 0.0
        or pass_rate < 0.50
        or max_drawdown_pct_maker >= 60.0
    ):
        reasons: List[str] = []
        if avg_net_bps_maker <= 0.0:
            reasons.append(f"negative Maker net EV ({avg_net_bps_maker:+.1f} bps)")
        if net_sharpe_maker <= 0.0:
            reasons.append(f"non-positive Sharpe ({net_sharpe_maker:.2f})")
        if pass_rate < 0.50:
            reasons.append(f"failed majority OOS windows ({oos_passing_maker}/{oos_windows})")
        if max_drawdown_pct_maker >= 60.0:
            reasons.append(f"extreme drawdown ({max_drawdown_pct_maker:.1f}%)")
        return (
            "DEAD",
            tuple(caveats),
            "DEAD: " + "; ".join(reasons),
        )

    # Backtests missing actual hourly funding accrual cannot be promoted to LEAD / VALIDATED
    if missing_funding:
        return (
            "SPECULATIVE",
            tuple(caveats),
            f"Capped at SPECULATIVE (missing hourly funding history on {funding_missing_frac * 100.0:.0f}% of trades; "
            f"{oos_passing_maker}/{oos_windows} OOS, Maker Sharpe {net_sharpe_maker:.2f})",
        )

    # Proxy-only OI playbooks without real OI history are strictly capped at SPECULATIVE
    if uses_proxy_only_oi:
        return (
            "SPECULATIVE",
            tuple(caveats),
            f"Capped at SPECULATIVE (real OI history absent; proxy-only backtest, "
            f"{oos_passing_maker}/{oos_windows} OOS, Maker Sharpe {net_sharpe_maker:.2f})",
        )

    taker_ok = avg_net_bps_taker is None or float(avg_net_bps_taker) > 0.0
    significant = net_tstat_maker is None or float(net_tstat_maker) >= LEAD_MIN_TSTAT

    meets_strong_bar = (
        taker_ok
        and significant
        and oos_windows >= 3
        and pass_rate >= 0.65
        and net_sharpe_maker >= 0.75
        and avg_net_bps_maker > 0.0
        and avg_stress2x_bps_maker > 0.0
        and stress2x_sharpe_maker >= 0.25
        and stress2x_pass_rate >= 0.50
        and max_drawdown_pct_maker < 35.0
    )

    if meets_strong_bar:
        if survivorship_caveat or not forward_paper_confirmed:
            return (
                "LEAD",
                tuple(caveats),
                f"LEAD ({oos_passing_maker}/{oos_windows} OOS, Maker Sharpe {net_sharpe_maker:.2f}, "
                f"2x stress Sharpe {stress2x_sharpe_maker:.2f}) — capped at LEAD by SURVIVORSHIP_CAVEAT "
                "until forward paper validation confirms edge",
            )
        return (
            "VALIDATED",
            tuple(caveats),
            f"VALIDATED ({oos_passing_maker}/{oos_windows} OOS, Maker Sharpe {net_sharpe_maker:.2f}, "
            "confirmed via forward paper ledger)",
        )

    # Positive Maker EV but fails 2x stress or strong OOS consistency bar -> SPECULATIVE
    weak_reasons: List[str] = []
    if not taker_ok:
        caveats.append("MAKER_ONLY_EDGE")
        weak_reasons.append(f"no edge after taker costs ({float(avg_net_bps_taker or 0.0):+.1f} bps)")
    if not significant:
        caveats.append("NOT_SIGNIFICANT")
        weak_reasons.append(f"t = {float(net_tstat_maker or 0.0):.2f} < {LEAD_MIN_TSTAT:.2f} on daily OOS returns")
    if avg_stress2x_bps_maker <= 0.0 or stress2x_sharpe_maker < 0.25 or stress2x_pass_rate < 0.50:
        caveats.append("FAILS_2X_COST_STRESS")
        weak_reasons.append(
            f"weak 2x cost stress ({avg_stress2x_bps_maker:+.1f} bps / Sharpe {stress2x_sharpe_maker:.2f})"
        )
    if net_sharpe_maker < 0.75:
        weak_reasons.append(f"modest Maker Sharpe ({net_sharpe_maker:.2f} < 0.75)")
    if oos_windows < 3 or pass_rate < 0.65:
        weak_reasons.append(f"limited OOS consistency ({oos_passing_maker}/{oos_windows})")
    if max_drawdown_pct_maker >= 35.0:
        weak_reasons.append(f"elevated max DD ({max_drawdown_pct_maker:.1f}%)")
    return (
        "SPECULATIVE",
        tuple(caveats),
        "SPECULATIVE: positive Maker EV but " + "; ".join(weak_reasons),
    )


# ── Main Walk-Forward Backtester Entrypoints ──────────────────────────────

def backtest_playbook(
    playbook_id: str,
    candles_by_coin: Mapping[str, pd.DataFrame],
    funding_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    *,
    oi_by_coin: Optional[Mapping[str, Any]] = None,
    btc_coin: str = "BTC",
    train_days: int = 30,
    test_days: int = 20,
    embargo_days: int = 3,
    step_days: Optional[int] = None,
    min_daily_dollar_vlm: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    cost_model: Optional[BacktestCostModel] = None,
    survivorship_caveat: bool = True,
    forward_paper_confirmed: bool = False,
    playbook_kwargs: Optional[Dict[str, Any]] = None,
) -> WalkForwardReport:
    """Run a strict zero-lookahead walk-forward OOS backtest for one Option B playbook."""
    pid = str(playbook_id or "").strip().lower()
    if pid not in SUPPORTED_PLAYBOOKS:
        raise ValueError(
            f"Unsupported playbook_id {playbook_id!r}; expected one of {sorted(SUPPORTED_PLAYBOOKS)}"
        )
    if step_days is not None and int(step_days) < int(test_days):
        raise ValueError(
            f"step_days ({step_days}) must be >= test_days ({test_days}) to prevent overlapping OOS windows"
        )

    costs = cost_model if cost_model is not None else BacktestCostModel()
    extra = dict(playbook_kwargs or {})

    master_ts, spacing_h, panels, has_real_oi = _build_aligned_panel(
        candles_by_coin, funding_by_coin, oi_by_coin
    )
    horizon_lbl = f"{int(round(spacing_h))}h" if spacing_h < 20.0 else "1d"
    oi_dependent = pid in (PLAYBOOK_OI_WASHOUT, PLAYBOOK_NEG_FUNDING_SQUEEZE)
    uses_proxy_only_oi = oi_dependent and (not has_real_oi)

    if len(master_ts) < 10 or not panels:
        status, caveats, notes = assign_validation_tier(
            oos_windows=0,
            oos_passing_maker=0,
            net_sharpe_maker=0.0,
            avg_net_bps_maker=0.0,
            stress2x_sharpe_maker=0.0,
            avg_stress2x_bps_maker=0.0,
            max_drawdown_pct_maker=0.0,
            total_trades=0,
            oos_passing_stress2x_maker=0,
            funding_missing_frac=0.0,
            survivorship_caveat=survivorship_caveat,
            forward_paper_confirmed=forward_paper_confirmed,
            uses_proxy_only_oi=uses_proxy_only_oi,
        )
        return WalkForwardReport(
            strategy_id=pid,
            horizon=horizon_lbl,
            universe_size=0,
            total_coins_supplied=len(candles_by_coin),
            oos_windows=0,
            oos_passing_maker=0,
            oos_passing_taker=0,
            oos_passing_stress2x_maker=0,
            total_trades=0,
            gross_sharpe=0.0,
            net_sharpe_maker=0.0,
            net_sharpe_taker=0.0,
            stress2x_sharpe_maker=0.0,
            stress2x_sharpe_taker=0.0,
            max_drawdown_pct_maker=0.0,
            max_drawdown_pct_taker=0.0,
            win_rate_maker=0.0,
            win_rate_taker=0.0,
            avg_gross_bps=0.0,
            avg_funding_bps=0.0,
            avg_net_bps_maker=0.0,
            avg_net_bps_taker=0.0,
            avg_stress2x_bps_maker=0.0,
            avg_stress2x_bps_taker=0.0,
            status=status,
            survivorship_caveat=survivorship_caveat,
            uses_proxy_only_oi=uses_proxy_only_oi,
            caveats=caveats,
            notes=notes,
            windows=(),
            trades=(),
            weekend_vs_weekday={},
            avg_gross_price_bps=0.0,
            funding_missing_frac=0.0,
        )

    bars_per_day = max(0.1, 24.0 / max(spacing_h, 0.25))
    bar_ms_panel = int(round(spacing_h * 3_600_000.0))
    tr_bars = max(5, int(round(train_days * bars_per_day)))
    te_bars = max(5, int(round(test_days * bars_per_day)))
    emb_bars = max(1, int(round(embargo_days * bars_per_day)))
    st_bars = max(1, int(round(step_days * bars_per_day))) if step_days is not None else te_bars

    win_slices = generate_walk_forward_windows(
        len(master_ts),
        train_bars=tr_bars,
        test_bars=te_bars,
        embargo_bars=emb_bars,
        step_bars=st_bars,
    )

    window_results: List[WalkForwardWindowResult] = []
    all_trades: List[SimulatedTrade] = []
    oos_ts_chunks: List[np.ndarray] = []

    for w_idx, (tr_s, tr_e, te_s, te_e) in enumerate(win_slices):
        if pid == PLAYBOOK_XSECT_MOMENTUM:
            w_trades, avg_u = _run_xsect_momentum_window(
                w_idx,
                te_s,
                te_e,
                master_ts,
                spacing_h,
                panels,
                btc_coin=btc_coin,
                min_daily_dollar_vlm=min_daily_dollar_vlm,
                cost_model=costs,
                **extra,
            )
        elif pid == PLAYBOOK_FUNDING_CARRY:
            w_trades, avg_u = _run_funding_carry_window(
                w_idx,
                te_s,
                te_e,
                master_ts,
                spacing_h,
                panels,
                min_daily_dollar_vlm=min_daily_dollar_vlm,
                cost_model=costs,
                **extra,
            )
        elif pid == PLAYBOOK_OI_WASHOUT:
            w_trades, avg_u = _run_oi_washout_window(
                w_idx,
                te_s,
                te_e,
                master_ts,
                spacing_h,
                panels,
                min_daily_dollar_vlm=min_daily_dollar_vlm,
                cost_model=costs,
                has_real_oi=has_real_oi,
                **extra,
            )
        else:
            w_trades, avg_u = _run_neg_funding_squeeze_window(
                w_idx,
                te_s,
                te_e,
                master_ts,
                spacing_h,
                panels,
                btc_coin=btc_coin,
                min_daily_dollar_vlm=min_daily_dollar_vlm,
                cost_model=costs,
                has_real_oi=has_real_oi,
                **extra,
            )

        w_ts = master_ts[te_s:te_e]
        oos_ts_chunks.append(w_ts)
        all_trades.extend(w_trades)

        cal = _calendar_portfolio_metrics(
            w_trades,
            w_ts,
            spacing_h,
            panels=panels,
            master_ts=master_ts,
            bar_ms=bar_ms_panel,
        )
        n_tr = len(w_trades)
        if n_tr > 0:
            w_win_m = float(sum(1 for x in w_trades if x.maker_net_ret > 0.0)) / float(n_tr)
            w_avg_g = float(np.mean([x.gross_total_ret * 10_000.0 for x in w_trades]))
            w_avg_f = float(np.mean([x.funding_pnl_ret * 10_000.0 for x in w_trades]))
            w_avg_m = float(np.mean([x.maker_net_ret * 10_000.0 for x in w_trades]))
            w_avg_t = float(np.mean([x.taker_net_ret * 10_000.0 for x in w_trades]))
            w_avg_m2 = float(np.mean([x.maker_stress2x_net_ret * 10_000.0 for x in w_trades]))
            w_avg_t2 = float(np.mean([x.taker_stress2x_net_ret * 10_000.0 for x in w_trades]))
        else:
            w_win_m = w_avg_g = w_avg_f = w_avg_m = w_avg_t = w_avg_m2 = w_avg_t2 = 0.0

        window_results.append(
            WalkForwardWindowResult(
                window_idx=w_idx,
                train_start_ms=int(master_ts[tr_s]),
                train_end_ms=int(master_ts[tr_e - 1]),
                test_start_ms=int(master_ts[te_s]),
                test_end_ms=int(master_ts[te_e - 1]),
                embargo_bars=emb_bars,
                n_trades=n_tr,
                avg_universe_size=avg_u,
                gross_return_pct=cal["gross_return_pct"],
                maker_net_return_pct=cal["maker_net_return_pct"],
                taker_net_return_pct=cal["taker_net_return_pct"],
                maker_stress2x_return_pct=cal["maker_stress2x_return_pct"],
                taker_stress2x_return_pct=cal["taker_stress2x_return_pct"],
                gross_sharpe=cal["gross_sharpe"],
                maker_net_sharpe=cal["maker_net_sharpe"],
                taker_net_sharpe=cal["taker_net_sharpe"],
                maker_stress2x_sharpe=cal["maker_stress2x_sharpe"],
                taker_stress2x_sharpe=cal["taker_stress2x_sharpe"],
                maker_max_drawdown_pct=cal["maker_max_drawdown_pct"],
                taker_max_drawdown_pct=cal["taker_max_drawdown_pct"],
                maker_win_rate=w_win_m,
                avg_gross_bps=w_avg_g,
                avg_funding_bps=w_avg_f,
                avg_maker_net_bps=w_avg_m,
                avg_taker_net_bps=w_avg_t,
                avg_maker_stress2x_bps=w_avg_m2,
                avg_taker_stress2x_bps=w_avg_t2,
                passing_maker=(n_tr > 0 and cal["maker_net_return_pct"] > 0.0 and cal["maker_net_sharpe"] > 0.0),
                passing_taker=(n_tr > 0 and cal["taker_net_return_pct"] > 0.0 and cal["taker_net_sharpe"] > 0.0),
                passing_stress2x_maker=(
                    n_tr > 0 and cal["maker_stress2x_return_pct"] > 0.0 and cal["maker_stress2x_sharpe"] > 0.0
                ),
            )
        )

    # Aggregate full OOS calendar timeline metrics (true bar-by-bar mark-to-market!)
    if oos_ts_chunks:
        oos_all_ts = np.unique(np.concatenate(oos_ts_chunks))
        agg = _calendar_portfolio_metrics(
            all_trades,
            oos_all_ts,
            spacing_h,
            panels=panels,
            master_ts=master_ts,
            bar_ms=bar_ms_panel,
        )
    else:
        agg = _calendar_portfolio_metrics([], np.array([], dtype=np.int64), spacing_h)

    tot_tr = len(all_trades)
    if tot_tr > 0:
        win_m = float(sum(1 for x in all_trades if x.maker_net_ret > 0.0)) / float(tot_tr)
        win_t = float(sum(1 for x in all_trades if x.taker_net_ret > 0.0)) / float(tot_tr)
        avg_gp_bps = float(np.mean([x.gross_price_ret * 10_000.0 for x in all_trades]))
        avg_g_bps = float(np.mean([x.gross_total_ret * 10_000.0 for x in all_trades]))
        avg_f_bps = float(np.mean([x.funding_pnl_ret * 10_000.0 for x in all_trades]))
        avg_m_bps = float(np.mean([x.maker_net_ret * 10_000.0 for x in all_trades]))
        avg_t_bps = float(np.mean([x.taker_net_ret * 10_000.0 for x in all_trades]))
        avg_m2_bps = float(np.mean([x.maker_stress2x_net_ret * 10_000.0 for x in all_trades]))
        avg_t2_bps = float(np.mean([x.taker_stress2x_net_ret * 10_000.0 for x in all_trades]))
        funding_missing_frac = float(sum(1 for x in all_trades if x.funding_missing)) / float(tot_tr)
    else:
        win_m = win_t = avg_gp_bps = avg_g_bps = avg_f_bps = avg_m_bps = avg_t_bps = avg_m2_bps = avg_t2_bps = 0.0
        funding_missing_frac = 0.0

    # Trades opened on the same bar share one market move, so the edge SE clusters by entry bar
    by_entry: Dict[int, List[float]] = {}
    for x in all_trades:
        by_entry.setdefault(x.entry_ts_ms, []).append(x.gross_price_ret * 10_000.0)
    entry_means = np.array([float(np.mean(v)) for v in by_entry.values()], dtype=float)
    se_gp_bps: Optional[float] = (
        float(entry_means.std(ddof=1)) / math.sqrt(len(entry_means)) if len(entry_means) >= 5 else None
    )
    oos_days = int(agg["n_days"])
    t_scale = math.sqrt(oos_days / DAYS_PER_YEAR) if oos_days > 0 else 0.0
    tstat_m = agg["maker_net_sharpe"] * t_scale
    tstat_t = agg["taker_net_sharpe"] * t_scale

    # Weekend (Fri 21:00 -> Sun 21:00 UTC) vs Weekday OOS split
    wknd_tr = [x for x in all_trades if x.is_weekend_entry]
    wkdy_tr = [x for x in all_trades if not x.is_weekend_entry]
    weekend_split: Dict[str, Any] = {
        "weekend_trades": len(wknd_tr),
        "weekend_avg_maker_net_bps": float(np.mean([x.maker_net_ret * 10_000.0 for x in wknd_tr])) if wknd_tr else None,
        "weekday_trades": len(wkdy_tr),
        "weekday_avg_maker_net_bps": float(np.mean([x.maker_net_ret * 10_000.0 for x in wkdy_tr])) if wkdy_tr else None,
    }

    oos_w = len(window_results)
    oos_pass_m = sum(1 for w in window_results if w.passing_maker)
    oos_pass_t = sum(1 for w in window_results if w.passing_taker)
    oos_pass_m2 = sum(1 for w in window_results if w.passing_stress2x_maker)
    uni_sz = int(round(float(np.median([w.avg_universe_size for w in window_results])))) if window_results else 0

    status, caveats, notes = assign_validation_tier(
        oos_windows=oos_w,
        oos_passing_maker=oos_pass_m,
        net_sharpe_maker=agg["maker_net_sharpe"],
        avg_net_bps_maker=avg_m_bps,
        stress2x_sharpe_maker=agg["maker_stress2x_sharpe"],
        avg_stress2x_bps_maker=avg_m2_bps,
        max_drawdown_pct_maker=agg["maker_max_drawdown_pct"],
        total_trades=tot_tr,
        oos_passing_stress2x_maker=oos_pass_m2,
        avg_net_bps_taker=avg_t_bps,
        net_tstat_maker=tstat_m,
        funding_missing_frac=funding_missing_frac,
        survivorship_caveat=survivorship_caveat,
        forward_paper_confirmed=forward_paper_confirmed,
        uses_proxy_only_oi=uses_proxy_only_oi,
    )

    return WalkForwardReport(
        strategy_id=pid,
        horizon=horizon_lbl,
        universe_size=uni_sz,
        total_coins_supplied=len(candles_by_coin),
        oos_windows=oos_w,
        oos_passing_maker=oos_pass_m,
        oos_passing_taker=oos_pass_t,
        oos_passing_stress2x_maker=oos_pass_m2,
        total_trades=tot_tr,
        gross_sharpe=agg["gross_sharpe"],
        net_sharpe_maker=agg["maker_net_sharpe"],
        net_sharpe_taker=agg["taker_net_sharpe"],
        stress2x_sharpe_maker=agg["maker_stress2x_sharpe"],
        stress2x_sharpe_taker=agg["taker_stress2x_sharpe"],
        max_drawdown_pct_maker=agg["maker_max_drawdown_pct"],
        max_drawdown_pct_taker=agg["taker_max_drawdown_pct"],
        win_rate_maker=win_m,
        win_rate_taker=win_t,
        avg_gross_bps=avg_g_bps,
        avg_funding_bps=avg_f_bps,
        avg_net_bps_maker=avg_m_bps,
        avg_net_bps_taker=avg_t_bps,
        avg_stress2x_bps_maker=avg_m2_bps,
        avg_stress2x_bps_taker=avg_t2_bps,
        status=status,
        survivorship_caveat=survivorship_caveat,
        uses_proxy_only_oi=uses_proxy_only_oi,
        caveats=caveats,
        notes=notes,
        windows=tuple(window_results),
        trades=tuple(all_trades),
        weekend_vs_weekday=weekend_split,
        avg_gross_price_bps=avg_gp_bps,
        funding_missing_frac=funding_missing_frac,
        se_gross_price_bps=se_gp_bps,
        net_tstat_maker=tstat_m,
        net_tstat_taker=tstat_t,
        oos_days=oos_days,
    )


def persist_validation_report(
    report: WalkForwardReport,
    *,
    db_path: str = DEFAULT_MARKET_DB_PATH,
    run_ts: Optional[int] = None,
) -> int:
    """Persist a `WalkForwardReport` into `validation_scoreboard` in SQLite."""
    details = {
        "total_coins_supplied": report.total_coins_supplied,
        "total_trades": report.total_trades,
        "oos_passing_maker": report.oos_passing_maker,
        "oos_passing_taker": report.oos_passing_taker,
        "oos_passing_stress2x_maker": report.oos_passing_stress2x_maker,
        "net_sharpe_maker": report.net_sharpe_maker,
        "net_sharpe_taker": report.net_sharpe_taker,
        "stress2x_sharpe_maker": report.stress2x_sharpe_maker,
        "stress2x_sharpe_taker": report.stress2x_sharpe_taker,
        "max_drawdown_pct_maker": report.max_drawdown_pct_maker,
        "max_drawdown_pct_taker": report.max_drawdown_pct_taker,
        "win_rate_maker": report.win_rate_maker,
        "win_rate_taker": report.win_rate_taker,
        "avg_gross_price_bps": report.avg_gross_price_bps,
        "se_gross_price_bps": report.se_gross_price_bps,
        "net_tstat_maker": report.net_tstat_maker,
        "net_tstat_taker": report.net_tstat_taker,
        "oos_days": report.oos_days,
        "avg_gross_bps": report.avg_gross_bps,
        "avg_funding_bps": report.avg_funding_bps,
        "avg_net_bps_maker": report.avg_net_bps_maker,
        "avg_net_bps_taker": report.avg_net_bps_taker,
        "avg_stress2x_bps_maker": report.avg_stress2x_bps_maker,
        "avg_stress2x_bps_taker": report.avg_stress2x_bps_taker,
        "funding_missing_frac": report.funding_missing_frac,
        "survivorship_caveat": report.survivorship_caveat,
        "uses_proxy_only_oi": report.uses_proxy_only_oi,
        "caveats": list(report.caveats),
        "weekend_vs_weekday": report.weekend_vs_weekday,
        "window_returns": [[w.test_start_ms, w.maker_net_return_pct] for w in report.windows],
    }
    return record_validation_result(
        report.strategy_id,
        universe_size=report.universe_size,
        horizon=report.horizon,
        oos_windows=report.oos_windows,
        oos_passing=report.oos_passing_maker,
        status=report.status,
        net_sharpe=report.net_sharpe_maker,
        gross_sharpe=report.gross_sharpe,
        max_drawdown_pct=report.max_drawdown_pct_maker,
        win_rate=report.win_rate_maker,
        avg_net_bps=report.avg_net_bps_maker,
        notes=report.notes,
        details=details,
        run_ts=int(run_ts if run_ts is not None else time.time()),
        db_path=db_path,
    )


def backtest_all_playbooks(
    candles_by_coin: Mapping[str, pd.DataFrame],
    funding_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    *,
    oi_by_coin: Optional[Mapping[str, Any]] = None,
    btc_coin: str = "BTC",
    train_days: int = 30,
    test_days: int = 20,
    embargo_days: int = 3,
    min_daily_dollar_vlm: float = DEFAULT_SCANNER_MIN_DAY_VLM_USD,
    cost_model: Optional[BacktestCostModel] = None,
    hl_spot_coins: Optional[Iterable[str]] = None,
    persist_db_path: Optional[str] = None,
) -> Dict[str, WalkForwardReport]:
    """Run walk-forward OOS validation for all 4 Option B playbooks and optionally persist."""
    reports: Dict[str, WalkForwardReport] = {}
    native = set(hl_spot_coins or ())
    for pid in (
        PLAYBOOK_XSECT_MOMENTUM,
        PLAYBOOK_FUNDING_CARRY,
        PLAYBOOK_OI_WASHOUT,
        PLAYBOOK_NEG_FUNDING_SQUEEZE,
    ):
        rep = backtest_playbook(
            pid,
            candles_by_coin,
            funding_by_coin,
            oi_by_coin=oi_by_coin,
            btc_coin=btc_coin,
            train_days=train_days,
            test_days=test_days,
            embargo_days=embargo_days,
            min_daily_dollar_vlm=min_daily_dollar_vlm,
            cost_model=cost_model,
            playbook_kwargs={"hl_spot_coins": native} if pid == PLAYBOOK_FUNDING_CARRY else None,
        )
        reports[pid] = rep
        if persist_db_path is not None:
            persist_validation_report(rep, db_path=persist_db_path)
    return reports


def load_scoreboard_summary(
    *,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> List[Dict[str, Any]]:
    """Read latest persisted walk-forward validation scoreboard rows from SQLite."""
    return latest_validation_scoreboard(db_path=db_path)


__all__ = [
    "BacktestCostModel",
    "SUPPORTED_PLAYBOOKS",
    "SimulatedTrade",
    "WalkForwardReport",
    "WalkForwardWindowResult",
    "accrue_funding_between",
    "LEAD_MIN_TSTAT",
    "assign_validation_tier",
    "carry_basis_pnl",
    "backtest_all_playbooks",
    "backtest_playbook",
    "compute_causal_adv_14d",
    "generate_walk_forward_windows",
    "load_scoreboard_summary",
    "persist_validation_report",
    "trailing_funding_apr",
]
