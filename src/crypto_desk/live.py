"""Live desk engine shared by the web cockpit, TUI, CLI and alerts.

One `refresh()` reads the market, runs the playbooks, advances the paper books and returns an
immutable snapshot. Every feed reports its own health; a feed that fails keeps its last value only
until it is too old to trust, and is then treated as unavailable.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.crypto_desk import feeds as feeds_mod
from src.crypto_desk import intermarket as im
from src.crypto_desk import liq_map as liq_map_mod
from src.crypto_desk import paper_book as pb
from src.crypto_desk import pred_bridge as bridge
from src.crypto_desk.decision import btc_correlation
from src.crypto_desk.db import (
    DEFAULT_MARKET_DB_PATH,
    insert_book_snapshots,
    insert_l2_depth_snapshots,
    load_funding_history,
    load_l2_depth_snapshots,
    load_oi_snapshots,
    load_oracle_marks,
    load_perp_candles,
)
from src.crypto_desk.orderbook import analyze_order_book, choose_macro_sig_figs, l2_depth_snapshot_row
from src.crypto_desk.evidence import DEFAULT_EVIDENCE_PATH, desk_scoreboard
from src.crypto_desk.features import (
    FUNDING_WINDOW_DAYS,
    MIN_FUNDING_PRINTS,
    SQUEEZE_MIN_OI_CHANGE,
    MicroFeatures,
    book_features,
    book_row,
    build_features,
    oi_change,
)
from src.crypto_desk.hyperliquid import (
    HyperliquidClient,
    L2BookSnapshot,
    PerpAssetContext,
    PredictedFundingQuote,
    SpotAssetContext,
    match_spot_for_perp,
    spot_px_for_perp,
    sync_oi_snapshots_from_ctxs,
    sync_predicted_fundings,
)
from src.crypto_desk.paper_book import DEFAULT_PAPER_DB_PATH
from src.crypto_desk.pricing import FeeSchedule, HOURS_PER_YEAR, max_safe_leverage, realized_vol_annualized
from src.crypto_desk.profile import CryptoProfile, DEFAULT_CRYPTO_PROFILE_PATH, load_crypto_profile
from src.crypto_desk.scanners import (
    CarryOpportunity,
    DEFAULT_MIN_CARRY_FUNDING_APR,
    DeskScanBundle,
    LeverageShout,
    PLAYBOOK_FUNDING_CARRY,
    PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_COMPRESSION,
    PLAYBOOK_OI_WASHOUT,
    PLAYBOOK_PERSISTENT_CARRY,
    PLAYBOOK_XSECT_MOMENTUM,
    _build_leverage_shout,
    _extract_oi_series,
    carry_triggered,
    compute_atr,
    drop_incomplete_bars,
    load_validation_tiers,
    run_all_playbooks,
    select_scanner_universe,
)
from src.crypto_desk.staging import (
    BookState,
    CarryTicket,
    LeverageTicket,
    SIGNAL_TTL_MS,
    build_carry_ticket,
    build_leverage_ticket,
)
from src.crypto_desk import coin_call as cc
from src.crypto_desk import research_gate
from src.crypto_desk.odds_study import download_daily
from src.crypto_desk import trade_lab as tl
from src.crypto_desk.high_risk import HighRiskBet, build_bet, find_bets
from src.crypto_desk.sync import DAY_MS, sync_candles, sync_funding
from src.crypto_desk.vehicle import CryptoVehicleComparison, compare_perp_vs_option, select_deribit_option_for_view
from src.crypto_desk.wallet import WalletSnapshot, read_wallet

PLAYBOOK_LABELS: Dict[str, str] = {
    PLAYBOOK_XSECT_MOMENTUM: "Momentum",
    PLAYBOOK_FUNDING_CARRY: "Funding carry",
    PLAYBOOK_OI_WASHOUT: "Washout reversal",
    PLAYBOOK_NEG_FUNDING_SQUEEZE: "Short squeeze",
    PLAYBOOK_OI_COMPRESSION: "OI-compression squeeze",
    PLAYBOOK_PERSISTENT_CARRY: "Persistent carry",
    "manual": "Manual idea",
    "coin_call": "Coin call",
}
PLAYBOOK_ORDER: Tuple[str, ...] = (
    PLAYBOOK_XSECT_MOMENTUM, PLAYBOOK_FUNDING_CARRY, PLAYBOOK_OI_WASHOUT, PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_COMPRESSION, PLAYBOOK_PERSISTENT_CARRY,
)
CARRY_PLAYBOOKS: Tuple[str, ...] = (PLAYBOOK_FUNDING_CARRY, PLAYBOOK_PERSISTENT_CARRY)
MIN_REFRESH_SEC: float = 20.0
MACRO_MAX_AGE_SEC: float = 3600.0
SHADOW_ADVANCE_SEC: float = 1800.0       # shadow positions are marked less often to save request budget
OI_RECORD_SEC: float = 1800.0
OI_RECORD_MIN_USD: float = 1_000_000.0
UNIVERSE_LIMIT: int = 60
LIQ_SWEEP_TTL_SEC: float = 1800.0        # a liquidation map is re-read after 30 minutes
LIQ_ACCOUNTS_TTL_SEC: int = 86_400       # the leaderboard sample is re-picked daily
LIQ_SAVED_MAX_AGE_SEC: int = 86_400      # after a restart the last saved read is shown, with its age, for up to a day
SWEEP_WATCHLIST: Tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE")
SWEEP_15M_LOOKBACK_DAYS: float = 1.5
SIDES_FRESH_MS = 5 * 60 * 1000          # Evaluate reuses a Levels read this young instead of making another
LEVELS_15M_LOOKBACK_DAYS: float = 8.0   # 7 full days of 1h swings for equal_1h lines + warm cache for 15M chart
INTRADAY_ODDS_LOOKBACK_DAYS: float = 30.0
# 15m history for the suggested plans' intraday lines (previous week + 7 days of 1h swings)
SUGGEST_15M_DAYS: float = 15.0
# Levels chart intervals fetched on demand: (lookback days, bars shown, refresh seconds)
CHART_INTERVALS: Dict[str, Tuple[float, int, int]] = {"15m": (5.0, 480, 60), "5m": (2.0, 576, 30)}
DAILY_LOOKBACK_DAYS: int = 260
HOURLY_LOOKBACK_DAYS: float = 3.0
# Thirty days of hourly funding costs about 90 weight a coin, so it is read only where a signal could need it: coins
# whose open interest is near the squeeze trigger, coins paying carry, and a few more each scan until all are cached.
NEAR_SQUEEZE_OI_CHANGE: float = 0.8 * SQUEEZE_MIN_OI_CHANGE
HYDRATE_PER_SCAN: int = 3
Ticket = Union[LeverageTicket, CarryTicket]


class DeskError(RuntimeError):
    """A desk request that cannot be served; the message is safe to show to the user."""


@dataclass
class DeskFeeds:
    """Injectable data sources (production defaults call the real public APIs)."""

    client: HyperliquidClient
    macro: Callable[[], List[bridge.PredMarketContract]]
    crypto_contracts: Callable[[], List[bridge.PredMarketContract]]
    deribit_chain: Callable[[str], pd.DataFrame]
    oi_history: Callable[[str], Dict[str, Any]]
    kraken: Callable[[], Dict[str, Dict[str, Any]]]
    context: Callable[[], Dict[str, Any]]
    usdc_chain: Callable[[str], pd.DataFrame] = lambda coin: pd.DataFrame()

    @classmethod
    def production(cls, db_path: str = DEFAULT_MARKET_DB_PATH) -> "DeskFeeds":
        def macro() -> List[bridge.PredMarketContract]:
            kalshi = bridge.fetch_kalshi_markets(list(bridge.KALSHI_MACRO_SERIES), category="macro")
            return [*kalshi, *bridge.fetch_polymarket_markets(category="macro")]

        def crypto() -> List[bridge.PredMarketContract]:
            kalshi = bridge.fetch_kalshi_markets(list(bridge.KALSHI_CRYPTO_SERIES), category="crypto")
            return [*kalshi, *bridge.fetch_polymarket_markets(category="crypto")]

        def context() -> Dict[str, Any]:
            return {
                "dvol_btc": feeds_mod.get_deribit_dvol("BTC", db_path=db_path),
                "dvol_eth": feeds_mod.get_deribit_dvol("ETH", db_path=db_path),
                "fear_greed": feeds_mod.get_fear_and_greed(db_path=db_path),
                "stablecoins": feeds_mod.get_stablecoin_liquidity(),
            }

        return cls(
            client=HyperliquidClient(),
            macro=macro,
            crypto_contracts=crypto,
            deribit_chain=feeds_mod.get_deribit_chain_snapshot,
            oi_history=lambda coin: feeds_mod.get_historical_oi(coin, days=7, db_path=db_path),
            kraken=lambda: feeds_mod.get_kraken_futures_tickers(db_path=db_path),
            context=context,
            usdc_chain=feeds_mod.get_deribit_usdc_chain,
        )


@dataclass(frozen=True)
class PipeStatus:
    name: str
    status: str               # ok / stale / error / off
    detail: str
    age_sec: Optional[float]


@dataclass(frozen=True)
class DeskSnapshot:
    asof_ms: int
    status: str               # LIVE / DEGRADED
    profile: CryptoProfile
    assets: Dict[str, PerpAssetContext]
    spots: Tuple[SpotAssetContext, ...]
    universe: Tuple[str, ...]
    bundle: DeskScanBundle
    macro: bridge.MacroCatalystAssessment
    divergence: Optional[bridge.DivergenceScanReport]
    vehicles: Tuple[CryptoVehicleComparison, ...]
    context: Dict[str, Any]
    wallet: WalletSnapshot
    book_state: BookState
    paper_rows: Tuple[Dict[str, Any], ...]
    paper_summary: Dict[str, Any]
    paper_events: Tuple[Dict[str, Any], ...]
    shadow: Dict[str, Any]
    scoreboard: Tuple[Dict[str, Any], ...]
    pipes: Tuple[PipeStatus, ...]
    events_note: str = ""
    high_risk: Dict[str, List[HighRiskBet]] = field(default_factory=dict)
    high_risk_rows: Tuple[Dict[str, Any], ...] = ()
    high_risk_summary: Dict[str, Any] = field(default_factory=dict)
    high_risk_daily: Dict[str, pd.DataFrame] = field(default_factory=dict)
    btc_correlation: Dict[str, Optional[float]] = field(default_factory=dict)
    books: Dict[str, L2BookSnapshot] = field(default_factory=dict)
    closed_research: Dict[str, str] = field(default_factory=dict)      # playbook -> its closed study


# ── Small pure helpers ────────────────────────────────────────────────────

def overlay_mark(df: pd.DataFrame, mark_px: float, now_ms: int, bar_ms: int = DAY_MS) -> pd.DataFrame:
    """Bring the bar still forming up to the live mark so a cached candle cannot lag the price.

    A gap of more than one bar is left as it is: the missing bars are not invented.
    """
    if df.empty or mark_px <= 0.0:
        return df
    out = df.copy()
    cur_open = int(now_ms) - int(now_ms) % bar_ms
    last_open = int(out["open_time_ms"].iloc[-1])
    if last_open == cur_open:
        i = out.index[-1]
        out.loc[i, "close"] = mark_px
        out.loc[i, "high"] = max(float(out.loc[i, "high"]), mark_px)
        out.loc[i, "low"] = min(float(out.loc[i, "low"]), mark_px)
    elif last_open == cur_open - bar_ms:
        row = {c: math.nan for c in out.columns}
        row.update(open_time_ms=cur_open, open=mark_px, high=mark_px, low=mark_px, close=mark_px, volume=0.0)
        out.loc[pd.Timestamp(cur_open, unit="ms", tz="UTC")] = pd.Series(row)
        out["open_time_ms"] = out["open_time_ms"].astype("int64")
    return out


def _bars_payload(df: Optional[pd.DataFrame], limit: int) -> List[Dict[str, float]]:
    """The last `limit` candles for a chart, as {t: open time in UTC seconds, o, h, l, c, v}, oldest first.

    A candle with any missing or non-finite price is left out, so the chart shows a gap; nothing is filled. `v` is the
    volume in coins and is there only when the source gave a positive number.
    """
    if df is None or df.empty or limit <= 0:
        return []
    out: List[Dict[str, float]] = []
    vols = df["volume"].tolist() if "volume" in df.columns else [None] * len(df)
    for t, o, h, low, c, v in zip(df["open_time_ms"], df["open"], df["high"], df["low"], df["close"], vols):
        vals = (float(o), float(h), float(low), float(c))
        if all(math.isfinite(x) for x in vals):
            bar = {"t": int(t) // 1000, "o": vals[0], "h": vals[1], "l": vals[2], "c": vals[3]}
            vol = float(v) if v is not None else math.nan
            if math.isfinite(vol) and vol > 0:
                bar["v"] = vol
            out.append(bar)
    return out[-limit:]


def range_ahead(paths: Any, price: float) -> List[Dict[str, float]]:
    """Where the Odds model ends each of the next days: half the time (50) and 4 times in 5 (80), as prices.

    The same simulated paths as the touch chances on the Levels screen and the same quantiles as the Odds screen.
    """
    if paths is None or not (math.isfinite(price) and price > 0):
        return []
    out: List[Dict[str, float]] = []
    for i in range(int(paths.close.shape[1])):
        q10, q25, q75, q90 = (float(x) for x in np.quantile(paths.close[:, i], (0.10, 0.25, 0.75, 0.90)))
        if not all(math.isfinite(x) for x in (q10, q25, q75, q90)):
            return []
        out.append({"days": i + 1, "lo80": price * math.exp(q10), "lo50": price * math.exp(q25),
                    "hi50": price * math.exp(q75), "hi80": price * math.exp(q90)})
    return out


def leverage_curve(asset: PerpAssetContext, *, buffer: float, notional_usd: float = 10_000.0) -> List[Dict[str, float]]:
    """Highest leverage that keeps liquidation `buffer` stops away, for a range of stop distances."""
    out: List[Dict[str, float]] = []
    for pct in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
        row: Dict[str, float] = {"stop_pct": float(pct)}
        for side in ("long", "short"):
            row[side] = max(0.0, max_safe_leverage(
                pct / 100.0, side, liq_buffer=buffer, notional_usd=notional_usd, margin_table=asset.margin_table,
                max_leverage=asset.max_leverage,
            ))
        out.append(row)
    return out


class _Cached:
    """Last good value of a slow feed, with a refresh interval and a maximum usable age."""

    def __init__(self, name: str, ttl_sec: float, max_age_sec: float) -> None:
        self.name, self.ttl_sec, self.max_age_sec = name, ttl_sec, max_age_sec
        self.value: Any = None
        self.fetched_at: Optional[float] = None
        self.error: str = ""

    def get(self, fetch: Callable[[], Any], now: float, *, force: bool = False) -> Any:
        fresh = self.fetched_at is not None and now - self.fetched_at < self.ttl_sec
        if force or not fresh:
            try:
                got = fetch()
                if got is None or (isinstance(got, (list, dict)) and not got):
                    raise ValueError("feed returned no data")
                self.value, self.fetched_at, self.error = got, now, ""
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"[:160]
        if self.fetched_at is None or now - self.fetched_at > self.max_age_sec:
            self.value = None
        return self.value

    def status(self, now: float) -> PipeStatus:
        age = None if self.fetched_at is None else now - self.fetched_at
        if self.value is None:
            return PipeStatus(self.name, "error", self.error or "no data", age)
        if self.error:
            return PipeStatus(self.name, "stale", self.error, age)
        return PipeStatus(self.name, "ok", "", age)


# ── Engine ────────────────────────────────────────────────────────────────

def _sweep_note() -> str:
    from src.crypto_desk import report_cards as rc

    card = rc.lookup("setup:sweep_reclaim")
    return f"Intraday Sweep & Reclaim: {card['grade']}. {card['sentence']} Context only; risk capped at 0.5%, paper only."


class CryptoDesk:
    def __init__(
        self,
        feeds: Optional[DeskFeeds] = None,
        *,
        market_db: str = DEFAULT_MARKET_DB_PATH,
        paper_db: str = DEFAULT_PAPER_DB_PATH,
        profile_path: str = DEFAULT_CRYPTO_PROFILE_PATH,
        clock: Callable[[], float] = time.time,
        record_shadow: bool = True,
        evidence_path: Optional[str] = DEFAULT_EVIDENCE_PATH,
        crowding_db: Optional[str] = None,
        closed_research: Callable[[], Dict[str, str]] = research_gate.closed_playbooks,
    ) -> None:
        self.closed_research = closed_research
        self.feeds = feeds if feeds is not None else DeskFeeds.production(market_db)
        self.market_db, self.paper_db, self.profile_path = market_db, paper_db, profile_path
        self.clock = clock
        self.record_shadow = record_shadow
        self.evidence_path = evidence_path
        self.crowding_db = crowding_db
        self.odds_history_fetch: Callable[[str, int, int], pd.DataFrame] = download_daily
        self._lock = threading.RLock()          # held for a whole market scan (20 to 30 s): never take it to answer a page
        self._last: Optional[DeskSnapshot] = None
        self._tickets: Dict[str, Ticket] = {}
        self._last_oi_record = 0.0
        self._last_prediction_record = 0.0
        self._last_shadow_advance = 0.0
        self._caches: Dict[str, _Cached] = {
            "macro": _Cached("macro odds", 600.0, MACRO_MAX_AGE_SEC),
            "bridge": _Cached("prediction bridge", 600.0, 3600.0),
            "context": _Cached("vol and sentiment", 900.0, 6 * 3600.0),
            "kraken": _Cached("Kraken funding", 300.0, 1800.0),
            "predicted": _Cached("predicted funding", 120.0, 600.0),
            "spots": _Cached("HL spot", 120.0, 600.0),
        }
        self._call_chain: Dict[str, _Cached] = {}
        self._chain: Dict[str, _Cached] = {
            c: _Cached(f"Deribit {c}", 600.0, 1800.0) for c in ("BTC", "ETH")
        }
        self._oi: Dict[str, _Cached] = {}
        # Levels: Hyperliquid liquidation map, read in the background (src/crypto_desk/liq_map.py)
        self.liq_leaderboard_fetch: Callable[[], List[Dict[str, Any]]] = liq_map_mod.fetch_leaderboard
        self.liq_hlp_vault_fetch: Optional[Callable[[], Any]] = None
        self.liq_run_async: Callable[[Callable[[], None]], None] = (
            lambda fn: threading.Thread(target=fn, daemon=True, name="liq-map").start())
        self._liq_lock = threading.Lock()
        self._liq_sweep: Optional[liq_map_mod.Sweep] = None
        self._liq_saved = False          # the held read was loaded from disk, not read by this desk
        self._liq_saved_checked = False
        self._liq_state: Dict[str, Any] = {"status": "idle", "progress": [0, 0], "error": ""}
        self._last_levels_screen: Dict[str, Dict[str, Any]] = {}
        self._screen_lock = threading.Lock()
        self._replay_gym: Optional[Any] = None

    def _get_replay_gym(self) -> Any:
        if self._replay_gym is None:
            from pathlib import Path as _Path
            from src.crypto_desk.replay_gym import CryptoReplayGym, DEFAULT_REPLAY_DB

            if self.paper_db == DEFAULT_PAPER_DB_PATH:
                rdb = DEFAULT_REPLAY_DB
            else:
                rdb = str(_Path(self.paper_db).with_name("crypto_replay.db"))
            self._replay_gym = CryptoReplayGym(db_path=rdb)
        return self._replay_gym

    def replay_new(
        self,
        *,
        interval: str = "1h",
        coin: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        return dict(self._get_replay_gym().new_session(
            interval=interval, coin=coin, profile=self.profile(), seed=seed,
        ))

    def replay_commit(
        self,
        session_id: str,
        *,
        action: str,
        entry: Optional[float] = None,
        stop: Optional[float] = None,
        target: Optional[float] = None,
        hold_bars: Optional[int] = None,
        order_mode: str = "maker_alo",
    ) -> Dict[str, Any]:
        return dict(self._get_replay_gym().commit(
            session_id,
            action=action,
            entry=entry,
            stop=stop,
            target=target,
            hold_bars=hold_bars,
            order_mode=order_mode,
        ))

    def replay_step(self, session_id: str, *, steps: int = 1) -> Dict[str, Any]:
        return dict(self._get_replay_gym().step(session_id, steps=steps))

    def replay_stats(self, *, limit: int = 50) -> Dict[str, Any]:
        return dict(self._get_replay_gym().stats(limit=limit))

    def execution_coach(self) -> Dict[str, Any]:
        """Maker ALO fill-rate vs missed-fill audit for the desk paper book & plan journal."""
        from src.execution_coach import build_crypto_maker_audit

        return build_crypto_maker_audit(crypto_paper_db=self.paper_db)

    @property
    def last(self) -> Optional[DeskSnapshot]:
        return self._last

    def profile(self) -> CryptoProfile:
        return load_crypto_profile(self.profile_path)

    # ── Market history ────────────────────────────────────────────────────

    def _candles(self, coin: str, interval: str, lookback_days: float, refresh_sec: int, now_ms: int) -> pd.DataFrame:
        sync_candles(
            self.feeds.client, coin, interval, lookback_days=lookback_days, now_ms=now_ms, refresh_sec=refresh_sec,
            db_path=self.market_db,
        )
        return load_perp_candles(
            coin, interval, start_ms=int(now_ms - lookback_days * DAY_MS), db_path=self.market_db
        )

    def _funding(self, coin: str, days: float, now_ms: int) -> pd.DataFrame:
        # Funding prints hourly: ask only up to the last print that has certainly been published
        end = (now_ms - 120_000) // 3_600_000 * 3_600_000 + 60_000
        start = int(now_ms - days * DAY_MS)
        sync_funding(self.feeds.client, coin, start, end, db_path=self.market_db)
        return load_funding_history(coin, start_ms=start, end_ms=now_ms, db_path=self.market_db)

    def _oi_for(self, coin: str, now: float) -> Optional[Dict[str, Any]]:
        cache = self._oi.setdefault(coin, _Cached(f"OI {coin}", 3600.0, 12 * 3600.0))

        def fetch() -> Optional[Dict[str, Any]]:
            got = self.feeds.oi_history(coin)
            df = got.get("df")
            return got if isinstance(df, pd.DataFrame) and not df.empty else None

        value = cache.get(fetch, now)
        return value if isinstance(value, dict) else None

    def _microstructure_history(
        self,
        universe: Sequence[PerpAssetContext],
        predicted: Mapping[str, Mapping[str, PredictedFundingQuote]],
        oi_series: Mapping[str, Tuple[Optional[pd.Series], str, bool, str]],
        failed: List[str],
        now_ms: int,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """30 days of hourly funding and recent hourly candles, for the coins that could need them."""
        funding: Dict[str, pd.DataFrame] = {}
        hourly: Dict[str, pd.DataFrame] = {}
        spare = HYDRATE_PER_SCAN
        for a in universe:
            chg = oi_change(oi_series[a.coin][0], asof_ms=now_ms)
            near = chg is not None and chg >= NEAR_SQUEEZE_OI_CHANGE
            pred = (predicted.get(a.coin) or {}).get("HlPerp")
            carry = max(a.funding_apr_simple, pred.apr_simple if pred is not None else -math.inf) >= DEFAULT_MIN_CARRY_FUNDING_APR
            cached = load_funding_history(
                a.coin, start_ms=now_ms - FUNDING_WINDOW_DAYS * DAY_MS, end_ms=now_ms, db_path=self.market_db
            )
            backfill = len(cached) < MIN_FUNDING_PRINTS and spare > 0
            funding[a.coin] = cached
            if near or carry or backfill:
                spare -= int(not (near or carry))
                try:
                    funding[a.coin] = self._funding(a.coin, float(FUNDING_WINDOW_DAYS), now_ms)
                except Exception:
                    failed.append(f"{a.coin} funding")
            if near:
                try:
                    hourly[a.coin] = self._candles(a.coin, "1h", HOURLY_LOOKBACK_DAYS, 600, now_ms)
                except Exception:
                    failed.append(f"{a.coin} 1h")
        return funding, hourly

    def _book(self, coin: str) -> Optional[L2BookSnapshot]:
        try:
            book = self.feeds.client.get_l2_book(coin)
            # Top-20 levels of a tight book span only a few bps; widen the view before calling it thin
            if book.bids and book.asks and book.mid_px:
                span = (book.bids[0][0] - book.bids[-1][0]) / book.mid_px * 10_000.0
                if len(book.bids) >= 20 and span < 15.0:
                    wide = self.feeds.client.get_l2_book(coin, n_sig_figs=4)
                    if wide.bids and wide.asks:
                        return _merge_books(book, wide)
            return book
        except Exception:
            return None

    def fetch_dual_books(self, coin: str) -> Tuple[Optional[L2BookSnapshot], Optional[L2BookSnapshot]]:
        """Fetch fine top-of-book (`nSigFigs=None`) plus macro aggregated book (~±2%..±10% around spot).

        Gracefully degrades to `(fine, None)` or `(None, None)` when offline or if the macro query fails.
        """
        try:
            fine = self.feeds.client.get_l2_book(coin)
        except Exception:
            return None, None
        if not fine.bids or not fine.asks or not fine.mid_px:
            return fine, None

        mid = float(fine.mid_px)
        macro: Optional[L2BookSnapshot] = None
        try:
            n_sf = choose_macro_sig_figs(mid)
            cand = self.feeds.client.get_l2_book(coin, n_sig_figs=n_sf)
            if cand.bids and cand.asks:
                span_b = (mid - cand.bids[-1][0]) / mid
                span_a = (cand.asks[-1][0] - mid) / mid
                # If 20 levels at nSigFigs=3 still span <1.8%, step down once to nSigFigs=2 for wider macro view
                if min(span_b, span_a) < 0.018 and len(cand.bids) >= 20 and n_sf > 2:
                    try:
                        wider = self.feeds.client.get_l2_book(coin, n_sig_figs=2)
                        if wider.bids and wider.asks:
                            cand = wider
                    except Exception:
                        pass
                macro = cand
        except Exception:
            macro = None
        return fine, macro

    # ── Refresh ───────────────────────────────────────────────────────────

    def refresh(self, *, force: bool = False) -> DeskSnapshot:
        """Return a current snapshot, reusing the last one if it is only seconds old."""
        with self._lock:
            now = self.clock()
            if not force and self._last is not None and now - self._last.asof_ms / 1000.0 < MIN_REFRESH_SEC:
                return self._last
            self._last = self._build(now)
            return self._last

    def _build(self, now: float) -> DeskSnapshot:
        now_ms = int(now * 1000)
        profile = self.profile()
        client = self.feeds.client
        pipes: List[PipeStatus] = []
        try:
            assets, _ = client.get_meta_and_asset_ctxs()
        except Exception as exc:
            raise DeskError(f"Hyperliquid market data is unavailable: {exc}") from exc
        if not assets:
            raise DeskError("Hyperliquid returned no markets.")
        pipes.append(PipeStatus("Hyperliquid perps", "ok", f"{len(assets)} markets", 0.0))
        if now - self._last_oi_record >= OI_RECORD_SEC:
            liquid = [a for a in assets.values() if a.open_interest_usd >= OI_RECORD_MIN_USD]
            sync_oi_snapshots_from_ctxs(liquid, ts_ms=now_ms, db_path=self.market_db)
            self._last_oi_record = now

        spots: List[SpotAssetContext] = []
        try:
            spots = client.get_spot_meta_and_asset_ctxs()
            pipes.append(PipeStatus("Hyperliquid spot", "ok", f"{len(spots)} pairs", 0.0))
        except Exception as exc:
            pipes.append(PipeStatus("Hyperliquid spot", "error", str(exc)[:160], None))
        predicted: Dict[str, Dict[str, PredictedFundingQuote]] = {}
        try:
            predicted = client.get_predicted_fundings()
            if now - self._last_prediction_record >= OI_RECORD_SEC:
                sync_predicted_fundings(predicted, ts_ms=now_ms, db_path=self.market_db)
                self._last_prediction_record = now
            pipes.append(PipeStatus("predicted funding", "ok", f"{len(predicted)} coins", 0.0))
        except Exception as exc:
            pipes.append(PipeStatus("predicted funding", "error", str(exc)[:160], None))

        universe = select_scanner_universe(
            assets, min_day_vlm_usd=profile.min_24h_volume_usd, min_oi_usd=profile.min_oi_usd, limit=UNIVERSE_LIMIT
        )
        coins = [a.coin for a in universe]
        daily: Dict[str, pd.DataFrame] = {}
        intraday: Dict[str, pd.DataFrame] = {}
        failed: List[str] = []
        for coin in dict.fromkeys([*coins, "BTC", "ETH"]):
            if coin not in assets:
                continue
            try:
                df = self._candles(coin, "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms)
                daily[coin] = overlay_mark(df, assets[coin].mark_px, now_ms)
            except Exception:
                failed.append(coin)
        for a in universe:
            if a.funding_hourly <= 0.0:          # the washout playbook requires reset funding
                try:
                    intraday[a.coin] = self._candles(a.coin, "4h", 30, 900, now_ms)
                except Exception:
                    failed.append(f"{a.coin} 4h")
        pipes.append(
            PipeStatus("candles", "stale" if failed else "ok",
                       f"missing {', '.join(failed[:6])}" if failed else f"{len(daily)} coins", 0.0)
        )

        oi: Dict[str, Dict[str, Any]] = {}
        for coin in coins:
            got = self._oi_for(coin, now)
            if got is not None:
                oi[coin] = got
        pipes.append(PipeStatus("open interest", "ok" if oi else "error", f"{len(oi)}/{len(coins)} coins", 0.0))
        oi_series = {c: _extract_oi_series(oi.get(c), daily.get(c)) for c in coins}
        funding_hist, hourly = self._microstructure_history(universe, predicted, oi_series, failed, now_ms)

        macro_contracts = self._caches["macro"].get(self.feeds.macro, now) or []
        macro = bridge.assess_macro_catalyst_throttle(macro_contracts, now_ms=now_ms)
        kraken = self._caches["kraken"].get(self.feeds.kraken, now) or {}
        context = self._caches["context"].get(self.feeds.context, now) or {}
        scoreboard = desk_scoreboard(db_path=self.market_db, registry_path=self.evidence_path)
        tiers = load_validation_tiers(rows=scoreboard)
        fees = FeeSchedule.for_profile(profile)
        atr = {c: compute_atr(drop_incomplete_bars(daily.get(c), now_ms), 14) for c in coins}

        def features(books: Mapping[str, L2BookSnapshot]) -> Dict[str, MicroFeatures]:
            return {
                a.coin: build_features(
                    a, asof_ms=now_ms, funding_df=funding_hist.get(a.coin), predicted=predicted.get(a.coin),
                    oi_series=oi_series[a.coin][0], oi_source=oi_series[a.coin][1], oi_is_proxy=oi_series[a.coin][2],
                    hourly=hourly.get(a.coin), atr_daily=atr[a.coin], book=books.get(a.coin),
                    target_notional_usd=profile.default_staged_notional_usd, fees=fees,
                )
                for a in universe
            }

        def scan(
            books: Optional[Mapping[str, L2BookSnapshot]], spot_books: Optional[Mapping[str, L2BookSnapshot]]
        ) -> DeskScanBundle:
            return run_all_playbooks(
                assets=assets, spot_contexts=spots, candles_by_coin=daily, intraday_candles_by_coin=intraday,
                predicted_fundings=predicted, funding_history_by_coin=funding_hist, oi_history_by_coin=oi,
                kraken_tickers=kraken, l2_books=books, spot_l2_books=spot_books, macro_assessment=macro,
                profile=profile, validation_tiers=tiers, asof_ms=now_ms, universe_limit=UNIVERSE_LIMIT,
                features_by_coin=features(books or {}),
            )

        first = scan(None, None)
        books: Dict[str, L2BookSnapshot] = {}
        spot_books: Dict[str, L2BookSnapshot] = {}
        wanted = dict.fromkeys([*(s.coin for s in first.directional), *(o.coin for o in first.carry)])
        for coin in wanted:
            got_book = self._book(coin)
            if got_book is not None:
                books[coin] = got_book
        for o in {c.coin: c for c in first.carry}.values():
            sp = match_spot_for_perp(o.coin, spots, perp_px=assets[o.coin].mark_px)
            if sp is not None:
                got_book = self._book(sp.pair_name)
                if got_book is not None:
                    spot_books[sp.pair_name] = got_book
        bundle = scan(books, spot_books) if books else first
        insert_book_snapshots(
            [book_row(c, now_ms, f.book) for c, f in bundle.features.items() if f.book is not None], db_path=self.market_db
        )
        if books:
            depth_rows = []
            for _c, b_snap in books.items():
                row = l2_depth_snapshot_row(analyze_order_book(b_snap, asof_ms=now_ms), ts_ms=now_ms)
                if row is not None:
                    depth_rows.append(row)
            if depth_rows:
                try:
                    insert_l2_depth_snapshots(depth_rows, db_path=self.market_db)
                except Exception:
                    pass

        divergence, vehicles = self._bridge_and_vehicles(assets, daily, context, macro, profile, now, now_ms)

        events = self._advance_paper(now_ms, pipes)
        marks = {c: a.mark_px for c, a in assets.items()}
        spot_marks = self._spot_marks(assets, spots)
        rows = tuple(pb.mark_positions(marks, spot_marks=spot_marks, db_path=self.paper_db))
        state = pb.book_state(profile, marks=marks, now_ms=now_ms, spot_marks=spot_marks, db_path=self.paper_db)
        if self.record_shadow:
            self._log_shadow(bundle, assets, spots, books, profile, now_ms)
            self._log_calls(now_ms)
        try:
            wallet = read_wallet(profile, client, assets=assets, now_ms=now_ms)
        except Exception as exc:
            wallet = WalletSnapshot(status="ERROR", note=str(exc)[:160], asof_ms=now_ms)
        pipes.append(PipeStatus(
            "wallet", {"LIVE": "ok", "NOT_CONFIGURED": "off"}.get(wallet.status, "error"), wallet.note, 0.0
        ))
        # "predicted" and "spots" serve the single-coin pages; this refresh fetched both feeds itself and listed them above.
        pipes.extend(c.status(now) for k, c in self._caches.items() if k not in ("predicted", "spots"))
        pipes.extend(c.status(now) for c in self._chain.values())
        degraded = any(p.status == "error" for p in pipes)
        return DeskSnapshot(
            asof_ms=now_ms,
            status="DEGRADED" if degraded else "LIVE",
            profile=profile,
            assets=assets,
            spots=tuple(spots),
            universe=tuple(coins),
            bundle=bundle,
            macro=macro,
            divergence=divergence,
            vehicles=vehicles,
            context=context,
            wallet=wallet,
            book_state=state,
            paper_rows=rows,
            paper_summary=pb.summarize(profile, db_path=self.paper_db),
            paper_events=tuple(events),
            shadow=pb.shadow_progress(db_path=self.paper_db),
            scoreboard=tuple(scoreboard),
            high_risk=find_bets(
                assets, {c: daily[c] for c in coins if c in daily}, now_ms=now_ms, fees=FeeSchedule.for_profile(profile),
                max_leverage=profile.max_leverage_cap,
            ),
            high_risk_rows=tuple(pb.mark_positions(marks, book=pb.BOOK_HIGH_RISK, db_path=self.paper_db)),
            high_risk_summary=pb.high_risk_summary(db_path=self.paper_db),
            high_risk_daily={c: daily[c] for c in coins if c in daily},
            btc_correlation={
                c: btc_correlation(daily.get(c), daily.get("BTC"), asof_ms=now_ms) for c in {s.coin for s in bundle.directional}
            },
            books=books,
            pipes=tuple(pipes),
            closed_research=self.closed_research(),
        )

    def _bridge_and_vehicles(
        self,
        assets: Mapping[str, PerpAssetContext],
        daily: Mapping[str, pd.DataFrame],
        context: Mapping[str, Any],
        macro: bridge.MacroCatalystAssessment,
        profile: CryptoProfile,
        now: float,
        now_ms: int,
    ) -> Tuple[Optional[bridge.DivergenceScanReport], Tuple[CryptoVehicleComparison, ...]]:
        surfaces: Dict[str, bridge.DeribitSurface] = {}
        vehicles: List[CryptoVehicleComparison] = []
        for ccy, cache in self._chain.items():
            def fetch(currency: str = ccy) -> Optional[pd.DataFrame]:
                df = self.feeds.deribit_chain(currency)
                return None if df is None or df.empty else df

            chain = cache.get(fetch, now)
            asset = assets.get(ccy)
            if chain is None or asset is None:
                continue
            try:
                surfaces[ccy] = bridge.build_deribit_surface(chain, currency=ccy, now_ms=now_ms, spot_px=asset.oracle_px)
            except Exception as exc:
                cache.error = f"surface: {exc}"[:160]
            full_days = drop_incomplete_bars(daily.get(ccy), now_ms)
            closes = full_days["close"].astype(float).tolist() if not full_days.empty else []
            rv = realized_vol_annualized(closes, window=20)
            dvol = (context.get(f"dvol_{ccy.lower()}") or {}).get("current_dvol")
            for direction in ("long", "short"):
                try:
                    opt = select_deribit_option_for_view(chain, direction)
                    if opt is None:
                        continue
                    vehicles.append(compare_perp_vs_option(
                        coin=ccy, option_type=opt["option_type"], spot_px=asset.mark_px, strike_px=opt["strike_px"],
                        dte_days=opt["dte_days"], option_iv=opt["option_iv"], hourly_funding_rate=asset.funding_hourly,
                        rv_annual=rv, dvol_annual=dvol, forward_px=opt["forward_px"],
                        option_premium_usd=opt["option_premium_usd"], option_delta=opt["option_delta"],
                        risk_budget_usd=profile.bankroll_usd * profile.risk_per_trade_pct / 100.0, hold_hours=120.0,
                        margin_table=asset.margin_table, asset_max_leverage=asset.max_leverage,
                        fee_schedule=FeeSchedule.for_profile(profile), order_mode=profile.default_order_mode,
                        liq_buffer=profile.liq_safety_buffer, binary_catalyst_risk=macro.binary_catalyst_risk,
                        oracle_px=asset.oracle_px,
                    ))
                except Exception as exc:
                    cache.error = f"vehicle: {exc}"[:160]

        def build() -> Optional[bridge.DivergenceScanReport]:
            if not surfaces:
                return None
            contracts = self.feeds.crypto_contracts()
            return bridge.scan_pred_vs_deribit(contracts, surfaces, now_ms=now_ms) if contracts else None

        report = self._caches["bridge"].get(build, now)
        return report, tuple(vehicles)

    # ── Paper books ───────────────────────────────────────────────────────

    def _advance_paper(self, now_ms: int, pipes: List[PipeStatus]) -> List[Dict[str, Any]]:
        due_shadow = now_ms / 1000.0 - self._last_shadow_advance >= SHADOW_ADVANCE_SEC
        live = pb.live_coins(book=None if due_shadow else pb.BOOK_DESK, db_path=self.paper_db)
        if not due_shadow:
            for c, t in pb.live_coins(book=pb.BOOK_HIGH_RISK, db_path=self.paper_db).items():
                live[c] = min(t, live.get(c, t))
        if due_shadow:
            self._last_shadow_advance = now_ms / 1000.0
        candles: Dict[str, pd.DataFrame] = {}
        funding: Dict[str, pd.DataFrame] = {}
        oracle: Dict[str, pd.DataFrame] = {}
        missing: List[str] = []
        for coin, since_ms in live.items():
            try:
                days = max(0.25, (now_ms - since_ms) / DAY_MS + 0.1)
                interval = "15m" if days < 45 else "1h"
                start = int(now_ms - days * DAY_MS)
                rows = self.feeds.client.get_candle_snapshot(coin, interval, start, now_ms)
                candles[coin] = pd.DataFrame(rows)[["open_time_ms", "open", "high", "low", "close"]]
                funding[coin] = self._funding(coin, max(2.0, days), now_ms)
                oracle[coin] = load_oracle_marks(coin, start_ms=start, end_ms=now_ms, db_path=self.market_db)
            except Exception:
                missing.append(coin)
        detail = f"no marks for {', '.join(missing)}" if missing else f"{len(live)} live positions"
        pipes.append(PipeStatus("paper book", "stale" if missing else "ok", detail, 0.0))
        return pb.process_book(candles, funding, now_ms=now_ms, oracle_by_coin=oracle, db_path=self.paper_db)

    @staticmethod
    def _spot_marks(
        assets: Mapping[str, PerpAssetContext], spots: Sequence[SpotAssetContext]
    ) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for coin, a in assets.items():
            sp = match_spot_for_perp(coin, spots, perp_px=a.mark_px)
            if sp is not None:
                out[coin] = float(sp.mid_px if sp.mid_px else sp.mark_px)
        return out

    def _log_shadow(
        self,
        bundle: DeskScanBundle,
        assets: Mapping[str, PerpAssetContext],
        spots: Sequence[SpotAssetContext],
        books: Mapping[str, L2BookSnapshot],
        profile: CryptoProfile,
        now_ms: int,
    ) -> None:
        """Log every signal in the forward sample with an empty book, so nothing depends on discretion."""
        empty = BookState(equity_usd=profile.bankroll_usd)
        fees = FeeSchedule.for_profile(profile)
        for s in bundle.directional:
            t = build_leverage_ticket(
                s, assets[s.coin], profile, book_state=empty, now_ms=now_ms, l2_book=books.get(s.coin), fee_schedule=fees
            )
            pb.open_shadow(t, now_ms=now_ms, fee_schedule=fees, db_path=self.paper_db)
        for o in bundle.carry:
            if o.auto_exit_triggered or (o.playbook_id == PLAYBOOK_PERSISTENT_CARRY and not carry_triggered(o)):
                continue
            a = assets[o.coin]
            c = build_carry_ticket(
                o, a, match_spot_for_perp(o.coin, spots, perp_px=a.mark_px), profile, book_state=empty, now_ms=now_ms,
                fee_schedule=fees,
            )
            pb.open_shadow(c, now_ms=now_ms, fee_schedule=fees, db_path=self.paper_db)

    # ── Tickets ───────────────────────────────────────────────────────────

    def _fresh_asset(self, coin: str) -> PerpAssetContext:
        try:
            assets, _ = self.feeds.client.get_meta_and_asset_ctxs()
        except Exception as exc:
            raise DeskError(f"No live price for {coin}: {exc}") from exc
        if coin not in assets:
            raise DeskError(f"{coin} is not an active Hyperliquid perp.")
        return assets[coin]

    def _book_state(self, profile: CryptoProfile, now_ms: int) -> BookState:
        snap = self._last
        marks = {c: a.mark_px for c, a in snap.assets.items()} if snap is not None else {}
        spot_marks = self._spot_marks(snap.assets, snap.spots) if snap is not None else {}
        return pb.book_state(profile, marks=marks, now_ms=now_ms, spot_marks=spot_marks, db_path=self.paper_db)

    def _remember(self, ticket: Ticket) -> Ticket:
        self._tickets[ticket.ticket_id] = ticket
        while len(self._tickets) > 200:
            self._tickets.pop(next(iter(self._tickets)))
        return ticket

    def find_shout(self, playbook_id: str, coin: str, side: Optional[str] = None) -> LeverageShout:
        snap = self._last
        if snap is None:
            raise DeskError("Scan the market first.")
        for s in snap.bundle.directional:
            if s.playbook_id == playbook_id and s.coin == coin and (side is None or s.side == side):
                return s
        raise DeskError(f"No current {PLAYBOOK_LABELS.get(playbook_id, playbook_id)} signal for {coin}.")

    def stage(
        self,
        playbook_id: str,
        coin: str,
        *,
        side: Optional[str] = None,
        risk_pct: Optional[float] = None,
        leverage: Optional[float] = None,
        order_mode: Optional[str] = None,
    ) -> Ticket:
        """Build a ticket for a current signal at live prices.

        Reads only the immutable last snapshot, so it never waits for a scan in progress.
        """
        now_ms = int(self.clock() * 1000)
        profile = self.profile()
        if playbook_id in CARRY_PLAYBOOKS:
            snap = self._last
            opp: Optional[CarryOpportunity] = next(
                (o for o in snap.bundle.carry if o.coin == coin and o.playbook_id == playbook_id), None
            ) if snap is not None else None
            if snap is None or opp is None:
                raise DeskError(f"No current {PLAYBOOK_LABELS[playbook_id].lower()} signal for {coin}.")
            asset = self._fresh_asset(coin)
            spot = match_spot_for_perp(coin, snap.spots, perp_px=asset.mark_px)
            return self._remember(self._research_gated(build_carry_ticket(
                opp, asset, spot, profile, book_state=self._book_state(profile, now_ms), now_ms=now_ms
            )))
        shout = self.find_shout(playbook_id, coin, side)
        return self._remember(self._research_gated(build_leverage_ticket(
            shout, self._fresh_asset(coin), profile, book_state=self._book_state(profile, now_ms), now_ms=now_ms,
            l2_book=self._book(coin), risk_pct=risk_pct, leverage=leverage, order_mode=order_mode,
        )))

    def _research_gated(self, ticket: Any) -> Any:
        """The ticket can still be read, but not opened, when its playbook's test is closed. The shadow book, which
        builds its own tickets, is not affected."""
        if ticket.playbook_id not in self.closed_research():
            return ticket
        gate = research_gate.GATE
        return dataclasses.replace(
            ticket, gates=(gate, *ticket.gates), hard_gates=(gate, *ticket.hard_gates), stageable=False,
        )

    def stage_manual(
        self,
        coin: str,
        side: str,
        *,
        stop_px: float,
        target_px: Optional[float] = None,
        hold_hours: float = 72.0,
        risk_pct: Optional[float] = None,
        leverage: Optional[float] = None,
        order_mode: Optional[str] = None,
    ) -> LeverageTicket:
        """Size and gate the user's own idea. It carries no tested edge, so its expected value is never positive."""
        if side not in ("long", "short"):
            raise DeskError("Side must be long or short.")
        now_ms = int(self.clock() * 1000)
        profile = self.profile()
        asset = self._fresh_asset(coin)
        book = self._book(coin)
        entry = float(book.mid_px if book is not None and book.mid_px else asset.mark_px)
        sign = 1.0 if side == "long" else -1.0
        if not (math.isfinite(stop_px) and stop_px > 0.0) or sign * (entry - stop_px) <= 0.0:
            raise DeskError(f"A {side} stop must be {'below' if side == 'long' else 'above'} the price ({entry:g}).")
        if target_px is not None and sign * (target_px - entry) <= 0.0:
            raise DeskError(f"A {side} target must be {'above' if side == 'long' else 'below'} the price ({entry:g}).")
        target = target_px if target_px is not None else entry + sign * 2.0 * abs(entry - stop_px)
        if target <= 0.0:
            raise DeskError("The target price is not positive; enter a closer target.")
        rv: Optional[float] = None
        atr = abs(entry - stop_px)
        try:
            daily = drop_incomplete_bars(self._candles(coin, "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms), now_ms)
            rv = realized_vol_annualized(daily["close"].astype(float).tolist(), window=20)
            atr = compute_atr(daily, 14) or atr
        except Exception:
            pass
        macro = self._last.macro if self._last is not None else bridge.assess_macro_catalyst_throttle([], now_ms=now_ms)
        shout = _build_leverage_shout(
            playbook_id="manual", playbook_name="Manual idea", asset=asset, side=side, horizon_hours=float(hold_hours),
            asof_ms=now_ms, signal_score=0.0,
            btc_regime=self._last.bundle.btc_regime if self._last is not None else "unknown",
            entry_px=entry, stop_px=float(stop_px), target_px=float(target), atr_value=float(atr),
            atr_stop_mult=abs(entry - stop_px) / atr if atr > 0 else 0.0, rv_20_annual=rv, assumed_win_rate=0.35,
            max_prior_expected_move_frac=0.0, profile=profile, fee_schedule=FeeSchedule.for_profile(profile),
            macro_assessment=macro, l2_book=book, rationale="Your own idea: sized and gated, with no tested edge.",
        )
        shout = dataclasses.replace(shout, metrics={
            **shout.metrics, "exit_plan": {"take_profit": target_px is not None, "time_exit_hours": float(hold_hours)},
        })
        ticket = build_leverage_ticket(
            shout, asset, profile, book_state=self._book_state(profile, now_ms), now_ms=now_ms, l2_book=book,
            risk_pct=risk_pct, leverage=leverage, order_mode=order_mode,
        )
        ticket = dataclasses.replace(
            ticket,
            gates=tuple(dict.fromkeys([*ticket.gates, "NEGATIVE_NET_EV"])), stageable=False,
        )
        self._remember(ticket)
        return ticket

    # ── Coin call ─────────────────────────────────────────────────────────

    def _call_surface(self, coin: str, spot_px: float, now_ms: int) -> Optional[bridge.DeribitSurface]:
        """The option surface for a coin call, or None: a missing chain is shown as unavailable."""
        cache = self._call_chain.setdefault(coin, _Cached(f"{coin} options for calls", 300.0, 1800.0))

        def fetch() -> Optional[pd.DataFrame]:
            df = self.feeds.usdc_chain(coin) if coin == "SOL" else self.feeds.deribit_chain(coin)
            return None if df is None or df.empty else df

        chain = cache.get(fetch, now_ms / 1000.0)
        if chain is None:
            return None
        try:
            surface = bridge.build_deribit_surface(chain, currency=coin, now_ms=now_ms, spot_px=spot_px)
        except Exception:
            return None
        return surface if surface.slices else None

    def _intermarket_snapshot(
        self,
        coin: str,
        *,
        now_ms: int,
        btc_daily: Optional[pd.DataFrame],
        asset: PerpAssetContext,
    ) -> Optional[Dict[str, Any]]:
        """Read-only local equities + institutional spot-flow + wick-risk snapshot; never stalls on network."""
        try:
            asof_utc = dt.datetime.fromtimestamp(now_ms / 1000.0, tz=dt.timezone.utc).date()
            oracle = float(asset.oracle_px)
            mark = float(asset.mark_px)
            basis_bps = ((mark - oracle) / oracle) * 10_000.0 if (math.isfinite(oracle) and oracle > 0.0 and math.isfinite(mark)) else None
            return im.load_intermarket_snapshot(
                coin,
                asof_date=asof_utc,
                asof_ms=now_ms,
                btc_daily=btc_daily,
                archive_db=self.crowding_db,
                live_funding_ann=float(asset.funding_apr_simple),
                live_mark_oracle_bps=basis_bps,
            )
        except Exception:  # noqa: BLE001 - local context must never break core desk views
            return None

    def coin_call(self, coin: str) -> cc.CoinCall:
        """Lean, size and exit for BTC, ETH or SOL at live prices. Only completed daily bars decide the lean."""
        if coin not in cc.COINS:
            raise DeskError(f"Coin calls cover {', '.join(cc.COINS)} only.")
        now_ms = int(self.clock() * 1000)
        asset = self._fresh_asset(coin)
        try:
            daily = self._candles(coin, "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms)
        except Exception as exc:
            raise DeskError(f"No price history for {coin}: {exc}") from exc
        state = self._book_state(self.profile(), now_ms)
        btc_daily: Optional[pd.DataFrame] = daily if coin == "BTC" else None
        if btc_daily is None:
            try:
                btc_daily = load_perp_candles("BTC", "1d", start_ms=int(now_ms - 90 * DAY_MS), db_path=self.market_db)
            except Exception:  # noqa: BLE001
                btc_daily = None
        intermarket = self._intermarket_snapshot(coin, now_ms=now_ms, btc_daily=btc_daily, asset=asset)
        return cc.build_call(
            coin, daily, asset, now_ms=now_ms, surface=self._call_surface(coin, asset.oracle_px, now_ms),
            held=[(e.coin, e.side) for e in state.exposures], bankroll_usd=max(1.0, float(state.equity_usd)),
            intermarket=intermarket,
        )

    # ── Odds ──────────────────────────────────────────────────────────────

    def _odds_history(self, coin: str, now_ms: int) -> pd.DataFrame:
        """Bitstamp daily bars for the Odds model (the registered source), cached for an hour, an older copy if offline."""
        from src.crypto_desk import odds_model as om
        from src.crypto_desk import odds_study as ost
        from src.crypto_desk.db import cache_get, cache_put

        pair = ost.PAIRS[coin]
        cols = ["open_time_ms", "open", "high", "low", "close", "volume"]
        now_s = int(now_ms // 1000)
        fresh = cache_get("odds_daily", pair, ttl_override=3600, now_ts=now_s, db_path=self.market_db)
        if isinstance(fresh, list) and fresh:
            return pd.DataFrame(fresh, columns=cols)
        today = now_ms // om.DAY_MS * om.DAY_MS
        try:
            df = self.odds_history_fetch(pair, today - (om.WINDOW_DAYS + 7) * om.DAY_MS, today)
        except Exception as exc:
            stale = cache_get("odds_daily", pair, ttl_override=3 * 86_400, now_ts=now_s, db_path=self.market_db)
            if isinstance(stale, list) and stale:
                return pd.DataFrame(stale, columns=cols)
            raise DeskError(f"No daily history for {coin} from Bitstamp: {exc}") from exc
        cache_put("odds_daily", pair, df[cols].values.tolist(), ttl_sec=3600, now_ts=now_s, db_path=self.market_db)
        return df

    def coin_regime(self, coin: str) -> Dict[str, Any]:
        """How wild BTC, ETH or SOL is now against its usual, from price history alone."""
        from src.crypto_desk import odds as od

        coin = str(coin).upper()
        if coin not in cc.COINS:
            raise DeskError(f"Odds cover {', '.join(cc.COINS)} only.")
        now_ms = int(self.clock() * 1000)
        try:
            return od.coin_regime(coin, self._odds_history(coin, now_ms), now_ms=now_ms)
        except od.OddsError as exc:
            raise DeskError(str(exc)) from exc

    def coin_odds(
        self, coin: str, *, horizon_days: int = 7, side: Optional[str] = None, leverage: Optional[float] = None,
        stop_px: Optional[float] = None, target_px: Optional[float] = None,
    ) -> Dict[str, Any]:
        """How far and how fast BTC, ETH or SOL may move, and what that means for a trade, at the live price."""
        from src.crypto_desk import odds as od

        coin = str(coin).upper()
        if coin not in cc.COINS:
            raise DeskError(f"Odds cover {', '.join(cc.COINS)} only.")
        now_ms = int(self.clock() * 1000)
        asset = self._fresh_asset(coin)
        daily = self._odds_history(coin, now_ms)
        price = float(asset.mark_px)
        market = None
        if int(horizon_days) == cc.HOLD_DAYS:
            market = od.market_from_call_odds(
                cc._odds(self._call_surface(coin, asset.oracle_px, now_ms), price, stop_px if side else None)
            )
        fees = FeeSchedule.for_profile(self.profile())
        try:
            out = od.build_odds(
                coin, daily, price=price, now_ms=now_ms, horizon_days=int(horizon_days), side=side, leverage=leverage,
                stop_px=stop_px, target_px=target_px, max_leverage=int(asset.max_leverage),
                funding_hourly=float(asset.funding_hourly), fee_round_trip=fees.perp_round_trip("taker"), market=market,
            )
        except od.OddsError as exc:
            raise DeskError(str(exc)) from exc
        try:
            from src.crypto_desk.odds_context import build_crypto_odds_context

            asof_utc = dt.datetime.fromtimestamp(now_ms / 1000, tz=dt.timezone.utc).date()
            btc_df: Optional[pd.DataFrame] = daily if coin == "BTC" else None
            if btc_df is None:
                try:
                    btc_df = load_perp_candles("BTC", "1d", start_ms=int(now_ms - 90 * DAY_MS), db_path=self.market_db)
                except Exception:  # noqa: BLE001
                    btc_df = None
            ctx = build_crypto_odds_context(
                coin,
                asof=asof_utc,
                horizon_days=int(horizon_days),
                archive_db=self.crowding_db,
                side=side,
                btc_daily=btc_df,
                asof_ms=now_ms,
            )
            out["context_flags"] = ctx["flags"]
            out["crowding"] = ctx["crowding"]
            out["intermarket"] = ctx.get("intermarket")
            out["macro_events"] = ctx["macro_events"]
            if ctx["lines"] and isinstance(out.get("lines"), list) and out["lines"]:
                out["lines"] = [*out["lines"][:-1], *ctx["lines"], out["lines"][-1]]
        except Exception:  # noqa: BLE001 - context overlay must never break core Odds
            out.setdefault("context_flags", [])
        try:
            from src.crypto_desk.chart_read import build_odds_cone_read

            out["chart_read"] = build_odds_cone_read(out, profile=self.profile())
        except Exception:  # noqa: BLE001
            out["chart_read"] = None
        return out

    def stage_call(
        self, coin: str, *, risk_pct: Optional[float] = None, leverage: Optional[float] = None, order_mode: Optional[str] = None
    ) -> LeverageTicket:
        """An order ticket for the current call. The size can be lowered but never raised above the evidence."""
        call = self.coin_call(coin)
        if call.side is None or call.stop_px is None:
            raise DeskError(f"There is no lean on {coin} right now, so there is nothing to size.")
        risk = call.risk_pct if risk_pct is None else min(call.risk_pct, float(risk_pct))
        ticket = self.stage_manual(
            coin, call.side, stop_px=call.stop_px, hold_hours=cc.HOLD_DAYS * 24.0, risk_pct=risk, leverage=leverage,
            order_mode=order_mode,
        )
        ticket = dataclasses.replace(
            ticket, playbook_id="coin_call", playbook_name="Coin call", validation_status=call.evidence.upper(),
            validation_note=call.evidence_text, rationale=f"{call.headline}. {call.evidence_text}",
        )
        self._remember(ticket)
        return ticket

    def _log_calls(self, now_ms: int) -> None:
        """One forward row per coin per UTC week, only in the first 24 hours of Monday (see the registration)."""
        week = cc.log_week(now_ms)
        if week is None:
            return
        done = pb.logged_calls(week, db_path=self.paper_db)
        for coin in cc.COINS:
            if coin not in done:
                try:
                    pb.log_call(week, self.coin_call(coin), db_path=self.paper_db)
                except DeskError:
                    continue      # no price or history now; a later scan in the window tries again

    def open_paper(self, ticket_id: str, *, override_reason: Optional[str] = None) -> int:
        ticket = self._tickets.get(ticket_id)
        if ticket is None:
            raise DeskError("That ticket is no longer available; stage it again.")
        pid = pb.open_ticket(
            ticket, now_ms=int(self.clock() * 1000), override_reason=override_reason,
            fee_schedule=FeeSchedule.for_profile(self.profile()), db_path=self.paper_db,
        )
        self._invalidate()
        return pid

    def open_high_risk(self, coin: str, side: str) -> int:
        """Re-price a listed bet at what the live book charges for its size, then open it on paper."""
        snap = self._last
        listed = [] if snap is None else [*snap.high_risk.get("longs", []), *snap.high_risk.get("shorts", [])]
        found = next((b for b in listed if b.coin == coin and b.side == side), None)
        if found is None or snap is None:
            raise DeskError(f"{coin} {side} is not listed in the high-risk section; scan again.")
        if int(self.clock() * 1000) - snap.asof_ms > SIGNAL_TTL_MS:
            raise DeskError("This scan is too old to open a bet from; scan again.")
        asset = self._fresh_asset(coin)
        book = self._book(coin)
        if book is None or book.mid_px is None:
            raise DeskError(f"No live order book for {coin}; try again.")
        px = _exit_vwap(book, "buy" if side == "long" else "sell", found.notional_usd / float(book.mid_px))
        if px is None:
            raise DeskError(f"The visible {coin} book cannot fill this bet.")
        now_ms = int(self.clock() * 1000)
        bet = build_bet(
            asset, snap.high_risk_daily[coin], side, now_ms=now_ms, entry_px=px,
            fees=FeeSchedule.for_profile(snap.profile), max_leverage=min(found.leverage, snap.profile.max_leverage_cap),
        )
        if bet is None:
            raise DeskError(f"{coin} no longer fits the high-risk limits; scan again.")
        pid = pb.open_high_risk(bet, now_ms=now_ms, db_path=self.paper_db)
        self._invalidate()
        return pid

    def close_paper(self, position_id: int, *, tag: Optional[str] = None, note: str = "") -> Dict[str, Any]:
        """Close at what the live book would pay for this size; refuse rather than guess a price."""
        rows = {
            int(r["id"]): r for b in (pb.BOOK_DESK, pb.BOOK_HIGH_RISK)
            for r in pb.list_positions(status=("working", "open"), book=b, db_path=self.paper_db)
        }
        pos = rows.get(int(position_id))
        if pos is None:
            raise DeskError(f"Paper position #{position_id} is not open.")
        now_ms = int(self.clock() * 1000)
        if pos["status"] == "working":
            out = pb.close_position(position_id, px=1.0, now_ms=now_ms, tag=tag, note=note, db_path=self.paper_db)
            self._invalidate()
            return out
        coin, qty = str(pos["coin"]), float(pos["qty"])
        book = self._book(coin)
        if book is None or book.mid_px is None:
            raise DeskError(f"No live order book for {coin}; try again.")
        px = _exit_vwap(book, "sell" if pos["side"] == "long" else "buy", qty)
        if px is None:
            raise DeskError(f"The visible {coin} book cannot fill {qty:g}; close part of it by hand.")
        spot_px: Optional[float] = None
        if pos["kind"] == "carry":
            snap = self._last
            sp = match_spot_for_perp(coin, snap.spots, perp_px=px) if snap is not None else None
            sbook = self._book(sp.pair_name) if sp is not None else None
            spot_px = _exit_vwap(sbook, "sell", float(pos["spot_qty"])) if sbook is not None else None
            if spot_px is None:
                raise DeskError(f"No live spot book for {coin}; both legs must close together.")
        out = pb.close_position(
            position_id, px=px, spot_px=spot_px, now_ms=now_ms, tag=tag, note=note, db_path=self.paper_db
        )
        self._invalidate()
        return out

    def tag_paper(self, position_id: int, tag: str, note: str = "") -> None:
        pb.tag_position(position_id, tag, note, db_path=self.paper_db)
        self._invalidate()

    def _invalidate(self) -> None:
        """Recompute the paper view of the last snapshot without re-reading the market."""
        snap = self._last
        if snap is None:
            return
        marks = {c: a.mark_px for c, a in snap.assets.items()}
        spot_marks = self._spot_marks(snap.assets, snap.spots)
        now_ms = int(self.clock() * 1000)
        self._last = dataclasses.replace(
            snap,
            paper_rows=tuple(pb.mark_positions(marks, spot_marks=spot_marks, db_path=self.paper_db)),
            book_state=pb.book_state(snap.profile, marks=marks, now_ms=now_ms, spot_marks=spot_marks, db_path=self.paper_db),
            paper_summary=pb.summarize(snap.profile, db_path=self.paper_db),
            high_risk_rows=tuple(pb.mark_positions(marks, book=pb.BOOK_HIGH_RISK, db_path=self.paper_db)),
            high_risk_summary=pb.high_risk_summary(db_path=self.paper_db),
        )

    # ── Coin detail ───────────────────────────────────────────────────────

    def coin_detail(self, coin: str) -> Dict[str, Any]:
        """Everything the cockpit shows for one coin: price, funding, book depth and safe leverage."""
        now_ms = int(self.clock() * 1000)
        profile = self.profile()
        asset = self._fresh_asset(coin)
        daily = overlay_mark(self._candles(coin, "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms), asset.mark_px, now_ms)
        funding = self._funding(coin, 8.0, now_ms)
        book = self._book(coin)
        # Finished days only, as Evaluate and Levels do: a part-day bar counts as a full day's (small) move.
        finished = drop_incomplete_bars(daily, now_ms)
        rv = realized_vol_annualized(finished["close"].astype(float).tolist(), window=20)
        atr = compute_atr(finished, 14)
        oi_df = load_oi_snapshots(coin, venue="hyperliquid", start_ms=now_ms - 7 * DAY_MS, db_path=self.market_db)
        f7 = funding["funding_rate"].astype(float) if not funding.empty else pd.Series(dtype=float)
        detail: Dict[str, Any] = {
            "coin": coin,
            "asof_ms": now_ms,
            "mark_px": asset.mark_px,
            "oracle_px": asset.oracle_px,
            "return_24h": asset.return_24h,
            "funding_apr": asset.funding_apr_simple,
            "funding_7d_avg_apr": float(f7.mean() * HOURS_PER_YEAR) if len(f7) >= 24 else None,
            "funding_7d": [
                {"t": int(t), "apr": float(r) * HOURS_PER_YEAR} for t, r in zip(funding["time_ms"], f7)
            ] if not funding.empty else [],
            "open_interest_usd": asset.open_interest_usd,
            "day_volume_usd": asset.day_ntl_vlm,
            "max_leverage": asset.max_leverage,
            "rv20": rv,
            "atr14": atr,
            "atr_pct": atr / asset.mark_px if atr and asset.mark_px > 0 else None,
            "candles": [
                {**b, "t": int(b["t"]) * 1000} for b in _bars_payload(daily, 180)
            ],
            "oi_points": [{"t": int(t), "oi": float(v)} for t, v in zip(oi_df["ts_ms"], oi_df["oi_base"])][-400:]
            if not oi_df.empty else [],
            "leverage_curve": leverage_curve(asset, buffer=profile.liq_safety_buffer),
            "slippage": [
                {"notional": k, **{f: v[f] for f in ("entry_slippage_bps", "exit_slippage_bps", "fully_filled")}}
                for k, v in book.assess_liquidity("long", 10_000.0).notional_ladder.items()
            ] if book is not None else [],
            "spread_bps": ((book.best_ask - book.best_bid) / book.mid_px * 10_000.0)
            if book is not None and book.best_ask and book.best_bid and book.mid_px else None,
        }
        try:
            from src.crypto_desk.chart_read import build_coin_dialog_read

            detail["chart_read"] = build_coin_dialog_read(
                detail, profile=profile, book_state=self._book_state(profile, now_ms),
            )
        except Exception:  # noqa: BLE001
            detail["chart_read"] = None
        return detail

    # ── Levels: key highs and lows, liquidation clusters, walls, pullback plan ──

    def _liq_accounts(self, now_ms: int) -> Tuple[List[str], Dict[str, str]]:
        """The registered leaderboard sample plus cohort tags, re-picked once a day (never shown)."""
        from src.crypto_desk import liq_map as lm
        from src.crypto_desk.db import cache_get, cache_put

        now_s = int(now_ms // 1000)
        got = cache_get("liq_map", "accounts", ttl_override=LIQ_ACCOUNTS_TTL_SEC, now_ts=now_s, db_path=self.market_db)
        got_c = cache_get("liq_map", "cohorts", ttl_override=LIQ_ACCOUNTS_TTL_SEC, now_ts=now_s, db_path=self.market_db)
        if isinstance(got, list) and got:
            addrs = [str(a) for a in got]
            if isinstance(got_c, dict) and got_c:
                return addrs, {str(k): str(v) for k, v in got_c.items()}
            inferred = {a: ("whale" if i < lm.TOP_VALUE else "active") for i, a in enumerate(addrs)}
            return addrs, inferred
        accounts, cohorts = lm.pick_account_cohorts(self.liq_leaderboard_fetch())
        if accounts:
            cache_put("liq_map", "accounts", accounts, ttl_sec=LIQ_ACCOUNTS_TTL_SEC, now_ts=now_s,
                      db_path=self.market_db)
            cache_put("liq_map", "cohorts", cohorts, ttl_sec=LIQ_ACCOUNTS_TTL_SEC, now_ts=now_s,
                      db_path=self.market_db)
        return accounts, cohorts

    def _liq_hlp_addresses(self, now_ms: int) -> List[str]:
        """Hyperliquid HLP parent + child strategy vault addresses, cached daily (optional)."""
        from src.crypto_desk import liq_map as lm
        from src.crypto_desk.db import cache_get, cache_put

        now_s = int(now_ms // 1000)
        got = cache_get("liq_map", "hlp_addresses", ttl_override=LIQ_ACCOUNTS_TTL_SEC, now_ts=now_s,
                        db_path=self.market_db)
        if isinstance(got, list) and got:
            return [str(a) for a in got]
        fetcher = self.liq_hlp_vault_fetch
        if fetcher is None:
            post_info = getattr(self.feeds.client, "_post_info", None)
            if not callable(post_info):
                return []
            fetcher = lambda: post_info({"type": "vaultDetails", "vaultAddress": lm.HLP_VAULT_ADDRESS})  # noqa: E731
        try:
            addrs = lm.extract_hlp_addresses(fetcher())
        except Exception:  # noqa: BLE001 - HLP is optional context; never block the sweep
            addrs = [lm.HLP_VAULT_ADDRESS]
        if addrs:
            cache_put("liq_map", "hlp_addresses", addrs, ttl_sec=LIQ_ACCOUNTS_TTL_SEC, now_ts=now_s,
                      db_path=self.market_db)
        return addrs

    def _liq_load_saved(self) -> None:
        """Once per desk: hold the last read saved on disk, so Levels has a map straight after a restart."""
        from src.crypto_desk import liq_map as lm
        from src.crypto_desk.db import cache_get

        with self._liq_lock:
            if self._liq_saved_checked:
                return
            self._liq_saved_checked = True
            if self._liq_sweep is not None:
                return
        raw = cache_get("liq_map", "last_sweep", ttl_override=LIQ_SAVED_MAX_AGE_SEC, now_ts=int(self.clock()),
                        db_path=self.market_db)
        swept = lm.sweep_from_payload(raw)
        if swept is None:
            return
        with self._liq_lock:
            if self._liq_sweep is None:
                self._liq_sweep, self._liq_saved = swept, True

    def _liq_save(self, swept: Any) -> None:
        from src.crypto_desk import liq_map as lm
        from src.crypto_desk.db import cache_put

        try:
            cache_put("liq_map", "last_sweep", lm.sweep_to_payload(swept), ttl_sec=LIQ_SAVED_MAX_AGE_SEC,
                      now_ts=int(swept.asof_ms // 1000), db_path=self.market_db)
        except Exception:  # noqa: BLE001 - saving only speeds up the next start; the read itself stands
            pass

    def start_liq_sweep(self, *, force: bool = False) -> bool:
        """Read the sampled accounts' positions in the background (about four minutes).

        False when a read is already running, or this desk's last read is under 30 minutes old and `force` is not
        set. A read loaded from disk never counts as fresh: it is shown, with its age, while a new one runs.
        """
        from src.crypto_desk import liq_map as lm

        self._liq_load_saved()
        with self._liq_lock:
            if self._liq_state["status"] == "reading":
                return False
            last = self._liq_sweep
            if (not force and last is not None and not self._liq_saved
                    and self.clock() - last.asof_ms / 1000.0 < LIQ_SWEEP_TTL_SEC):
                return False
            self._liq_state = {"status": "reading", "progress": [0, 0], "error": ""}

        def progress(done: int, total: int) -> None:
            with self._liq_lock:
                self._liq_state["progress"] = [done, total]

        def work() -> None:
            try:
                now_ms = int(self.clock() * 1000)
                accounts, cohorts = self._liq_accounts(now_ms)
                if not accounts:
                    raise DeskError("The Hyperliquid leaderboard returned no accounts.")
                hlp_addrs = self._liq_hlp_addresses(now_ms)
                client = self.feeds.client
                swept = lm.sweep(
                    accounts,
                    lambda a: client.post_info_weighted({"type": "clearinghouseState", "user": a},
                                                        weight=lm.STATE_WEIGHT),
                    now_ms=now_ms, progress=progress, cohorts=cohorts, hlp_addresses=hlp_addrs,
                )
                if swept.read == 0:
                    raise DeskError("No Hyperliquid account could be read.")
                with self._liq_lock:
                    self._liq_sweep, self._liq_saved = swept, False
                    self._liq_state = {"status": "ready", "progress": [swept.accounts, swept.accounts], "error": ""}
                self._liq_save(swept)
            except Exception as exc:  # noqa: BLE001 - the map is optional; the screen says it failed
                with self._liq_lock:
                    self._liq_state = {"status": "failed", "progress": [0, 0], "error": str(exc)}

        self.liq_run_async(work)
        return True

    def liq_status(self) -> Dict[str, Any]:
        """The background account read: idle, reading (with progress), ready or failed."""
        with self._liq_lock:
            return {**self._liq_state, "progress": list(self._liq_state["progress"])}

    def _liq_view(self, coin: str, price: float, atr: float, oi_usd: Optional[float]) -> Dict[str, Any]:
        from src.crypto_desk import liq_map as lm

        self._liq_load_saved()
        with self._liq_lock:
            state = dict(self._liq_state)
            swept, saved = self._liq_sweep, self._liq_saved
        out: Dict[str, Any] = {"status": state["status"], "progress": list(state["progress"]),
                               "error": state.get("error", "")}
        if swept is not None:
            coin_ps = swept.for_coin(coin)
            out.update({
                "saved": saved,
                "map": lm.build_map(coin, coin_ps, price=price, atr=atr, oi_usd=oi_usd),
                "positioning": lm.build_positioning(
                    coin, coin_ps, price=price, atr=atr, oi_usd=oi_usd,
                    hlp_positions=swept.hlp_for_coin(coin), hlp_vaults_read=swept.hlp_vaults_read,
                ),
                "accounts": swept.accounts, "accounts_read": swept.read, "sweep_ms": swept.asof_ms,
                "age_sec": max(0.0, self.clock() - swept.asof_ms / 1000.0),
            })
        return out

    def _resolve_asset(self, raw_coin: str) -> PerpAssetContext:
        from src.crypto_desk.db import canonical_coin_key

        raw = str(raw_coin).strip()
        candidates: List[str] = []
        for cand in (raw, canonical_coin_key(raw), raw.upper()):
            if cand and cand not in candidates:
                candidates.append(cand)
        last_err: Optional[DeskError] = None
        for cand in candidates:
            try:
                return self._fresh_asset(cand)
            except DeskError as exc:
                last_err = exc
        raise last_err or DeskError(f"Unknown coin: {raw}")

    def coin_levels(self, coin: str, *, with_map: bool = True, with_sweeps: bool = True) -> Dict[str, Any]:
        """Key highs and lows, Hyperliquid's liquidation clusters, positioning, sweeps, walls and pullback plan.

        Touch chances come from the registered Odds model for BTC, ETH and SOL only. The day's first screen with a
        ready map is stored for the forward study (counts only until 2027-06-01).
        """
        from src.crypto_desk import levels as lv
        from src.crypto_desk import levels_screen as lsc
        from src.crypto_desk import odds as od
        from src.crypto_desk import odds_model as om
        from src.crypto_desk.db import insert_liq_map_intraday, insert_liq_map_snapshot, liq_map_snapshot_counts

        now_ms = int(self.clock() * 1000)
        asset = self._resolve_asset(coin)
        coin = asset.coin
        price = float(asset.mark_px)
        try:
            daily = self._candles(coin, "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms)
        except Exception as exc:
            raise DeskError(f"No price history for {coin}: {exc}") from exc
        today = now_ms // DAY_MS
        bars = lv.Bars.from_frame(daily)
        part = daily[pd.to_numeric(daily["open_time_ms"]) // DAY_MS == today] if not daily.empty else daily
        live_high = float(part["high"].max()) if not part.empty else None
        live_low = float(part["low"].min()) if not part.empty else None
        atr = lv.atr(bars.upto(today))
        if atr is None:
            raise DeskError(f"{coin} needs more daily history to place levels.")

        paths: Optional[om.Paths] = None
        odds_ev: Optional[Dict[str, Any]] = None
        if coin in cc.COINS:
            try:
                fc = om.forecast(self._odds_history(coin, now_ms), now_ms, horizon_days=lsc.HORIZON,
                                 seed=om.seed_for(coin, today * DAY_MS))
                if fc is not None:
                    paths = fc[1]
                    odds_ev = od.evidence(coin, lsc.HORIZON)
            except Exception:  # noqa: BLE001 - levels stand without touch chances
                paths = None

        liq: Dict[str, Any] = {"status": "off"}
        if with_map:
            self.start_liq_sweep()
            liq = self._liq_view(coin, price, atr, float(asset.open_interest_usd or 0.0) or None)

        walls: List[Dict[str, Any]] = []
        try:
            fine, macro = self.fetch_dual_books(coin)
            book = analyze_order_book(fine, macro, asof_ms=now_ms)
            walls = [*book.get("bid_walls", []), *book.get("ask_walls", [])]
        except Exception:  # noqa: BLE001
            walls = []

        c1h: Optional[pd.DataFrame] = None
        c15m: Optional[pd.DataFrame] = None
        oi_df: Optional[pd.DataFrame] = None
        if with_sweeps:
            try:
                c1h = self._candles(coin, "1h", INTRADAY_ODDS_LOOKBACK_DAYS, 600, now_ms)
            except Exception:  # noqa: BLE001
                c1h = None
            try:
                c15m = self._candles(coin, "15m", LEVELS_15M_LOOKBACK_DAYS, 180, now_ms)
            except Exception:  # noqa: BLE001
                c15m = None
            try:
                oi_df = load_oi_snapshots(coin, start_ms=now_ms - 2 * DAY_MS, db_path=self.market_db)
            except Exception:  # noqa: BLE001
                oi_df = None

        deribit_chain: Optional[pd.DataFrame] = None
        if with_sweeps and coin in cc.COINS:
            try:
                deribit_chain = self._deribit_chain(coin, now_ms)
            except Exception:  # noqa: BLE001
                deribit_chain = None

        funding_df: Optional[pd.DataFrame] = None
        pred_coin: Optional[Mapping[str, Any]] = None
        spot_px: Optional[float] = None
        if with_sweeps:
            try:
                funding_df = load_funding_history(coin, start_ms=now_ms - 3 * DAY_MS, db_path=self.market_db)
            except Exception:  # noqa: BLE001
                funding_df = None
            try:
                pred_all = self._caches["predicted"].get(self.feeds.client.get_predicted_fundings, now_ms / 1000.0)
                if isinstance(pred_all, Mapping):
                    pred_coin = pred_all.get(coin)
            except Exception:  # noqa: BLE001
                pred_coin = None
            try:
                spots_all = self._caches["spots"].get(self.feeds.client.get_spot_meta_and_asset_ctxs, now_ms / 1000.0)
                if isinstance(spots_all, list) and spots_all:
                    matched = match_spot_for_perp(coin, spots_all, perp_px=price)
                    if matched is not None:
                        spx = spot_px_for_perp(coin, matched)
                        spot_px = spx if spx > 0 else None
            except Exception:  # noqa: BLE001
                spot_px = None

        profile = self.profile()
        state = self._book_state(profile, now_ms)
        try:
            out = lsc.build_screen(
                coin, bars, price=price, now_ms=now_ms, live_high=live_high, live_low=live_low, paths=paths,
                odds_evidence=odds_ev, liq=liq, walls=walls, equity_usd=max(1.0, float(state.equity_usd)),
                risk_pct=float(profile.risk_per_trade_pct), max_leverage=int(asset.max_leverage),
                leverage_cap=float(profile.max_leverage_cap), margin_table=asset.margin_table,
                candles_1h=c1h, candles_15m=c15m, oi_snapshots=oi_df, deribit_chain=deribit_chain,
                funding_df=funding_df, predicted_fundings=pred_coin, spot_px=spot_px,
                oracle_px=float(asset.oracle_px or 0.0) or None,
                funding_hourly=float(asset.funding_hourly) if with_sweeps else None,
            )
        except lsc.ScreenError as exc:
            raise DeskError(str(exc)) from exc
        out["chart"] = {"daily": _bars_payload(daily, 180), "hourly": _bars_payload(c1h, 168)}
        out["range_ahead"] = range_ahead(paths, price)
        try:
            from src.crypto_desk.chart_read import build_screen_chart_reads

            reads, strip = build_screen_chart_reads(
                out,
                daily_bars=daily,
                hourly_bars=c1h,
                m15_bars=c15m,
                profile=profile,
                book_state=state,
                max_leverage=int(asset.max_leverage),
                margin_table=asset.margin_table,
            )
            out["chart_reads"] = reads
            out["timeframe_strip"] = strip
        except Exception:  # noqa: BLE001 - chart read must never break levels screen
            out["chart_reads"] = {}
            out["timeframe_strip"] = []
        try:
            from src.crypto_desk.coin_sides import coin_sides

            out["both_sides"] = coin_sides(out, btc=self._btc_context(coin, daily, now_ms))
        except Exception:  # noqa: BLE001 - the levels stand without it
            out["both_sides"] = None
        with self._screen_lock:
            self._last_levels_screen[coin] = {k: v for k, v in out.items() if k not in ("chart", "chart_reads")}
            while len(self._last_levels_screen) > 16:
                self._last_levels_screen.pop(next(iter(self._last_levels_screen)))
        out["snapshot_stored"] = False
        # A read loaded from disk after a restart is shown, but never stored for the forward study.
        snap = None if liq.get("saved") else lsc.snapshot_payload(out, paths)
        if snap is not None:
            try:
                out["snapshot_stored"] = insert_liq_map_snapshot(coin, now_ms, snap, db_path=self.market_db)
            except Exception:  # noqa: BLE001
                pass
            if liq.get("sweep_ms"):
                try:
                    insert_liq_map_intraday(coin, sweep_ms=int(liq["sweep_ms"]), ts_ms=now_ms,
                                            payload={**snap, "price": float(out.get("price") or 0.0)},
                                            db_path=self.market_db)
                except Exception:  # noqa: BLE001
                    pass
        try:
            out["forward"] = liq_map_snapshot_counts(db_path=self.market_db)
        except Exception:  # noqa: BLE001
            out["forward"] = None
        return out

    def _btc_context(self, coin: str, daily: pd.DataFrame, now_ms: int) -> Optional[Dict[str, Optional[float]]]:
        """How closely a coin follows Bitcoin, and Bitcoin's own trend; None for Bitcoin or when it cannot be read."""
        if coin == "BTC":
            return None
        try:
            btc = self._candles("BTC", "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms)
        except Exception:  # noqa: BLE001
            return None
        got = cc.lean(drop_incomplete_bars(btc, now_ms)["close"].to_numpy(dtype=float))
        return {"corr": btc_correlation(daily, btc, asof_ms=now_ms), "ret28": got.ret28, "vs_sma100": got.vs_sma100}

    def coin_sides(self, coin: str) -> Dict[str, Any]:
        """What points up, down and either way for one coin: the last Levels read if fresh, else one without the map."""
        now_ms = int(self.clock() * 1000)
        name = self._resolve_asset(coin).coin
        with self._screen_lock:
            last = self._last_levels_screen.get(name)
        if last is None or not last.get("both_sides") or now_ms - int(last.get("asof_ms") or 0) > SIDES_FRESH_MS:
            last = self.coin_levels(name, with_map=False)
        sides = last.get("both_sides")
        if not isinstance(sides, dict):
            raise DeskError(f"Both sides could not be worked out for {name}.")
        return sides

    def scan_sweeps(self, coins: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Scan a fast watchlist for fresh 15m/1h Sweep & Reclaim tight-stop setups (never blocks on a liq sweep)."""
        from src.crypto_desk import levels as lv
        from src.crypto_desk import levels_screen as lsc
        from src.crypto_desk import sweeps as sw

        now_ms = int(self.clock() * 1000)
        today = now_ms // DAY_MS
        profile = self.profile()
        state = self._book_state(profile, now_ms)
        equity = max(1.0, float(state.equity_usd))
        targets = list(coins) if coins else list(SWEEP_WATCHLIST)
        targets = targets[:12]

        scanned: List[str] = []
        setups: List[Dict[str, Any]] = []
        errors: List[str] = []
        for raw in targets:
            try:
                asset = self._resolve_asset(raw)
                coin = asset.coin
                price = float(asset.mark_px)
                daily = self._candles(coin, "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms)
                bars = lv.Bars.from_frame(daily)
                b = bars.upto(today)
                a = lv.atr(b)
                if a is None or len(b) < 30:
                    continue
                scanned.append(coin)
                lean_side, _, _ = lsc._lean(b, today)
                liq = self._liq_view(coin, price, a, float(asset.open_interest_usd or 0.0) or None)
                clusters = ((liq.get("map") or {}).get("clusters") or []) if isinstance(liq.get("map"), Mapping) else []
                refs = sw.reference_levels(b, asof_day=today, daily_atr=a, clusters=clusters)
                oi_df = load_oi_snapshots(coin, start_ms=now_ms - 2 * DAY_MS, db_path=self.market_db)
                for interval, lookback, refresh in (
                    ("15m", SWEEP_15M_LOOKBACK_DAYS, 180),
                    ("1h", HOURLY_LOOKBACK_DAYS, 600),
                ):
                    try:
                        cdf = self._candles(coin, interval, lookback, refresh, now_ms)
                    except Exception:  # noqa: BLE001
                        continue
                    setups += sw.detect_sweeps(
                        coin, cdf, refs, interval=interval, price=price, now_ms=now_ms, daily_atr=a,
                        clusters=clusters, oi_df=oi_df, lean_side=lean_side, equity_usd=equity,
                        risk_pct=float(profile.risk_per_trade_pct), max_leverage=int(asset.max_leverage),
                        leverage_cap=float(profile.max_leverage_cap), margin_table=asset.margin_table,
                    )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{raw}: {exc}")
        setups.sort(key=lambda x: (-x["score"], x["age_bars"]))
        return {
            "asof_ms": now_ms,
            "coins_scanned": scanned,
            "setups": setups,
            "errors": errors,
            "note": _sweep_note(),
        }

    def coin_intraday_odds(
        self,
        coin: str,
        *,
        side: Optional[str] = None,
        stop_px: Optional[float] = None,
        target_px: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Short-horizon (4h/12h/24h/48h) UTC session-volatility Odds for one coin (unchecked)."""
        from src.crypto_desk import intraday_odds as io

        now_ms = int(self.clock() * 1000)
        asset = self._resolve_asset(coin)
        coin = asset.coin
        price = float(asset.mark_px)
        try:
            hourly = self._candles(coin, "1h", INTRADAY_ODDS_LOOKBACK_DAYS, 600, now_ms)
        except Exception as exc:
            raise DeskError(f"No 1h history for {coin}: {exc}") from exc
        out = io.build_intraday_odds(
            coin, hourly, price=price, now_ms=now_ms, max_leverage=int(asset.max_leverage),
            margin_table=asset.margin_table, side=side, stop_px=stop_px, target_px=target_px,
        )
        if out is None:
            raise DeskError(f"{coin} needs at least 7 days of 1h candles for intraday odds.")
        out.pop("_paths", None)
        return out

    def plan_card(
        self,
        coin: str,
        *,
        side: str,
        stop_px: float,
        target_px: float,
        entry_px: Optional[float] = None,
        hold_hours: float = 72.0,
        risk_pct: Optional[float] = None,
        context_key: Optional[str] = None,
        order_mode: Optional[str] = None,
        target_context_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Target-before-stop odds vs geometry and break-even after fees, with sizing, for one trade idea."""
        from src.crypto_desk import plan_card as pc

        now_ms = int(self.clock() * 1000)
        profile = self.profile()
        asset = self._resolve_asset(coin)
        price = float(asset.mark_px)
        try:
            hourly: Optional[pd.DataFrame] = self._candles(asset.coin, "1h", INTRADAY_ODDS_LOOKBACK_DAYS, 600, now_ms)
        except Exception:
            hourly = None                       # the card still shows geometry, fees and size
        inp = pc.PlanInputs(
            coin=asset.coin,
            side=str(side or "").lower(),
            entry=float(entry_px) if entry_px is not None else price,
            stop=float(stop_px),
            target=float(target_px),
            hold_hours=float(hold_hours),
            risk_pct=float(risk_pct) if risk_pct is not None else float(profile.risk_per_trade_pct),
            equity_usd=float(profile.bankroll_usd),
            order_mode=str(order_mode or profile.default_order_mode or "maker_alo"),
            context_key=context_key or None,
            target_key=target_context_key or None,
        )
        out = pc.build_plan_card(inp, hourly=hourly, now_ms=now_ms, max_leverage=int(asset.max_leverage),
                                 margin_table=asset.margin_table)
        out["provenance"]["coin_price"] = price
        return out

    def suggest_plans(self, coin: str, *, hold_hours: float = 72.0) -> Dict[str, Any]:
        """Long and short plans placed by the measured line rules (plan_suggest), each as a full trade card."""
        from src.crypto_desk import plan_suggest as ps
        from src.crypto_desk.intraday_levels import intraday_lines

        now_ms = int(self.clock() * 1000)
        asset = self._resolve_asset(coin)
        price = float(asset.mark_px)
        try:
            k15 = self._candles(asset.coin, "15m", SUGGEST_15M_DAYS, 300, now_ms)
            daily = self._candles(asset.coin, "1d", 60.0, 3600, now_ms)
        except Exception as exc:  # noqa: BLE001
            raise DeskError(f"No candles for {asset.coin}: {exc}") from exc
        atr = compute_atr(drop_incomplete_bars(daily, now_ms), 14) if not daily.empty else None
        if atr is None or not atr > 0:
            raise DeskError(f"{asset.coin} needs at least 15 completed days for a daily ATR.")
        lines = intraday_lines(k15, asof_ms=now_ms, daily_atr=float(atr)) if not k15.empty else []
        res = ps.suggest(price, float(atr), lines)
        out: Dict[str, Any] = {"coin": asset.coin, "price": price, "atr": float(atr), "hold_hours": float(hold_hours),
                               "asof_ms": now_ms, "rules": res["rules"], "lines": ps.lines_used(lines)}
        for side in ("long", "short"):
            s = res[side]
            if s is None:
                out[side] = {"reason": res["reasons"].get(side) or "No plan."}
                continue
            card = self.plan_card(asset.coin, side=side, stop_px=s.stop, target_px=s.target, hold_hours=hold_hours,
                                  context_key=s.stop_key, target_context_key=s.target_key)
            out[side] = {"suggestion": s.to_dict(), "card": card}
        return out

    def stored_candles(self, coin: str, interval: str) -> Dict[str, Any]:
        """Daily or hourly candles already saved here, without asking the exchange, so a chart can draw at once.

        They may be old; `last_t` says how far they go and the page labels them until the live ones arrive.
        """
        limits = {"1d": (float(DAILY_LOOKBACK_DAYS), 180), "1h": (8.0, 168)}
        if interval not in limits:
            raise DeskError("Stored candles are daily (1d) or hourly (1h).")
        from src.crypto_desk.db import canonical_coin_key

        days, limit = limits[interval]
        name = canonical_coin_key(str(coin).strip())
        df = load_perp_candles(name, interval, start_ms=int(self.clock() * 1000 - days * DAY_MS), db_path=self.market_db)
        bars = _bars_payload(df, limit)
        return {"coin": name, "interval": interval, "bars": bars, "stored": True, "last_t": bars[-1]["t"] if bars else None}

    def chart_candles(self, coin: str, interval: str) -> Dict[str, Any]:
        """Recent 5m or 15m candles for the Levels chart, fetched only when the chart asks for them."""
        spec = CHART_INTERVALS.get(str(interval))
        if spec is None:
            raise DeskError(f"Chart interval must be one of {', '.join(CHART_INTERVALS)}.")
        days, limit, refresh = spec
        now_ms = int(self.clock() * 1000)
        asset = self._resolve_asset(coin)
        try:
            df = self._candles(asset.coin, str(interval), days, refresh, now_ms)
        except Exception as exc:  # noqa: BLE001
            raise DeskError(f"No {interval} candles for {asset.coin}: {exc}") from exc
        # The last bar may still be forming (as on any live chart); missing bars stay gaps.
        payload_bars = _bars_payload(df, limit)
        chart_read: Optional[Dict[str, Any]] = None
        strip_item: Optional[Dict[str, Any]] = None
        try:
            from src.crypto_desk.chart_read import _strip_entry, build_chart_read

            with self._screen_lock:
                cached_screen = dict(self._last_levels_screen.get(asset.coin) or {})
            live_px = float(asset.mark_px)
            if not cached_screen:
                cached_screen = {
                    "coin": asset.coin,
                    "price": live_px,
                    "atr": live_px * 0.03,
                    "atr_frac": 0.03,
                }
            else:
                cached_screen["price"] = live_px
            profile = self.profile()
            state = self._book_state(profile, now_ms)
            strip_item = _strip_entry(str(interval), df, live_px)
            strip = list(cached_screen.get("timeframe_strip") or [])
            if strip:
                strip = [strip_item if str(x.get("iv")) == str(interval) else x for x in strip]
            chart_read = build_chart_read(
                asset.coin,
                str(interval),
                df,
                cached_screen,
                profile=profile,
                book_state=state,
                max_leverage=int(asset.max_leverage),
                margin_table=asset.margin_table,
                timeframe_strip=strip,
            )
        except Exception:  # noqa: BLE001
            chart_read = None
            strip_item = None
        return {
            "coin": asset.coin,
            "interval": str(interval),
            "bars": payload_bars,
            "asof_ms": now_ms,
            "chart_read": chart_read,
            "strip_item": strip_item,
        }

    def log_plan(
        self,
        card: Mapping[str, Any],
        *,
        thesis_note: Optional[str] = None,
        setup_tag: Optional[str] = None,
        chart_read_stance: Optional[str] = None,
        chart_read_interval: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Store a trade card as an open paper plan (the user's own journal)."""
        from src.crypto_desk import plan_journal as pj

        return {
            "id": pj.log_plan(
                card,
                db_path=self.paper_db,
                now_ms=int(self.clock() * 1000),
                thesis_note=thesis_note,
                setup_tag=setup_tag,
                chart_read_stance=chart_read_stance,
                chart_read_interval=chart_read_interval,
            )
        }

    def plans(self, *, limit: int = 100) -> Dict[str, Any]:
        """Resolve open plans from completed 15m candles, then list plans, forensics, and calibration."""
        from src.crypto_desk import plan_journal as pj

        now_ms = int(self.clock() * 1000)
        open_rows = pj.list_plans(db_path=self.paper_db, status=("open",), limit=500)
        updates: List[Dict[str, Any]] = []
        for coin in sorted({str(r["coin"]) for r in open_rows}):
            mine = [r for r in open_rows if r["coin"] == coin]
            days = min(50.0, max(1.0, (now_ms - min(int(r["logged_ms"]) for r in mine)) / 86_400_000 + 1.0))
            try:
                c15 = self._candles(coin, "15m", days, 300, now_ms)
            except Exception:  # noqa: BLE001  (no candles now: the plan stays open)
                continue
            for r in mine:
                u = pj.resolve_one(r, c15, now_ms=now_ms, interval_ms=900_000)
                if u is not None:
                    updates.append(u)
        if updates:
            pj.save_resolutions(updates, db_path=self.paper_db)
        rows = pj.list_plans(db_path=self.paper_db, limit=limit)
        all_rows = pj.list_plans(db_path=self.paper_db, limit=100_000)
        return {
            "plans": [{k: v for k, v in r.items() if k != "card_json"} for r in rows],
            "calibration": pj.calibration(all_rows),
            "forensics": pj.forensics_summary(all_rows),
            "resolved_now": len(updates),
        }

    # ── Trade Lab simulation ──────────────────────────────────────────────

    def _deribit_chain_and_surface(
        self, coin: str, spot_px: float, now_ms: int
    ) -> Tuple[Optional[pd.DataFrame], Optional[bridge.DeribitSurface]]:
        """Cached Deribit chain & SVI surface for BTC, ETH or SOL; (None, None) when unavailable."""
        chain = self._deribit_chain(coin, now_ms)
        if chain is None:
            return None, None
        try:
            surface = bridge.build_deribit_surface(chain, currency=coin, now_ms=now_ms, spot_px=spot_px)
        except Exception:
            return chain, None
        return chain, (surface if surface.slices else None)

    def _deribit_chain(self, coin: str, now_ms: int) -> Optional[pd.DataFrame]:
        """Cached Deribit chain for BTC, ETH or SOL, without the surface fit (1.7 s for BTC); None if unavailable."""
        if coin not in cc.COINS:
            return None
        now = now_ms / 1000.0
        if coin in self._chain:
            cache = self._chain[coin]

            def fetch() -> Optional[pd.DataFrame]:
                df = self.feeds.deribit_chain(coin)
                return None if df is None or df.empty else df
        else:
            cache = self._call_chain.setdefault(coin, _Cached(f"{coin} options for calls", 300.0, 1800.0))

            def fetch() -> Optional[pd.DataFrame]:
                df = self.feeds.usdc_chain(coin)
                return None if df is None or df.empty else df

        chain = cache.get(fetch, now)
        if chain is None or not isinstance(chain, pd.DataFrame) or chain.empty:
            return None
        return chain

    def simulate_trade(
        self,
        coin: str,
        *,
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
    ) -> Dict[str, Any]:
        """Run the multi-model Trade Lab analysis for one coin without mutating any book."""
        if not str(coin or "").strip():
            raise DeskError("Enter a coin symbol.")
        now_ms = int(self.clock() * 1000)
        profile = self.profile()
        asset = self._resolve_asset(coin)
        coin_key = asset.coin
        fine_book, macro_book = self.fetch_dual_books(coin_key)
        book = fine_book
        if (
            fine_book is not None
            and macro_book is not None
            and fine_book.bids
            and fine_book.asks
            and fine_book.mid_px
            and len(fine_book.bids) >= 20
            and ((fine_book.bids[0][0] - fine_book.bids[-1][0]) / fine_book.mid_px * 10_000.0) < 15.0
        ):
            book = _merge_books(fine_book, macro_book)
        recent_l2 = load_l2_depth_snapshots(coin_key, limit=12, db_path=self.market_db)
        snap = self._last
        fees = FeeSchedule.for_profile(profile)

        try:
            daily = overlay_mark(
                self._candles(coin_key, "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms), asset.mark_px, now_ms
            )
        except Exception:
            daily = load_perp_candles(
                coin_key, "1d", start_ms=int(now_ms - DAILY_LOOKBACK_DAYS * DAY_MS), db_path=self.market_db
            )

        # Prefer cached 1h history; sync only when empty & horizon <= 7d (graceful fallback on error)
        hourly = load_perp_candles(
            coin_key, "1h", start_ms=int(now_ms - 30 * DAY_MS), db_path=self.market_db
        )
        if len(hourly) < 72 and hold_hours <= 168.0:
            try:
                hourly = self._candles(coin_key, "1h", 30.0, 1800, now_ms)
            except Exception:
                pass

        # BTC daily history for correlation & portfolio beta stress
        btc_daily: Optional[pd.DataFrame] = None
        if coin_key == "BTC":
            btc_daily = daily
        elif snap is not None and "BTC" in snap.high_risk_daily:
            btc_daily = snap.high_risk_daily["BTC"]
        else:
            btc_daily = load_perp_candles(
                "BTC", "1d", start_ms=int(now_ms - DAILY_LOOKBACK_DAYS * DAY_MS), db_path=self.market_db
            )
            if btc_daily.empty:
                try:
                    btc_daily = self._candles("BTC", "1d", DAILY_LOOKBACK_DAYS, 3600, now_ms)
                except Exception:
                    btc_daily = None

        # Microstructure features (reuse snapshot when available, refreshed with live L2 book)
        micro: Optional[MicroFeatures] = snap.bundle.features.get(coin_key) if snap is not None else None
        if micro is not None and book is not None:
            micro = dataclasses.replace(micro, book=book_features(book, profile.default_staged_notional_usd))
        elif micro is None:
            cached_funding = load_funding_history(
                coin_key, start_ms=now_ms - FUNDING_WINDOW_DAYS * DAY_MS, end_ms=now_ms, db_path=self.market_db
            )
            atr_d = compute_atr(drop_incomplete_bars(daily, now_ms), 14) if not daily.empty else None
            micro = build_features(
                asset,
                asof_ms=now_ms,
                funding_df=cached_funding if not cached_funding.empty else None,
                hourly=hourly if not hourly.empty else None,
                atr_daily=atr_d,
                book=book,
                target_notional_usd=profile.default_staged_notional_usd,
                fees=fees,
            )

        chain_df, surface = self._deribit_chain_and_surface(coin_key, asset.oracle_px, now_ms)
        dvol = (
            (snap.context.get(f"dvol_{coin_key.lower()}") or {}).get("current_dvol")
            if snap is not None
            else None
        )
        btc_gate = snap.bundle.btc_gate if snap is not None else None
        divergence = snap.divergence if snap is not None else None
        macro = snap.macro if snap is not None else None

        state = self._book_state(profile, now_ms)
        existing: List[tl.BookPositionInput] = []
        paper_rows = (
            snap.paper_rows
            if snap is not None
            else tuple(pb.mark_positions({coin_key: asset.mark_px}, db_path=self.paper_db))
        )
        for row in paper_rows:
            if row.get("status") != "open":
                continue
            r_mark = float(row.get("mark_px") or row.get("entry_px") or 0.0)
            r_qty = float(row.get("qty") or 0.0)
            if r_mark <= 0.0 or r_qty <= 0.0:
                continue
            existing.append(
                tl.BookPositionInput(
                    coin=str(row["coin"]),
                    side="carry" if row.get("kind") == "carry" else str(row["side"]),
                    source="paper",
                    qty=r_qty,
                    mark_px=r_mark,
                    margin_usd=float(row.get("margin_usd") or 0.0),
                    stop_px=float(row["stop_px"]) if row.get("stop_px") else None,
                    liq_px=float(row["liq_px"]) if row.get("liq_px") else None,
                )
            )
        if snap is not None and snap.wallet.status == "LIVE":
            for wp in snap.wallet.positions:
                w_mark = float(wp.mark_px or wp.entry_px or 0.0)
                if w_mark <= 0.0 or wp.size == 0.0:
                    continue
                existing.append(
                    tl.BookPositionInput(
                        coin=wp.coin,
                        side=wp.side,
                        source="wallet",
                        qty=abs(float(wp.size)),
                        mark_px=w_mark,
                        margin_usd=float(wp.margin_used_usd),
                        stop_px=wp.stop_px,
                        liq_px=wp.liq_px,
                    )
                )

        # Compute 30d BTC betas for open positions (purely from cached candles)
        pos_betas: Dict[str, Optional[float]] = {}
        for pos in existing:
            if pos.coin in pos_betas:
                continue
            if pos.coin == "BTC":
                pos_betas[pos.coin] = 1.0
                continue
            c_df = (
                daily
                if pos.coin == coin_key
                else snap.high_risk_daily.get(pos.coin)
                if snap is not None and pos.coin in snap.high_risk_daily
                else load_perp_candles(
                    pos.coin, "1d", start_ms=int(now_ms - 90 * DAY_MS), db_path=self.market_db
                )
            )
            beta_val, _ = tl.estimate_btc_beta(c_df, btc_daily, asof_ms=now_ms)
            pos_betas[pos.coin] = beta_val

        intermarket = self._intermarket_snapshot(coin_key, now_ms=now_ms, btc_daily=btc_daily, asset=asset)

        result = tl.simulate_trade_lab(
            asset=asset,
            profile=profile,
            side=side,
            compare_both=compare_both,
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
            hourly=hourly if not hourly.empty else None,
            btc_daily=btc_daily,
            asof_ms=now_ms,
            book=book,
            fine_book=fine_book,
            macro_book=macro_book,
            recent_l2_snapshots=recent_l2,
            micro=micro,
            btc_gate=btc_gate,
            surface=surface,
            deribit_chain=chain_df,
            dvol=float(dvol) if dvol is not None else None,
            divergence=divergence,
            macro=macro,
            equity_usd=float(state.equity_usd),
            open_risk_usd=float(state.open_risk_usd),
            daily_pnl_usd=float(state.daily_pnl_usd),
            existing_positions=existing,
            position_betas=pos_betas,
            fee_schedule=fees,
            intermarket=intermarket,
        )
        ob_row = l2_depth_snapshot_row(result.get("orderbook") or {}, ts_ms=now_ms)
        if ob_row is not None:
            try:
                insert_l2_depth_snapshots([ob_row], db_path=self.market_db)
            except Exception:
                pass
        # Attach short-horizon session-vol Odds and intraday funding/basis trap flags (unchecked context)
        try:
            from src.crypto_desk import intraday_odds as io
            from src.crypto_desk import micro_flow as mf

            plan0 = (result.get("primary") or {}).get("plan") or {}
            io_res = io.build_intraday_odds(
                coin_key, hourly if not hourly.empty else None, price=float(asset.mark_px), now_ms=now_ms,
                max_leverage=int(asset.max_leverage), margin_table=asset.margin_table,
                side=plan0.get("side"), stop_px=plan0.get("stop_px"), target_px=plan0.get("target_px"),
            )
            if io_res is not None:
                io_res.pop("_paths", None)
                result["intraday_odds"] = io_res
            pred_all = self._caches["predicted"].get(self.feeds.client.get_predicted_fundings, now_ms / 1000.0)
            pred_c = pred_all.get(coin_key) if isinstance(pred_all, Mapping) else None
            spots_all = self._caches["spots"].get(self.feeds.client.get_spot_meta_and_asset_ctxs, now_ms / 1000.0)
            matched = match_spot_for_perp(coin_key, spots_all, perp_px=float(asset.mark_px)) if isinstance(spots_all, list) and spots_all else None
            spx = spot_px_for_perp(coin_key, matched) if matched is not None else None
            ob_walls = [*(result.get("orderbook") or {}).get("bid_walls", []), *(result.get("orderbook") or {}).get("ask_walls", [])]
            result["micro_flow"] = mf.analyze_micro_flow(
                coin_key, mark_px=float(asset.mark_px), oracle_px=float(asset.oracle_px or 0.0) or None,
                funding_hourly=float(asset.funding_hourly), now_ms=now_ms,
                funding_df=load_funding_history(coin_key, start_ms=now_ms - 3 * DAY_MS, db_path=self.market_db),
                predicted_fundings=pred_c, spot_px=spx if (spx and spx > 0) else None,
                candles_1h=hourly if not hourly.empty else None,
                oi_df=load_oi_snapshots(coin_key, start_ms=now_ms - 2 * DAY_MS, db_path=self.market_db),
                walls=ob_walls,
            )
        except Exception:  # noqa: BLE001 - optional context must never fail Trade Lab
            pass
        return result


def _merge_books(fine: L2BookSnapshot, wide: L2BookSnapshot) -> L2BookSnapshot:
    """Fine levels near the touch plus aggregated levels strictly beyond them, preserving order counts."""
    last_bid, last_ask = fine.bids[-1][0], fine.asks[-1][0]
    fine_has_b = len(fine.bid_counts) == len(fine.bids)
    wide_has_b = len(wide.bid_counts) == len(wide.bids)
    fine_has_a = len(fine.ask_counts) == len(fine.asks)
    wide_has_a = len(wide.ask_counts) == len(wide.asks)

    # Skip the first aggregated level past the fine view: it overlaps levels already counted
    wide_bids_idx = [i for i, lv in enumerate(wide.bids) if lv[0] < last_bid][1:]
    wide_asks_idx = [i for i, lv in enumerate(wide.asks) if lv[0] > last_ask][1:]

    bids = tuple([*fine.bids, *(wide.bids[i] for i in wide_bids_idx)])
    asks = tuple([*fine.asks, *(wide.asks[i] for i in wide_asks_idx)])
    bid_counts = (
        tuple([*fine.bid_counts, *(wide.bid_counts[i] for i in wide_bids_idx)])
        if (fine_has_b and wide_has_b)
        else ()
    )
    ask_counts = (
        tuple([*fine.ask_counts, *(wide.ask_counts[i] for i in wide_asks_idx)])
        if (fine_has_a and wide_has_a)
        else ()
    )
    return L2BookSnapshot(
        coin=fine.coin, time_ms=fine.time_ms, bids=bids, asks=asks,
        bid_counts=bid_counts, ask_counts=ask_counts,
    )


def _exit_vwap(book: L2BookSnapshot, order_side: str, qty: float) -> Optional[float]:
    """Average price for `qty`, or None when the visible book cannot fill it."""
    levels = book.bids if order_side == "sell" else book.asks
    left, cost = float(qty), 0.0
    for px, sz in levels:
        take = min(left, sz)
        cost += take * px
        left -= take
        if left <= 1e-12:
            return cost / float(qty)
    return None


__all__ = [
    "CryptoDesk", "DeskError", "DeskFeeds", "DeskSnapshot", "PLAYBOOK_LABELS", "PLAYBOOK_ORDER", "PipeStatus",
    "leverage_curve", "overlay_mark",
]
