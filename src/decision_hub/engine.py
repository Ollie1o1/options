"""Unified Decision Hub engine orchestrating Finder, Cross-Asset Conviction Evaluation & Journal."""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.crypto_desk.db import load_perp_candles
from src.crypto_desk.live import CryptoDesk, DAY_MS, DAILY_LOOKBACK_DAYS
from src.crypto_desk.payload import ticket_payload
from src.crypto_desk.scanners import drop_incomplete_bars
from src.decision_hub import journal as jmod
from src.decision_hub.alerts import send_open_position_alerts
from src.decision_hub.analogues import find_historical_analogues
from src.decision_hub.chain_loader import (
    DEFAULT_CHAIN_DB,
    DEFAULT_DOLT_DB,
    DEFAULT_OHLCV_DB,
    inspect_local_freshness,
    load_equity_intraday_hl,
    load_equity_option_quotes,
    load_upcoming_earnings_days,
    option_commission_per_contract,
)
from src.decision_hub.chain_ranker import find_long_contract, rank_crypto_structures, rank_equity_chain
from src.decision_hub.evidence import check_idea, signal_status
from src.decision_hub.finder import SLOT_SIGNAL, build_opportunity_finder
from src.decision_hub.market_odds import (
    analyze_equity_market_odds,
    fit_chain_svi_densities,
    summarize_expiry_surface,
)
from src.decision_hub.pick_log import record_picks
from src.decision_hub.gate import (
    OPTION_VEHICLE_IDS,
    trade_risk_limit,
    build_steelman_redteam_crypto,
    build_steelman_redteam_equity,
    compute_equity_spy_stress,
    evaluate_prebuy_gate,
    is_option_vehicle_id,
)
from src.decision_hub.scenarios import build_crypto_scenario_matrix, build_equity_scenario_matrix, build_long_option_vehicle
from src.odds.equity_model import sessions_between
from src.fill_experiment import DEFAULT_FILLS_DB, o1_fill_verdict, o1_progress_line
from src.paths import repo_path
from src.profile import UserProfile, load_profile
from src.radar.live_options import options_execution_window_guidance
from src.structure.staging import record_desk_real_fill
from src.topdown.best_action import BestActionBundle, build_best_action
from src.topdown.hub import DiscoveryHub, cached_hub
from src.topdown.portfolio_fit import is_target_only

KNOWN_CRYPTO_PREFIXES: frozenset[str] = frozenset({
    "BTC", "ETH", "SOL", "XRP", "DOGE", "HYPE", "AVAX", "LINK", "SUI", "ARB", "OP", "ADA", "LTC", "BNB", "AAVE",
    "UNI", "PEPE", "kPEPE", "kBONK", "WIF", "TIA", "SEI", "APT", "NEAR", "ATOM", "DOT", "FET", "RENDER", "ONDO",
    "ENA", "PENGU", "PUMP", "TRUMP",
})


def _cap_book_impact(impact: Mapping[str, Any], max_loss_usd: float) -> Dict[str, Any]:
    """An option adds at most the most it can lose: a week's move times its delta overstates it past that point."""
    out = dict(impact)
    if not out.get("available"):
        return out
    for before, after, marginal in (("before_bad_week_usd", "after_bad_week_usd", "marginal_bad_week_usd"),
                                    ("before_stress_usd", "after_stress_usd", "marginal_stress_usd")):
        added = out.get(marginal)
        if added is None or float(added) <= max_loss_usd:
            continue
        base = float(out.get(before) or 0.0)
        out[marginal], out[after] = round(max_loss_usd, 2), round(base + max_loss_usd, 2)
        if marginal == "marginal_bad_week_usd":
            total = float(out.get("after_total_usd") or 0.0)
            pct = round((base + max_loss_usd) / total, 4) if total > 0 else out.get("after_bad_week_pct")
            out["after_bad_week_pct"] = pct
            out["marginal_bad_week_pct"] = round(float(pct or 0.0) - float(out.get("before_bad_week_pct") or 0.0), 4)
            out["summary"] = (f"Whole-book 1-in-20 bad week: -${base:,.0f} -> -${base + max_loss_usd:,.0f} "
                              f"({max_loss_usd:+,.0f} marginal, the most this option can lose).")
    return out


PRICE_BEHIND_SESSIONS = 3      # one missed night is not a dead stock; four sessions of others trading without it is


def price_behind_note(symbol: str, last_day: str, newest_day: str) -> str:
    """What to say when other stocks have newer prices than this one, as after a buyout; empty when it is current."""
    from src.data_status import sessions_behind

    if sessions_behind(last_day, newest_day) <= PRICE_BEHIND_SESSIONS:
        return ""
    return (f"{symbol} has no price after {last_day}, while other stocks have prices to {newest_day}. It may have been bought out or "
            "stopped trading, so nothing here can be traded on.")


class DecisionHubError(RuntimeError):
    """User-safe error returned as HTTP 400 by `DecisionWebApp`."""


def _probability_labels(asset_class: str = "equity") -> List[Dict[str, Any]]:
    """How far each probability and score input on the Evaluate page was checked (configs/probability_labels.json)."""
    try:
        from src.odds.labels import label

        ids = (
            ("crypto_odds", "book_bad_week", "trade_lab_fat_tail", "analogues")
            if asset_class == "crypto"
            else (
                "equity_odds_etf", "equity_odds_stock", "equity_odds_short", "book_bad_week", "market_odds", "decision_hub_rv20", "analogues",
                "screener_short_interest_bonus", "screener_macro_penalty_48h", "screener_vix_multipliers",
                "screener_gex_score",
            )
        )
        return [label(i) for i in ids]
    except Exception:
        return []


def _normalize_symbol(raw: str) -> Tuple[str, Optional[str]]:
    s = str(raw or "").strip().upper()
    if not s:
        raise DecisionHubError("Enter a stock ticker or crypto coin.")
    if s.endswith("-USD") or s.endswith("USDT") or s.endswith("-PERP"):
        coin = s.replace("-USD", "").replace("-PERP", "")
        if coin.endswith("USDT") and len(coin) > 4:
            coin = coin[:-4]
        return coin, "crypto"
    return s, None


def _norm_dir(raw: str) -> str:
    d = str(raw or "bull").strip().lower()
    if d in ("bull", "bullish", "long", "up", "buy", "call"):
        return "bull"
    if d in ("bear", "bearish", "short", "down", "sell", "put"):
        return "bear"
    raise DecisionHubError("Direction must be bull/long or bear/short.")


class DecisionHub:
    """Shared orchestrator for `/decide`: read-only against Option A/B caches; writes only to Decision Journal."""

    def __init__(
        self,
        *,
        equity_hub_loader: Optional[Callable[[], Optional[DiscoveryHub]]] = None,
        equity_best_loader: Optional[Callable[[Optional[DiscoveryHub]], Optional[BestActionBundle]]] = None,
        crypto_desk_loader: Optional[Callable[[], Optional[CryptoDesk]]] = None,
        crypto_refresh_fn: Optional[Callable[[bool], bool]] = None,
        profile_loader: Optional[Callable[[], UserProfile]] = None,
        exec_window_fn: Callable[[], Dict[str, Any]] = options_execution_window_guidance,
        cboe_fetcher: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
        ohlcv_db: Optional[str] = DEFAULT_OHLCV_DB,
        chain_db: Optional[str] = DEFAULT_CHAIN_DB,
        dolt_db: str = DEFAULT_DOLT_DB,
        journal_db: str = jmod.DEFAULT_JOURNAL_DB_PATH,
        fills_db: str = DEFAULT_FILLS_DB,
        clock: Callable[[], float] = time.time,
        pick_log_db: Optional[str] = None,
    ) -> None:
        self._equity_hub_loader = equity_hub_loader
        self._equity_best_loader = equity_best_loader
        self._crypto_desk_loader = crypto_desk_loader
        self._crypto_refresh_fn = crypto_refresh_fn
        self._profile_loader = profile_loader or load_profile
        self._exec_window_fn = exec_window_fn
        self._cboe_fetcher = cboe_fetcher
        self.ohlcv_db = ohlcv_db
        self.chain_db = chain_db
        self.dolt_db = dolt_db
        self.journal_db = journal_db
        self.fills_db = fills_db
        self.clock = clock
        self.pick_log_db = pick_log_db
        self._cached_hub: Optional[DiscoveryHub] = None
        self._cached_hub_at: float = 0.0

    def o1_fill_progress(self) -> Dict[str, Any]:
        """Return live O1 fill-experiment verdict & progress line from `fills_db`."""
        try:
            verdict = o1_fill_verdict(db_path=repo_path(self.fills_db))
            return {**verdict, "progress_line": o1_progress_line(verdict)}
        except Exception:
            return {"attempts": 0, "filled": 0, "needed": 20, "target_k": 0.35, "verdict": "COLLECTING", "progress_line": ""}

    def log_fill_attempt(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Log a 1-click limit-order attempt (filled or aborted) into `data/fills.db`."""
        try:
            return record_desk_real_fill(dict(payload), fills_db=self.fills_db)
        except (KeyError, TypeError, ValueError) as exc:
            raise DecisionHubError(str(exc)) from exc

    def _base_book_holdings(
        self,
        *,
        hub: Optional[DiscoveryHub],
        prof: Optional[UserProfile],
        open_entries: Sequence[Mapping[str, Any]],
        crypto_desk: Optional[CryptoDesk],
    ) -> Dict[str, float]:
        """Assemble current signed USD exposure across equity + crypto holdings (never reads locked shadow books)."""
        from src.odds.service import CRYPTO_BOOK_COINS, _load_open_desk_crypto_holdings

        out: Dict[str, float] = {}
        eq_usd = float(prof.tfsa_usd) if (prof and prof.tfsa_usd > 0) else 5_000.0
        core_map = dict(prof.core_holdings) if (prof and prof.core_holdings) else {}

        def _eq_last(tk: str) -> Optional[float]:
            if hub is not None and tk in hub.ohlcv and len(hub.ohlcv[tk][1]) > 0:
                px = float(hub.ohlcv[tk][1][-1])
                return px if math.isfinite(px) and px > 0 else None
            return None

        for tk, sh in core_map.items():
            px = _eq_last(tk.upper())
            if px is not None and float(sh or 0) > 0:
                out[tk.upper()] = out.get(tk.upper(), 0.0) + float(sh) * px

        if hub is not None:
            try:
                for h in hub.holdings():
                    tk = str(getattr(h, "ticker", "") or "").upper().strip()
                    src = str(getattr(h, "source", "") or "")
                    if not tk or is_target_only(src):
                        continue
                    h_shares = getattr(h, "shares", None)
                    h_weight = getattr(h, "weight", None)
                    px = _eq_last(tk)
                    if h_shares is not None and float(h_shares) > 0 and px is not None:
                        out[tk] = out.get(tk, 0.0) + float(h_shares) * px
                    elif h_weight is not None and float(h_weight) > 0:
                        out[tk] = out.get(tk, 0.0) + float(h_weight) * eq_usd
            except Exception:
                pass

        # Open journal equity + BTC/ETH/SOL positions
        for r in open_entries:
            ac = str(r.get("asset_class") or "").lower()
            sym = str(r.get("symbol") or "").upper().strip()
            if not sym or (ac == "crypto" and sym not in CRYPTO_BOOK_COINS):
                continue
            rk = max(0.0, float(r.get("max_risk_usd") or 0.0))
            if rk <= 0:
                continue
            sgn = -1.0 if str(r.get("direction") or "bull").lower() in ("bear", "short") else 1.0
            epx = float(r.get("entry_px") or 0.0)
            spx = float(r["stop_px"]) if r.get("stop_px") not in (None, "") else None
            stop_d = abs(epx - spx) / epx if (epx > 0 and spx is not None and abs(epx - spx) > 1e-9) else 0.05
            ntl = min(rk / max(0.01, stop_d), rk * 20.0)
            out[sym] = out.get(sym, 0.0) + sgn * ntl

        # Open desk crypto book (BOOK_DESK only — never touches shadow/call research books)
        paper_db = getattr(crypto_desk, "paper_db", None) if crypto_desk is not None else None
        if paper_db:
            for coin, signed_usd in _load_open_desk_crypto_holdings(
                crypto_paper_db=str(paper_db), journal_db=""
            ).items():
                out[coin] = out.get(coin, 0.0) + signed_usd
        elif self._crypto_desk_loader is None:
            for coin, signed_usd in _load_open_desk_crypto_holdings(journal_db="").items():
                out[coin] = out.get(coin, 0.0) + signed_usd

        return {k: v for k, v in out.items() if abs(v) > 1e-6}

    # ── Lazy Safe Data Loaders ────────────────────────────────────────────

    def _get_equity_hub(self, *, refresh: bool = False) -> Optional[DiscoveryHub]:
        if self._equity_hub_loader is not None:
            return self._equity_hub_loader()
        now = self.clock()
        if not refresh and self._cached_hub is not None and now - self._cached_hub_at < 300.0:
            return self._cached_hub
        try:
            # Shared with the /desk pages (src/topdown/hub.cached_hub): rebuilt only when its files change.
            self._cached_hub = cached_hub(refresh=refresh)
            self._cached_hub_at = now
        except Exception:
            return self._cached_hub
        return self._cached_hub

    def _get_equity_best(self, hub: Optional[DiscoveryHub]) -> Optional[BestActionBundle]:
        if self._equity_best_loader is not None:
            return self._equity_best_loader(hub)
        try:
            return build_best_action(hub=hub)
        except Exception:
            return None

    def _get_crypto_desk(self) -> Optional[CryptoDesk]:
        if self._crypto_desk_loader is not None:
            return self._crypto_desk_loader()
        try:
            from src.crypto_desk.web import get_app

            return get_app().desk
        except Exception:
            return None

    def _crypto_is_refreshing(self) -> bool:
        if self._crypto_desk_loader is not None:
            return False
        try:
            from src.crypto_desk.web import get_app

            return bool(getattr(get_app(), "_refreshing", False))
        except Exception:
            return False

    # ── Unified Data Freshness & Opt-In Refresh ───────────────────────────

    def freshness(self) -> Dict[str, Any]:
        """Inspect timestamps & status of equity OHLCV, option chain archive, and crypto snapshot."""
        hub = self._cached_hub
        if hub is None and self._equity_hub_loader is not None:
            hub = self._equity_hub_loader()
        desk = self._get_crypto_desk()
        snap = desk.last if desk is not None else None
        return inspect_local_freshness(
            ohlcv_db=self.ohlcv_db,
            chain_db=self.chain_db,
            equity_hub=hub,
            crypto_snap=snap,
            crypto_refreshing=self._crypto_is_refreshing(),
            now_ts=self.clock(),
        )

    def drop_equity_cache(self) -> None:
        """Forget the loaded price table, so the next answer reads the bars just stored."""
        self._cached_hub = None
        self._cached_hub_at = 0.0

    def refresh_data(self, *, target: str = "all") -> Dict[str, Any]:
        """Opt-in refresh for equity local caches and/or crypto live snapshot."""
        tgt = str(target or "all").strip().lower()
        if tgt not in ("all", "equity", "crypto"):
            raise DecisionHubError("refresh target must be 'all', 'equity', or 'crypto'.")
        started_crypto = False
        reloaded_equity = False

        if tgt in ("all", "equity"):
            self._cached_hub = None
            self._cached_hub_at = 0.0
            self._get_equity_hub(refresh=True)
            reloaded_equity = True

        if tgt in ("all", "crypto"):
            if self._crypto_refresh_fn is not None:
                started_crypto = bool(self._crypto_refresh_fn(True))
            elif self._crypto_desk_loader is not None:
                desk = self._crypto_desk_loader()
                if desk is not None:
                    try:
                        desk.refresh(force=True)
                        started_crypto = True
                    except Exception:
                        started_crypto = False
            else:
                try:
                    from src.crypto_desk.web import get_app

                    started_crypto = bool(get_app().start_refresh(force=True))
                except Exception:
                    started_crypto = False

        return {
            "target": tgt,
            "equity_reloaded": reloaded_equity,
            "crypto_refresh_started": started_crypto,
            "freshness": self.freshness(),
        }

    # ── Mode 1: Find Something For Me ─────────────────────────────────────

    def finder(self, *, asset_filter: str = "all", scheduled: bool = False) -> Dict[str, Any]:
        """Build the Opportunity Finder and record what it shows.

        `scheduled` is the evening research job's run (pick-log amendment 2026-12-03): it is flagged in the record
        and skips the open-position alerts, which are for a person looking at the page.
        """
        hub = self._get_equity_hub() if asset_filter in ("all", "equity") else None
        best = self._get_equity_best(hub) if asset_filter in ("all", "equity") else None
        desk = self._get_crypto_desk() if asset_filter in ("all", "crypto") else None
        snap = desk.last if desk is not None else None
        fresh = inspect_local_freshness(
            ohlcv_db=self.ohlcv_db,
            chain_db=self.chain_db,
            equity_hub=hub,
            crypto_snap=snap,
            crypto_refreshing=self._crypto_is_refreshing(),
            now_ts=self.clock(),
        )
        out = build_opportunity_finder(
            equity_hub=hub, equity_best=best, crypto_snap=snap, asset_filter=asset_filter, freshness=fresh,
        )
        out["asof_ms"] = int(self.clock() * 1000)
        out["execution_window"] = self._exec_window_fn()
        out["freshness"] = fresh
        try:
            # Forward record for docs/PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md; never blocks the page
            out["pick_log"] = record_picks(out, now_ms=int(out["asof_ms"]), db_path=self.pick_log_db,
                                           scheduled=scheduled)
        except Exception as exc:  # noqa: BLE001 - a recording failure must not hide the picks
            out["pick_log"] = {"error": f"{type(exc).__name__}: {exc}"}
        out["action_alerts"] = [] if scheduled else self.open_position_alerts(equity_hub=hub, crypto_desk=desk)
        return out

    # ── Mode 2: Evaluate My Idea ──────────────────────────────────────────

    def _resolve_asset_class(self, symbol: str, requested: str, hint: Optional[str]) -> str:
        req = str(requested or "auto").strip().lower()
        if req in ("equity", "stock", "options"):
            return "equity"
        if req in ("crypto", "perp"):
            return "crypto"
        if hint is not None:
            return hint
        desk = self._get_crypto_desk()
        if desk is not None and desk.last is not None and symbol in desk.last.assets:
            return "crypto"
        if symbol in KNOWN_CRYPTO_PREFIXES:
            return "crypto"
        return "equity"

    def evaluate_idea(
        self,
        *,
        symbol: str,
        asset_class: str = "auto",
        direction: str = "bull",
        horizon_days: float = 14.0,
        risk_usd: Optional[float] = None,
        stop_pct: float = 0.05,
        target_pct: Optional[float] = None,
        leverage: Optional[float] = None,
        account_type: Optional[str] = None,
        vehicle_id: Optional[str] = None,
        refresh_live_quotes: bool = False,
        signal_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate one idea. `signal_id` names the finder source it came from (None: your own idea); the gate
        checks that this exact idea is the tested rule before it will say PROCEED."""
        sym, hint = _normalize_symbol(symbol)
        dir_norm = _norm_dir(direction)
        ac = self._resolve_asset_class(sym, asset_class, hint)

        h_days = float(horizon_days)
        if not math.isfinite(h_days) or h_days <= 0.0 or h_days > 365.0:
            raise DecisionHubError("horizon_days must be between 0.25 and 365.")
        sp = float(stop_pct)
        if not math.isfinite(sp) or sp <= 0.002 or sp >= 0.80:
            raise DecisionHubError("stop_pct must be between 0.2% and 80%.")
        tp: Optional[float] = None
        if target_pct is not None:
            tp_f = float(target_pct)
            if not math.isfinite(tp_f) or tp_f <= 0.002 or tp_f > 5.0:
                raise DecisionHubError("target_pct must be between 0.2% and 500%.")
            tp = tp_f

        if ac == "crypto":
            return self._evaluate_crypto(
                coin=sym, direction=dir_norm, horizon_days=h_days, risk_usd=risk_usd,
                stop_pct=sp, target_pct=tp, leverage=leverage, vehicle_id=vehicle_id, signal_id=signal_id,
            )
        return self._evaluate_equity(
            ticker=sym, direction=dir_norm, horizon_days=h_days, risk_usd=risk_usd,
            stop_pct=sp, target_pct=tp, account_type=account_type, vehicle_id=vehicle_id,
            refresh_live_quotes=bool(refresh_live_quotes), signal_id=signal_id,
        )

    def _current_equity_picks(
        self, hub: Optional[DiscoveryHub], signal_id: Optional[str], *, stale: bool = False,
    ) -> Optional[Tuple[str, ...]]:
        """Symbols a stock Tier 1 source shows right now; None for other sources (nothing to confirm)."""
        sid = str(signal_id or "").strip().lower()
        if sid not in SLOT_SIGNAL.values():
            return None
        if stale:
            return ()
        best = self._get_equity_best(hub)
        return tuple(
            t for a in (best.actions if best is not None else [])
            if SLOT_SIGNAL.get(a.slot) == sid and a.evidence_label in ("PROVEN", "PROMISING")
            for t in a.tickers
        )

    def _evaluate_equity(
        self,
        *,
        ticker: str,
        direction: str,
        horizon_days: float,
        risk_usd: Optional[float],
        stop_pct: float,
        target_pct: Optional[float],
        account_type: Optional[str],
        vehicle_id: Optional[str],
        refresh_live_quotes: bool = False,
        signal_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        hub = self._get_equity_hub()
        prof = self._profile_loader()
        acct = str(account_type or prof.account_type or "tfsa").strip().lower()
        tfsa_eq = float(prof.tfsa_usd) if prof.tfsa_usd > 0 else 5_000.0
        tax_eq = float(prof.taxable_usd) if prof.taxable_usd > 0 else 0.0
        equity_usd = tax_eq if (acct == "taxable" and tax_eq > 0.0) else tfsa_eq
        total_equity_usd = max(equity_usd, tfsa_eq + tax_eq)
        # The profile's risk per trade, held to the share of the account the risk check accepts
        default_rk = trade_risk_limit(prof.risk_budget_usd, equity_usd)
        rk = float(risk_usd) if (risk_usd is not None and risk_usd > 0.0) else default_rk
        broker = str(prof.broker or "wealthsimple_usd")
        comm = option_commission_per_contract(broker, ticker)

        if hub is None or ticker not in hub.ohlcv:
            raise DecisionHubError(
                f"No local daily price history cached for {ticker}. Run `opt refresh` or pick a cached symbol."
            )

        dates, closes_arr, _vols = hub.ohlcv[ticker]
        closes = np.asarray(closes_arr, dtype=float)
        if len(closes) < 25:
            raise DecisionHubError(f"Insufficient price history for {ticker} ({len(closes)} bars).")

        spot_px = float(closes[-1])
        log_rets = np.diff(np.log(np.maximum(closes[-21:], 1e-9)))
        rv20 = float(np.std(log_rets, ddof=1) * math.sqrt(252.0)) if len(log_rets) >= 5 else 0.30
        rv20 = max(0.001, min(10.0, rv20))       # shown as it is; only guards against zero and a broken bar

        now_ts = self.clock()
        now_ms = int(now_ts * 1000)
        asof_date = dt.datetime.fromtimestamp(now_ts, tz=ZoneInfo("America/New_York")).date()   # an evening check is still today's

        card_dict: Optional[Dict[str, Any]] = None
        earnings_days: Optional[int] = None
        option_iv: Optional[float] = None
        try:
            card = hub.card(ticker)
            card_dict = card.to_dict() if hasattr(card, "to_dict") else None
            dossier = card.dossier
            if dossier is not None:
                ed = getattr(dossier, "days_to_earnings", None)
                if ed is None:
                    ed = getattr(dossier, "earnings_days", None)
                if isinstance(ed, (int, float)) and math.isfinite(ed):
                    earnings_days = int(ed)
                iv_val = getattr(dossier, "atm_iv", None) or getattr(dossier, "iv30", None)
                if isinstance(iv_val, (int, float)) and math.isfinite(iv_val) and iv_val > 0.0:
                    option_iv = float(iv_val) / 100.0      # the dossier's figure is always in percent
        except Exception:
            card_dict = None
        if earnings_days is None:
            earnings_days = load_upcoming_earnings_days(
                ticker, dolt_db=self.dolt_db, chain_db=self.chain_db or DEFAULT_CHAIN_DB, today=asof_date
            )

        # Real intraday highs/lows from equity_ohlcv.db for true equity stop-wick measurement
        highs, lows = load_equity_intraday_hl(ticker, dates, closes, ohlcv_db=self.ohlcv_db)

        h_bars = max(1, int(round(horizon_days * 252.0 / 365.0)))
        analogues = find_historical_analogues(
            closes, dates=dates, highs=highs, lows=lows, horizon_bars=h_bars, direction=direction,
            stop_dist_frac=stop_pct, target_dist_frac=target_pct, ann_days=252.0,
        )

        # Real option chains from chain_archive.db (+ optional opt-in live CBOE refresh)
        chain_bundle = load_equity_option_quotes(
            ticker,
            direction=direction,
            horizon_days=horizon_days,
            target_dist_frac=target_pct,
            fallback_spot=spot_px,
            chain_db=self.chain_db,
            refresh_live=refresh_live_quotes,
            cboe_fetcher=self._cboe_fetcher,
            today=asof_date,
        )
        chain_spot = chain_bundle.get("chain_spot")
        # One price for the whole answer. The option chain is often a session newer than the last stored close; pricing
        # shares and stops from Tuesday's close beside options from Wednesday's compares two different days.
        spot_as_of, spot_source = str(dates[-1])[:10], "daily close"
        chain_day = str(chain_bundle.get("snap_date") or "")[:10]
        if chain_spot is not None and float(chain_spot) > 0.0 and chain_day > spot_as_of:
            spot_px, spot_as_of, spot_source = float(chain_spot), chain_day, "option chain"
        by_exp_calls = chain_bundle.get("by_exp_calls") or {}
        by_exp_puts = chain_bundle.get("by_exp_puts") or {}
        chain_stats = chain_bundle.get("chain_stats") or {}

        # Base scenario matrix (Shares + ~90D option + debit vertical + O1 bull put)
        scenarios = build_equity_scenario_matrix(
            symbol=ticker, direction=direction, spot_px=spot_px, sigma_annual=rv20,
            horizon_days=horizon_days, risk_budget_usd=rk, max_capital_usd=equity_usd,
            stop_dist_frac=stop_pct, target_dist_frac=target_pct,
            account_type=acct, option_iv=option_iv,
            broker=broker, commission_per_contract=comm,
            option_quote_long=chain_bundle.get("long_option"),
            option_quote_spread=chain_bundle.get("debit_vertical"),
            option_quote_bull_put=chain_bundle.get("bull_put_spread"),
        )

        # Fit SVI Risk-Neutral Densities once per expiry and run Full-Chain Contract Ranker
        svi_spot = float(chain_spot) if (chain_spot is not None and float(chain_spot) > 0.0) else spot_px
        svi_fits = (
            fit_chain_svi_densities(by_exp_calls=by_exp_calls, by_exp_puts=by_exp_puts, spot_px=svi_spot)
            if (by_exp_calls or by_exp_puts)
            else {}
        )
        expiry_surface = summarize_expiry_surface(
            by_exp_calls=by_exp_calls,
            by_exp_puts=by_exp_puts,
            spot_px=svi_spot,
            earnings_days=earnings_days,
            svi_fits=svi_fits,
        )
        shares_v = next((v for v in scenarios["vehicles"] if v["id"] == "shares"), scenarios["vehicles"][0])
        chain_ranking, shortlist_vehicles = rank_equity_chain(
            symbol=ticker,
            direction=direction,
            spot_px=spot_px,
            chain_spot=float(chain_spot) if chain_spot is not None else None,
            rv20=rv20,
            horizon_days=horizon_days,
            risk_budget_usd=rk,
            max_capital_usd=equity_usd,
            target_dist_frac=target_pct,
            account_type=acct,
            broker=broker,
            comm=comm,
            cols=scenarios["columns"],
            ckpts=scenarios["checkpoints"],
            shares_vehicle=shares_v,
            by_exp_calls=by_exp_calls,
            by_exp_puts=by_exp_puts,
            svi_fits=svi_fits,
            expiry_surface=expiry_surface,
            chain_stats=chain_stats,
            legacy_long_quote=chain_bundle.get("long_option"),
            legacy_debit_quote=chain_bundle.get("debit_vertical"),
            legacy_bull_put_quote=chain_bundle.get("bull_put_spread"),
            limit_k=float(scenarios.get("calibrated_limit_k") or 0.35),
        )
        seen_vids = {str(v["id"]) for v in scenarios["vehicles"]}
        if shortlist_vehicles:
            for sv in shortlist_vehicles:
                sv_id = str(sv.get("id") or "")
                if sv_id and sv_id not in seen_vids:
                    scenarios["vehicles"].append(sv)
                    seen_vids.add(sv_id)

        if vehicle_id and str(vehicle_id).startswith("rank_long_") and vehicle_id not in seen_vids:
            # One exact contract was asked for (the cost board links to it), whether or not the ranking kept it.
            asked = find_long_contract(str(vehicle_id), by_exp_calls if direction == "bull" else by_exp_puts)
            legacy = chain_bundle.get("long_option") or {}
            if asked is not None and asked.get("contract") and asked.get("contract") == legacy.get("contract"):
                vehicle_id = "long_option_90d"
            elif asked is not None:
                up = direction == "bull"
                scenarios["vehicles"].append(build_long_option_vehicle(
                    symbol=ticker, direction=direction, spot=svi_spot, iv_default=rv20, horizon_days=horizon_days, risk_usd=rk,
                    comm=comm, k_val=float(scenarios.get("calibrated_limit_k") or 0.35), cols=scenarios["columns"],
                    ckpts=scenarios["checkpoints"], fav_idx=3 if up else 1, adv_idx=1 if up else 3,
                    option_quote_long={**asked, "chain_spot": svi_spot}, vehicle_id=str(vehicle_id)))

        sid_norm = str(signal_id or "").strip().lower()
        has_bp = any(v["id"] == "bull_put_spread" for v in scenarios["vehicles"])
        ranked_best_id = chain_ranking.get("best_vehicle_id")
        if (
            ranked_best_id
            and any(
                v["id"] == ranked_best_id and v.get("available") and not v.get("tfsa_blocked") and not v.get("over_budget")
                for v in scenarios["vehicles"]
            )
            and sid_norm not in ("core_sleeve", "equity_pullback", "spy_o1_bull_put")
        ):
            scenarios["recommended_id"] = str(ranked_best_id)

        win_info = self._exec_window_fn()
        win_code = str(win_info.get("window") or "")
        win_note = str(win_info.get("note") or "")

        steel_red = build_steelman_redteam_equity(
            direction=direction, symbol=ticker, card_dict=card_dict,
            analogues=analogues, scenario_matrix=scenarios,
            execution_window=win_code, earnings_days=earnings_days,
        )

        if sid_norm == "spy_o1_bull_put" and has_bp:
            default_vid = "bull_put_spread"
        elif sid_norm in ("core_sleeve", "equity_pullback"):
            default_vid = "shares"
        else:
            default_vid = str(scenarios["recommended_id"])
        chosen_id = vehicle_id or default_vid
        chosen_v = next((v for v in scenarios["vehicles"] if v["id"] == chosen_id), scenarios["vehicles"][0])
        is_opt_vehicle = is_option_vehicle_id(str(chosen_v["id"]))
        stale_equity = False
        try:
            stale_equity = (asof_date - dt.date.fromisoformat(str(dates[-1])[:10])).days > 4
        except ValueError:
            stale_equity = False
        if not stale_equity and "SPY" in hub.ohlcv and hub.ohlcv["SPY"][0]:
            try:
                stale_equity = (asof_date - dt.date.fromisoformat(str(hub.ohlcv["SPY"][0][-1])[:10])).days > 4
            except ValueError:
                pass
        if not stale_equity and sid_norm == "spy_o1_bull_put":
            snap_d = chain_bundle.get("snap_date")
            if not snap_d:
                stale_equity = True
            else:
                try:
                    stale_equity = (asof_date - dt.date.fromisoformat(str(snap_d)[:10])).days > 4
                except ValueError:
                    stale_equity = True
        evidence = check_idea(
            signal_id, asset_class="equity", symbol=ticker, direction=direction, vehicle_id=chosen_v["id"],
            current_symbols=self._current_equity_picks(hub, signal_id, stale=stale_equity),
        )
        ref_spot = float(chosen_v.get("chain_spot") or spot_px) if is_opt_vehicle else spot_px
        sign = 1.0 if direction == "bull" else -1.0
        stop_px = ref_spot * (1.0 - sign * stop_pct)
        target_px = ref_spot * (1.0 + sign * target_pct) if target_pct is not None else None

        # Market-Implied Outcome Distribution (SVI RND) with breakeven odds synced to `chosen_v`
        market_odds = analyze_equity_market_odds(
            symbol=ticker,
            spot_px=svi_spot,
            rv20=rv20,
            direction=direction,
            horizon_days=horizon_days,
            stop_px=svi_spot * (1.0 - sign * stop_pct),
            target_px=(svi_spot * (1.0 + sign * target_pct)) if target_pct is not None else None,
            breakeven_px=float(chosen_v["breakeven_px"]) if chosen_v.get("breakeven_px") is not None else None,
            by_exp_calls=by_exp_calls,
            by_exp_puts=by_exp_puts,
            earnings_days=earnings_days,
            quote_source=str(chain_bundle.get("quote_source") or "theoretical_bs"),
            quote_as_of=chain_bundle.get("quote_as_of"),
            svi_fits=svi_fits,
            selected_vehicle=chosen_v,
            today=asof_date,
        )

        # History odds: the registered move-size model (docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md)
        from src.odds.service import decision_hub_odds, marginal_book_bad_week, market_vs_model_vol

        history_odds = decision_hub_odds(
            ticker, direction=direction, spot_px=spot_px, horizon_days=horizon_days, stop_pct=stop_pct,
            target_pct=target_pct, vehicle=chosen_v, market_odds=market_odds, risk_budget_usd=rk,
            ohlcv_db=self.ohlcv_db,
        )
        from src.decision_hub.cost_check import build_cost_check, delta_notional_usd, hold_break_even

        cost_check = build_cost_check(
            ticker, direction=direction, vehicles=scenarios["vehicles"], selected_id=str(chosen_v["id"]),
            commission=comm, ohlcv_db=self.ohlcv_db,
        )
        chosen_iv = (
            chosen_v.get("iv")
            or (market_odds.get("iv_surface") or {}).get("atm_iv")
            or option_iv
        )
        market_vs_model = market_vs_model_vol(history_odds, chosen_iv)

        # Real Equity SPY-Beta Portfolio Stress + Marginal Whole-Book 1-in-20 Bad Week + Open Heat + Tilt
        open_entries = jmod.list_decisions(status="open", limit=200, db_path=self.journal_db)
        open_eq_entries = [r for r in open_entries if str(r.get("asset_class") or "").lower() == "equity"]
        try:
            real_holdings = hub.holdings()
        except Exception:
            real_holdings = []

        cand_notional = float(chosen_v.get("capital_required_usd") or rk / max(stop_pct, 0.01))
        delta_usd = delta_notional_usd(chosen_v) if is_opt_vehicle else None
        cand_max_loss = float(chosen_v.get("max_loss_usd") or rk)
        spy_stress = compute_equity_spy_stress(
            candidate_symbol=ticker,
            candidate_direction=direction,
            candidate_notional_usd=cand_notional,
            candidate_max_loss_usd=cand_max_loss,
            candidate_vehicle_id=str(chosen_v["id"]),
            ohlcv=hub.ohlcv,
            holdings=real_holdings,
            core_holdings=prof.core_holdings,
            open_journal_equity=open_eq_entries,
            equity_usd=total_equity_usd,
            candidate_delta_usd=delta_usd,
        )
        base_holdings = self._base_book_holdings(
            hub=hub, prof=prof, open_entries=open_entries, crypto_desk=self._get_crypto_desk(),
        )
        cand_book_usd = (delta_usd or max(cand_max_loss, cand_notional * 0.55)) if is_opt_vehicle else cand_notional
        book_impact = marginal_book_bad_week(
            base_holdings,
            candidate_ticker=ticker,
            candidate_usd=cand_book_usd,
            direction=direction,
            ohlcv_db=self.ohlcv_db,
            n_paths=6_000,
        )
        if is_opt_vehicle:
            book_impact = _cap_book_impact(book_impact, cand_max_loss)
        tilt = jmod.compute_tilt_status(now_ms=now_ms, db_path=self.journal_db)

        cat_block = earnings_days is not None and 0 <= earnings_days <= 5
        cat_warn = (earnings_days is not None and 6 <= earnings_days <= 12) or (win_code == "FED_1400_WINDOW")
        cat_note = (
            f"Earnings in {earnings_days} days — high gap & IV-crush risk."
            if earnings_days is not None and 0 <= earnings_days <= 12
            else win_note if win_code == "FED_1400_WINDOW"
            else "No earnings or FOMC blackout flagged."
        )

        # Quoted option spread when a real quote exists. No share quote is read here, so a share spread is
        # unavailable, never an assumed number.
        real_spread_bps = chosen_v.get("spread_bps") if is_opt_vehicle else None
        q_lbl = str(chosen_v.get("quote_source") or "theoretical_bs").replace("_", " ")
        exec_detail = (
            f"{win_note} · Quote source: {q_lbl}"
            + (f" ({chosen_v['quote_as_of']})" if chosen_v.get("quote_as_of") else "")
            + (f" · Broker {broker} (${comm:.2f}/ct)" if is_opt_vehicle else "")
        ).strip(" ·")

        open_heat_eq_usd = float(spy_stress.get("open_journal_heat_usd") or 0.0)
        if self.journal_db == jmod.DEFAULT_JOURNAL_DB_PATH:
            try:
                from src.structure.staging import compute_portfolio_heat

                desk_heat = compute_portfolio_heat(journal_db="")
                open_heat_eq_usd += float(desk_heat.get("total_heat_usd") or 0.0)
            except Exception:
                pass

        gate = evaluate_prebuy_gate(
            asset_class="equity", symbol=ticker, direction=direction,
            spot_px=ref_spot, stop_px=stop_px, target_px=target_px,
            horizon_days=horizon_days, risk_usd=rk, equity_usd=total_equity_usd,
            selected_vehicle=chosen_v, all_vehicles=scenarios["vehicles"],
            spread_or_slip_bps=float(real_spread_bps) if real_spread_bps is not None else None,
            execution_window_note=exec_detail,
            execution_window_bad=is_opt_vehicle and win_code == "OPEN_WIDE",
            catalyst_block=cat_block, catalyst_warn=cat_warn, catalyst_note=cat_note,
            shock_10_pct_equity=spy_stress.get("shock_m10_equity_pct"),
            asof_date=asof_date,
            open_heat_usd=open_heat_eq_usd,
            max_portfolio_heat_pct=float(prof.max_portfolio_heat_pct),
            tilt_status=tilt,
            walk_away_ladder=chosen_v.get("walk_away_ladder"),
            broker=broker,
            evidence=evidence,
            history_odds=history_odds,
            market_vs_model=market_vs_model,
            book_impact=book_impact,
        )

        exit_day = dt.date.fromisoformat(gate["walk_away_plan"]["exit_date"])
        hold_sessions = len(sessions_between(asof_date, exit_day))
        hold_be = hold_break_even(
            chosen_v, direction=direction, today=asof_date, exit_day=exit_day, sessions=hold_sessions, commission=comm,
        ) if is_opt_vehicle else None

        mkt_prob = analogues["summary"]["favorable_hit_rate"] if analogues.get("available") else None
        exec_guards: Dict[str, Any] = {}
        try:
            from src.decision_hub.execution_guards import evaluate_equity_execution_guards

            exec_guards = evaluate_equity_execution_guards(
                selected_vehicle=chosen_v,
                window_code=win_code,
                risk_usd=rk,
                spread_bps=float(real_spread_bps) if real_spread_bps is not None else None,
            )
        except Exception:
            exec_guards = {}
        return {
            "asset_class": "equity",
            "symbol": ticker,
            "direction": direction,
            "account_type": acct,
            "broker": broker,
            "commission_per_contract": comm,
            "spot_px": ref_spot,
            "ohlcv_spot_px": float(closes[-1]),
            "hold_sessions": hold_sessions,
            "hold_break_even": hold_be,
            "spot_as_of": chain_day if (is_opt_vehicle and chosen_v.get("chain_spot") and chain_day) else spot_as_of,
            "spot_source": "option chain" if (is_opt_vehicle and chosen_v.get("chain_spot") and chain_day) else spot_source,
            "price_note": price_behind_note(ticker, spot_as_of, max(str(h[0][-1])[:10] for h in hub.ohlcv.values() if len(h[0]))),
            "chain_spot_px": chain_spot,
            "quote_source": scenarios.get("quote_source"),
            "quote_as_of": scenarios.get("quote_as_of"),
            "rv20": rv20,
            "horizon_days": horizon_days,
            "risk_usd": rk,
            "stop_pct": stop_pct,
            "target_pct": target_pct,
            "market_win_prob_ref": mkt_prob,
            "market_win_prob_note": (
                "Uncalibrated reference: how often similar past setups in this same symbol reached the target "
                "first. Not a tested forecast."
            ),
            "selected_vehicle_id": chosen_v["id"],
            "market_odds": market_odds,
            "history_odds": history_odds,
            "cost_check": cost_check,
            "market_vs_model": market_vs_model,
            "book_impact": book_impact,
            "execution_guards": exec_guards,
            "o1_fill_progress": self.o1_fill_progress(),
            "labels": _probability_labels("equity"),
            "chain_ranking": chain_ranking,
            "steelman_redteam": steel_red,
            "scenarios": scenarios,
            "analogues": analogues,
            "portfolio_stress": spy_stress,
            "gate": gate,
            "evidence": evidence,
            "deep_link": "/desk",
            "asof_ms": now_ms,
        }

    def _evaluate_crypto(
        self,
        *,
        coin: str,
        direction: str,
        horizon_days: float,
        risk_usd: Optional[float],
        stop_pct: float,
        target_pct: Optional[float],
        leverage: Optional[float],
        vehicle_id: Optional[str],
        signal_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        desk = self._get_crypto_desk()
        if desk is None:
            raise DecisionHubError("Crypto desk engine is unavailable.")

        prof = desk.profile()
        equity_usd = float(desk.last.book_state.equity_usd) if desk.last is not None else float(prof.bankroll_usd)
        equity_usd = max(100.0, equity_usd)
        risk_pct = (
            max(0.25, min(20.0, float(risk_usd) / equity_usd * 100.0))
            if (risk_usd is not None and risk_usd > 0.0)
            else float(prof.risk_per_trade_pct)
        )
        side = "long" if direction == "bull" else "short"
        target_r = (target_pct / stop_pct) if (target_pct is not None and stop_pct > 0.0) else 2.0

        try:
            sim = desk.simulate_trade(
                coin,
                side=side,
                compare_both=True,
                stop_pct=stop_pct,
                target_r=target_r,
                hold_hours=horizon_days * 24.0,
                risk_pct=risk_pct,
                leverage=leverage,
            )
        except Exception as exc:
            raise DecisionHubError(str(exc)) from exc

        # Daily OHLC analogues from local crypto_market.db (with real intraday high/low!)
        now_ms = int(self.clock() * 1000)
        daily = load_perp_candles(
            coin, "1d", start_ms=int(now_ms - DAILY_LOOKBACK_DAYS * DAY_MS), db_path=desk.market_db
        )
        done = drop_incomplete_bars(daily, now_ms) if not daily.empty else pd.DataFrame()
        if not done.empty:
            dates = [
                dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
                for t in done["open_time_ms"]
            ]
            analogues = find_historical_analogues(
                done["close"].to_numpy(dtype=float),
                dates=dates,
                highs=done["high"].to_numpy(dtype=float),
                lows=done["low"].to_numpy(dtype=float),
                horizon_bars=max(1, int(round(horizon_days))),
                direction=direction,
                stop_dist_frac=stop_pct,
                target_dist_frac=target_pct if target_pct is not None else 2.0 * stop_pct,
                ann_days=365.0,
            )
        else:
            analogues = {"available": False, "reason": "No daily candles cached for analogues.", "n_found": 0, "analogues": []}

        scenarios = build_crypto_scenario_matrix(sim_result=sim)
        crypto_ranking = rank_crypto_structures(sim_result=sim, scenarios=scenarios, direction=direction)
        if crypto_ranking.get("best_vehicle_id"):
            scenarios["recommended_id"] = str(crypto_ranking["best_vehicle_id"])
        steel_red = build_steelman_redteam_crypto(direction=direction, sim_result=sim, analogues=analogues)

        chosen_id = vehicle_id or str(scenarios["recommended_id"])
        chosen_v = next((v for v in scenarios["vehicles"] if v["id"] == chosen_id), scenarios["vehicles"][0])
        evidence = check_idea(signal_id, asset_class="crypto", symbol=coin, direction=direction, vehicle_id=chosen_v["id"])
        pl = sim["primary"]["plan"]
        mc_zero = sim["primary"]["models"]["monte_carlo"]["zero_drift"]
        slip_bps = float(pl.get("entry_slip_bps") or 0.0) + float(pl.get("exit_slip_bps") or 0.0)
        orderbook = sim.get("orderbook")

        snap = desk.last
        macro_posture = snap.macro.posture if snap is not None else "DEPLOY"
        macro_block = macro_posture == "HEDGED_ONLY"
        macro_warn = macro_posture == "HALF_SIZE"
        macro_note = (
            " ".join(snap.macro.reasons) if snap is not None and snap.macro.reasons
            else f"Macro posture: {macro_posture.lower()}."
        )

        shock_m10 = next(
            (s["combined_equity_pct"] for s in (sim.get("portfolio_stress") or {}).get("shocks", []) if s["btc_shock_pct"] == -0.10),
            None,
        )

        open_entries = jmod.list_decisions(status="open", limit=200, db_path=self.journal_db)
        journal_cr_heat = sum(
            max(0.0, float(r.get("max_risk_usd") or 0.0))
            for r in open_entries
            if str(r.get("asset_class") or "").lower() == "crypto"
        )
        desk_heat = float(snap.book_state.open_risk_usd) if snap is not None else 0.0
        open_heat = max(desk_heat, journal_cr_heat)
        tilt = jmod.compute_tilt_status(now_ms=now_ms, db_path=self.journal_db)

        # Calibrated Crypto Odds (GARCH(1,1) checked on BTC/ETH; powers stop-in-noise & p_liq > 5% brakes)
        # The model needs two years of daily bars, more than the desk's Hyperliquid candles hold: read the history it
        # was checked on, as the Odds page does.
        history_odds: Dict[str, Any] = {"available": False, "reason": "Insufficient daily history for calibrated Crypto Odds."}
        odds_daily = pd.DataFrame()
        try:
            odds_daily = desk._odds_history(coin, now_ms)
        except Exception as exc:
            history_odds["reason"] = str(exc) or type(exc).__name__
        if not odds_daily.empty:
            try:
                from src.crypto_desk.odds import HORIZONS as _CR_HORIZONS, build_odds as _build_crypto_odds

                asset_obj = snap.assets.get(coin) if (snap is not None and snap.assets) else None
                max_lev = int(getattr(asset_obj, "max_leverage", 20) or 20)
                fund_hr = getattr(asset_obj, "funding_hourly", None)
                eff_lev = float(pl["leverage"]) if chosen_v["id"] == "hl_perp" else 1.0
                h_clamped = max(1, min(int(max(_CR_HORIZONS)), int(round(horizon_days))))
                co = _build_crypto_odds(
                    coin,
                    odds_daily,
                    price=float(pl["entry_px"]),
                    now_ms=now_ms,
                    horizon_days=h_clamped,
                    side=side,
                    leverage=min(float(max_lev), max(1.0, eff_lev)),
                    stop_px=float(pl["stop_px"]),
                    target_px=float(pl["target_px"]) if pl.get("target_px") is not None else None,
                    max_leverage=max_lev,
                    funding_hourly=float(fund_hr) if fund_hr is not None else None,
                    n_paths=10_000,
                )
                co["available"] = True
                history_odds = co
            except Exception as exc:
                history_odds = {"available": False, "reason": str(exc) or type(exc).__name__}

        # Marginal whole-book 1-in-20 bad week across equity + crypto holdings
        from src.odds.service import marginal_book_bad_week

        eq_hub = self._cached_hub if self._equity_hub_loader is None else self._get_equity_hub()
        eq_prof = None
        try:
            eq_prof = self._profile_loader()
        except Exception:
            eq_prof = None
        base_holdings = self._base_book_holdings(
            hub=eq_hub, prof=eq_prof, open_entries=open_entries, crypto_desk=desk,
        )
        cand_frames: Dict[str, Any] = {}
        coin_bars = drop_incomplete_bars(odds_daily, now_ms) if not odds_daily.empty else done
        if not coin_bars.empty:
            c_dates = [
                dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).date().isoformat()
                for t in coin_bars["open_time_ms"]
            ]
            cand_frames[coin] = pd.DataFrame({"date": c_dates, "close": coin_bars["close"].to_numpy(dtype=float)}).drop_duplicates(
                subset=["date"], keep="last"
            )
        is_coin_option = chosen_v["id"] == "deribit_option"
        cand_book_usd = float(
            (chosen_v.get("delta_notional_usd") if is_coin_option else chosen_v.get("notional_usd"))
            or pl.get("notional_usd") or pl.get("risk_usd") or 0.0
        )
        book_impact = marginal_book_bad_week(
            base_holdings,
            candidate_ticker=coin,
            candidate_usd=cand_book_usd,
            direction=direction,
            ohlcv_db=self.ohlcv_db,
            crypto_db=desk.market_db,
            crypto_frames=cand_frames or None,
            n_paths=6_000,
        )
        if is_coin_option:
            book_impact = _cap_book_impact(book_impact, float(chosen_v["max_loss_usd"]))

        gate = evaluate_prebuy_gate(
            asset_class="crypto", symbol=coin, direction=direction,
            spot_px=float(pl["entry_px"]), stop_px=float(pl["stop_px"]), target_px=pl.get("target_px"),
            horizon_days=horizon_days, risk_usd=float(pl["risk_usd"]), equity_usd=equity_usd,
            selected_vehicle=chosen_v, all_vehicles=scenarios["vehicles"],
            spread_or_slip_bps=chosen_v.get("spread_bps") if is_coin_option else slip_bps,
            execution_window_note=(
                "Deribit's own bid and ask; open 24/7."
                if is_coin_option
                else f"24/7 Hyperliquid book ({pl['slippage_source']}); use post-only Maker ALO limits."
            ),
            execution_window_bad=False,
            catalyst_block=macro_block, catalyst_warn=macro_warn, catalyst_note=macro_note,
            liq_trap=bool(pl.get("liq_trap")) and chosen_v["id"] == "hl_perp",
            shock_10_pct_equity=float(shock_m10) if shock_m10 is not None else None,
            asof_date=dt.datetime.fromtimestamp(self.clock(), tz=dt.timezone.utc).date(),
            open_heat_usd=open_heat,
            max_portfolio_heat_pct=float(prof.max_portfolio_heat_pct),
            tilt_status=tilt,
            orderbook_analysis=None if is_coin_option else orderbook,      # the perp's book says nothing of the option's
            broker="hyperliquid",
            evidence=evidence,
            history_odds=history_odds,
            book_impact=book_impact,
        )

        line_geometry: Dict[str, Any] = {}
        try:
            from src.decision_hub.execution_guards import evaluate_crypto_line_geometry

            line_geometry = evaluate_crypto_line_geometry(
                coin=coin,
                side="long" if direction == "bull" else "short",
                entry_px=float(pl["entry_px"]),
                stop_px=float(pl["stop_px"]),
                target_px=float(pl["target_px"]) if pl.get("target_px") else None,
                daily_df=done,
            )
        except Exception:
            line_geometry = {}

        return {
            "asset_class": "crypto",
            "symbol": coin,
            "direction": direction,
            "account_type": "crypto_perp",
            "broker": "hyperliquid",
            "spot_px": float(pl["entry_px"]),
            "rv20": sim.get("rv20"),
            "horizon_days": horizon_days,
            "risk_usd": float(pl["risk_usd"]),
            "risk_pct": float(pl["risk_pct"]),
            "leverage": float(pl["leverage"]),
            "stop_pct": stop_pct,
            "target_pct": pl.get("target_dist_frac"),
            "market_win_prob_ref": float(mc_zero["p_profit"]),
            "market_win_prob_note": "Uncalibrated reference: a zero-drift simulation that assumes no edge. Not a forecast.",
            "selected_vehicle_id": chosen_v["id"],
            "history_odds": history_odds,
            "book_impact": book_impact,
            "line_geometry": line_geometry,
            "labels": _probability_labels("crypto"),
            "crypto_structure_ranking": crypto_ranking,
            "steelman_redteam": steel_red,
            "scenarios": scenarios,
            "analogues": analogues,
            "orderbook": orderbook,
            "portfolio_stress": sim.get("portfolio_stress"),
            "gate": gate,
            "evidence": evidence,
            "crypto_summary": {
                "mc_zero_drift": mc_zero,
                "required_edge": sim["primary"]["required_edge"],
                "mirror_highlights": (sim.get("mirror_summary") or {}).get("highlights", []),
                "compass_counts": (sim.get("compass") or {}).get("counts", {}),
                "btc_beta": (sim.get("portfolio_stress") or {}).get("candidate_btc_beta"),
                "orderbook": orderbook,
            },
            "deep_link": "/crypto#tab=trade",
            "asof_ms": now_ms,
        }

    # ── 1-Click Crypto Paper Book Handoff (Desk Book Only; Never Touches Shadow/Call) ──

    def stage_crypto(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Stage a manual crypto perp ticket via `CryptoDesk.stage_manual` without touching shadow/call logs."""
        desk = self._get_crypto_desk()
        if desk is None:
            raise DecisionHubError("Crypto desk engine is unavailable.")
        coin, _ = _normalize_symbol(str(payload.get("coin") or payload.get("symbol") or ""))
        dir_norm = _norm_dir(str(payload.get("direction") or payload.get("side") or "bull"))
        side = "long" if dir_norm == "bull" else "short"
        raw_stop = payload.get("stop_px")
        if raw_stop is None or raw_stop == "":
            raise DecisionHubError("stop_px is required to stage on Crypto Paper Book.")
        stop_px = float(raw_stop)
        raw_tgt = payload.get("target_px")
        target_px = float(raw_tgt) if (raw_tgt is not None and raw_tgt != "") else None
        hold_hours = float(payload.get("hold_hours") or (float(payload.get("horizon_days") or 3.0) * 24.0))
        risk_pct = float(payload["risk_pct"]) if payload.get("risk_pct") not in (None, "") else None
        leverage = float(payload["leverage"]) if payload.get("leverage") not in (None, "") else None
        order_mode = str(payload.get("order_mode") or "") or None
        try:
            ticket = desk.stage_manual(
                coin,
                side,
                stop_px=stop_px,
                target_px=target_px,
                hold_hours=hold_hours,
                risk_pct=risk_pct,
                leverage=leverage,
                order_mode=order_mode,
            )
        except Exception as exc:
            raise DecisionHubError(str(exc)) from exc
        return {"staged": True, "ticket": ticket_payload(ticket)}

    def open_crypto_paper(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Commit a previously staged crypto ticket into the Desk paper book (`BOOK_DESK` only)."""
        desk = self._get_crypto_desk()
        if desk is None:
            raise DecisionHubError("Crypto desk engine is unavailable.")
        ticket_id = str(payload.get("ticket_id") or "").strip()
        if not ticket_id:
            raise DecisionHubError("ticket_id is required.")
        reason = str(payload.get("reason") or payload.get("override_reason") or "").strip() or None
        try:
            pid = desk.open_paper(ticket_id, override_reason=reason)
        except Exception as exc:
            raise DecisionHubError(str(exc)) from exc
        return {"opened": True, "position_id": int(pid)}

    # ── Mode 3: Auto-Marked Open Positions, Action Alerts & Scorecard ─────

    def _collect_open_marks(
        self,
        open_rows: List[Dict[str, Any]],
        *,
        equity_hub: Optional[DiscoveryHub],
        crypto_desk: Optional[CryptoDesk],
    ) -> Tuple[
        Dict[str, Tuple[float, Optional[str]]],
        Dict[str, Tuple[float, Optional[str], str]],
        Dict[str, Optional[int]],
        Optional[str],
    ]:
        eq_marks: Dict[str, Tuple[float, Optional[str]]] = {}
        cr_marks: Dict[str, Tuple[float, Optional[str], str]] = {}
        earn_map: Dict[str, Optional[int]] = {}
        today = dt.datetime.fromtimestamp(self.clock(), tz=dt.timezone.utc).date()

        eq_syms = sorted({str(r["symbol"]).upper() for r in open_rows if str(r.get("asset_class") or "").lower() == "equity"})
        cr_syms = sorted({str(r["symbol"]).upper() for r in open_rows if str(r.get("asset_class") or "").lower() == "crypto"})

        if eq_syms:
            hub = equity_hub if equity_hub is not None else self._cached_hub
            missing_eq: List[str] = []
            for sym in eq_syms:
                if hub is not None and sym in hub.ohlcv and len(hub.ohlcv[sym][1]) > 0:
                    ds, cs, _ = hub.ohlcv[sym]
                    eq_marks[sym] = (float(cs[-1]), str(ds[-1])[:10] if ds else None)
                else:
                    missing_eq.append(sym)
                earn_map[sym] = load_upcoming_earnings_days(
                    sym, dolt_db=self.dolt_db, chain_db=self.chain_db or DEFAULT_CHAIN_DB, today=today
                )
            if missing_eq and self.ohlcv_db:
                full_eq = repo_path(self.ohlcv_db)
                if os.path.exists(full_eq):
                    try:
                        con = sqlite3.connect(f"file:{full_eq}?mode=ro", uri=True, timeout=5.0)
                        try:
                            for sym in missing_eq:
                                row = con.execute(
                                    "SELECT date, close FROM ohlcv WHERE ticker = ? ORDER BY date DESC LIMIT 1",
                                    (sym,),
                                ).fetchone()
                                if row and row[1] is not None and float(row[1]) > 0.0:
                                    eq_marks[sym] = (float(row[1]), str(row[0])[:10])
                        finally:
                            con.close()
                    except sqlite3.Error:
                        pass

        macro_posture: Optional[str] = None
        if cr_syms or crypto_desk is not None:
            desk = crypto_desk if crypto_desk is not None else self._get_crypto_desk()
            snap = desk.last if desk is not None else None
            if snap is not None:
                macro_posture = str(snap.macro.posture)
            cr_marks = jmod.crypto_marks_from_desk(desk, cr_syms)

        return eq_marks, cr_marks, earn_map, macro_posture

    def _collect_thesis_health_context(
        self,
        open_rows: Sequence[Mapping[str, Any]],
        *,
        crypto_desk: Optional[CryptoDesk],
    ) -> Tuple[Optional[str], List[Dict[str, Any]], Dict[str, float], Dict[str, float]]:
        """Collect offline regime posture, policy markets, crypto funding & symbol IV ratios for Thesis Health alerts."""
        cur_regime: Optional[str] = None
        policy_markets: List[Dict[str, Any]] = []
        cr_funding: Dict[str, float] = {}
        iv_ratios: Dict[str, float] = {}

        if not open_rows:
            return cur_regime, policy_markets, cr_funding, iv_ratios

        try:
            from src.regime_router import build_cross_asset_regime

            xr = build_cross_asset_regime(ohlcv_db=self.ohlcv_db or DEFAULT_OHLCV_DB)
            cur_regime = str(xr.get("posture") or "") or None
            policy_markets = list(xr.get("policy_markets") or [])
            cr_st = xr.get("crypto") or {}
            if cr_st.get("btc_funding_apr") is not None:
                cr_funding["BTC"] = float(cr_st["btc_funding_apr"])
            if cr_st.get("eth_funding_apr") is not None:
                cr_funding["ETH"] = float(cr_st["eth_funding_apr"])
        except Exception:
            pass

        if crypto_desk is not None and crypto_desk.last is not None:
            for coin, asset in (crypto_desk.last.assets or {}).items():
                f_apr = getattr(asset, "funding_apr_simple", None)
                if f_apr is not None and math.isfinite(float(f_apr)):
                    cr_funding[str(coin).upper()] = float(f_apr) * 100.0 if abs(float(f_apr)) < 3.0 else float(f_apr)

        # Latest front_iv / rv20 ratio for open equity option rows (offline local DBs)
        opt_syms = sorted({
            str(r["symbol"]).upper()
            for r in open_rows
            if str(r.get("asset_class") or "").lower() == "equity"
            and str(r.get("vehicle") or "").lower() in jmod.OPTION_JOURNAL_VEHICLES
        })
        if opt_syms:
            try:
                from src.decision_hub.thesis_engine import _load_latest_ohlcv_snapshot, _load_symbol_chain_vol

                for sym in opt_syms:
                    ch = _load_symbol_chain_vol(sym)
                    sn = _load_latest_ohlcv_snapshot(sym, ohlcv_db=self.ohlcv_db or DEFAULT_OHLCV_DB)
                    fiv = ch.get("front_iv")
                    rv = sn.get("rv20")
                    if fiv is not None and rv is not None and float(rv) > 0.02:
                        iv_ratios[sym] = round(float(fiv) / float(rv), 3)
            except Exception:
                pass

        return cur_regime, policy_markets, cr_funding, iv_ratios

    def open_position_alerts(
        self,
        *,
        equity_hub: Optional[DiscoveryHub] = None,
        crypto_desk: Optional[CryptoDesk] = None,
    ) -> List[Dict[str, Any]]:
        open_rows = jmod.list_decisions(status="open", db_path=self.journal_db)
        if not open_rows:
            return []
        eq_marks, cr_marks, earn_map, macro_posture = self._collect_open_marks(
            open_rows, equity_hub=equity_hub, crypto_desk=crypto_desk
        )
        cur_reg, pm_list, cr_fund, iv_map = self._collect_thesis_health_context(
            open_rows, crypto_desk=crypto_desk
        )
        today = dt.datetime.fromtimestamp(self.clock(), tz=dt.timezone.utc).date()
        _, alerts = jmod.mark_open_decisions(
            open_rows,
            equity_marks=eq_marks,
            crypto_marks=cr_marks,
            earnings_days_by_symbol=earn_map,
            crypto_macro_posture=macro_posture,
            current_regime_posture=cur_reg,
            policy_markets=pm_list,
            crypto_funding_by_coin=cr_fund,
            symbol_iv_ratio_by_ticker=iv_map,
            today=today,
        )
        return alerts

    def journal_overview(self) -> Dict[str, Any]:
        open_rows = jmod.list_decisions(status="open", db_path=self.journal_db)
        hub = self._get_equity_hub() if any(str(r.get("asset_class") or "").lower() == "equity" for r in open_rows) else self._cached_hub
        desk = self._get_crypto_desk() if any(str(r.get("asset_class") or "").lower() == "crypto" for r in open_rows) else None
        eq_marks, cr_marks, earn_map, macro_posture = self._collect_open_marks(
            open_rows, equity_hub=hub, crypto_desk=desk
        )
        cur_reg, pm_list, cr_fund, iv_map = self._collect_thesis_health_context(
            open_rows, crypto_desk=desk
        )
        now_ts = self.clock()
        today = dt.datetime.fromtimestamp(now_ts, tz=dt.timezone.utc).date()
        marked_open, alerts = jmod.mark_open_decisions(
            open_rows,
            equity_marks=eq_marks,
            crypto_marks=cr_marks,
            earnings_days_by_symbol=earn_map,
            crypto_macro_posture=macro_posture,
            current_regime_posture=cur_reg,
            policy_markets=pm_list,
            crypto_funding_by_coin=cr_fund,
            symbol_iv_ratio_by_ticker=iv_map,
            today=today,
        )
        return {
            "open": marked_open,
            "action_alerts": alerts,
            "closed": jmod.list_decisions(status="closed", db_path=self.journal_db),
            "scorecard": jmod.compute_scorecard(db_path=self.journal_db, now_ms=int(now_ts * 1000)),
            "meta": {
                "sources": list(jmod.VALID_SOURCES),
                "thesis_tags": list(jmod.VALID_THESIS_TAGS),
                "thesis_types": list(jmod.VALID_THESIS_TYPES),
                "vehicles": list(jmod.VALID_VEHICLES),
            },
        }

    def notify_open_positions(
        self,
        *,
        dry_run: bool = False,
        chans: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Opt-in open-position alert sender (reuses `src.trade_alerts` Discord/Telegram webhooks)."""
        alerts = self.open_position_alerts()
        return send_open_position_alerts(alerts, dry_run=bool(dry_run), chans=chans)

    def log_entry(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        source = signal_status(str(payload.get("signal_id") or "my_idea"))
        if source["status"] in ("CLOSED", "NULL"):
            raise DecisionHubError(
                f"{source['title']}: its test is closed without a pass, so it cannot be logged as a trade. {source['finding']}"
            )
        try:
            row = jmod.log_decision(
                asset_class=str(payload.get("asset_class") or ""),
                symbol=str(payload.get("symbol") or ""),
                direction=str(payload.get("direction") or ""),
                vehicle=str(payload.get("vehicle") or "other"),
                source=str(payload.get("source") or "my_idea"),
                thesis_tag=str(payload.get("thesis_tag") or "other"),
                conviction=int(payload.get("conviction") or 2),
                thesis=str(payload.get("thesis") or ""),
                entry_px=float(payload["entry_px"]),
                max_risk_usd=float(payload["max_risk_usd"]),
                stop_px=float(payload["stop_px"]) if payload.get("stop_px") not in (None, "") else None,
                target_px=float(payload["target_px"]) if payload.get("target_px") not in (None, "") else None,
                exit_date=str(payload.get("exit_date") or "") or None,
                mode=str(payload.get("mode") or "paper"),
                gate_verdict=str(payload.get("gate_verdict") or ""),
                gate_pass_count=int(payload.get("gate_pass_count") or 0),
                user_win_prob=float(payload["user_win_prob"]) if payload.get("user_win_prob") not in (None, "") else None,
                market_win_prob=float(payload["market_win_prob"]) if payload.get("market_win_prob") not in (None, "") else None,
                odds_p_stop=float(payload["odds_p_stop"]) if payload.get("odds_p_stop") not in (None, "") else None,
                odds_p_target_first=float(payload["odds_p_target_first"]) if payload.get("odds_p_target_first") not in (None, "") else None,
                odds_bad_week_pct=float(payload["odds_bad_week_pct"]) if payload.get("odds_bad_week_pct") not in (None, "") else None,
                odds_book_marginal_usd=float(payload["odds_book_marginal_usd"]) if payload.get("odds_book_marginal_usd") not in (None, "") else None,
                odds_market_vs_model=float(payload["odds_market_vs_model"]) if payload.get("odds_market_vs_model") not in (None, "") else None,
                thesis_type=str(payload.get("thesis_type") or "") or None,
                invalidation_note=str(payload.get("invalidation_note") or "") or None,
                counter_thesis=str(payload.get("counter_thesis") or "") or None,
                regime_at_entry=str(payload.get("regime_at_entry") or "") or None,
                catalyst_trigger=str(payload.get("catalyst_trigger") or "") or None,
                now_ms=int(self.clock() * 1000),
                db_path=self.journal_db,
            )
            return {"id": row["id"], "row": row}
        except (KeyError, TypeError, ValueError) as exc:
            raise DecisionHubError(str(exc)) from exc

    def close_entry(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        try:
            now_ms = int(self.clock() * 1000)
            row = jmod.close_decision(
                int(payload["id"]),
                pnl_usd=float(payload["pnl_usd"]),
                exit_px=float(payload["exit_px"]) if payload.get("exit_px") not in (None, "") else None,
                underlying_exit_px=(
                    float(payload["underlying_exit_px"])
                    if payload.get("underlying_exit_px") not in (None, "")
                    else None
                ),
                used_limit=bool(payload.get("used_limit", True)),
                honored_stop=bool(payload.get("honored_stop", True)),
                honored_time=bool(payload.get("honored_time", True)),
                chased_fomo=bool(payload.get("chased_fomo", False)),
                lesson=str(payload.get("lesson") or ""),
                now_ms=now_ms,
                db_path=self.journal_db,
            )
            return {"row": row, "scorecard": jmod.compute_scorecard(db_path=self.journal_db, now_ms=now_ms)}
        except (KeyError, TypeError, ValueError) as exc:
            raise DecisionHubError(str(exc)) from exc

    def catalyst_theses(self, *, use_ai: bool = False) -> Dict[str, Any]:
        """Cross-asset Macro/Vol/Trend Regime Router + Catalyst Thesis Radar (offline-safe)."""
        from src.decision_hub.thesis_engine import build_catalyst_theses

        prof_acct = "tfsa"
        try:
            prof = self._profile_loader()
            prof_acct = str(getattr(prof, "account_type", "tfsa") or "tfsa")
        except Exception:
            pass

        pred_divs: List[Dict[str, Any]] = []
        try:
            desk = self._get_crypto_desk()
            snap = desk.last if desk is not None else None
            pb = getattr(snap, "pred_bridge", None) if snap is not None else None
            if pb is not None:
                for d in getattr(pb, "divergences", ()) or ():
                    pred_divs.append({
                        "coin": getattr(d, "coin", "BTC"),
                        "question": getattr(d, "question", ""),
                        "divergence_pts": getattr(d, "divergence_pts", None),
                    })
        except Exception:
            pass

        return build_catalyst_theses(
            ohlcv_db=self.ohlcv_db or DEFAULT_OHLCV_DB,
            account_type=prof_acct,
            pred_bridge_divergences=pred_divs or None,
            use_ai=bool(use_ai),
        )

    def plan_thesis(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        """Turn any user news/political/macro catalyst prompt into a structured 5-part Thesis Card."""
        from src.decision_hub.thesis_engine import plan_custom_thesis

        try:
            raw_h = payload.get("horizon_days")
            h_days = int(float(raw_h)) if (raw_h is not None and raw_h != "") else None
            return plan_custom_thesis(
                prompt=str(payload.get("prompt") or ""),
                symbol=str(payload.get("symbol") or "") or None,
                direction=str(payload.get("direction") or "") or None,
                horizon_days=h_days,
                account_type=str(payload.get("account_type") or "tfsa"),
                use_ai=bool(payload.get("use_ai", False)),
                ohlcv_db=self.ohlcv_db or DEFAULT_OHLCV_DB,
            )
        except ValueError as exc:
            raise DecisionHubError(str(exc)) from exc


__all__ = ["DecisionHub", "DecisionHubError"]
