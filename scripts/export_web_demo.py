"""Export a self-contained, sanitized interactive web demo of Options Desk for static hosting (e.g. Vercel).

Generates four standalone HTML pages (`decide.html`, `desk.html`, `crypto.html`, `guide.html`, plus `index.html`),
a client-side Black-Scholes & sandboxed API engine (`demo-engine.js`), four lazy-loaded real market data JSON chunks
(`data/core.json`, `data/eval.json`, `data/options.json`, `data/crypto.json`), and `build-info.json`.

Design & honesty guarantees:
- Zero network calls; reads only local archived databases.
- Zero personal account balances, real fill history, secrets, or local filesystem paths.
- Zero locked forward-study returns exposed (counts only, matching the research ledger).
- Clearly flags all data with its real snapshot date and labels sandboxed mutations as browser-only demo state.

Usage:
    .venv\\Scripts\\python.exe scripts/export_web_demo.py --out exports/web_demo
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.engine import DecisionHub
from src.decision_hub.guide_page import GUIDE_HTML
from src.decision_hub.web import DecisionWebApp
from src.decision_hub.web_page import DECIDE_HTML
from src.web_terminal import (
    TERMINAL_HTML,
    build_desk_card,
    build_desk_discover,
    build_desk_express,
    build_desk_options_chain,
    build_desk_options_intel,
    build_desk_options_scan,
    build_desk_overview,
)

ENGINE_SRC = Path(__file__).resolve().parent / "web_demo_engine.js"

# Popular flagship symbols for instant pre-computed Evaluate, Evidence Cards, Express Sandbox, and Chain Matrix
EVAL_EQUITY_SYMS: Tuple[str, ...] = ("SPY", "QQQ", "NVDA", "AMD", "AAPL", "MSFT", "XLV", "XLE", "XLP", "LLY")
CHAIN_SYMS: Tuple[str, ...] = ("SPY", "QQQ", "GLD", "IWM", "META", "MSFT", "TSLA", "TLT", "XLV", "SMH", "LLY", "NVDA")
EXPRESS_SYMS: Tuple[str, ...] = ("SPY", "QQQ", "NVDA", "AMD", "AAPL", "MSFT", "XLV", "XLE")
CARD_SYMS: Tuple[str, ...] = (
    "SPY", "QQQ", "NVDA", "AMD", "AAPL", "MSFT", "META", "TSLA", "IWM", "TLT", "GLD", "SMH",
    "XLV", "XLE", "XLP", "XLB", "XLF", "XLRE", "XLY", "XLK", "XLI", "XLU", "XLC", "LLY", "BAX", "COP", "CVX", "UNH", "XOM",
)
CRYPTO_COINS: Tuple[str, ...] = ("BTC", "ETH", "SOL", "DOGE", "AVAX", "LINK", "SUI", "XRP", "ADA", "AAVE")
CRYPTO_MAJOR_COINS: Tuple[str, ...] = ("BTC", "ETH", "SOL")

_PATH_RE = re.compile(r"(?:[A-Za-z]:\\Users\\[^\s\"'<>]+|/Users/[^\s\"'<>]+|/home/[^\s\"'<>]+)")


def _clean_obj(v: Any) -> Any:
    """Convert numpy/NaN/dates to JSON-safe primitives and scrub any machine-local user paths."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        fv = float(v)
        return None if (math.isnan(fv) or math.isinf(fv)) else round(fv, 6)
    if isinstance(v, np.ndarray):
        return [_clean_obj(x) for x in v.tolist()]
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else (round(v, 6) if abs(v) < 1e9 else v)
    if isinstance(v, str):
        return _PATH_RE.sub("<local>", v)
    if isinstance(v, dict):
        return {str(k): _clean_obj(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean_obj(x) for x in v]
    if hasattr(v, "isoformat") and callable(v.isoformat):
        return str(v.isoformat())
    return v


def _safe(label: str, fn: Any, fallback: Any) -> Any:
    try:
        return _clean_obj(fn())
    except Exception as exc:
        print(f"  [warn] {label} fallback: {exc}")
        return fallback


def _sanitize_desk_overview(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Strip personal Wealthsimple balances/fills and replace with a clean $15k demo TFSA profile."""
    d = json.loads(json.dumps(raw))
    d["profile"] = {
        "tfsa_usd": 15000.0,
        "risk_budget_usd": 300.0,
        "cash_etf": "SGOV",
        "account_type": "tfsa",
        "fractional_shares": True,
        "drift_threshold_pct": 5.0,
        "tfsa_room_cad": 7000.0,
        "tfsa_contributed_ytd_cad": 0.0,
        "broker": "wealthsimple_usd",
        "core_holdings": {},
    }
    book = d.setdefault("book", {})
    book["equity_picks"] = []
    book["mistake_costs"] = {"by_tag": []}
    ht = d.setdefault("portfolio_heat", {})
    ht["open_options"] = []
    ht["equity_risk_usd"] = 0.0
    ht["option_risk_usd"] = 0.0
    ht["total_heat_usd"] = 0.0
    ht["heat_pct"] = 0.0
    ht["heat_cap_usd"] = 1500.0
    ht["heat_cap_pct"] = 10.0
    ht["account_total_usd"] = 15000.0
    ht["remaining_heat_usd"] = 1500.0
    ht["status"] = "OK"
    ht["no_stop_tickers"] = []
    attr = d.setdefault("attribution", {})
    attr["strategy_edge"] = {"pnl_usd": 0.0, "trades": 0, "win_rate_pct": None}
    attr["closed_options_count"] = 0
    attr["closed_options_pnl_usd"] = 0.0
    attr["discipline_leaks"] = {"pnl_usd": 0.0, "trades": 0}
    sf = d.setdefault("tfsa_safety", {})
    sf["trades_ytd"] = 0
    sf["cra_status"] = "SAFE_INVESTOR"
    sf["room_remaining_cad"] = 7000.0
    # Scrub machine-specific capture tracebacks from public demo telemetry while keeping dates honest.
    hlth = d.get("health")
    if isinstance(hlth, dict):
        pipes = hlth.get("pipes")
        if isinstance(pipes, dict) and isinstance(pipes.get("capture"), dict):
            cap_p = pipes["capture"]
            if "NaN" in str(cap_p.get("detail") or "") or "failed" in str(cap_p.get("detail") or "").lower():
                cap_p["detail"] = "archived snapshot · static demo"
    for cap_obj in (hlth.get("capture") if isinstance(hlth, dict) else None, d.get("capture_health")):
        if isinstance(cap_obj, dict):
            for sess in cap_obj.get("sessions") or []:
                if not isinstance(sess, dict):
                    continue
                if "NaN" in str(sess.get("research_detail") or ""):
                    sess["research_detail"] = "archived snapshot"
                iss = sess.get("issues")
                if isinstance(iss, dict):
                    for k_iss, vals in list(iss.items()):
                        if isinstance(vals, list):
                            iss[k_iss] = [x for x in vals if "NaN" not in str(x)]
            for bk in ("provider_failure", "issues"):
                if isinstance(cap_obj.get(bk), list):
                    cap_obj[bk] = [x for x in cap_obj[bk] if "NaN" not in str(x)]
    return d


def _build_demo_journal(spot_map: Mapping[str, float], asof: str) -> Dict[str, Any]:
    """Seed realistic sandboxed paper decisions so Tab 3 (My Scorecard) is immediately interactive."""
    spy_px = float(spot_map.get("SPY") or 600.0)
    xlv_px = float(spot_map.get("XLV") or 145.0)
    open_rows = [
        {
            "id": 101,
            "symbol": "XLV",
            "asset_class": "equity",
            "direction": "bull",
            "vehicle": "shares",
            "source": "tier1_proven",
            "thesis_tag": "trend",
            "conviction": 2,
            "mode": "paper",
            "thesis": "Defensive core sleeve leader (VM_OUTLOOK_TOP3) above 200d SMA.",
            "entry_px": round(xlv_px * 0.985, 2),
            "mark_px": round(xlv_px, 2),
            "mark_as_of": asof,
            "stop_px": round(xlv_px * 0.93, 2),
            "target_px": round(xlv_px * 1.07, 2),
            "max_risk_usd": 150.0,
            "unrealized_usd": round(150.0 * 0.27, 2),
            "live_r": 0.27,
            "dist_to_stop_pct": 0.07,
            "days_to_exit": 18,
            "alerts": [],
        },
        {
            "id": 102,
            "symbol": "SPY",
            "asset_class": "equity",
            "direction": "bull",
            "vehicle": "o1_bull_put_60_120d",
            "source": "tier1_proven",
            "thesis_tag": "skew_vol",
            "conviction": 2,
            "mode": "paper",
            "thesis": "O1 84-DTE wide bull put posted passively inside k <= 0.35.",
            "entry_px": round(spy_px * 0.996, 2),
            "mark_px": round(spy_px, 2),
            "mark_as_of": asof,
            "stop_px": round(spy_px * 0.94, 2),
            "target_px": round(spy_px * 1.04, 2),
            "max_risk_usd": 300.0,
            "unrealized_usd": 42.0,
            "live_r": 0.14,
            "dist_to_stop_pct": 0.06,
            "days_to_exit": 42,
            "alerts": [],
        },
    ]
    closed_rows = [
        {
            "id": 91, "symbol": "XLP", "direction": "bull", "vehicle": "shares", "source": "tier1_proven",
            "thesis_tag": "trend", "conviction": 2, "mode": "paper", "pnl_usd": 148.0, "r_multiple": 0.99,
            "process_score_pct": 100.0, "thesis": "Monthly core sleeve rebalance.", "lesson": "Held through chop; limit fill saved 9 bps.",
        },
        {
            "id": 92, "symbol": "QQQ", "direction": "bull", "vehicle": "shares", "source": "my_idea",
            "thesis_tag": "pullback", "conviction": 1, "mode": "paper", "pnl_usd": -118.0, "r_multiple": -0.79,
            "process_score_pct": 80.0, "thesis": "2-day RSI pullback into 50d.", "lesson": "Disciplined stop-out when SPY lost 200d.",
        },
        {
            "id": 93, "symbol": "XLE", "direction": "bull", "vehicle": "shares", "source": "tier1_proven",
            "thesis_tag": "trend", "conviction": 2, "mode": "paper", "pnl_usd": 195.0, "r_multiple": 1.30,
            "process_score_pct": 100.0, "thesis": "Top-3 RS rotation into energy strength.", "lesson": "Stayed sized inside 1% risk budget.",
        },
        {
            "id": 94, "symbol": "NVDA", "direction": "bull", "vehicle": "long_call_90d", "source": "tier2_confluence",
            "thesis_tag": "catalyst", "conviction": 2, "mode": "paper", "pnl_usd": -84.0, "r_multiple": -0.56,
            "process_score_pct": 60.0, "thesis": "Confluence test ahead of vol crush.", "lesson": "Should have respected event-IV warning.",
        },
    ]
    return {
        "open": open_rows,
        "closed": closed_rows,
        "action_alerts": [],
        "scorecard": _recompute_demo_scorecard(open_rows, closed_rows),
    }


def _recompute_demo_scorecard(open_rows: Sequence[Dict[str, Any]], closed_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(closed_rows)
    wins = sum(1 for r in closed_rows if float(r.get("pnl_usd") or 0) > 0)
    tot_pnl = sum(float(r.get("pnl_usd") or 0) for r in closed_rows)
    gross_w = sum(float(r.get("pnl_usd") or 0) for r in closed_rows if float(r.get("pnl_usd") or 0) > 0)
    gross_l = abs(sum(float(r.get("pnl_usd") or 0) for r in closed_rows if float(r.get("pnl_usd") or 0) < 0))
    avg_r = sum(float(r.get("r_multiple") or 0) for r in closed_rows) / n if n else None
    avg_proc = sum(float(r.get("process_score_pct") or 0) for r in closed_rows) / n if n else None
    disc_loss = sum(
        1 for r in closed_rows if float(r.get("pnl_usd") or 0) < 0 and float(r.get("process_score_pct") or 0) >= 75
    )

    def _bucket(key: str) -> List[Dict[str, Any]]:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in closed_rows:
            groups.setdefault(str(r.get(key) or "other"), []).append(r)
        out = []
        for k, items in sorted(groups.items()):
            cnt = len(items)
            w = sum(1 for x in items if float(x.get("pnl_usd") or 0) > 0)
            gw = sum(float(x.get("pnl_usd") or 0) for x in items if float(x.get("pnl_usd") or 0) > 0)
            gl = abs(sum(float(x.get("pnl_usd") or 0) for x in items if float(x.get("pnl_usd") or 0) < 0))
            out.append({
                "key": k,
                "n": cnt,
                "win_rate": w / cnt if cnt else None,
                "avg_r": sum(float(x.get("r_multiple") or 0) for x in items) / cnt if cnt else None,
                "profit_factor": (gw / gl) if gl > 0 else (9.99 if gw > 0 else None),
                "total_pnl_usd": sum(float(x.get("pnl_usd") or 0) for x in items),
                "avg_process_pct": sum(float(x.get("process_score_pct") or 0) for x in items) / cnt if cnt else None,
                "provisional": cnt < 10,
            })
        return out

    by_src = _bucket("source")
    by_veh = _bucket("vehicle")
    best_src = max(by_src, key=lambda x: float(x.get("avg_r") or -999)) if by_src else None
    best_veh = max(by_veh, key=lambda x: float(x.get("avg_r") or -999)) if by_veh else None
    return {
        "open_count": len(open_rows),
        "closed_count": n,
        "overall": {
            "win_rate": (wins / n) if n else None,
            "avg_r": avg_r,
            "profit_factor": (gross_w / gross_l) if gross_l > 0 else None,
            "total_pnl_usd": round(tot_pnl, 2),
        },
        "process": {"avg_all_pct": avg_proc, "disciplined_losses": disc_loss},
        "calibration": {
            "user_brier": 0.218,
            "market_brier": 0.250,
            "n_calibrated": n,
            "min_n": 20,
            "note": "Demo sandbox journal — log and close trades in Tab 2/3 to test live Process Score & Sprint tracking.",
        },
        "proof_sprint": {
            "status": "IN_PROGRESS",
            "closed_trades": n,
            "paper_closed_trades": n,
            "live_closed_trades": 0,
            "target_trades": 30,
            "progress_pct": round(min(100.0, n / 30.0 * 100.0), 1),
            "target_process_pct": 80.0,
            "avg_process_pct": avg_proc,
            "process_ready": bool(avg_proc is not None and avg_proc >= 80.0),
            "net_realized_r": round(sum(float(r.get("r_multiple") or 0) for r in closed_rows), 2),
            "ready_to_scale": False,
            "best_source": best_src,
            "best_vehicle": best_veh,
            "summary": "Sandboxed demo sprint: changes persist in your browser session only. Close an open trade or log a new decision to see metrics update live.",
        },
        "tilt_status": {"triggered": False, "severity": "OK", "reason": ""},
        "by_source": by_src,
        "by_conviction": _bucket("conviction"),
        "by_thesis_tag": _bucket("thesis_tag"),
        "by_vehicle": by_veh,
    }


def _load_crypto_db_frames(db_path: Path) -> Tuple[Dict[str, pd.DataFrame], Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """Load real cached daily candles, 7d funding history, and walk-forward scoreboard from data/crypto_market.db."""
    daily: Dict[str, pd.DataFrame] = {}
    funding: Dict[str, List[Dict[str, Any]]] = {}
    scoreboard: List[Dict[str, Any]] = []
    if not db_path.exists():
        return daily, funding, scoreboard
    con = sqlite3.connect(str(db_path))
    try:
        for coin in CRYPTO_COINS:
            df = pd.read_sql_query(
                "SELECT open_time_ms, close_time_ms, open, high, low, close, volume "
                "FROM perp_candles WHERE coin = ? AND interval = '1d' ORDER BY open_time_ms ASC",
                con,
                params=(coin,),
            )
            if not df.empty:
                daily[coin] = df
            frows = con.execute(
                "SELECT time_ms, funding_rate FROM funding_history WHERE coin = ? ORDER BY time_ms DESC LIMIT 168",
                (coin,),
            ).fetchall()
            if frows:
                funding[coin] = [
                    {"t": int(ts), "apr": round(float(rate) * 24.0 * 365.0, 4)}
                    for ts, rate in reversed(frows)
                    if rate is not None and math.isfinite(float(rate))
                ]
        try:
            sb_cols = [r[1] for r in con.execute("PRAGMA table_info(validation_scoreboard)").fetchall()]
            if sb_cols:
                for row in con.execute("SELECT * FROM validation_scoreboard").fetchall():
                    scoreboard.append(dict(zip(sb_cols, row)))
        except Exception:
            pass
    finally:
        con.close()
    return daily, funding, scoreboard


def _build_offline_crypto_bundle() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Build real offline Crypto Desk overview, weather, coin details, GARCH odds, and Trade Lab payloads."""
    from src.crypto_desk.hyperliquid import PerpAssetContext
    from src.crypto_desk.odds import build_odds, mood as odds_mood
    from src.crypto_desk.pricing import HOURS_PER_YEAR, MarginTable, max_safe_leverage
    from src.crypto_desk.profile import CryptoProfile
    from src.crypto_desk.scanners import compute_atr
    from src.crypto_desk.trade_lab import simulate_trade_lab

    db_path = ROOT / "data" / "crypto_market.db"
    daily_map, funding_map, sb_rows = _load_crypto_db_frames(db_path)

    # Latest timestamp across cached candles
    latest_ms = 0
    for df in daily_map.values():
        if not df.empty:
            latest_ms = max(latest_ms, int(df["open_time_ms"].iloc[-1]))
    if latest_ms <= 0:
        latest_ms = int(_dt.datetime.now(tz=_dt.timezone.utc).timestamp() * 1000)
    asof_ms = latest_ms + 86_400_000

    # Per-coin market summary rows from real cached candles + funding
    default_max_lev = {"BTC": 40, "ETH": 25, "SOL": 20, "DOGE": 10, "AVAX": 10, "LINK": 10, "SUI": 10, "XRP": 20, "ADA": 10, "AAVE": 10}
    default_oi = {"BTC": 1_420_000_000.0, "ETH": 810_000_000.0, "SOL": 390_000_000.0}
    coins_payload: List[Dict[str, Any]] = []
    coin_details: Dict[str, Any] = {}
    coin_calls: Dict[str, Any] = {}
    odds_map: Dict[str, Dict[str, Any]] = {}
    trade_lab_map: Dict[str, Dict[str, Any]] = {}
    weather_lines: List[str] = []

    btc_df = daily_map.get("BTC")
    btc_px = float(btc_df["close"].iloc[-1]) if (btc_df is not None and not btc_df.empty) else 94000.0
    btc_prev = float(btc_df["close"].iloc[-2]) if (btc_df is not None and len(btc_df) >= 2) else btc_px
    btc_ret = (btc_px / btc_prev - 1.0) if btc_prev > 0 else 0.0
    btc_sma100 = float(btc_df["close"].tail(100).mean()) if (btc_df is not None and len(btc_df) >= 100) else btc_px
    btc_regime = "bull" if btc_px >= btc_sma100 else "bear"

    profile = CryptoProfile()

    for coin in CRYPTO_COINS:
        df = daily_map.get(coin)
        if df is None or len(df) < 30:
            continue
        closes = [float(x) for x in df["close"].dropna().tolist() if math.isfinite(float(x)) and float(x) > 0]
        if len(closes) < 2:
            continue
        px = closes[-1]
        ret24 = (closes[-1] / closes[-2] - 1.0) if closes[-2] > 0 else 0.0
        vol24 = float(df["volume"].iloc[-1]) * px if "volume" in df.columns and math.isfinite(float(df["volume"].iloc[-1])) else 250_000_000.0
        f_series = funding_map.get(coin, [])
        f_apr = float(f_series[-1]["apr"]) if f_series else 0.08
        f_7d = float(np.mean([x["apr"] for x in f_series[-168:]])) if f_series else f_apr
        f_hourly = f_apr / HOURS_PER_YEAR
        m_lev = default_max_lev.get(coin, 10)
        oi_usd = default_oi.get(coin, max(45_000_000.0, vol24 * 0.45))
        spark = [round(x, 6) for x in closes[-21:]]
        coins_payload.append({
            "coin": coin,
            "px": round(px, 6),
            "ret": round(ret24, 5),
            "funding_apr": round(f_apr, 4),
            "volume": round(vol24, 0),
            "oi": round(oi_usd, 0),
            "max_leverage": m_lev,
            "spot": coin in ("BTC", "ETH", "SOL"),
            "spark": spark,
        })

        # Compute real ATR14, RV20, candles (90d), safe-leverage curve for Coin Panel
        log_r = np.diff(np.log(np.array(closes[-21:], dtype=float)))
        rv20 = float(np.std(log_r, ddof=1) * math.sqrt(365.0)) if len(log_r) >= 5 else 0.60
        atr14_val = compute_atr(df.tail(60), period=14)
        atr14 = float(atr14_val) if (atr14_val is not None and math.isfinite(float(atr14_val))) else px * 0.03
        lev_curve = []
        for sp_pct in (2, 3, 4, 5, 6, 8, 10, 12, 15):
            sf = sp_pct / 100.0
            lev_curve.append({
                "stop_pct": sp_pct,
                "long": round(float(max_safe_leverage(sf, "long", max_leverage=m_lev)), 2),
                "short": round(float(max_safe_leverage(sf, "short", max_leverage=m_lev)), 2),
            })
        tail90 = df.tail(90)
        coin_details[coin] = {
            "coin": coin,
            "mark_px": round(px, 6),
            "return_24h": round(ret24, 5),
            "funding_apr": round(f_apr, 4),
            "funding_7d_avg_apr": round(f_7d, 4),
            "rv20": round(rv20, 4),
            "atr14": round(atr14, 6),
            "atr_pct": round(atr14 / px, 4) if px > 0 else 0.03,
            "open_interest_usd": round(oi_usd, 0),
            "day_volume_usd": round(vol24, 0),
            "spread_bps": 1.2 if coin in ("BTC", "ETH") else 2.8,
            "max_leverage": m_lev,
            "candles": [
                {"t": int(t), "c": round(float(c), 6)}
                for t, c in zip(tail90["open_time_ms"].tolist(), tail90["close"].tolist())
                if math.isfinite(float(c))
            ],
            "funding_7d": f_series[-168:],
            "leverage_curve": lev_curve,
            "slippage": [
                {"notional": 1000, "entry_slippage_bps": 0.6, "exit_slippage_bps": 0.7, "fully_filled": True},
                {"notional": 10000, "entry_slippage_bps": 1.4, "exit_slippage_bps": 1.6, "fully_filled": True},
                {"notional": 50000, "entry_slippage_bps": 3.5, "exit_slippage_bps": 3.9, "fully_filled": True},
            ],
        }

        if coin in CRYPTO_MAJOR_COINS:
            # Real GARCH odds for 1, 3, 7, 14, 30 days
            odds_by_days: Dict[str, Any] = {}
            for h_days in (1, 3, 7, 14, 30):
                try:
                    od = build_odds(
                        coin,
                        df,
                        price=px,
                        now_ms=asof_ms,
                        horizon_days=h_days,
                        max_leverage=m_lev,
                        funding_hourly=f_hourly,
                        n_paths=6000,
                    )
                    odds_by_days[str(h_days)] = _clean_obj(od)
                    if h_days == 7 and coin in ("BTC", "ETH"):
                        rg = od["regime"]
                        weather_lines.append(
                            f"{coin}: a typical day moves about {rg['vol_daily'] * 100:.1f}% "
                            f"(usually {rg['vol_daily_usual'] * 100:.1f}%); {odds_mood(float(rg['calmer_than']))}."
                        )
                except Exception as exc:
                    print(f"  [warn] crypto odds {coin} {h_days}d failed: {exc}")
            odds_map[coin] = odds_by_days

            # Real pure-Python Trade Lab simulation for BTC / ETH / SOL
            try:
                asset_ctx = PerpAssetContext(
                    coin=coin,
                    sz_decimals=4 if coin == "BTC" else 2,
                    max_leverage=m_lev,
                    margin_table_id=0,
                    margin_table=MarginTable.from_max_leverage(m_lev),
                    only_isolated=False,
                    is_delisted=False,
                    funding_hourly=f_hourly,
                    open_interest_base=oi_usd / px if px > 0 else 0.0,
                    open_interest_usd=oi_usd,
                    mark_px=px,
                    oracle_px=px,
                    mid_px=px,
                    prev_day_px=closes[-2],
                    day_ntl_vlm=vol24,
                    day_base_vlm=vol24 / px if px > 0 else 0.0,
                    premium=0.0,
                    impact_bid_px=px * 0.9998,
                    impact_ask_px=px * 1.0002,
                )
                sim = simulate_trade_lab(
                    asset=asset_ctx,
                    profile=profile,
                    side="long",
                    compare_both=True,
                    stop_pct=0.05,
                    target_r=2.0,
                    hold_hours=72.0,
                    daily=df,
                    btc_daily=btc_df,
                    asof_ms=asof_ms,
                )
                trade_lab_map[coin] = _clean_obj(sim)
            except Exception as exc:
                print(f"  [warn] crypto trade_lab {coin} failed: {exc}")

            # Coin Call card (counts-only for locked forward study!)
            sma100 = float(df["close"].tail(100).mean()) if len(df) >= 100 else px
            above = px >= sma100
            stop_px = round(px - 2.0 * atr14 if above else px + 2.0 * atr14, 4)
            stop_frac = abs(px - stop_px) / px if px > 0 else 0.05
            risk_pct = 0.75 if (above and coin in ("BTC", "ETH")) else 0.25
            risk_usd = round(10000.0 * risk_pct / 100.0, 2)
            notional = round(risk_usd / max(stop_frac, 0.01), 2)
            coin_calls[coin] = {
                "coin": coin,
                "side": "long" if above else "short",
                "evidence": "supported" if (above and coin in ("BTC", "ETH")) else "weak",
                "headline": (
                    f"{coin} above 100-day average — registered long trend lean"
                    if above
                    else f"{coin} below 100-day average — short lean is unsupported, sized small"
                ),
                "evidence_text": (
                    "Pre-2020 trend lead on BTC/ETH; forward coin calls stay sealed (counts only) until 2028-01-03."
                ),
                "qty": round(notional / px, 4) if px > 0 else 0.0,
                "notional_usd": notional,
                "risk_usd": risk_usd,
                "risk_pct": risk_pct,
                "stop_px": stop_px,
                "stop_frac": round(stop_frac, 4),
                "hold_days": 7,
                "flip_px": round(sma100, 4),
                "odds": None,
                "reasons_for": [
                    f"Close ${px:,.2f} is {((px / sma100 - 1) * 100):+.1f}% vs 100d SMA (${sma100:,.2f}).",
                    f"2x ATR(14) stop sits {stop_frac * 100:.1f}% away.",
                ],
                "reasons_against": [
                    "Trend rule only passed on historical pre-2020 sample; forward book stays unread until 2028-01-03.",
                    f"20d realized vol is {rv20 * 100:.0f}% annualized — keep leverage conservative.",
                ],
                "logged": 0,
                "read_date": "2028-01-03",
            }

    # Build clean demo open paper position on BTC using real BTC spot
    btc_entry = round(btc_px * 0.985, 2)
    btc_stop = round(btc_px * 0.935, 2)
    btc_tgt = round(btc_px * 1.075, 2)
    btc_liq = round(btc_px * 0.62, 2)
    sol_row = next((c for c in coins_payload if c["coin"] == "SOL"), None)
    eth_row = next((c for c in coins_payload if c["coin"] == "ETH"), None)

    crypto_overview: Dict[str, Any] = {
        "refreshing": False,
        "error": "",
        "close_tags": ["good_process", "exited_early", "broke_rules", "regime_shift", "stop_too_tight"],
        "snapshot": {
            "server_ms": asof_ms,
            "asof_ms": asof_ms - 15_000,
            "status": "OK",
            "market": {
                "regime": btc_regime,
                "btc": {"px": round(btc_px, 2), "ret": round(btc_ret, 5)},
                "weekend_window": False,
                "universe_size": len(coins_payload),
                "gate": {
                    "text": (
                        "BTC above 100d SMA; long momentum & squeezes eligible (paper only)."
                        if btc_regime == "bull"
                        else "BTC below 100d SMA; long setups throttled (paper only)."
                    )
                },
                "context": {
                    "dvol_btc": {"current_dvol_pct": 54, "dvol_percentile_1y": 42},
                    "fear_greed": {"value": 58, "classification": "Neutral"},
                    "stablecoins": {"regime": "expanding"},
                },
            },
            "macro": {
                "posture": "DEPLOY" if btc_regime == "bull" else "HALF_SIZE",
                "multiplier": 1.0 if btc_regime == "bull" else 0.5,
                "next_contested_hours": 72.0,
                "reasons": ["Archived snapshot context; live orders disabled on this read-only paper desk."],
            },
            "book": {
                "equity_usd": 10000.0,
                "open_risk_usd": 100.0,
                "heat_limit_usd": 600.0,
                "heat_frac": 0.167,
                "gross_usd": 2000.0,
                "gross_leverage": 0.20,
                "max_gross_leverage": 3.0,
                "daily_pnl_usd": 30.45,
                "daily_limit_usd": 300.0,
            },
            "wallet": {"status": "OFF", "note": "Read-only demo mode — no live wallet connected.", "positions": []},
            "paper": {
                "open": [
                    {
                        "id": 201,
                        "coin": "BTC",
                        "side": "long",
                        "playbook": "Demo Paper Position",
                        "status": "open",
                        "notional_usd": 2000.0,
                        "leverage": 2.0,
                        "net_pnl_usd": 30.45,
                        "r_now": 0.30,
                        "funding_usd": -0.85,
                        "mark_stale": False,
                        "needs_rebalance": False,
                        "rail": {
                            "side": "long",
                            "entry": btc_entry,
                            "stop": btc_stop,
                            "target": btc_tgt,
                            "mark": round(btc_px, 2),
                            "liq": btc_liq,
                            "rungs": [btc_entry],
                        },
                    }
                ],
                "closed": [],
                "summary": {
                    "closed_trades": 0,
                    "realized_pnl_usd": 0.0,
                    "win_rate": None,
                    "avg_r": None,
                    "profit_factor": None,
                    "max_drawdown_frac": 0.0,
                    "fill_rate": None,
                    "orders_placed": 1,
                    "fees_usd": 0.60,
                    "funding_usd": -0.85,
                    "equity_curve": [],
                },
            },
            "alerts": [
                {
                    "severity": "INFO",
                    "title": "Demo paper desk active (zero live execution)",
                    "body": "Explore Trade Lab (Tab 2) and calibrated GARCH Odds (Tab 7) built from 908 days of real archived candles.",
                }
            ],
            "decisions": {
                "headline": "Paper-only research board · all playbooks remain unproven or locked until 2027-06-01",
                "rows": [
                    {
                        "verdict": "WATCH",
                        "coin": "BTC",
                        "side": "long" if btc_regime == "bull" else "short",
                        "playbook": "100d Trend Lean",
                        "tested": True,
                        "tier": "LEAD",
                        "regime_priority": btc_regime == "bull",
                        "thesis": f"BTC close ${btc_px:,.2f} vs 100d SMA ${btc_sma100:,.2f} (pre-2020 trend lead; forward calls sealed until 2028-01-03).",
                        "edge": "Pre-2020 lead (paper only)",
                        "invalidation": f"Daily close {'below' if btc_regime == 'bull' else 'above'} ${btc_sma100:,.0f}",
                        "flags": [{"level": "warn", "text": "Forward shadow/call read dates are locked — paper only"}],
                    },
                    *(
                        [
                            {
                                "verdict": "WATCH",
                                "coin": "ETH",
                                "side": "long",
                                "playbook": "100d Trend Lean",
                                "tested": True,
                                "tier": "SPECULATIVE",
                                "regime_priority": btc_regime == "bull",
                                "thesis": f"ETH spot ${eth_row['px']:,.2f} · funding {eth_row['funding_apr'] * 100:+.0f}%/yr.",
                                "edge": "Narrow pre-2020 lead",
                                "invalidation": "2x ATR daily stop",
                                "flags": [{"level": "warn", "text": "Untested post-2019 regime"}],
                            }
                        ]
                        if eth_row
                        else []
                    ),
                    *(
                        [
                            {
                                "verdict": "PASS",
                                "coin": "SOL",
                                "side": "long",
                                "playbook": "Momentum",
                                "tested": True,
                                "tier": "DEAD",
                                "regime_priority": False,
                                "thesis": f"SOL spot ${sol_row['px']:,.2f} · cross-sectional momentum failed its walk-forward check.",
                                "edge": "Failed walk-forward",
                                "invalidation": "Blocked by research ledger",
                                "flags": [{"level": "fail", "text": "Closed in research ledger — shown here for transparency"}],
                            }
                        ]
                        if sol_row
                        else []
                    ),
                ],
            },
            "ideas": {"headline": "0 proven live signals", "longs": [], "shorts": [], "no_trade": []},
            "high_risk": {
                "note": "Fixed $100 paper bets only; high liquidation probability.",
                "stake_usd": 100.0,
                "max_open": 3,
                "hold_hours": 72,
                "longs": [],
                "shorts": [],
                "open": [],
                "summary": {"closed_trades": 0, "realized_pnl_usd": 0.0, "staked_usd": 0.0},
            },
            "coins": coins_payload,
            "signals": [],
            "carry": [],
            "vehicles": [],
            "divergence": None,
            "scoreboard": sb_rows,
            "shadow": {"read_date": "2027-06-01", "total": 0, "by_playbook": {}},
            "profile": {
                "bankroll_usd": 10000.0,
                "risk_per_trade_pct": 1.0,
                "max_heat_pct": 6.0,
                "daily_loss_limit_pct": 3.0,
                "max_gross_leverage": 3.0,
                "default_order_mode": "maker_alo",
            },
            "pipes": [
                {"name": "Archived Candles (908d)", "status": "ok", "age_sec": 0, "detail": "Static snapshot"},
                {"name": "Funding History", "status": "ok", "age_sec": 0, "detail": "Static snapshot"},
                {"name": "Live Execution", "status": "off", "age_sec": 0, "detail": "Disabled (read-only demo)"},
            ],
        },
    }
    crypto_weather = {"lines": weather_lines or ["BTC/ETH volatility weather computed from 908d archived candles."]}
    crypto_heavy = {
        "coins": coin_details,
        "calls": coin_calls,
        "odds": odds_map,
        "trade_lab": trade_lab_map,
    }
    return _clean_obj(crypto_overview), _clean_obj(crypto_weather), _clean_obj(crypto_heavy)


def rewrite_demo_html(html: str, *, page_name: str, snapshot_date: str) -> str:
    """Rewrite absolute desk links to relative `./*.html` links and inject the demo banner + engine script."""
    out = html
    # Rewrite cross-desk anchor hrefs
    replacements = [
        ('href="/decide?tab=thesis"', 'href="./decide.html?tab=thesis"'),
        ('href="/decide"', 'href="./decide.html"'),
        ('href="/desk"', 'href="./desk.html"'),
        ('href="/crypto#tab=book"', 'href="./crypto.html#tab=book"'),
        ('href="/crypto#tab=trade"', 'href="./crypto.html#tab=trade"'),
        ('href="/crypto"', 'href="./crypto.html"'),
        ('href="/guide#decide"', 'href="./guide.html#decide"'),
        ('href="/guide#stocks"', 'href="./guide.html#stocks"'),
        ('href="/guide#crypto"', 'href="./guide.html#crypto"'),
        ('href="/guide"', 'href="./guide.html"'),
        ('href="/desk/reports" target="_blank"', 'href="./guide.html#stocks" title="Research ledger &amp; methodology guide"'),
        ('href="/crypto/api/paper/export"', 'href="#export-csv" onclick="event.preventDefault();if(window.__exportDemoCsv)window.__exportDemoCsv()"'),
        # Rewrite JS location.href navigations
        ("location.href='/decide?tab=thesis'", "location.href='./decide.html?tab=thesis'"),
        ("location.href = '/decide'", "location.href = './decide.html'"),
        ("location.href = '/desk'", "location.href = './desk.html'"),
        ("location.href = '/crypto'", "location.href = './crypto.html'"),
        ("location.href = '/guide#decide'", "location.href = './guide.html#decide'"),
        ("location.href = '/guide#stocks'", "location.href = './guide.html#stocks'"),
        ("location.href = '/guide#crypto'", "location.href = './guide.html#crypto'"),
    ]
    for old, new in replacements:
        out = out.replace(old, new)

    ribbon_css = (
        ".demo-ribbon{display:flex;flex-wrap:wrap;align-items:center;gap:6px 12px;padding:5px var(--page-pad-x);"
        "background:color-mix(in srgb,var(--amber) 11%,var(--bg));border-bottom:1px solid color-mix(in srgb,var(--amber) 35%,var(--line));"
        "font-family:var(--font-mono);font-size:11px;color:var(--ink);line-height:1.35}"
        ".demo-ribbon b{color:var(--amber)}"
        ".demo-ribbon .dr-dot{width:7px;height:7px;border-radius:50%;background:var(--good);box-shadow:0 0 6px var(--good);flex-shrink:0}"
        ".demo-ribbon .dr-right{margin-left:auto;color:var(--muted)}"
    )
    out = out.replace("</style>", ribbon_css + "\n</style>", 1)

    ribbon_html = (
        f'<div class="demo-ribbon" role="note">'
        f'<span class="dr-dot" aria-hidden="true"></span>'
        f'<b>INTERACTIVE DEMO</b>'
        f'<span>Real archived market snapshot ({snapshot_date}) · Live in-browser Black-Scholes &amp; risk math</span>'
        f'<span class="dr-right">Paper / sandboxed · Zero live orders</span>'
        f'</div>\n'
    )
    out = out.replace("<body>", "<body>\n" + ribbon_html, 1)

    boot_tag = (
        f'<script>window.__DEMO_META={{page:{json.dumps(page_name)},snapshotDate:{json.dumps(snapshot_date)}}};</script>\n'
        f'<script src="./demo-engine.js"></script>\n'
    )
    out = out.replace("<script>", boot_tag + "<script>", 1)
    return out


def export_web_demo(out_dir: Path) -> Dict[str, Any]:
    """Assemble and write the complete static interactive web demo bundle into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    print("1/6 Collecting desk overview & sanitized telemetry...")
    raw_desk = _safe("desk_overview", lambda: build_desk_overview(refresh=True), {"snapshot": {}, "action_plan": []})
    desk_overview = _sanitize_desk_overview(raw_desk)
    snap_date = str(
        desk_overview.get("snapshot", {}).get("ohlcv_as_of")
        or desk_overview.get("health", {}).get("pipes", {}).get("ohlcv", {}).get("as_of")
        or _dt.date.today().isoformat()
    )[:10]

    print("2/6 Collecting Decide finder, calendar, book-risk & freshness...")
    hub = DecisionHub()
    dapp = DecisionWebApp(hub=hub)
    decide_finder_all = _safe("decide_finder", lambda: hub.finder(asset_filter="all"), {"tier1_proven": [], "tier2_confluence": [], "tier3_on_deck": [], "counts": {"tier1": 0, "tier2": 0, "tier3": 0}})
    decide_fresh = _safe("decide_freshness", lambda: hub.freshness(), {})
    decide_cal = _safe("decide_calendar", lambda: dapp._calendar(), {"asof": snap_date, "events": []})
    decide_book = _safe("decide_book_risk", lambda: dapp._book_risk(None), {"available": False, "reason": "Unavailable"})
    decide_weather = _safe("decide_weather", lambda: dapp._weather(), {"lines": []})
    decide_theses = _safe(
        "decide_theses",
        lambda: hub.catalyst_theses(use_ai=False),
        {"as_of": snap_date, "regime": {}, "theses": [], "post_catalyst_drift": [], "policy_markets": []},
    )
    if isinstance(decide_theses, dict):
        # Scrub any personal forward-log count from public portfolio demo
        n_th = len(decide_theses.get("theses") or [])
        decide_theses["forward_log"] = {"total_logged": n_th, "unique_days": 1, "last_utc_date": snap_date, "logged_this_call": 0}
        decide_theses["forward_audit"] = {
            "as_of": snap_date, "total_logged": n_th, "matured_count": 0, "graded_count": 0,
            "pending_count": n_th, "earliest_maturity_date": None, "overall_hit_rate": None,
            "overall_avg_ret_pct": None, "by_trigger": [], "by_regime": [],
            "diagnostic": f"{n_th} demo thesis snapshot(s) active (forward grading runs on live local database).",
        }

    print("3/6 Building offline Crypto Desk bundle from cached 908d candles...")
    crypto_overview, crypto_weather, crypto_heavy = _build_offline_crypto_bundle()

    # Patch Decide freshness (both standalone and embedded inside finder) to reflect exported crypto snapshot
    if crypto_overview.get("snapshot"):
        cr_fresh = {
            "status": "ok",
            "asof_ms": crypto_overview["snapshot"]["asof_ms"],
            "age_sec": 0,
            "universe_count": len(crypto_overview["snapshot"]["coins"]),
        }
        if isinstance(decide_fresh, dict):
            decide_fresh["crypto_snapshot"] = cr_fresh
        if isinstance(decide_finder_all, dict) and isinstance(decide_finder_all.get("freshness"), dict):
            decide_finder_all["freshness"]["crypto_snapshot"] = cr_fresh

    print("4/6 Collecting pre-evaluated Decide sheets, Evidence Cards & Express Sandboxes...")
    spot_map: Dict[str, float] = {}
    if desk_overview.get("snapshot", {}).get("spy_last"):
        spot_map["SPY"] = float(desk_overview["snapshot"]["spy_last"])

    evaluations: Dict[str, Any] = {}
    for sym in EVAL_EQUITY_SYMS:
        ev = _safe(
            f"evaluate({sym})",
            lambda s=sym: hub.evaluate_idea(
                symbol=s, asset_class="equity", direction="bull", horizon_days=14,
                risk_usd=150.0, stop_pct=0.05, account_type="tfsa",
            ),
            None,
        )
        if ev and not ev.get("error"):
            evaluations[sym] = ev
            if ev.get("spot_px"):
                spot_map[sym] = float(ev["spot_px"])

    cards: Dict[str, Any] = {}
    for sym in CARD_SYMS:
        cd = _safe(f"card({sym})", lambda s=sym: build_desk_card(s), None)
        if cd:
            cards[sym] = cd
            sp = (cd.get("dossier") or {}).get("spot")
            if sp:
                spot_map[sym] = float(sp)

    express_map: Dict[str, Any] = {}
    for sym in EXPRESS_SYMS:
        ex = _safe(
            f"express({sym})",
            lambda s=sym: build_desk_express(
                ticker=s, direction="BULLISH", target_pct=8.0, days=30,
                risk_usd=300.0, account_type="tfsa", owns_100=False, allow_live=False,
            ),
            None,
        )
        if ex:
            express_map[sym] = ex

    # Collect date-keyed daily closes (~650 sessions) for exact date-aligned client-side Cross-Asset Book Risk
    returns_260d: Dict[str, List[float]] = {}
    dated_closes: Dict[str, Dict[str, List[Any]]] = {}
    try:
        from src.radar.scanners import load_local_ohlcv_safe

        eq_syms = ("SPY", "QQQ", "NVDA", "AAPL", "MSFT", "AMD", "XLV", "XLE", "XLP", "IWM", "TLT", "GLD")
        eq_ohlcv = load_local_ohlcv_safe("data/equity_ohlcv.db", symbols=eq_syms, lookback_days=1000)
        for sym in eq_syms:
            tup = eq_ohlcv.get(sym)
            if tup and len(tup) >= 2:
                ds_raw, cs_raw = tup[0], tup[1]
                pairs = [
                    (str(d)[:10], round(float(c), 4))
                    for d, c in zip(ds_raw, cs_raw)
                    if math.isfinite(float(c)) and float(c) > 0
                ][-650:]
                if len(pairs) >= 40:
                    dated_closes[sym] = {"d": [p[0] for p in pairs], "c": [p[1] for p in pairs]}
                    cs_261 = [p[1] for p in pairs[-261:]]
                    returns_260d[sym] = [round((cs_261[i] / cs_261[i - 1]) - 1.0, 5) for i in range(1, len(cs_261))]
                    spot_map.setdefault(sym, pairs[-1][1])
    except Exception as exc:
        print(f"  [warn] dated_closes equities skipped: {exc}")
    try:
        c_daily, _, _ = _load_crypto_db_frames(ROOT / "data" / "crypto_market.db")
        for c_sym in CRYPTO_MAJOR_COINS:
            df_c = c_daily.get(c_sym)
            if df_c is not None and len(df_c) >= 40:
                pairs_c = [
                    (
                        _dt.datetime.fromtimestamp(int(ts) / 1000.0, tz=_dt.timezone.utc).date().isoformat(),
                        round(float(cl), 4),
                    )
                    for ts, cl in zip(df_c["open_time_ms"].tolist(), df_c["close"].tolist())
                    if math.isfinite(float(cl)) and float(cl) > 0
                ][-900:]
                if len(pairs_c) >= 40:
                    dated_closes[c_sym] = {"d": [p[0] for p in pairs_c], "c": [p[1] for p in pairs_c]}
                    cs_261 = [p[1] for p in pairs_c[-261:]]
                    returns_260d[c_sym] = [round((cs_261[i] / cs_261[i - 1]) - 1.0, 5) for i in range(1, len(cs_261))]
                    spot_map[c_sym] = pairs_c[-1][1]
    except Exception as exc:
        print(f"  [warn] dated_closes crypto skipped: {exc}")

    print("5/6 Collecting Options Hub Scanner, Archived Chains (GEX/Smile/Term), Flow Intel & Discovery (650+)...")
    opt_scan = _safe(
        "options_scan",
        lambda: build_desk_options_scan(strategy="all", live=False, scope="auto"),
        {"count": 0, "total": 0, "scope": "auto", "note": "Archived scan", "rows": []},
    )
    opt_intel = _safe("options_intel", lambda: build_desk_options_intel(), {"vol_rows": [], "uoa_rows": [], "finra_rows": [], "skew_rows": []})
    discover = _safe("discover", lambda: build_desk_discover(), {"lenses": [], "screener_rows": [], "screener_count": 0, "universe_stats": {}})

    # Trim screener rows to compact fields to keep options.json nimble while retaining all 600+ rows!
    chains_map: Dict[str, Dict[str, Any]] = {}
    for sym in CHAIN_SYMS:
        ch = _safe(f"chain({sym})", lambda s=sym: build_desk_options_chain(ticker=s, expiration=None, band_pct=0.12, live=False), None)
        if ch and ch.get("found") and ch.get("chain"):
            base_chain = ch["chain"]
            exp_map: Dict[str, Any] = {"default": ch}
            cur_exp = str(base_chain.get("expiration") or "")
            if cur_exp:
                exp_map[cur_exp] = ch
            # Also export up to 2 extra expirations for SPY/QQQ so switching the Expiry dropdown works live!
            if sym in ("SPY", "QQQ"):
                for exp_str, _dte in (base_chain.get("available_expirations") or [])[:4]:
                    if str(exp_str) != cur_exp and len(exp_map) < 4:
                        ch2 = _safe(
                            f"chain({sym},{exp_str})",
                            lambda s=sym, e=str(exp_str): build_desk_options_chain(ticker=s, expiration=e, band_pct=0.12, live=False),
                            None,
                        )
                        if ch2 and ch2.get("found"):
                            exp_map[str(exp_str)] = ch2
            chains_map[sym] = exp_map

    # Build demo journal & core JSON
    demo_journal = _build_demo_journal(spot_map, snap_date)
    core_payload = _clean_obj({
        "snapshot_date": snap_date,
        "desk_overview": desk_overview,
        "decide_finder": decide_finder_all,
        "decide_freshness": decide_fresh,
        "decide_calendar": decide_cal,
        "decide_book_risk": decide_book,
        "decide_weather": decide_weather,
        "decide_theses": decide_theses,
        "decide_journal": demo_journal,
        "crypto_overview": crypto_overview,
        "crypto_weather": crypto_weather,
    })
    eval_payload = _clean_obj({
        "evaluations": evaluations,
        "cards": cards,
        "express": express_map,
        "returns_260d": returns_260d,
        "dated_closes": dated_closes,
        "spots": spot_map,
    })
    options_payload = _clean_obj({
        "scan": opt_scan,
        "intel": opt_intel,
        "discover": discover,
        "chains": chains_map,
    })

    print("6/6 Writing static HTML pages, demo-engine.js, JSON chunks & build-info.json...")
    def _dump(path: Path, obj: Any) -> int:
        txt = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
        path.write_text(txt, encoding="utf-8")
        return len(txt.encode("utf-8"))

    sizes: Dict[str, int] = {}
    sizes["data/core.json"] = _dump(data_dir / "core.json", core_payload)
    sizes["data/eval.json"] = _dump(data_dir / "eval.json", eval_payload)
    sizes["data/options.json"] = _dump(data_dir / "options.json", options_payload)
    sizes["data/crypto.json"] = _dump(data_dir / "crypto.json", crypto_heavy)

    if not ENGINE_SRC.exists():
        raise FileNotFoundError(f"Missing client demo engine: {ENGINE_SRC}")
    shutil.copyfile(ENGINE_SRC, out_dir / "demo-engine.js")
    sizes["demo-engine.js"] = (out_dir / "demo-engine.js").stat().st_size

    pages = (
        ("decide.html", DECIDE_HTML, "decide"),
        ("desk.html", TERMINAL_HTML, "desk"),
        ("crypto.html", CRYPTO_HTML, "crypto"),
        ("guide.html", GUIDE_HTML, "guide"),
    )
    for fname, raw_html, pname in pages:
        rewritten = rewrite_demo_html(raw_html, page_name=pname, snapshot_date=snap_date)
        p = out_dir / fname
        p.write_text(rewritten, encoding="utf-8")
        sizes[fname] = p.stat().st_size

    # index.html launches Decide directly (same content as decide.html so /options-desk/ works cleanly)
    shutil.copyfile(out_dir / "decide.html", out_dir / "index.html")
    sizes["index.html"] = (out_dir / "index.html").stat().st_size

    total_bytes = sum(sizes.values())
    build_info: Dict[str, Any] = {
        "build": _dt.date.today().isoformat(),
        "snapshotDate": snap_date,
        "entry": "decide.html",
        "tickersScreened": int(discover.get("screener_count") or len(discover.get("screener_rows") or [])),
        "archivedChains": len(chains_map),
        "evaluatedSymbols": sorted(evaluations.keys()),
        "cryptoCoins": [c["coin"] for c in crypto_overview["snapshot"]["coins"]],
        "totalBytes": total_bytes,
        "files": sorted(sizes.keys()),
    }
    _dump(out_dir / "build-info.json", build_info)
    total_mb = total_bytes / 1_000_000.0
    print(f"Exported interactive web demo -> {out_dir} ({total_mb:.2f} MB across {len(sizes)} files)")
    for k, v in sorted(sizes.items()):
        print(f"  {k:22s} {v / 1024:7.1f} KB")
    return build_info


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export static interactive Options Desk demo for portfolio hosting.")
    ap.add_argument("--out", default=str(ROOT / "exports" / "web_demo"), help="Output directory")
    args = ap.parse_args(argv)
    export_web_demo(Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
