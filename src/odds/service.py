"""Gathers the inputs the stock-side Odds need (stored prices, SEC earnings history, the next earnings date, the risk
budget, VIX) and runs them. Network calls are cached and failure-safe: missing earnings history or VIX is reported as
missing, never filled in."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from src.crypto_desk import odds_model as core
from src.odds import equity_model as em
from src.odds.equity_odds import ETFS, EquityOddsError, build_equity_odds
from src.paths import repo_path

CACHE = "data/odds_cache"
EARNINGS_MAX_AGE_DAYS = 7.0
VIX_MAX_AGE_S = 12 * 3600
TYPICAL_VIX_RATIO = 1.29          # the check's median VIX range width over the model's (SPY, 21 sessions)
BAD_WEEK_Q = 0.05


def _db(ohlcv_db: Optional[str]) -> str:
    return ohlcv_db or repo_path(em.DEFAULT_DB)


OFFLINE_ENV = "OPTIONS_ODDS_OFFLINE"     # tests set it: no SEC or FRED call is made


def _offline() -> bool:
    return os.environ.get(OFFLINE_ENV) == "1"


def risk_budget() -> Optional[float]:
    try:
        d = json.loads(Path(repo_path("data/tfsa_profile.json")).read_text(encoding="utf-8"))
        v = float(d.get("risk_budget_usd") or 0)
        return v if v > 0 else None
    except (OSError, ValueError):
        return None


def earnings_history(ticker: str) -> Tuple[List[str], Optional[str]]:
    """SEC 8-K item 2.02 acceptance times, cached for a week. (times, problem) — a failure is reported, not hidden."""
    if ticker.upper() in ETFS:
        return [], None
    if _offline():
        return [], "SEC earnings history not fetched (offline)"
    try:
        from src.odds.earnings import load_or_fetch

        got = load_or_fetch([ticker.upper()], repo_path(f"{CACHE}/edgar_202.json"), max_age_days=EARNINGS_MAX_AGE_DAYS)
        return got.get(ticker.upper(), []), None
    except Exception as exc:          # noqa: BLE001 - an overlay; the odds still run without it
        return [], f"SEC earnings history unavailable ({type(exc).__name__})"


def next_earnings(ticker: str, today: dt.date) -> Optional[dt.date]:
    if ticker.upper() in ETFS:
        return None
    try:
        from src.decision_hub.chain_loader import load_upcoming_earnings_days

        days = load_upcoming_earnings_days(ticker.upper(), today=today)
    except Exception:                 # noqa: BLE001
        return None
    return today + dt.timedelta(days=int(days)) if days is not None and days >= 0 else None


def _attach_context_flags(
    out: Dict[str, Any],
    ticker: str,
    *,
    hist: Any,
    accepted: List[str],
    next_earn: Optional[dt.date],
    asof: dt.date,
    next_ex_div: Optional[dt.date] = None,
    calendar_path: Optional[str] = None,
    archive_db: Optional[str] = None,
    news_db: Optional[str] = None,
    vol_db: Optional[str] = None,
) -> None:
    """Attach non-directional event, news-volume, and chain microstructure flags (fail-safe)."""
    try:
        from src.odds.event_flags import build_equity_context_flags

        end_date = dt.date.fromisoformat(str(out["end_date"]))
        ctx = build_equity_context_flags(
            ticker,
            asof=asof,
            end_date=end_date,
            hist=hist,
            accepted=accepted,
            next_earnings=next_earn,
            next_ex_div=next_ex_div,
            calendar_path=calendar_path,
            archive_db=archive_db,
            news_db=news_db,
            vol_db=vol_db,
        )
        out["context_flags"] = ctx["flags"]
        out["earnings_comparison"] = ctx["earnings_comparison"]
        out["macro_events"] = ctx["macro_events"]
        out["structure_events"] = ctx["structure_events"]
        if ctx["lines"] and isinstance(out.get("lines"), list) and out["lines"]:
            # Insert warnings/context just before the closing evidence sentence.
            out["lines"] = [*out["lines"][:-1], *ctx["lines"], out["lines"][-1]]
    except Exception:  # noqa: BLE001 - context overlay must never break core Odds
        out.setdefault("context_flags", [])


def stock_odds(ticker: str, *, horizon_days: int = 7, expiry: Optional[dt.date] = None, direction: Optional[str] = None,
               stop_px: Optional[float] = None, target_px: Optional[float] = None,
               spread: Optional[Mapping[str, Any]] = None, market: Optional[Mapping[str, Any]] = None,
               risk_budget_usd: Optional[float] = None, ohlcv_db: Optional[str] = None,
               n_paths: int = em.N_PATHS, next_ex_div: Optional[dt.date] = None,
               calendar_path: Optional[str] = None, archive_db: Optional[str] = None,
               news_db: Optional[str] = None, vol_db: Optional[str] = None) -> Dict[str, Any]:
    """The Odds for one stock or ETF at its last stored close."""
    t = ticker.upper()
    hist = em.load_history(t, _db(ohlcv_db))
    if hist.empty:
        raise EquityOddsError(f"No stored price history for {t}. Run `opt refresh` first.")
    asof = dt.date.fromisoformat(str(hist["date"].iloc[-1]))
    accepted, problem = earnings_history(t)
    next_earn = next_earnings(t, asof)
    out = build_equity_odds(
        t, hist, price=float(hist["close"].iloc[-1]), asof=asof, horizon_days=horizon_days, expiry=expiry,
        direction=direction, stop_px=stop_px, target_px=target_px, spread=spread, earnings_accepted=accepted,
        next_earnings=next_earn, risk_budget_usd=risk_budget_usd if risk_budget_usd else risk_budget(),
        market=market, n_paths=n_paths,
    )
    _attach_context_flags(
        out, t, hist=hist, accepted=accepted, next_earn=next_earn, asof=asof, next_ex_div=next_ex_div,
        calendar_path=calendar_path, archive_db=archive_db, news_db=news_db, vol_db=vol_db,
    )
    out["price_note"] = f"As of the close of {asof.isoformat()} (stored prices)."
    if problem:
        out["earnings_problem"] = problem
    return out


def decision_hub_odds(ticker: str, *, direction: str, spot_px: float, horizon_days: float, stop_pct: float,
                      target_pct: Optional[float], vehicle: Optional[Mapping[str, Any]] = None,
                      market_odds: Optional[Mapping[str, Any]] = None, risk_budget_usd: Optional[float] = None,
                      ohlcv_db: Optional[str] = None) -> Dict[str, Any]:
    """The history odds block for Decision Hub Evaluate; {"available": False, "reason": ...} when they cannot run."""
    try:
        t = ticker.upper()
        v = vehicle or {}
        spread = None
        expiry: Optional[dt.date] = None
        price = float(spot_px)
        if v.get("is_credit") and v.get("short_strike") and v.get("long_strike"):
            kind = "bear_call" if str(v.get("opt_type") or "").lower() == "call" else "bull_put"
            spread = {"kind": kind, "short": float(v["short_strike"]), "long": float(v["long_strike"]),
                      "credit": float(v["entry_credit"]) if v.get("entry_credit") else None,
                      "contracts": int(v.get("contracts") or 1)}
            price = float(v.get("chain_spot") or spot_px)       # strikes are compared with the option chain's own spot
        if v.get("expiration"):
            try:
                expiry = dt.date.fromisoformat(str(v["expiration"])[:10])
            except ValueError:
                expiry = None
        sign = 1.0 if direction == "bull" else -1.0
        market = None
        mo = market_odds or {}
        if mo.get("available") and (mo.get("odds") or {}).get("p_stop") is not None:
            market = {"p_stop": mo["odds"]["p_stop"], "expiry": mo.get("target_expiration")}
        hist = em.load_history(t, _db(ohlcv_db))
        if hist.empty:
            return {"available": False, "reason": f"No stored price history for {t}."}
        asof = dt.date.fromisoformat(str(hist["date"].iloc[-1]))
        accepted, problem = earnings_history(t)
        next_earn = next_earnings(t, asof)
        out = build_equity_odds(
            t, hist, price=price, asof=asof, horizon_days=max(1, int(round(horizon_days))), expiry=expiry,
            direction="long" if sign > 0 else "short", stop_px=price * (1 - sign * stop_pct),
            target_px=price * (1 + sign * target_pct) if target_pct else None, spread=spread,
            earnings_accepted=accepted, next_earnings=next_earn,
            risk_budget_usd=risk_budget_usd or risk_budget(), market=market,
        )
        _attach_context_flags(out, t, hist=hist, accepted=accepted, next_earn=next_earn, asof=asof)
        out["available"] = True
        if problem:
            out["earnings_problem"] = problem
        return out
    except Exception as exc:          # noqa: BLE001 - an added view; Evaluate still answers without it
        return {"available": False, "reason": str(exc) or type(exc).__name__}


# ── Market weather ───────────────────────────────────────────────────────

def latest_vix() -> Optional[Tuple[str, float]]:
    """The latest VIX close from FRED, cached for 12 hours; None when it cannot be read."""
    path = Path(repo_path(f"{CACHE}/vix_latest.json"))
    if _offline():
        return None
    try:
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            if time.time() - float(d["fetched"]) < VIX_MAX_AGE_S:
                return str(d["date"]), float(d["vix"])
        import requests

        resp = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": "VIXCLS"}, timeout=30)
        resp.raise_for_status()
        rows = [ln.split(",") for ln in resp.text.splitlines()[1:]]
        good = [(d, float(v)) for d, v in rows if v.strip() not in ("", ".")]
        date, vix = good[-1]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"date": date, "vix": vix, "fetched": time.time()}), encoding="utf-8")
        return date, vix
    except Exception:                 # noqa: BLE001
        return None


def stock_weather(*, ohlcv_db: Optional[str] = None, vix: Optional[Tuple[str, float]] = None,
                  n_paths: int = 10_000) -> Dict[str, Any]:
    """One line on how wild the stock market is now, for the top of each desk."""
    from src.odds.equity_odds import mood

    o = stock_odds("SPY", horizon_days=7, ohlcv_db=ohlcv_db, n_paths=n_paths, risk_budget_usd=None)
    r = o["regime"]
    lo, hi = o["range"]["80"]
    calm = float(r["calmer_than"])
    text = (f"SPY: a typical day moves about {r['vol_daily'] * 100:.1f}% (usually {r['vol_daily_usual'] * 100:.1f}%), "
            f"{mood(calm)}. 4 weeks in 5 it ends the week between ${lo:,.0f} and ${hi:,.0f}.")
    ratio = None
    v = vix if vix is not None else latest_vix()
    if v is not None and v[1] > 0:
        month = stock_odds("SPY", horizon_days=30, ohlcv_db=ohlcv_db, n_paths=n_paths, risk_budget_usd=None)
        mlo, mhi = month["range"]["80"]
        model_w = math.log(mhi / mlo)
        vix_w = 2 * 1.2815515655446004 * v[1] / 100 * math.sqrt(month["sessions"] / 252)
        ratio = vix_w / model_w if model_w > 0 else None
        if ratio is not None:
            if ratio >= 1.6:
                note = "more nervous than usual"
            elif ratio <= 1.05:
                note = "less than usual — options are pricing about what history suggests, not more"
            else:
                note = "about the usual premium"
            text += (f" Options (VIX {v[1]:.1f}) price the next month about {ratio:.1f}x as wide as history suggests "
                     f"(usually about {TYPICAL_VIX_RATIO:.1f}x): {note}.")
    return {"text": text, "asof": o["asof"], "vix": v, "vix_ratio": ratio, "calmer_than": calm,
            "vol_daily": r["vol_daily"], "vol_daily_usual": r["vol_daily_usual"], "evidence": o["evidence"]["label"]}


# ── The whole book's bad week (descriptive) ──────────────────────────────

CRYPTO_BOOK_COINS = frozenset({"BTC", "ETH", "SOL"})


def _load_crypto_daily_close(coin: str, *, crypto_db: Optional[str] = None) -> Any:
    """Offline loader for BTC/ETH/SOL daily closes from `data/crypto_market.db::perp_candles`."""
    import sqlite3
    import pandas as pd

    path = Path(crypto_db or repo_path("data/crypto_market.db"))
    if not path.is_file():
        return pd.DataFrame(columns=["date", "close"])
    try:
        con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT open_time_ms, close FROM perp_candles WHERE upper(coin)=? AND interval='1d' ORDER BY open_time_ms",
                (coin.upper(),),
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return pd.DataFrame(columns=["date", "close"])
    if not rows:
        return pd.DataFrame(columns=["date", "close"])
    dates = [dt.datetime.fromtimestamp(int(ts) / 1000, tz=dt.timezone.utc).date().isoformat() for ts, _ in rows]
    closes = [float(cl) for _, cl in rows]
    df = pd.DataFrame({"date": dates, "close": closes})
    return df[df["close"] > 0].drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)


def book_bad_week(holdings: Mapping[str, float], *, ohlcv_db: Optional[str] = None,
                  crypto_db: Optional[str] = None, crypto_frames: Optional[Mapping[str, Any]] = None,
                  n_paths: int = 20_000, q: float = BAD_WEEK_Q) -> Dict[str, Any]:
    """Joint 1-in-20 bad week of holdings {ticker: USD} across equities, ETFs, and BTC/ETH/SOL.

    Each holding uses its own GARCH(1,1) filter while shocks are drawn jointly from matching historical
    sessions so cross-asset co-movement is preserved. Also reports a descriptive top-quartile
    stressed-regime joint bad week to highlight drawdown correlation convergence.
    """
    import pandas as pd

    items = {t.upper(): float(v) for t, v in holdings.items() if v and v > 0}
    if not items:
        raise EquityOddsError("No holdings to measure.")
    frames: Dict[str, Any] = {}
    crypto_included: List[str] = []
    for t in items:
        if crypto_frames is not None and t in crypto_frames:
            frames[t] = crypto_frames[t]
            crypto_included.append(t)
            continue
        eq_df = em.load_history(t, _db(ohlcv_db))
        if not eq_df.empty:
            frames[t] = eq_df
        elif t in CRYPTO_BOOK_COINS:
            c_df = _load_crypto_daily_close(t, crypto_db=crypto_db)
            frames[t] = c_df
            if not c_df.empty:
                crypto_included.append(t)
        else:
            frames[t] = eq_df
    missing = [t for t, f in frames.items() if f.empty]
    if missing:
        raise EquityOddsError(f"No stored prices for {', '.join(missing)}.")
    wide = pd.DataFrame({t: f.set_index("date")["close"] for t, f in frames.items()}).dropna()
    wide = wide.iloc[-em.SESSIONS:]
    if len(wide) < em.MIN_RETURNS:
        raise EquityOddsError("Too few sessions where every holding has a price.")
    r = np.diff(np.log(wide.to_numpy(dtype=float)), axis=0)
    names = list(wide.columns)
    fits = [core.fit_garch(r[:, j]) for j in range(len(names))]
    z = np.column_stack([f.residuals for f in fits])
    rng = np.random.default_rng(em.seed_for("BOOK", str(wide.index[-1])))
    s2 = np.tile([f.s2_next for f in fits], (n_paths, 1))
    w = np.array([f.w for f in fits]); a = np.array([f.a for f in fits]); b = np.array([f.b for f in fits])
    cum = np.zeros((n_paths, len(names)))
    for _ in range(5):
        step = np.sqrt(s2) * z[rng.integers(0, len(z), n_paths)]
        cum += step
        s2 = w + a * step * step + b * s2
    usd = np.array([items[t] for t in names])
    pnl = (np.expm1(cum) * usd).sum(axis=1)
    own = {t: float(-np.quantile(np.expm1(cum[:, j]) * usd[j], q)) for j, t in enumerate(names)}
    joint = float(-np.quantile(pnl, q))
    total = float(usd.sum())

    # Stressed-regime comparison (top quartile of historical equal-weight squared shock days).
    day_stress = np.mean(r * r, axis=1)
    stress_mask = day_stress >= float(np.quantile(day_stress, 0.75))
    z_stress = z[stress_mask]
    stress_joint: Optional[float] = None
    stress_text: Optional[str] = None
    if len(z_stress) >= 60:
        rng_s = np.random.default_rng(em.seed_for("BOOK_STRESS", str(wide.index[-1])))
        s2_s = np.tile([f.s2_next for f in fits], (n_paths, 1))
        cum_s = np.zeros((n_paths, len(names)))
        for _ in range(5):
            step_s = np.sqrt(s2_s) * z_stress[rng_s.integers(0, len(z_stress), n_paths)]
            cum_s += step_s
            s2_s = w + a * step_s * step_s + b * s2_s
        pnl_s = (np.expm1(cum_s) * usd).sum(axis=1)
        stress_joint = float(-np.quantile(pnl_s, q))
        stress_text = (
            f"Stressed-regime comparison (top 25% volatility days): correlations tighten and the joint "
            f"1-in-20 week widens to about ${stress_joint:,.0f} ({stress_joint / total * 100:.1f}%) [DESCRIPTIVE]."
        )

    return {
        "asof": str(wide.index[-1]), "holdings": items, "total_usd": total, "q": q,
        "cross_asset_crypto": sorted(crypto_included),
        "common_sessions": int(len(wide)),
        "joint_bad_week_usd": joint, "joint_bad_week_pct": joint / total,
        "stress_bad_week_usd": stress_joint,
        "stress_bad_week_pct": (stress_joint / total) if stress_joint is not None else None,
        "stress_text": stress_text,
        "own_bad_week_usd": own, "sum_of_own_usd": float(sum(own.values())),
        "label": "descriptive",
        "check_note": ("In the registered check an ETF basket's joint 1-in-20 week was breached in 4.0% of 568 weeks "
                       "(5% claimed); adding each holding's own bad week was breached in only 1.4%, overstating it."),
        "text": (f"1 week in 20, these holdings together lose about ${joint:,.0f} ({joint / total * 100:.1f}%) or more. "
                 f"Adding up each one's own bad week gives ${sum(own.values()):,.0f}: they rarely all have their worst "
                 "week at once, but they do move together, and the joint figure counts that."),
    }


def default_holdings(*, ohlcv_db: Optional[str] = None) -> Dict[str, float]:
    """Real-money holdings the desk knows about (own picks, long-term plan, core-sleeve targets), in USD."""
    from src.topdown.portfolio_fit import load_holdings

    try:
        prof = json.loads(Path(repo_path("data/tfsa_profile.json")).read_text(encoding="utf-8"))
        tfsa = float(prof.get("tfsa_usd") or 0)
    except (OSError, ValueError):
        tfsa = 0.0
    out: Dict[str, float] = {}
    for h in load_holdings():
        hist = em.load_history(h.ticker, _db(ohlcv_db))
        if hist.empty:
            continue
        px = float(hist["close"].iloc[-1])
        val = (h.shares or 0) * px if h.shares else (h.weight or 0) * tfsa
        if val > 0:
            out[h.ticker] = out.get(h.ticker, 0.0) + val
    return out


__all__ = ["book_bad_week", "decision_hub_odds", "default_holdings", "earnings_history", "latest_vix", "next_earnings", "risk_budget",
           "stock_odds", "stock_weather"]
