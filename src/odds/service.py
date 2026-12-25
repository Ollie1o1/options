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
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from src.crypto_desk import odds_model as core
from src.odds import equity_model as em
from src.odds.equity_odds import ETFS, EquityOddsError, build_equity_odds
from src.paths import repo_path

CACHE = "data/odds_cache"
EARNINGS_MAX_AGE_DAYS = 7.0
VIX_MAX_AGE_S = 12 * 3600
VIX_RETRY_S = 1800                # how soon to look again while the newest finished session is still missing
TYPICAL_VIX_RATIO = 1.29          # the check's median VIX range width over the model's (SPY, 21 sessions)
BAD_WEEK_Q = 0.05


def _db(ohlcv_db: Optional[str]) -> str:
    return ohlcv_db or repo_path(em.DEFAULT_DB)


def _load_eq_history_safe(ticker: str, ohlcv_db: Optional[str]) -> Any:
    import sqlite3
    import pandas as pd

    db_path = _db(ohlcv_db)
    if not Path(db_path).is_file():
        return pd.DataFrame(columns=["date", "close", "high", "low", "volume"])
    try:
        return em.load_history(ticker, db_path)
    except (sqlite3.Error, OSError):
        return pd.DataFrame(columns=["date", "close", "high", "low", "volume"])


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
    today = dt.date.today()
    stale_days = max(0, (today - asof).days)
    end_dt: Optional[dt.date] = None
    try:
        end_dt = dt.date.fromisoformat(str(out.get("end_date") or "")[:10])
    except ValueError:
        end_dt = None
    is_stale = stale_days > 4 or (end_dt is not None and end_dt < today)
    out["stale_days"] = stale_days
    out["stale"] = is_stale
    if is_stale:
        past_note = f"; window ended {end_dt.isoformat()}" if (end_dt is not None and end_dt < today) else ""
        stale_msg = (
            f"STALE DATA ({stale_days}d old, last bar {asof.isoformat()}{past_note}) — "
            f"run `opt refresh` before using these ranges."
        )
        out["price_note"] = stale_msg
        if isinstance(out.get("lines"), list):
            out["lines"] = [stale_msg, *out["lines"]]
    else:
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

def _write_vix_cache(path: Path, date_str: str, vix: float, *, source: str = "FRED") -> Tuple[str, float]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(
        json.dumps({"date": date_str, "vix": round(float(vix), 4), "fetched": time.time(), "source": source}),
        encoding="utf-8",
    )
    os.replace(tmp, path)
    return date_str, float(vix)


def refresh_vix_cache(
    *,
    cache_path: Optional[str] = None,
    plumbing_path: str = "data/macro_plumbing.json",
    vol_db: str = "data/vol_context_archive.db",
    rates_path: str = "data/macro_rates_cache.json",
) -> Optional[Tuple[str, float]]:
    """Refresh ``data/odds_cache/vix_latest.json`` with the newest dated close: saved files, then FRED, then Yahoo."""
    path = Path(cache_path or repo_path(f"{CACHE}/vix_latest.json"))
    found: List[Tuple[str, float, str]] = []

    def add(day: Any, value: Any, source: str) -> None:
        d, v = str(day or "")[:10], float(value or 0.0)
        if len(d) == 10 and math.isfinite(v) and v > 0:
            found.append((d, v, source))

    from src.breakout.refresh import completed_session

    # Saved files first: another job often has the newest close already, while FRED can lag a day or not answer.
    _local_vix_readings(add, plumbing_path=plumbing_path, vol_db=vol_db, rates_path=rates_path)
    due = completed_session() or ""
    if not _offline() and max((d for d, _v, _s in found), default="") < due:
        try:
            from src.alpha.macro_plumbing import fetch_fred_observations

            pts = fetch_fred_observations("VIXCLS", limit=10, sort_order="desc")
            if pts:
                add(*max((str(d), v) for d, v in pts), "FRED")
        except Exception:  # noqa: BLE001
            pass
        if max((d for d, _v, _s in found), default="") < due:
            try:
                import yfinance as yf

                closes = yf.Ticker("^VIX").history(period="5d")["Close"].dropna()
                add(closes.index[-1].strftime("%Y-%m-%d"), closes.iloc[-1], "yfinance")
            except Exception:  # noqa: BLE001
                pass
    if not found:
        return None
    day, value, source = max(found, key=lambda x: x[0])
    return _write_vix_cache(path, day, value, source=source)


def _session_of(stamp: Any) -> str:
    """The session a saved VIX belongs to: a file written on a Sunday, or before the open, holds the previous close."""
    from src.data_quality import is_trading_day

    raw = str(stamp or "")
    try:
        when = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if len(raw) > 10:
        et = when.astimezone(ZoneInfo("America/New_York")) if when.tzinfo else when
        when = et - dt.timedelta(days=1) if et.time() < dt.time(9, 30) else et
    day = when.date()
    while not is_trading_day(day):
        day -= dt.timedelta(days=1)
    return day.isoformat()


def _local_vix_readings(add: Callable[[Any, Any, str], None], *, plumbing_path: str, vol_db: str, rates_path: str) -> None:
    """Every VIX close saved by another job, with its own date. The caller takes the newest, whichever file holds it."""
    try:
        plumb = json.loads(Path(repo_path(plumbing_path)).read_text(encoding="utf-8"))
        curve = plumb.get("vix_curve") if isinstance(plumb.get("vix_curve"), dict) else {}
        add(_session_of(plumb.get("updated_at") or plumb.get("as_of")), curve.get("vix") or plumb.get("vix_spot"), "macro_plumbing")
    except Exception:  # noqa: BLE001
        pass
    try:
        import sqlite3

        con = sqlite3.connect(Path(repo_path(vol_db)).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT snap_date, vix FROM vol_context_snapshots WHERE vix IS NOT NULL ORDER BY snap_date DESC LIMIT 1"
            ).fetchone()
        finally:
            con.close()
        if row:
            add(_session_of(row[0]), row[1], "vol_context_archive")
    except Exception:  # noqa: BLE001
        pass
    try:
        rates = json.loads(Path(repo_path(rates_path)).read_text(encoding="utf-8"))
        when = rates.get("as_of") or {}
        add(when.get("VIXCLS") or when.get("VIX"), rates.get("vixcls"), "macro_rates_cache")
    except Exception:  # noqa: BLE001
        pass


def latest_vix() -> Optional[Tuple[str, float]]:
    """The latest VIX close, looked up again after 12 hours or once a newer session has finished; None when unreadable."""
    path = Path(repo_path(f"{CACHE}/vix_latest.json"))
    if _offline():
        return None
    try:
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            from src.breakout.refresh import completed_session

            age = time.time() - float(d["fetched"])
            if age < VIX_MAX_AGE_S and (str(d["date"]) >= (completed_session() or "") or age < VIX_RETRY_S):
                return str(d["date"]), float(d["vix"])
        return refresh_vix_cache(cache_path=str(path))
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
    stale_prefix = (
        f"[STALE {o['stale_days']}d · as of {o['asof']}] "
        if o.get("stale") and o.get("stale_days")
        else ""
    )
    text = (f"{stale_prefix}SPY: a typical day moves about {r['vol_daily'] * 100:.1f}% (usually {r['vol_daily_usual'] * 100:.1f}%), "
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
            text += (f" Options (VIX {v[1]:.1f} on {v[0]}) price the next month about {ratio:.1f}x as wide as history suggests "
                     f"(usually about {TYPICAL_VIX_RATIO:.1f}x): {note}.")
    return {"text": text, "asof": o["asof"], "stale": bool(o.get("stale")), "stale_days": int(o.get("stale_days") or 0),
            "vix": v, "vix_ratio": ratio, "calmer_than": calm,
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
                  n_paths: int = 20_000, q: float = BAD_WEEK_Q,
                  allow_short: bool = False) -> Dict[str, Any]:
    """Joint 1-in-20 bad week of holdings {ticker: USD} across equities, ETFs, and BTC/ETH/SOL.

    Each holding uses its own GARCH(1,1) filter while shocks are drawn jointly from matching historical
    sessions so cross-asset co-movement is preserved. Also reports a descriptive top-quartile
    stressed-regime joint bad week to highlight drawdown correlation convergence.
    """
    import pandas as pd

    if allow_short:
        items = {t.upper(): float(v) for t, v in holdings.items() if v and abs(float(v)) > 1e-6}
    else:
        items = {t.upper(): float(v) for t, v in holdings.items() if v and float(v) > 0}
    if not items:
        raise EquityOddsError("No holdings to measure.")
    frames: Dict[str, Any] = {}
    crypto_included: List[str] = []
    for t in items:
        if crypto_frames is not None and t in crypto_frames:
            frames[t] = crypto_frames[t]
            crypto_included.append(t)
            continue
        eq_df = _load_eq_history_safe(t, ohlcv_db)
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
    total = float(np.abs(usd).sum())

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


def market_vs_model_vol(
    history_odds: Optional[Mapping[str, Any]],
    option_iv: Optional[float],
) -> Optional[float]:
    """Ratio of option-implied 80% range width to calibrated GARCH 80% range width.

    Values below 1.15x indicate options are cheap relative to calibrated historical swings
    (unfavourable for selling short-vol credit spreads; typical SPY premium is ~1.29x).
    """
    if not isinstance(history_odds, Mapping) or option_iv is None:
        return None
    try:
        iv_f = float(option_iv)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(iv_f) or iv_f <= 0.0:
        return None
    iv_dec = iv_f / 100.0 if iv_f > 3.0 else iv_f
    if iv_dec <= 0.01 or iv_dec > 5.0:
        return None
    rng = history_odds.get("range")
    if not isinstance(rng, Mapping):
        return None
    b80 = rng.get("80") or (rng.get("bands") or {}).get("80")
    if not isinstance(b80, (list, tuple)) or len(b80) != 2:
        return None
    lo, hi = float(b80[0]), float(b80[1])
    if lo <= 0.0 or hi <= lo:
        return None
    sessions = history_odds.get("sessions")
    if sessions is not None and float(sessions) > 0:
        t_years = float(sessions) / 252.0
    else:
        h_days = float(history_odds.get("horizon_days") or 7.0)
        t_years = h_days / 365.0
    model_w = math.log(hi / lo)
    if model_w <= 1e-9:
        return None
    mkt_w = 2.0 * 1.2815515655446004 * iv_dec * math.sqrt(max(t_years, 1.0 / 365.0))
    ratio = mkt_w / model_w
    return round(ratio, 3) if math.isfinite(ratio) and ratio > 0.0 else None


def _load_open_desk_crypto_holdings(
    *,
    crypto_paper_db: str = "data/crypto_paper.db",
    journal_db: str = "data/decision_journal.db",
) -> Dict[str, float]:
    """Read open desk/journal crypto exposures (BTC/ETH/SOL only; NEVER reads locked shadow or call books)."""
    import sqlite3

    out: Dict[str, float] = {}
    p_path = Path(repo_path(crypto_paper_db))
    if p_path.is_file():
        try:
            con = sqlite3.connect(p_path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "positions" in tables:
                    cols = {r[1] for r in con.execute("PRAGMA table_info(positions)")}
                    if {"coin", "side", "notional_usd", "status", "book"}.issubset(cols):
                        rows = con.execute(
                            "SELECT UPPER(coin), LOWER(side), notional_usd FROM positions "
                            "WHERE LOWER(status)='open' AND LOWER(book)='desk'"
                        ).fetchall()
                        for coin, side, ntl in rows:
                            if coin in CRYPTO_BOOK_COINS and ntl and float(ntl) > 0:
                                sgn = -1.0 if side == "short" else 1.0
                                out[coin] = out.get(coin, 0.0) + sgn * float(ntl)
            finally:
                con.close()
        except sqlite3.Error:
            pass

    j_path = Path(repo_path(journal_db))
    if j_path.is_file():
        try:
            con = sqlite3.connect(j_path.resolve().as_uri() + "?mode=ro", uri=True)
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "decisions" in tables:
                    rows = con.execute(
                        "SELECT UPPER(symbol), LOWER(direction), entry_px, stop_px, max_risk_usd "
                        "FROM decisions WHERE LOWER(status)='open' AND LOWER(asset_class)='crypto'"
                    ).fetchall()
                    for sym, direc, epx, spx, rk in rows:
                        if sym not in CRYPTO_BOOK_COINS or sym in out:
                            continue
                        rk_f = float(rk or 0.0)
                        if rk_f <= 0:
                            continue
                        epx_f = float(epx or 0.0)
                        spx_f = float(spx) if spx is not None else None
                        stop_d = abs(epx_f - spx_f) / epx_f if (epx_f > 0 and spx_f is not None and abs(epx_f - spx_f) > 1e-9) else 0.05
                        ntl = min(rk_f / max(0.01, stop_d), rk_f * 20.0)
                        sgn = -1.0 if direc in ("bear", "short") else 1.0
                        out[sym] = out.get(sym, 0.0) + sgn * ntl
            finally:
                con.close()
        except sqlite3.Error:
            pass
    return {k: v for k, v in out.items() if abs(v) > 1e-6}


def default_holdings(
    *,
    ohlcv_db: Optional[str] = None,
    profile_path: str = "data/tfsa_profile.json",
    include_crypto: bool = True,
    crypto_paper_db: str = "data/crypto_paper.db",
    journal_db: str = "data/decision_journal.db",
) -> Dict[str, float]:
    """Real-money & open-desk holdings (core TFSA, own picks, long-term plan, desk crypto), in USD."""
    from src.topdown.portfolio_fit import load_holdings

    tfsa = 0.0
    core_holdings: Dict[str, float] = {}
    try:
        prof = json.loads(Path(repo_path(profile_path)).read_text(encoding="utf-8"))
        tfsa = float(prof.get("tfsa_usd") or 0)
        raw_core = prof.get("core_holdings") or {}
        if isinstance(raw_core, dict):
            core_holdings = {str(k).upper().strip(): float(v) for k, v in raw_core.items() if k and float(v or 0) > 0}
    except (OSError, ValueError):
        pass

    out: Dict[str, float] = {}
    has_real_core = bool(core_holdings)
    for tk, sh in core_holdings.items():
        hist = _load_eq_history_safe(tk, ohlcv_db)
        if hist.empty:
            continue
        px = float(hist["close"].iloc[-1])
        val = sh * px
        if val > 0:
            out[tk] = out.get(tk, 0.0) + val

    for h in load_holdings():
        if has_real_core and "core sleeve" in str(getattr(h, "source", "") or "").lower():
            continue
        hist = _load_eq_history_safe(h.ticker, ohlcv_db)
        if hist.empty:
            continue
        px = float(hist["close"].iloc[-1])
        val = (h.shares or 0) * px if h.shares else (h.weight or 0) * tfsa
        if val > 0:
            out[h.ticker] = out.get(h.ticker, 0.0) + val

    if include_crypto:
        for coin, signed_usd in _load_open_desk_crypto_holdings(
            crypto_paper_db=crypto_paper_db, journal_db=journal_db
        ).items():
            if signed_usd > 0:
                out[coin] = out.get(coin, 0.0) + signed_usd
    return out


def marginal_book_bad_week(
    base_holdings: Mapping[str, float],
    *,
    candidate_ticker: str,
    candidate_usd: float,
    direction: str = "bull",
    ohlcv_db: Optional[str] = None,
    crypto_db: Optional[str] = None,
    crypto_frames: Optional[Mapping[str, Any]] = None,
    n_paths: int = 10_000,
) -> Dict[str, Any]:
    """Marginal whole-book 1-in-20 bad-week risk: before vs. after adding a candidate trade.

    Works across equities, ETFs, and BTC/ETH/SOL using joint historical GARCH shocks.
    Returns ``{"available": False, "reason": ...}`` cleanly whenever history is missing.
    """
    cand_tk = str(candidate_ticker or "").upper().strip()
    cand_amt = abs(float(candidate_usd or 0.0))
    if not cand_tk or not math.isfinite(cand_amt) or cand_amt <= 0.0:
        return {"available": False, "reason": "No positive candidate notional to simulate."}
    is_bull = str(direction or "bull").strip().lower() in ("bull", "long", "buy", "up")
    signed_cand = cand_amt if is_bull else -cand_amt

    # Keep only base holdings that actually have local price history so one missing ticker
    # does not blind the entire whole-book calculation.
    usable_base: Dict[str, float] = {}
    skipped: List[str] = []
    for raw_tk, raw_v in (base_holdings or {}).items():
        tk = str(raw_tk or "").upper().strip()
        try:
            vf = float(raw_v)
        except (TypeError, ValueError):
            continue
        if not tk or abs(vf) <= 1e-6:
            continue
        has_hist = False
        if crypto_frames is not None and tk in crypto_frames and not crypto_frames[tk].empty:
            has_hist = True
        elif not _load_eq_history_safe(tk, ohlcv_db).empty:
            has_hist = True
        elif tk in CRYPTO_BOOK_COINS and not _load_crypto_daily_close(tk, crypto_db=crypto_db).empty:
            has_hist = True
        if has_hist:
            usable_base[tk] = usable_base.get(tk, 0.0) + vf
        else:
            skipped.append(tk)

    after_map = dict(usable_base)
    after_map[cand_tk] = after_map.get(cand_tk, 0.0) + signed_cand
    if abs(after_map[cand_tk]) <= 1e-6:
        after_map.pop(cand_tk, None)

    try:
        before = (
            book_bad_week(
                usable_base, ohlcv_db=ohlcv_db, crypto_db=crypto_db, crypto_frames=crypto_frames,
                n_paths=n_paths, allow_short=True,
            )
            if usable_base
            else None
        )
        after = (
            book_bad_week(
                after_map, ohlcv_db=ohlcv_db, crypto_db=crypto_db, crypto_frames=crypto_frames,
                n_paths=n_paths, allow_short=True,
            )
            if after_map
            else None
        )
    except EquityOddsError as exc:
        return {"available": False, "reason": str(exc), "skipped_tickers": sorted(set(skipped))}

    if after is None:
        return {
            "available": True,
            "candidate_ticker": cand_tk,
            "candidate_usd": round(signed_cand, 2),
            "direction": "bull" if is_bull else "bear",
            "asof": before["asof"] if before else None,
            "common_sessions": before["common_sessions"] if before else 0,
            "cross_asset_crypto": before["cross_asset_crypto"] if before else [],
            "before_total_usd": round(float(before["total_usd"]), 2) if before else 0.0,
            "after_total_usd": 0.0,
            "before_bad_week_usd": round(float(before["joint_bad_week_usd"]), 2) if before else 0.0,
            "before_bad_week_pct": round(float(before["joint_bad_week_pct"]), 4) if before else 0.0,
            "after_bad_week_usd": 0.0,
            "after_bad_week_pct": 0.0,
            "marginal_bad_week_usd": round(-float(before["joint_bad_week_usd"]), 2) if before else 0.0,
            "marginal_bad_week_pct": round(-float(before["joint_bad_week_pct"]), 4) if before else 0.0,
            "before_stress_usd": round(float(before["stress_bad_week_usd"]), 2) if (before and before.get("stress_bad_week_usd") is not None) else None,
            "after_stress_usd": 0.0,
            "marginal_stress_usd": round(-float(before["stress_bad_week_usd"]), 2) if (before and before.get("stress_bad_week_usd") is not None) else None,
            "hedging": True,
            "holdings_count_before": len(usable_base),
            "holdings_count_after": 0,
            "skipped_tickers": sorted(set(skipped)),
            "label": "descriptive",
            "summary": f"Offsets existing {cand_tk} exposure completely (1-in-20 bad week drops to $0).",
        }

    b_tot = float(before["total_usd"]) if before else 0.0
    a_tot = float(after["total_usd"])
    b_usd = float(before["joint_bad_week_usd"]) if before else 0.0
    b_pct = float(before["joint_bad_week_pct"]) if before else 0.0
    a_usd = float(after["joint_bad_week_usd"])
    a_pct = float(after["joint_bad_week_pct"])
    d_usd = a_usd - b_usd
    d_pct = a_pct - b_pct

    b_str = float(before["stress_bad_week_usd"]) if (before and before.get("stress_bad_week_usd") is not None) else (0.0 if before is None else None)
    a_str = float(after["stress_bad_week_usd"]) if after.get("stress_bad_week_usd") is not None else None
    d_str = (a_str - b_str) if (a_str is not None and b_str is not None) else None

    if before is not None:
        stress_note = f"; stressed -${a_str:,.0f}" if a_str is not None else ""
        summary = (
            f"Whole-book 1-in-20 bad week: -${b_usd:,.0f} ({b_pct * 100:.1f}%) -> "
            f"-${a_usd:,.0f} ({a_pct * 100:.1f}%) ({d_usd:+,.0f} marginal{stress_note})."
        )
    else:
        stress_note = f"; stressed -${a_str:,.0f}" if a_str is not None else ""
        summary = (
            f"Standalone 1-in-20 bad week on ${a_tot:,.0f}: -${a_usd:,.0f} ({a_pct * 100:.1f}%{stress_note}; "
            "no existing holdings loaded)."
        )

    return {
        "available": True,
        "candidate_ticker": cand_tk,
        "candidate_usd": round(signed_cand, 2),
        "direction": "bull" if is_bull else "bear",
        "asof": after["asof"],
        "common_sessions": int(after["common_sessions"]),
        "cross_asset_crypto": list(after.get("cross_asset_crypto") or []),
        "before_total_usd": round(b_tot, 2),
        "after_total_usd": round(a_tot, 2),
        "before_bad_week_usd": round(b_usd, 2),
        "before_bad_week_pct": round(b_pct, 4),
        "after_bad_week_usd": round(a_usd, 2),
        "after_bad_week_pct": round(a_pct, 4),
        "marginal_bad_week_usd": round(d_usd, 2),
        "marginal_bad_week_pct": round(d_pct, 4),
        "before_stress_usd": round(b_str, 2) if b_str is not None else None,
        "after_stress_usd": round(a_str, 2) if a_str is not None else None,
        "marginal_stress_usd": round(d_str, 2) if d_str is not None else None,
        "hedging": bool(before is not None and d_usd < 0.0),
        "holdings_count_before": len(usable_base),
        "holdings_count_after": len(after_map),
        "skipped_tickers": sorted(set(skipped)),
        "label": "descriptive",
        "summary": summary,
    }


__all__ = [
    "book_bad_week", "decision_hub_odds", "default_holdings", "earnings_history",
    "latest_vix", "marginal_book_bad_week", "market_vs_model_vol", "next_earnings",
    "refresh_vix_cache", "risk_budget", "stock_odds", "stock_weather",
]
