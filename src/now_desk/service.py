"""What the front page says, one block per call so a slow one never holds the others back.

Each block returns plain sentences plus `facts`: a few named values the browser compares with the last visit to say what
changed. Nothing here is a new signal: the answers come from the same functions the stock and crypto pages use.
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.now_desk.positions import open_positions

DEFAULT_OHLCV = "data/equity_ohlcv.db"
LIVE_MAX_AGE_S = 15 * 60
EXIT_CHECK_EVERY_S = 600.0
# When option spreads are tightest, from the H4 test on real US option quotes (src/radar/live_options.py), in plain words.
_WINDOWS = {
    "AFTER_HOURS": "The market is closed. Option spreads are tightest from 11:30 to 13:30 and 15:15 to 15:50 New York time.",
    "OPEN_WIDE": "Early session: option spreads are about twice as wide as at midday. Wait until 11:30 New York time.",
    "FED_1400_WINDOW": "Around 14:00 New York time: check for a Fed announcement before trading options.",
    "OPTIMAL_OPRA_WINDOW": "Option spreads are at their tightest now.",
    "NORMAL_RTH": "The market is open. Option spreads are tightest from 11:30 to 13:30 and 15:15 to 15:50 New York time.",
}
_exit_lock = threading.Lock()
_exit_checked = [0.0]


def _fact(key: str, label: str, value: Any, href: str) -> Dict[str, Any]:
    return {"key": key, "label": label, "value": value, "href": href}


def stocks_block(*, ohlcv_db: str = DEFAULT_OHLCV, profile: Any = None, state: Optional[Mapping[str, Any]] = None,
                 coverage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The core sleeve's answer for today, with its orders, and whether an option can be traded well right now."""
    from src.core_sleeve import build_today_answer, core_sleeve_state
    from src.radar.live_options import options_execution_window_guidance

    if profile is None:
        from src.profile import load_profile

        profile = load_profile()
    st = dict(state) if state is not None else core_sleeve_state(profile, ohlcv_db=ohlcv_db)
    ans = build_today_answer(st, st.get("sleeve_guard"), profile)
    window = options_execution_window_guidance()
    freshness = _freshness(ohlcv_db, coverage)
    orders = ", ".join(f"{o['action'].lower()} {o['ticker']}" for o in ans["orders"]) or "none"
    return {
        "state": ans["state"], "headline": ans["action"], "why": ans["why"], "orders": ans["orders"], "cash_text": ans["cash_text"],
        "cost": ans["cost"], "history": ans["history"]["text"], "evidence": ans["evidence"], "as_of": ans["prices_as_of"],
        "window": {"good_now": window["window"] == "OPTIMAL_OPRA_WINDOW", "text": _WINDOWS.get(str(window["window"]), str(window.get("note") or ""))},
        "freshness": freshness, "href": "/desk#tab=today",
        "facts": [_fact("stocks.state", "Core sleeve", ans["state"].replace("_", " ").title(), "/desk#tab=today"),
                  _fact("stocks.orders", "Core sleeve orders", orders, "/desk#tab=today")],
    }


def _freshness(ohlcv_db: str, coverage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Whether the stock prices are current, judged by the same rule as the badge on the other pages."""
    from src.now_desk.positions import equity_marks
    from src.price_coverage import coverage_notes
    from src.web_desk.freshness import build_freshness_banner

    spy = equity_marks(["SPY"], ohlcv_db).get("SPY")
    b = build_freshness_banner(ohlcv_last=spy[1] if spy else None, ohlcv_db=ohlcv_db, coverage=coverage)
    cov, expected = b.get("coverage") or {}, b.get("expected_session")
    if not b["prices_need_update"]:
        text = f"Prices are current to the {expected} close."
    elif not spy or b.get("ohlcv_sessions_behind"):
        text = f"The newest close is {spy[1] if spy else 'missing'}; {expected} is out."
    else:
        text = "; ".join(coverage_notes({**cov, "missing_sessions": []})) + "."
    return {"ok": not b["prices_need_update"], "expected": expected, "text": text, "behind": cov.get("behind"), "tickers": cov.get("tickers")}


def crypto_block(desk: Any, *, now_ms: Optional[int] = None) -> Dict[str, Any]:
    """The BTC and ETH trend answers from the live scan, or from saved daily bars while the scan is loading."""
    from src.crypto_desk.coin_call import trend_call
    from src.crypto_desk.db import load_perp_candles

    now = now_ms or int(time.time() * 1000)
    snap: Any = getattr(desk, "last", None)
    live = snap is not None and (now - snap.asof_ms) / 1000.0 <= LIVE_MAX_AGE_S
    calls: List[Dict[str, Any]] = []
    for coin in ("BTC", "ETH"):
        if live and coin in snap.assets:
            daily, price, source = (snap.high_risk_daily or {}).get(coin), float(snap.assets[coin].mark_px), "live"
        else:
            daily = load_perp_candles(coin, "1d", limit=130, db_path=getattr(desk, "market_db", "data/crypto_market.db"))
            price, source = (float(daily["close"].iloc[-1]) if not daily.empty else 0.0), "saved daily bars"
        calls.append({**trend_call(coin, daily, now_ms=now, price=price), "source": source})
    posture = str(snap.macro.posture) if live else None
    return {
        "calls": calls, "live": live, "as_of_ms": snap.asof_ms if live else None, "posture": posture, "href": "/crypto#tab=desk",
        "facts": [*(_fact(f"crypto.{c['coin']}", f"{c['name']} trend", {"LONG": "Paper long", "CASH": "Cash"}.get(c["state"], "No reading"),
                          "/crypto#tab=desk") for c in calls),
                  *([_fact("crypto.posture", "Crypto macro posture", posture.replace("_", " ").title(), "/crypto#tab=desk")] if posture else [])],
    }


def close_paper_exits(*, journal_db: str, ohlcv_db: str, market_db: str, force: bool = False) -> List[Dict[str, Any]]:
    """Close paper decisions whose rule has fired, at most every ten minutes."""
    from src.decision_hub.paper_exits import close_due

    with _exit_lock:
        if not force and time.monotonic() - _exit_checked[0] < EXIT_CHECK_EVERY_S and _exit_checked[0]:
            return []
        _exit_checked[0] = time.monotonic()
        return close_due(journal_db=journal_db, ohlcv_db=ohlcv_db, market_db=market_db)


def positions_block(rows: Sequence[Dict[str, Any]], portfolio: Mapping[str, Any]) -> Dict[str, Any]:
    """Every open position and the one risk figure they add up to."""
    heat = dict(portfolio.get("heat") or {})
    held = sorted({r["symbol"] for r in rows})
    return {
        "rows": list(rows), "count": len(rows), "needs_action": sum(any(n["level"] == "act" for n in r["needs"]) for r in rows),
        "heat": {"risk_usd": heat.get("combined_risk_usd"), "pct": heat.get("combined_heat_pct"), "cap_pct": heat.get("cap_pct"),
                 "status": heat.get("status"), "worst_usd": heat.get("worst_crisis_pnl_usd"), "worst_label": heat.get("worst_crisis_label")},
        "capital_usd": (portfolio.get("capital") or {}).get("total_capital_usd"),
        "facts": [_fact("book.open", "Open positions", ", ".join(held) or "none", "/now#tab=positions"),
                  _fact("book.heat", "Risk used", str(heat.get("status") or "unknown").title(), "/now#tab=positions")],
    }


def attention_items(
    rows: Sequence[Mapping[str, Any]], *, stocks: Optional[Mapping[str, Any]] = None, journal_alerts: Sequence[Mapping[str, Any]] = (),
    crypto_events: Sequence[Mapping[str, Any]] = (), closed: Sequence[Mapping[str, Any]] = (), reads: Sequence[Mapping[str, Any]] = (),
    jobs: Sequence[str] = (),
) -> List[Dict[str, Any]]:
    """One list, worst first: act (a decision is due), watch (it may become one), info (worth knowing)."""
    out: List[Dict[str, Any]] = []

    def add(level: str, title: str, text: str, href: str, action: str) -> None:
        out.append({"level": level, "title": title, "text": text, "href": href, "action": action})

    for r in rows:
        if r["needs"]:
            top = r["needs"][0]
            add(top["level"], f"{r['symbol']} {r['side'].lower()} ({r['book_label'].lower()}, {r['mode']})",
                " ".join(n["text"] for n in r["needs"]), r["href"], "Open it")
    seen = {str(r["symbol"]) for r in rows if r["needs"]}
    own = {"STOP_HIT", "NEAR_STOP", "TIME_EXIT_DUE", "TARGET_HIT"}       # the position list above already says these
    for a in journal_alerts:
        if str(a.get("code")) in own and str(a.get("symbol")) in seen:
            continue
        add("act" if a.get("severity") == "CRITICAL" else "watch", str(a.get("title") or a.get("label") or a.get("symbol") or "Position"),
            str(a.get("detail") or ""), "/decide#tab=scorecard", "Open journal")
    if stocks:
        state = str(stocks.get("state"))
        if state in ("START", "REBALANCE"):
            add("act", "Core sleeve has orders", str(stocks["headline"]), "/desk#tab=today", "See the orders")
        elif state in ("REVIEW", "PAUSE"):
            add("act", "Core sleeve stop rule", str(stocks["headline"]), "/desk#tab=today", "Read why")
        fresh = stocks.get("freshness") or {}
        if not fresh.get("ok", True):
            add("act" if state == "STALE" else "watch", "Stock prices need updating", str(fresh.get("text") or ""), "", "update-prices")
    for c in closed:
        add("info", f"{c['symbol']} paper trade closed itself",
            f"{'Its stop was reached' if c['reason'] == 'stop' else 'Its time limit was up'} on {c['date']}.", "/decide#tab=scorecard", "See the result")
    for e in crypto_events:
        sev = str(e.get("severity") or "").upper()
        if sev in ("CRITICAL", "WARN", "WARNING", "HIGH"):
            add("act" if sev == "CRITICAL" else "watch", str(e.get("title") or "Crypto"), str(e.get("body") or e.get("detail") or ""), "/crypto#tab=desk", "Open crypto")
    for text in jobs:
        add("watch", "A background job needs a look", str(text), "/desk#tab=lab", "Open studies")
    for rd in reads:
        days = int(rd.get("days") or 0)
        when = "today" if days <= 0 else "tomorrow" if days == 1 else f"in {days} days"
        add("info", f"Study result due {when}", f"{str(rd.get('id')).replace('-', ' ')} is read on {rd.get('date')}.", "/desk#tab=lab", "Open studies")
    order = {"act": 0, "watch": 1, "info": 2}
    return sorted(out, key=lambda i: order[i["level"]])


def job_problems(now: Optional[dt.datetime] = None) -> List[str]:
    """Scheduled jobs that are overdue on the machine that runs them; empty where no job has ever run."""
    from src.maintenance import DEFAULT_STATE_PATH, load_state
    from src.maintenance_health import compute_health

    state = load_state(DEFAULT_STATE_PATH)
    if not state:
        return []
    rep = compute_health(state, now or dt.datetime.now())
    if rep.first_run:
        return []
    return [f"{j.name.replace('-', ' ')} last ran {j.last_run or 'never'}, {j.business_days_stale} working days ago."
            for j in rep.jobs if j.severity == "CRITICAL"]


def ideas_block(pick_log_db: Optional[str] = None) -> Dict[str, Any]:
    """The names on the newest saved idea list. It only reads the list; opening Find for me is what records one."""
    from src.decision_hub import pick_log
    from src.now_desk.positions import _query

    path = pick_log._path(pick_log_db)
    rows = _query(path, "SELECT et_date, tier, symbol, asset_class, signal_id FROM picks WHERE et_date=(SELECT MAX(et_date) FROM picks) "
                        "AND tier IN (1,2) ORDER BY tier, symbol")
    tiers: Dict[int, List[str]] = {1: [], 2: []}
    for r in rows:
        if r["symbol"] not in tiers[int(r["tier"])]:
            tiers[int(r["tier"])].append(str(r["symbol"]))
    day = str(rows[0]["et_date"]) if rows else None
    return {"as_of": day, "tested": tiers[1], "several_lenses": tiers[2], "href": "/decide#tab=finder",
            "facts": [_fact("ideas.tier2", "Names several lenses agree on", ", ".join(tiers[2]) or "none", "/decide#tab=finder")] if day else []}


__all__ = ["stocks_block", "crypto_block", "positions_block", "attention_items", "close_paper_exits", "job_problems", "ideas_block",
           "open_positions"]
