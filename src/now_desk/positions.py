"""Every open position in one list, read only, whichever book it was placed in.

Six places can hold a position: the core sleeve (profile), stock picks, the options paper ledger, the crypto paper book,
the decision journal and the Hyperliquid wallet. Each row says which one, what it risks, where its stop is and what
needs doing. Study books (shadow, coin calls, O1 and trend paper) are never read here. A price that is missing stays
missing, and an option shows no profit figure because none of these books stores a live quote for it.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
from contextlib import closing
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.paths import repo_path

NEAR_STOP = 0.015
NEAR_LIQ = 0.10
BOOKS: Dict[str, str] = {
    "core": "Core sleeve", "picks": "Stock picks", "options": "Options paper", "crypto": "Crypto paper",
    "high_risk": "Crypto high-risk paper", "journal": "Journal", "wallet": "Hyperliquid wallet",
}
Mark = Tuple[float, str]


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _query(path: str, sql: str, params: Sequence[Any] = ()) -> List[Dict[str, Any]]:
    full = repo_path(path)
    if not os.path.isfile(full):
        return []
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=5.0)) as con:
            con.row_factory = sqlite3.Row
            return [dict(r) for r in con.execute(sql, tuple(params))]
    except sqlite3.Error:
        return []


def equity_marks(symbols: Sequence[str], ohlcv_db: str) -> Dict[str, Mark]:
    out: Dict[str, Mark] = {}
    for sym in sorted({s for s in symbols if s}):
        got = _query(ohlcv_db, "SELECT date, close FROM ohlcv WHERE ticker=? ORDER BY date DESC LIMIT 1", (sym,))
        px = _num(got[0]["close"]) if got else None
        if got and px and px > 0:
            out[sym] = (px, str(got[0]["date"])[:10])
    return out


def _row(book: str, key: Any, symbol: str, side: str, **kw: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = {
        "id": f"{book}:{key}", "book": book, "book_label": BOOKS[book], "symbol": symbol, "side": side, "mode": "paper",
        "asset": "stock", "what": "", "opened": None, "entry": None, "mark": None, "mark_as_of": None, "stop": None,
        "target": None, "exit_by": None, "risk_usd": None, "pnl_usd": None, "liq": None, "closes_itself": False, "href": "",
        "value_usd": None,
    }
    return {**base, **kw}


def needs(row: Mapping[str, Any], today: dt.date) -> List[Dict[str, str]]:
    """What this position asks for, worst first. The same few checks for every book."""
    out: List[Dict[str, str]] = []
    sign = -1.0 if row["side"] == "SHORT" else 1.0
    mark, stop, target, liq = (_num(row.get(k)) for k in ("mark", "stop", "target", "liq"))
    if mark and stop:
        gap = sign * (mark - stop) / mark
        if gap <= 0:
            out.append({"level": "act", "code": "STOP", "text": f"Past its stop of {stop:,.6g} (last price {mark:,.6g})."})
        elif gap <= NEAR_STOP:
            out.append({"level": "watch", "code": "NEAR_STOP", "text": f"{gap * 100:.1f}% from its stop of {stop:,.6g}."})
    if mark and liq and abs(mark - liq) / mark <= NEAR_LIQ:
        out.append({"level": "act", "code": "LIQUIDATION", "text": f"{abs(mark - liq) / mark * 100:.0f}% from liquidation at {liq:,.6g}."})
    if row.get("exit_by"):
        try:
            left = (dt.date.fromisoformat(str(row["exit_by"])[:10]) - today).days
        except ValueError:
            left = 1
        if left <= 0:
            late = f"was due {abs(left)} day{'s' if left != -1 else ''} ago" if left < 0 else "is due today"
            out.append({"level": "act", "code": "TIME", "text": f"Its planned exit {late}."})
    if mark and target and sign * (target - mark) <= 0:
        out.append({"level": "watch", "code": "TARGET", "text": f"Reached its target of {target:,.6g}."})
    if row.get("closes_itself"):       # the rule takes care of the stop and the clock at the next finished day
        out = [{**n, "level": "watch", "text": n["text"] + " The rule closes it on the next finished daily bar."}
               if n["code"] in ("STOP", "TIME") else n for n in out]
    order = {"act": 0, "watch": 1}
    return sorted(out, key=lambda n: order[n["level"]])


def open_positions(
    *, profile: Any = None, crypto_desk: Any = None, today: Optional[dt.date] = None,
    ohlcv_db: str = "data/equity_ohlcv.db", own_picks_db: str = "data/own_picks.db", paper_trades_db: str = "paper_trades.db",
    crypto_paper_db: str = "data/crypto_paper.db", journal_db: str = "data/decision_journal.db",
) -> List[Dict[str, Any]]:
    """All open rows, the ones that need something first."""
    from src.crypto_desk import paper_book as pb
    from src.decision_hub import journal as jmod

    day = today or dt.date.today()
    if profile is None:
        from src.profile import load_profile

        profile = load_profile()
    picks = _query(own_picks_db, "SELECT * FROM picks WHERE status='OPEN' ORDER BY pick_id")
    options = _query(paper_trades_db, "SELECT * FROM trades WHERE status='OPEN' ORDER BY entry_id")
    decisions = _query(journal_db, "SELECT * FROM decisions WHERE status='open' ORDER BY id")
    core = {str(k).upper(): float(v) for k, v in (getattr(profile, "core_holdings", None) or {}).items() if _num(v)}
    stocks = [*core, *(str(p["ticker"]).upper() for p in picks),
              *(str(d["symbol"]).upper() for d in decisions if d["asset_class"] == "equity")]
    marks = equity_marks(stocks, ohlcv_db)
    snap = getattr(crypto_desk, "last", None)
    coin_marks = jmod.crypto_marks_from_desk(crypto_desk, sorted({str(d["symbol"]).upper() for d in decisions if d["asset_class"] == "crypto"}))
    rows: List[Dict[str, Any]] = []

    for tk, shares in core.items():
        m = marks.get(tk)
        rows.append(_row("core", tk, tk, "LONG", mode="real", what=f"{shares:g} shares", mark=m[0] if m else None,
                         mark_as_of=m[1] if m else None, value_usd=shares * m[0] if m else None, href="/desk#tab=today"))
    for p in picks:
        tk, side = str(p["ticker"]).upper(), str(p.get("side") or "LONG").upper()
        m, entry, qty = marks.get(tk), _num(p["entry_price"]) or 0.0, _num(p.get("shares")) or 0.0
        stop, sign = _num(p.get("stop_price")), -1.0 if side == "SHORT" else 1.0
        rows.append(_row("picks", p["pick_id"], tk, side, mode="logged", what=f"{qty:g} shares", opened=str(p["date"])[:10],
                         entry=entry, mark=m[0] if m else None, mark_as_of=m[1] if m else None, stop=stop,
                         target=_num(p.get("target_price")), risk_usd=qty * abs(entry - stop) if stop else qty * entry,
                         pnl_usd=sign * (m[0] - entry) * qty if m else None, value_usd=qty * m[0] if m else None, href="/desk#tab=book"))
    for t in options:
        lots = _num(t.get("quantity")) or 1.0
        risk = _num(t.get("capital_at_risk")) or _num(t.get("max_loss_usd")) or (_num(t.get("entry_price")) or 0.0) * 100.0 * lots
        strikes = "/".join(f"{_num(t.get(k)):g}" for k in ("strike", "long_strike") if _num(t.get(k)))
        rows.append(_row("options", t["entry_id"], str(t["ticker"]).upper(), "LONG" if str(t["strategy_name"] or "").startswith("Long") else "SPREAD",
                         asset="option", what=f"{t['strategy_name']} {strikes} exp {str(t['expiration'])[:10]}", opened=str(t["date"])[:10],
                         entry=_num(t.get("entry_price")), exit_by=str(t["expiration"])[:10] or None, risk_usd=risk or None,
                         closes_itself=True, href="/desk#tab=book"))
    live = {c: a.mark_px for c, a in snap.assets.items()} if snap is not None else {}
    asof = dt.datetime.fromtimestamp(snap.asof_ms / 1000, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if snap is not None else None
    if os.path.isfile(repo_path(crypto_paper_db)):
        for book, name in ((pb.BOOK_DESK, "crypto"), (pb.BOOK_HIGH_RISK, "high_risk")):
            for c in pb.mark_positions(live, book=book, db_path=repo_path(crypto_paper_db)):
                rows.append(_row(name, c["id"], str(c["coin"]), str(c["side"]).upper(), asset="crypto",
                                 what="waiting to fill" if c["status"] == "working" else f"{_num(c.get('leverage')) or 1:g}x perp",
                                 opened=_day(c.get("opened_ms") or c.get("created_ms")), entry=_num(c["entry_px"]) if c["status"] == "open" else None, mark=_num(c["mark_px"]),
                                 mark_as_of=asof if not c["mark_stale"] else "last saved mark", stop=_num(c.get("stop_px")),
                                 target=_num(c.get("target_px")), risk_usd=_num(c.get("planned_risk_usd")), liq=_num(c.get("liq_px")),
                                 pnl_usd=_num(c["net_pnl_usd"]) if c["status"] == "open" else None, value_usd=_num(c["notional_usd"]),
                                 exit_by=_day(c.get("time_exit_ms")), closes_itself=True, href="/crypto#tab=book"))
    for d in decisions:
        sym, crypto, side = str(d["symbol"]).upper(), d["asset_class"] == "crypto", "LONG" if d["direction"] == "bull" else "SHORT"
        cm = coin_marks.get(sym)
        m = (cm[0], str(cm[1])) if cm else (None if crypto else marks.get(sym))
        entry, stop, planned = _num(d["entry_px"]) or 0.0, _num(d.get("stop_px")), _num(d["max_risk_usd"])
        option, vehicle = d["vehicle"] in jmod.OPTION_JOURNAL_VEHICLES, str(d["vehicle"]).replace("_", " ")
        units = planned / abs(entry - stop) if (planned and stop and stop != entry and not option) else None
        lost = -min(0.0, (1 if side == "LONG" else -1) * (m[0] - entry) * units) if (units and m) else 0.0    # past its stop, it has cost more
        rows.append(_row("journal", d["id"], sym, side, mode="real" if d["mode"] == "live" else "paper",
                         asset="crypto" if crypto else ("option" if option else "stock"), what=vehicle, opened=_day(d["created_ms"]), entry=entry,
                         mark=m[0] if m else None, mark_as_of=m[1] if m else None, stop=stop, target=_num(d.get("target_px")),
                         exit_by=d.get("exit_date") or None, risk_usd=max(planned or 0.0, lost) or None, value_usd=units * m[0] if (units and m) else None,
                         pnl_usd=(1 if side == "LONG" else -1) * (m[0] - entry) * units if (units and m) else None,
                         closes_itself=bool(d.get("auto_exit")), href="/decide#tab=scorecard"))
    wallet = getattr(snap, "wallet", None)
    for w in getattr(wallet, "positions", ()) or ():
        rows.append(_row("wallet", w.coin, w.coin, str(w.side).upper(), mode="real", asset="crypto", what=f"{w.leverage:g}x perp", entry=w.entry_px,
                         mark=w.mark_px, mark_as_of=asof, stop=w.stop_px, liq=w.liq_px, risk_usd=w.risk_to_stop_usd,
                         pnl_usd=w.unrealized_pnl_usd, value_usd=w.value_usd, href="/crypto#tab=book"))
    for r in rows:
        r["needs"] = needs(r, day)
    rank = {"act": 0, "watch": 1}
    rows.sort(key=lambda r: min((rank[n["level"]] for n in r["needs"]), default=2))
    return rows


def _day(ms: Any) -> Optional[str]:
    v = _num(ms)
    return dt.datetime.fromtimestamp(v / 1000.0, tz=dt.timezone.utc).date().isoformat() if v else None


__all__ = ["BOOKS", "open_positions", "needs", "equity_marks"]
