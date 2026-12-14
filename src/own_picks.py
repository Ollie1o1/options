"""Scorecard for the operator's own long-option picks.

The ledger has tagged who opened a trade since schema v25 (`trades.origin`),
and nothing read the tag. This module does: it measures the trades the
operator logged by hand against what the board offered on the same days.

The scorecard observes: nothing gates, sizes or enters on it, and it opens the
ledger read-only. `log_pick` (`--log`) is the one writer — it records a pick
the operator chose, through `PaperManager.log_trade` like every other entry,
so contracts the board never showed can be scored too.

DEFINITIONS - fixed on 2026-10-11, before a single manual pick existed.

  pick         a ledger row with origin='manual' and strategy_name
               'Long Call' or 'Long Put'. NULL origin predates the column and
               is NOT a pick.
  session k    the k-th trading session after the entry date, k in 1, 2, 3,
               counted on the stock's own daily closes.
  direction    sign * (stock return - SPY return), entry-day close to
               session-k close; sign is +1 for a call and -1 for a put.
               Answers "right name, right way?" free of option pricing.
  option       bid at session k / recorded entry price - 1. The entry price
               is the fill that crossed the spread when the ledger has one,
               otherwise the logged entry price. A zero bid is a total loss;
               a missing quote is not recorded and is never counted as zero.
  board        every gate_passed=1 Long Call/Long Put in data/candidates.db
               on a day that has a pick, minus the picked contracts; one
               observation per (contract, day), bought at the recorded ask.
               Its option column exists only while the simulated position
               stayed open, so sessions 2 and 3 undercount early exits.
  cluster      (ticker, ISO week of entry). Statistics are over cluster
               means; the interval is a bootstrap over clusters.
  verdict      none below MIN_CLUSTERS clusters: the numbers are shown with
               "too few to judge" and no interval.
"""
from __future__ import annotations

import logging
import os
import random
import sqlite3
from datetime import date, timedelta
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from . import candidate_marks as cm
from . import candidate_record as cr

log = logging.getLogger(__name__)

SESSIONS = (1, 2, 3)
MIN_CLUSTERS = 30
BENCHMARK = "SPY"
# Three sessions never span more than a week of calendar days, holidays included.
MARK_WINDOW_DAYS = 7
_BOOTSTRAP_DRAWS = 2000
_STRATEGIES = ("Long Call", "Long Put")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pick_marks (
  entry_id  INTEGER NOT NULL,
  mark_date TEXT NOT NULL,
  bid REAL, ask REAL,
  PRIMARY KEY (entry_id, mark_date)
);
"""

Cluster = Tuple[str, int, int]
Closes = Dict[str, float]


def _ledger_path(ledger_path: Optional[str]) -> str:
    if ledger_path:
        return ledger_path
    from .check_pnl import DB_PATH
    return DB_PATH


def _connect(db_path: Optional[str]) -> sqlite3.Connection:
    conn = cm.connect(db_path)
    conn.executescript(_SCHEMA)
    return conn


# ── Definitions ──────────────────────────────────────────────────────────────

def session_date(dates: Iterable[str], entry_date: str, k: int) -> Optional[str]:
    """The k-th session after `entry_date`, or None if it has not happened."""
    ordered = sorted(dates)
    if entry_date not in ordered:
        return None
    i = ordered.index(entry_date) + k
    return ordered[i] if i < len(ordered) else None


def direction_return(closes: Closes, benchmark: Closes, entry_date: str,
                     k: int, opt_type: str) -> Optional[float]:
    target = session_date(closes.keys(), entry_date, k)
    if target is None:
        return None
    try:
        stock = closes[target] / closes[entry_date] - 1.0
        bench = benchmark[target] / benchmark[entry_date] - 1.0
    except (KeyError, ZeroDivisionError, TypeError):
        return None
    sign = -1.0 if str(opt_type).lower() == "put" else 1.0
    return sign * (stock - bench)


def option_return(entry_price: Optional[float],
                  bid: Optional[float]) -> Optional[float]:
    if bid is None or entry_price is None or entry_price <= 0:
        return None
    return bid / entry_price - 1.0


def cluster_key(ticker: str, entry_date: str) -> Cluster:
    iso = date.fromisoformat(entry_date[:10]).isocalendar()
    return (ticker, iso[0], iso[1])


def summarize(observations: List[Tuple[Cluster, float]]) -> Dict[str, Any]:
    """Cluster-mean statistics; an interval only at MIN_CLUSTERS or more."""
    by_cluster: Dict[Cluster, List[float]] = {}
    for key, value in observations:
        by_cluster.setdefault(key, []).append(value)
    means = [sum(v) / len(v) for _, v in sorted(by_cluster.items())]
    n = len(means)
    out: Dict[str, Any] = {"n_obs": len(observations), "n_clusters": n,
                           "mean": None, "hit_rate": None, "ci": None}
    if not n:
        return out
    out["mean"] = sum(means) / n
    out["hit_rate"] = sum(1 for m in means if m > 0) / n
    if n >= MIN_CLUSTERS:
        rng = random.Random(0)
        draws = sorted(sum(rng.choices(means, k=n)) / n
                       for _ in range(_BOOTSTRAP_DRAWS))
        out["ci"] = (draws[int(0.025 * _BOOTSTRAP_DRAWS)],
                     draws[int(0.975 * _BOOTSTRAP_DRAWS) - 1])
    return out


# ── The ledger side ──────────────────────────────────────────────────────────

def manual_picks(ledger_path: Optional[str] = None) -> List[Dict[str, Any]]:
    path = _ledger_path(ledger_path)
    if not os.path.exists(path):
        return []
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(trades)")}
        if "origin" not in cols:
            return []
        rows = conn.execute(
            "SELECT entry_id, date, ticker, expiration, strike, type, "
            "entry_price, entry_price_cross FROM trades "
            "WHERE origin = 'manual' AND strategy_name IN (?, ?) "
            "ORDER BY entry_id", _STRATEGIES).fetchall()
    finally:
        conn.close()
    picks = []
    for r in rows:
        pick = dict(r)
        pick["date"] = str(pick["date"])[:10]
        pick["expiration"] = str(pick["expiration"])[:10]
        pick["type"] = str(pick["type"]).lower()
        cross = pick.pop("entry_price_cross")
        pick["entry_basis"] = cross if cross is not None else pick["entry_price"]
        picks.append(pick)
    return picks


@cr._safe(default=0)
def record_pick_marks(*, ledger_path: Optional[str] = None,
                      db_path: Optional[str] = None,
                      today: Optional[str] = None, fetch=None) -> int:
    """Quote every manual pick still inside its three-session window.

    The candidate marker stops quoting a contract once its simulated exit
    fires, which would drop exactly the picks that moved most. These marks
    run to the end of the window regardless.
    """
    if today is None:
        today = date.today().isoformat()
    fetch = fetch or cm._default_fetch
    earliest = (date.fromisoformat(today)
                - timedelta(days=MARK_WINDOW_DAYS)).isoformat()
    due = [p for p in manual_picks(ledger_path)
           if earliest <= p["date"] <= today]
    if not due:
        return 0
    chains: Dict[Tuple[str, str], Dict[Any, Any]] = {}
    written = 0
    conn = _connect(db_path)
    try:
        for p in due:
            pair = (p["ticker"], p["expiration"])
            if pair not in chains:
                chains[pair] = cm._fetch_chain(fetch, *pair)
            quote = chains[pair].get((float(p["strike"]), p["type"]))
            if not quote or quote[0] is None:
                continue
            conn.execute(
                "INSERT OR REPLACE INTO pick_marks VALUES (?,?,?,?)",
                (p["entry_id"], today, quote[0], quote[1]))
            written += 1
        conn.commit()
    finally:
        conn.close()
    return written


# ── The scorecard ────────────────────────────────────────────────────────────

def _default_closes(ticker: str) -> Closes:
    from .paper_manager import _get_yf_and_session
    yf, session = _get_yf_and_session()
    hist = yf.Ticker(ticker, session=session).history(period="6mo",
                                                      interval="1d")
    return {ts.strftime("%Y-%m-%d"): float(close)
            for ts, close in hist["Close"].dropna().items()}


def _board_rows(conn: sqlite3.Connection, days: List[str],
                picked: set) -> List[Dict[str, Any]]:
    """One row per (contract, day) the board passed and the operator did not take."""
    # A ts range per day, not substr(ts): the range is what the
    # (strategy_name, ts) index can serve on a multi-gigabyte table. The day
    # is the scan timestamp's own (UTC) date.
    rows: List[tuple] = []
    for day in days:
        rows.extend(conn.execute(
            "SELECT contract_key, symbol, expiration, strike, opt_type, "
            "substr(ts, 1, 10) AS day, ask FROM candidates "
            "WHERE gate_passed = 1 AND strategy_name IN (?, ?) "
            "AND ts >= ? AND ts < ? ORDER BY ts",
            (*_STRATEGIES, day, day + "~")).fetchall())
    seen = set()
    out = []
    for key, symbol, expiration, strike, opt_type, day, ask in rows:
        opt_type = str(opt_type).lower()
        if (key, day) in seen:
            continue
        seen.add((key, day))
        if (symbol, str(expiration)[:10], opt_type, float(strike), day) in picked:
            continue
        out.append({"key": key, "ticker": symbol, "type": opt_type,
                    "date": day, "entry_basis": ask})
    return out


def _score(rows: List[Dict[str, Any]], closes: Callable[[str], Closes],
           bid_at: Callable[[Dict[str, Any], str], Optional[float]]
           ) -> Dict[str, Dict[int, Dict[str, Any]]]:
    direction: Dict[int, list] = {k: [] for k in SESSIONS}
    option: Dict[int, list] = {k: [] for k in SESSIONS}
    bench = closes(BENCHMARK)
    for row in rows:
        series = closes(row["ticker"])
        cluster = cluster_key(row["ticker"], row["date"])
        for k in SESSIONS:
            d = direction_return(series, bench, row["date"], k, row["type"])
            if d is not None:
                direction[k].append((cluster, d))
            target = session_date(series.keys(), row["date"], k)
            if target is None:
                continue
            o = option_return(row["entry_basis"], bid_at(row, target))
            if o is not None:
                option[k].append((cluster, o))
    return {"direction": {k: summarize(direction[k]) for k in SESSIONS},
            "option": {k: summarize(option[k]) for k in SESSIONS}}


def build_scorecard(*, ledger_path: Optional[str] = None,
                    db_path: Optional[str] = None,
                    closes_fn: Optional[Callable[[str], Closes]] = None,
                    include_board: bool = True) -> Dict[str, Any]:
    picks = manual_picks(ledger_path)
    if not picks:
        return {"n_picks": 0, "picks": None, "board": None}

    fetch_closes = closes_fn or _default_closes
    cache: Dict[str, Closes] = {}

    def closes(ticker: str) -> Closes:
        if ticker not in cache:
            try:
                cache[ticker] = fetch_closes(ticker) or {}
            except Exception:
                log.warning("no closes for %s", ticker, exc_info=True)
                cache[ticker] = {}
        return cache[ticker]

    conn = _connect(db_path)
    try:
        pick_marks = {(e, d): bid for e, d, bid in conn.execute(
            "SELECT entry_id, mark_date, bid FROM pick_marks")}
        days = sorted({p["date"] for p in picks})
        picked = {(p["ticker"], p["expiration"], p["type"],
                   float(p["strike"]), p["date"]) for p in picks}
        board = _board_rows(conn, days, picked) if include_board else []
        keys = sorted({b["key"] for b in board})
        cand_marks: Dict[Tuple[str, str], Optional[float]] = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            cand_marks.update({(k, d): bid for k, d, bid in conn.execute(
                "SELECT contract_key, mark_date, bid FROM candidate_marks "
                f"WHERE contract_key IN ({','.join('?' * len(chunk))})",
                chunk)})
    finally:
        conn.close()

    return {
        "n_picks": len(picks),
        "picks": _score(picks, closes,
                        lambda p, d: pick_marks.get((p["entry_id"], d))),
        "board": _score(board, closes,
                        lambda b, d: cand_marks.get((b["key"], d)))
        if include_board else None,
    }


# ── Rendering ────────────────────────────────────────────────────────────────

def _pct(value: float) -> str:
    return f"{value * 100:+.1f}%"


def _cell(stat: Dict[str, Any]) -> str:
    from . import formatting as fmt
    if not stat["n_clusters"]:
        return "not recorded"
    text = (f"{fmt.style_sign(_pct(stat['mean']), stat['mean'])}"
            f"  {stat['hit_rate'] * 100:.0f}% right"
            f"  n={stat['n_clusters']}")
    if stat["ci"] is not None:
        text += f"  CI [{_pct(stat['ci'][0])}, {_pct(stat['ci'][1])}]"
    return text


def render(card: Dict[str, Any]) -> List[str]:
    from . import formatting as fmt
    lines = [fmt.format_header("OWN PICKS - manual long options, 1-3 sessions")]
    if not card["n_picks"]:
        lines.append("  No manual long-option picks in the ledger yet. Log one "
                     "from a scan menu ([L]) or with "
                     "`python -m src.own_picks --log TICKER YYYY-MM-DD STRIKE call|put "
                     "--price FILL` and it is scored here.")
        return lines
    for title, side in (("Your picks", card["picks"]),
                        ("Board, same days, not picked", card["board"])):
        if side is None:
            continue
        lines.append(f"  {title}")
        for label, group in (("direction vs SPY", side["direction"]),
                             ("option, entry to bid", side["option"])):
            for k in SESSIONS:
                lines.append(f"    {label:<21} +{k}  {_cell(group[k])}")
    clusters = card["picks"]["direction"][1]["n_clusters"]
    if clusters < MIN_CLUSTERS:
        lines.append(f"  {clusters} of {MIN_CLUSTERS} clusters: too few to "
                     "judge. No interval, no verdict.")
    lines.append("  A cluster is one ticker in one week. Coin-flip base rate "
                 "for direction is 48-52%.")
    return lines


def panel_lines(*, ledger_path: Optional[str] = None,
                db_path: Optional[str] = None,
                closes_fn: Optional[Callable[[str], Closes]] = None
                ) -> List[str]:
    """The portfolio view's short form: the picks alone, no board fetch."""
    card = build_scorecard(ledger_path=ledger_path, db_path=db_path,
                           closes_fn=closes_fn, include_board=False)
    lines = render(card)
    if card["n_picks"]:
        lines.append("  Against the board: python -m src.own_picks")
    return lines


# ── Logging a pick ───────────────────────────────────────────────────────────

def log_pick(ticker: str, expiration: str, strike: float, opt_type: str, *,
             price: Optional[float] = None, force: bool = False,
             ledger_path: Optional[str] = None, fetch=None,
             manager=None, today: Optional[str] = None) -> Tuple[bool, str]:
    """Write one manual Long Call / Long Put to the ledger.

    ``price`` is the operator's fill. Without it the live ask is used — what
    buying at market would have cost. The ledger's own gates (DTE range,
    budget, sizing) still apply; ``force`` bypasses them for a deliberate
    entry, logged at quantity 1. Returns (logged, message).
    """
    from datetime import datetime as _dt
    opt_type = str(opt_type).lower()
    if opt_type not in ("call", "put"):
        return False, f"type must be call or put, got {opt_type!r}"
    try:
        exp = _dt.strptime(expiration, "%Y-%m-%d").date()
    except ValueError:
        return False, f"expiration must be YYYY-MM-DD, got {expiration!r}"
    today = today or date.today().isoformat()
    if exp.isoformat() <= today:
        return False, f"expiration {expiration} is not in the future"
    ticker = ticker.upper()
    strike = float(strike)

    quote = cm._fetch_chain(fetch or cm._default_fetch, ticker,
                            expiration).get((round(strike, 4), opt_type))
    bid, ask = (quote if quote else (None, None))
    notes: List[str] = []
    if quote is None:
        notes.append(f"no live quote for {ticker} {expiration} {strike:g} "
                     f"{opt_type} — check the contract; its marks may be missing")
    if price is None:
        if not ask or ask <= 0:
            return False, "no live ask to price it — pass --price with your fill"
        price = float(ask)
        notes.append(f"priced at the live ask ${price:.2f}")
    if price <= 0:
        return False, "price must be positive"

    if manager is None:
        from .paper_manager import PaperManager
        manager = PaperManager(db_path=_ledger_path(ledger_path))
    trade: Dict[str, Any] = {
        "ticker": ticker, "expiration": expiration, "strike": strike,
        "type": opt_type, "entry_price": price, "quality_score": None,
        "strategy_name": "Long Call" if opt_type == "call" else "Long Put",
    }
    if force:
        trade.update(allow_untradeable=True, allow_unaffordable=True,
                     allow_unsized=True)
    if not manager.log_trade(trade):
        return False, ("refused by the ledger (reason above); "
                       "re-run with --force to log it anyway")
    label = f"{ticker} {expiration} {strike:g} {opt_type.upper()} @ ${price:.2f}"
    if bid is not None and ask:
        notes.append(f"market was {bid:.2f} / {ask:.2f}")
    return True, "logged " + label + ("" if not notes else " (" + "; ".join(notes) + ")")


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="python -m src.own_picks",
        description="Scorecard for your own long-option picks; --log adds one.")
    ap.add_argument("--log", nargs=4,
                    metavar=("TICKER", "EXPIRATION", "STRIKE", "TYPE"),
                    help="log a Long Call/Put, e.g. --log AAPL 2026-11-20 250 call")
    ap.add_argument("--price", type=float,
                    help="your fill per share (default: the live ask)")
    ap.add_argument("--force", action="store_true",
                    help="bypass the ledger's DTE/budget/sizing gates")
    args = ap.parse_args(argv)
    if args.log:
        tk, exp, strike, typ = args.log
        try:
            strike_f = float(strike)
        except ValueError:
            print(f"strike must be a number, got {strike!r}")
            return 2
        ok, msg = log_pick(tk, exp, strike_f, typ, price=args.price,
                           force=args.force)
        print(("\u2713 " if ok else "\u2717 ") + msg)
        return 0 if ok else 1
    for line in render(build_scorecard()):
        print(line)
    return 0


# ── Stock / ETF Playbook Journal (`data/own_picks.db::picks`) ────────────────

OWN_PICKS_DB = "data/own_picks.db"
EQUITY_HORIZONS = (1, 3, 5, 10, 21)

POST_MORTEM_TAGS = (
    "PLAN_WORKED",
    "BAD_FILL",
    "THESIS_WRONG",
    "REGIME_SHIFT",
    "BROKE_RULES",
    "TIME_EXIT",
)

_EQUITY_PICKS_SCHEMA = """
CREATE TABLE IF NOT EXISTS picks (
    pick_id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    asset_class TEXT NOT NULL DEFAULT 'stock',
    side TEXT NOT NULL DEFAULT 'LONG',
    entry_price REAL NOT NULL,
    shares REAL NOT NULL DEFAULT 1.0,
    stop_price REAL,
    target_price REAL,
    playbook_id TEXT NOT NULL DEFAULT 'discretionary',
    exit_date TEXT,
    exit_price REAL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    notes TEXT DEFAULT '',
    close_tag TEXT DEFAULT '',
    thesis_note TEXT DEFAULT '',
    setup_tag TEXT DEFAULT '',
    chart_read_stance TEXT DEFAULT '',
    chart_read_interval TEXT DEFAULT ''
);
"""

_EQUITY_PICKS_MIGRATIONS = (
    ("close_tag", "TEXT DEFAULT ''"),
    ("thesis_note", "TEXT DEFAULT ''"),
    ("setup_tag", "TEXT DEFAULT ''"),
    ("chart_read_stance", "TEXT DEFAULT ''"),
    ("chart_read_interval", "TEXT DEFAULT ''"),
)


def _init_equity_picks_db(db_path: str = OWN_PICKS_DB) -> None:
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.executescript(_EQUITY_PICKS_SCHEMA)
        cols = {r[1] for r in con.execute("PRAGMA table_info(picks)").fetchall()}
        for col, col_def in _EQUITY_PICKS_MIGRATIONS:
            if col not in cols:
                con.execute(f"ALTER TABLE picks ADD COLUMN {col} {col_def}")
        con.commit()
    finally:
        con.close()


def log_equity_pick(
    ticker: str,
    entry_price: float,
    *,
    shares: float = 1.0,
    side: str = "LONG",
    asset_class: str = "stock",
    stop_price: Optional[float] = None,
    target_price: Optional[float] = None,
    playbook_id: str = "discretionary",
    notes: str = "",
    thesis_note: str = "",
    setup_tag: str = "",
    chart_read_stance: str = "",
    chart_read_interval: str = "",
    entry_date: Optional[str] = None,
    db_path: str = OWN_PICKS_DB,
) -> int:
    """Log a manual stock/ETF pick tagged with its Playbook ID and optional pre-trade thesis lock."""
    if float(entry_price) <= 0:
        raise ValueError("entry_price must be positive")
    if float(shares) <= 0:
        raise ValueError("shares must be positive")
    s_side = str(side).upper()
    if s_side not in ("LONG", "SHORT"):
        raise ValueError(f"side must be LONG or SHORT, got {side!r}")
    _init_equity_picks_db(db_path)
    d_str = entry_date or date.today().isoformat()
    thesis_s = str(thesis_note or "").strip()[:280]
    tag_s = str(setup_tag or "").strip().upper()[:48]
    stance_s = str(chart_read_stance or "").strip()[:80]
    iv_s = str(chart_read_interval or "").strip()[:16]
    con = sqlite3.connect(db_path)
    try:
        cur = con.execute(
            """
            INSERT INTO picks (
                date, ticker, asset_class, side, entry_price, shares,
                stop_price, target_price, playbook_id, status, notes,
                thesis_note, setup_tag, chart_read_stance, chart_read_interval
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?, ?, ?)
            """,
            (
                d_str,
                str(ticker).upper(),
                str(asset_class).lower(),
                s_side,
                float(entry_price),
                float(shares),
                None if stop_price is None else float(stop_price),
                None if target_price is None else float(target_price),
                str(playbook_id or "discretionary"),
                str(notes or ""),
                thesis_s,
                tag_s,
                stance_s,
                iv_s,
            ),
        )
        con.commit()
        return int(cur.lastrowid or 0)
    finally:
        con.close()


def close_equity_pick(
    pick_id: int,
    exit_price: float,
    *,
    exit_date: Optional[str] = None,
    notes: Optional[str] = None,
    close_tag: Optional[str] = None,
    db_path: str = OWN_PICKS_DB,
) -> bool:
    if not os.path.exists(db_path):
        return False
    _init_equity_picks_db(db_path)
    d_str = exit_date or date.today().isoformat()
    tag_s = str(close_tag or "").upper().strip()
    con = sqlite3.connect(db_path)
    try:
        if notes is not None:
            cur = con.execute(
                "UPDATE picks SET status='CLOSED', exit_date=?, exit_price=?, notes=?, close_tag=? WHERE pick_id=?",
                (d_str, float(exit_price), str(notes), tag_s, int(pick_id)),
            )
        else:
            cur = con.execute(
                "UPDATE picks SET status='CLOSED', exit_date=?, exit_price=?, close_tag=? WHERE pick_id=?",
                (d_str, float(exit_price), tag_s, int(pick_id)),
            )
        con.commit()
        return cur.rowcount > 0
    finally:
        con.close()


def build_mistake_cost_report(db_path: str = OWN_PICKS_DB) -> Dict[str, Any]:
    """Summarize realized $ P&L and win rate grouped by 10-second Post-Mortem `close_tag`."""
    picks = list_equity_picks(status="CLOSED", db_path=db_path)
    by_tag: Dict[str, Dict[str, Any]] = {}
    for p in picks:
        entry_px = float(p.get("entry_price") or 0.0)
        exit_px = float(p.get("exit_price") or 0.0)
        shares = float(p.get("shares") or 0.0)
        if entry_px <= 0 or exit_px <= 0 or shares <= 0:
            continue
        sgn = -1.0 if str(p.get("side") or "LONG").upper() == "SHORT" else 1.0
        pnl_usd = sgn * (exit_px - entry_px) * shares
        ret_pct = sgn * (exit_px / entry_px - 1.0) * 100.0
        tag = str(p.get("close_tag") or "").upper().strip() or "UNTAGGED"
        slot = by_tag.setdefault(tag, {"tag": tag, "count": 0, "wins": 0, "pnl_usd": 0.0, "_rets": []})
        slot["count"] += 1
        if pnl_usd > 0:
            slot["wins"] += 1
        slot["pnl_usd"] = round(slot["pnl_usd"] + pnl_usd, 2)
        slot["_rets"].append(ret_pct)

    rows: List[Dict[str, Any]] = []
    for tag, slot in by_tag.items():
        rets = slot.pop("_rets")
        cnt = int(slot["count"])
        slot["win_rate_pct"] = round((slot["wins"] / cnt) * 100.0, 1) if cnt else 0.0
        slot["avg_ret_pct"] = round(sum(rets) / cnt, 2) if cnt else 0.0
        rows.append(slot)
    rows.sort(key=lambda r: r["pnl_usd"])
    return {"total_closed": sum(r["count"] for r in rows), "by_tag": rows}


def list_equity_picks(
    *,
    status: Optional[str] = None,
    playbook_id: Optional[str] = None,
    db_path: str = OWN_PICKS_DB,
) -> List[Dict[str, Any]]:
    if not os.path.exists(db_path):
        return []
    _init_equity_picks_db(db_path)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(str(status).upper())
        if playbook_id:
            clauses.append("playbook_id = ?")
            params.append(str(playbook_id))
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = con.execute(
            f"SELECT * FROM picks{where} ORDER BY pick_id DESC",
            tuple(params),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def build_equity_scorecard(
    *,
    db_path: str = OWN_PICKS_DB,
    ohlcv_db: str = "data/equity_ohlcv.db",
    horizons: Tuple[int, ...] = EQUITY_HORIZONS,
) -> Dict[str, Any]:
    """Compute per-playbook cluster-mean SPY-relative returns at horizons (1,3,5,10,21)."""
    picks = list_equity_picks(db_path=db_path)
    if not picks:
        return {"total_picks": 0, "by_playbook": {}}

    closes_by_sym: Dict[str, Dict[str, float]] = {}
    if os.path.exists(ohlcv_db):
        from src.equity_playbooks.backtest import load_equity_ohlcv

        needed = sorted({str(p["ticker"]).upper() for p in picks if p.get("ticker")} | {BENCHMARK})
        ohlcv = load_equity_ohlcv(ohlcv_db, symbols=needed)
        for sym, (ds, cs, _vs) in ohlcv.items():
            closes_by_sym[sym] = {d: float(c) for d, c in zip(ds, cs)}

    spy_closes = closes_by_sym.get(BENCHMARK, {})
    by_pb: Dict[str, List[Dict[str, Any]]] = {}
    for p in picks:
        by_pb.setdefault(str(p["playbook_id"]), []).append(p)

    out_pb: Dict[str, Any] = {}
    for pb_id, items in sorted(by_pb.items()):
        h_stats: Dict[int, Dict[str, Any]] = {}
        for k in horizons:
            obs: List[Tuple[Cluster, float]] = []
            for p in items:
                sym = str(p["ticker"]).upper()
                sc = closes_by_sym.get(sym, {})
                if not sc or not spy_closes:
                    continue
                opt_t = "put" if str(p["side"]).upper() == "SHORT" else "call"
                dr = direction_return(sc, spy_closes, str(p["date"])[:10], k, opt_t)
                if dr is not None:
                    obs.append((cluster_key(sym, str(p["date"])[:10]), dr))
            s = summarize(obs)
            s["verdict"] = "too few to judge" if s["n_clusters"] < MIN_CLUSTERS else "evaluated"
            h_stats[k] = s

        closed_rets: List[float] = []
        for p in items:
            if p["status"] == "CLOSED" and p["exit_price"] and p["entry_price"]:
                sgn = -1.0 if str(p["side"]).upper() == "SHORT" else 1.0
                closed_rets.append(sgn * (float(p["exit_price"]) / float(p["entry_price"]) - 1.0))

        out_pb[pb_id] = {
            "n_picks": len(items),
            "n_open": sum(1 for p in items if p["status"] == "OPEN"),
            "n_closed": len(closed_rets),
            "closed_mean_ret": (sum(closed_rets) / len(closed_rets)) if closed_rets else None,
            "horizons": h_stats,
        }
    return {"total_picks": len(picks), "by_playbook": out_pb}


if __name__ == "__main__":
    raise SystemExit(main())
