"""Ring-fenced paper book for Option B (`data/crypto_paper.db`).

Three books share one engine:
  - `desk`: trades the user stages. Counted in equity, heat and the daily loss limit.
  - `shadow`: every signal the scanners emit, logged without discretion. It is the forward sample the
    playbooks are judged on, so only its counts are ever exposed until the registered read date.
  - `high_risk`: fixed small stakes opened by the user, kept out of desk equity, heat and results.

Fills are deliberately pessimistic: a resting order fills only when price trades through it, a stop
beats a target inside one bar, gaps fill at the worse open, and a bar that fills an entry can stop it
out but cannot also pay its target.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import json
import math
import sqlite3
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from src.crypto_desk.coin_call import CoinCall
from src.crypto_desk.high_risk import HOLD_HOURS, MAX_OPEN, HighRiskBet
from src.crypto_desk.pricing import FeeSchedule, funding_payment_usd
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.staging import (
    SIGNAL_TTL_MS,
    BookState,
    CarryTicket,
    LeverageTicket,
    OpenExposure,
)
from src.paths import repo_path

DEFAULT_PAPER_DB_PATH = "data/crypto_paper.db"
BOOK_DESK = "desk"
BOOK_SHADOW = "shadow"
BOOK_HIGH_RISK = "high_risk"
OPENING_BAR_MS = 900_000
ORACLE_MATCH_MS = 900_000       # a recorded oracle price further than this from a funding print is not its price
CLOSE_TAGS: Tuple[str, ...] = (
    "good_process", "thesis_wrong", "stopped_by_wick", "late_entry", "oversized", "funding_bleed",
    "exited_early", "other",
)
Ticket = Union[LeverageTicket, CarryTicket]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL UNIQUE,
    book TEXT NOT NULL,
    kind TEXT NOT NULL,
    playbook_id TEXT NOT NULL,
    coin TEXT NOT NULL,
    side TEXT NOT NULL,
    status TEXT NOT NULL,
    created_ms INTEGER NOT NULL,
    opened_ms INTEGER,
    closed_ms INTEGER,
    orders_expire_ms INTEGER,
    time_exit_ms INTEGER,
    order_mode TEXT NOT NULL,
    leverage REAL NOT NULL,
    planned_qty REAL NOT NULL,
    qty REAL NOT NULL DEFAULT 0,
    entry_px REAL NOT NULL DEFAULT 0,
    entry_fee_usd REAL NOT NULL DEFAULT 0,
    margin_usd REAL NOT NULL DEFAULT 0,
    stop_px REAL,
    target_px REAL,
    liq_px REAL,
    rebalance_px REAL,
    needs_rebalance INTEGER NOT NULL DEFAULT 0,
    spot_qty REAL NOT NULL DEFAULT 0,
    spot_entry_px REAL,
    spot_exit_px REAL,
    last_spot_px REAL,
    planned_risk_usd REAL NOT NULL DEFAULT 0,
    maker_fee REAL NOT NULL,
    taker_fee REAL NOT NULL,
    cost_half_frac REAL NOT NULL DEFAULT 0,
    exit_slippage_bps REAL NOT NULL DEFAULT 0,
    last_fill_bar_ms INTEGER,
    checked_through_ms INTEGER NOT NULL,
    last_mark_px REAL,
    last_mark_ms INTEGER,
    mae_frac REAL NOT NULL DEFAULT 0,
    mfe_frac REAL NOT NULL DEFAULT 0,
    funding_usd REAL NOT NULL DEFAULT 0,
    exit_px REAL,
    exit_reason TEXT,
    exit_fee_usd REAL NOT NULL DEFAULT 0,
    gross_pnl_usd REAL NOT NULL DEFAULT 0,
    realized_pnl_usd REAL NOT NULL DEFAULT 0,
    r_multiple REAL,
    validation_status TEXT,
    override_reason TEXT,
    close_tag TEXT,
    close_note TEXT,
    ticket_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_positions_status ON positions (book, status);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    position_id INTEGER NOT NULL REFERENCES positions(id),
    px REAL NOT NULL,
    qty REAL NOT NULL,
    status TEXT NOT NULL,
    created_ms INTEGER NOT NULL,
    filled_ms INTEGER
);
CREATE TABLE IF NOT EXISTS funding_accruals (
    position_id INTEGER NOT NULL REFERENCES positions(id),
    time_ms INTEGER NOT NULL,
    rate REAL NOT NULL,
    notional_usd REAL NOT NULL,
    usd REAL NOT NULL,
    PRIMARY KEY (position_id, time_ms)
);
CREATE TABLE IF NOT EXISTS coin_calls (
    week_ms INTEGER NOT NULL,
    coin TEXT NOT NULL,
    logged_ms INTEGER NOT NULL,
    side TEXT,
    price REAL NOT NULL,
    stop_px REAL,
    p_below REAL,
    call_json TEXT NOT NULL,
    PRIMARY KEY (week_ms, coin)
);
CREATE TABLE IF NOT EXISTS equity_marks (
    day_utc TEXT PRIMARY KEY,
    open_pnl REAL NOT NULL,
    last_pnl REAL NOT NULL,
    updated_ms INTEGER NOT NULL
);
"""


class PaperBookError(ValueError):
    """A paper-book rule refused the request; the message is safe to show to the user."""


@contextlib.contextmanager
def _connect(db_path: str, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    """Open the book. `write=True` takes the write lock first, so a check and its insert cannot interleave
    with another process (the web cockpit, TUI and CLI may all be running)."""
    resolved = repo_path(db_path)
    Path(resolved).parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(resolved, timeout=30.0)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA)
        if "max_loss_usd" not in {str(r["name"]) for r in conn.execute("PRAGMA table_info(positions)")}:
            with contextlib.suppress(sqlite3.OperationalError):  # another process added it first
                conn.execute("ALTER TABLE positions ADD COLUMN max_loss_usd REAL")
        if "oracle_px" not in {str(r["name"]) for r in conn.execute("PRAGMA table_info(funding_accruals)")}:
            for column in ("oracle_px REAL", "px_source TEXT"):
                with contextlib.suppress(sqlite3.OperationalError):
                    conn.execute(f"ALTER TABLE funding_accruals ADD COLUMN {column}")
        if write:
            conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def _sign(side: str) -> float:
    return 1.0 if side == "long" else -1.0


# ── Opening ───────────────────────────────────────────────────────────────

def _insert(conn: sqlite3.Connection, table: str, row: Mapping[str, Any]) -> int:
    cols = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    cur = conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", tuple(row.values()))
    return int(cur.lastrowid or 0)


def _insert_ticket(
    conn: sqlite3.Connection,
    ticket: Ticket,
    *,
    book: str,
    now_ms: int,
    override_reason: Optional[str],
    fees: FeeSchedule,
) -> int:
    base: Dict[str, Any] = dict(
        ticket_id=ticket.ticket_id,
        book=book,
        playbook_id=ticket.playbook_id,
        coin=ticket.coin,
        created_ms=int(now_ms),
        order_mode=ticket.order_mode,
        maker_fee=fees.effective_perp_maker,
        taker_fee=fees.effective_perp_taker,
        checked_through_ms=int(now_ms),
        validation_status=ticket.validation_status,
        override_reason=override_reason,
        ticket_json=json.dumps(asdict(ticket), default=str),
    )
    if isinstance(ticket, CarryTicket):
        half = 0.5 * ticket.round_trip_cost_bps / 10_000.0
        return _insert(conn, "positions", dict(
            **base, kind="carry", side="carry", status="open", opened_ms=int(now_ms),
            leverage=ticket.perp_leverage, planned_qty=ticket.perp_qty, qty=ticket.perp_qty, entry_px=ticket.perp_px,
            entry_fee_usd=half * ticket.notional_usd, margin_usd=ticket.perp_margin_usd, liq_px=ticket.perp_liq_px,
            rebalance_px=ticket.rebalance_px, spot_qty=ticket.spot_qty, spot_entry_px=ticket.spot_px,
            last_spot_px=ticket.spot_px, cost_half_frac=half, last_mark_px=ticket.perp_px, last_mark_ms=int(now_ms),
        ))
    pid = _insert(conn, "positions", dict(
        **base, kind="perp", side=ticket.side, status="working", orders_expire_ms=ticket.orders_expire_ms,
        time_exit_ms=ticket.time_exit_ms, leverage=ticket.leverage, planned_qty=ticket.qty, stop_px=ticket.stop_px,
        target_px=ticket.target_px, liq_px=ticket.liq_px if ticket.liq_px > 0.0 else None,
        planned_risk_usd=ticket.risk_usd, exit_slippage_bps=float(ticket.exit_slippage_bps or 0.0),
        last_mark_px=ticket.ref_px, last_mark_ms=int(now_ms),
    ))
    for rung in ticket.rungs:
        _insert(conn, "orders", dict(position_id=pid, px=rung.px, qty=rung.qty, status="working", created_ms=int(now_ms)))
    if ticket.order_mode == "taker":
        pos = _load(conn, pid)
        for order in _orders(conn, pid):
            _fill(conn, pos, order, filled_ms=int(now_ms), fee_rate=fees.effective_perp_taker, bar_ms=None)
        _save(conn, pos)
    return pid


def open_ticket(
    ticket: Ticket,
    *,
    now_ms: int,
    override_reason: Optional[str] = None,
    fee_schedule: Optional[FeeSchedule] = None,
    db_path: str = DEFAULT_PAPER_DB_PATH,
) -> int:
    """Open a staged ticket in the desk book. Hard gates always refuse; soft gates need a written reason."""
    if ticket.hard_gates:
        raise PaperBookError(f"Blocked by {', '.join(ticket.hard_gates)}. These limits cannot be overridden.")
    if now_ms - ticket.created_ms > SIGNAL_TTL_MS:
        raise PaperBookError("This ticket has expired; stage it again at current prices.")
    reason = (override_reason or "").strip() or None
    if ticket.gates and reason is None:
        raise PaperBookError(f"{', '.join(ticket.gates)}: write a reason to paper trade against this gate.")
    if not ticket.gates:
        reason = None
    with _connect(db_path, write=True) as conn:
        if conn.execute("SELECT 1 FROM positions WHERE ticket_id=?", (ticket.ticket_id,)).fetchone():
            raise PaperBookError("This ticket was already opened.")
        return _insert_ticket(
            conn, ticket, book=BOOK_DESK, now_ms=now_ms, override_reason=reason,
            fees=fee_schedule if fee_schedule is not None else FeeSchedule(),
        )


def open_shadow(
    ticket: Ticket,
    *,
    now_ms: int,
    fee_schedule: Optional[FeeSchedule] = None,
    db_path: str = DEFAULT_PAPER_DB_PATH,
) -> Optional[int]:
    """Log a signal in the forward sample regardless of its gates, one live position per playbook and coin."""
    if isinstance(ticket, LeverageTicket) and not ticket.rungs:
        return None
    if isinstance(ticket, CarryTicket) and (ticket.spot_px is None or ticket.perp_qty <= 0.0):
        return None
    with _connect(db_path, write=True) as conn:
        live = conn.execute(
            "SELECT 1 FROM positions WHERE book=? AND playbook_id=? AND coin=? AND status IN ('working','open')",
            (BOOK_SHADOW, ticket.playbook_id, ticket.coin),
        ).fetchone()
        if live or conn.execute("SELECT 1 FROM positions WHERE ticket_id=?", (ticket.ticket_id,)).fetchone():
            return None
        return _insert_ticket(
            conn, ticket, book=BOOK_SHADOW, now_ms=now_ms, override_reason=None,
            fees=fee_schedule if fee_schedule is not None else FeeSchedule(),
        )


def open_high_risk(bet: HighRiskBet, *, now_ms: int, db_path: str = DEFAULT_PAPER_DB_PATH) -> int:
    """Open a fixed-stake bet at its quoted price. At most three at once and one per coin."""
    if now_ms - bet.created_ms > SIGNAL_TTL_MS:
        raise PaperBookError("This bet has expired; scan again for current prices.")
    with _connect(db_path, write=True) as conn:
        rows = conn.execute(
            "SELECT coin FROM positions WHERE book=? AND status IN ('working','open')", (BOOK_HIGH_RISK,)
        ).fetchall()
        if len(rows) >= MAX_OPEN:
            raise PaperBookError("All three high-risk bets are already open; close one first.")
        if bet.coin in {str(r["coin"]) for r in rows}:
            raise PaperBookError(f"{bet.coin} already has an open high-risk bet.")
        qty = bet.notional_usd / bet.entry_px
        # The forming bar is checked too: it may liquidate the bet (even on a move before the entry) but never pay it
        bar_ms = int(now_ms) - int(now_ms) % OPENING_BAR_MS
        return _insert(conn, "positions", dict(
            ticket_id=bet.bet_id, book=BOOK_HIGH_RISK, kind="perp", playbook_id="high_risk", coin=bet.coin, side=bet.side,
            status="open", created_ms=int(now_ms), opened_ms=int(now_ms), time_exit_ms=int(now_ms + HOLD_HOURS * 3_600_000),
            order_mode="taker", leverage=bet.leverage, planned_qty=qty, qty=qty, entry_px=bet.entry_px,
            entry_fee_usd=bet.entry_fee_usd, margin_usd=bet.margin_usd, target_px=bet.target_px, liq_px=bet.liq_px,
            planned_risk_usd=bet.stake_usd, maker_fee=bet.taker_fee, taker_fee=bet.taker_fee,
            exit_slippage_bps=bet.slippage_bps, checked_through_ms=bar_ms, last_fill_bar_ms=bar_ms, last_mark_px=bet.entry_px,
            last_mark_ms=int(now_ms), validation_status="unproven", max_loss_usd=bet.stake_usd,
            ticket_json=json.dumps(asdict(bet), default=str),
        ))


# ── Row access ────────────────────────────────────────────────────────────

def _load(conn: sqlite3.Connection, pid: int) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM positions WHERE id=?", (int(pid),)).fetchone()
    if row is None:
        raise PaperBookError(f"No paper position #{pid}.")
    return dict(row)


def _save(conn: sqlite3.Connection, pos: Mapping[str, Any]) -> None:
    fields = [k for k in pos if k not in ("id", "ticket_id", "ticket_json")]
    conn.execute(
        f"UPDATE positions SET {', '.join(f'{k}=?' for k in fields)} WHERE id=?",
        (*[pos[k] for k in fields], pos["id"]),
    )


def _orders(conn: sqlite3.Connection, pid: int, status: str = "working") -> List[Dict[str, Any]]:
    return [dict(r) for r in conn.execute(
        "SELECT * FROM orders WHERE position_id=? AND status=? ORDER BY id", (int(pid), status)
    )]


def list_positions(
    *,
    status: Optional[Sequence[str]] = None,
    book: str = BOOK_DESK,
    db_path: str = DEFAULT_PAPER_DB_PATH,
) -> List[Dict[str, Any]]:
    """Positions newest first, without the bulky stored ticket."""
    with _connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM positions WHERE book=? ORDER BY id DESC", (book,))]
    for r in rows:
        r.pop("ticket_json", None)
    return [r for r in rows if status is None or r["status"] in status]


def live_coins(*, book: Optional[str] = None, db_path: str = DEFAULT_PAPER_DB_PATH) -> Dict[str, int]:
    """Coins with working or open positions (in one book or both) -> earliest bar time still to be checked."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT coin, MIN(checked_through_ms) AS t FROM positions WHERE status IN ('working','open') "
            "AND (? IS NULL OR book=?) GROUP BY coin", (book, book),
        ).fetchall()
    return {str(r["coin"]): int(r["t"]) for r in rows}


# ── Fill, funding and exit engine ─────────────────────────────────────────

def _fill(
    conn: sqlite3.Connection,
    pos: Dict[str, Any],
    order: Mapping[str, Any],
    *,
    filled_ms: int,
    fee_rate: float,
    bar_ms: Optional[int],
) -> None:
    q, px = float(order["qty"]), float(order["px"])
    total = float(pos["qty"]) + q
    pos["entry_px"] = (float(pos["entry_px"]) * float(pos["qty"]) + px * q) / total
    pos["qty"] = total
    pos["entry_fee_usd"] = float(pos["entry_fee_usd"]) + px * q * fee_rate
    pos["margin_usd"] = total * float(pos["entry_px"]) / float(pos["leverage"]) if float(pos["leverage"]) > 0 else 0.0
    pos["status"] = "open"
    pos["opened_ms"] = pos["opened_ms"] if pos["opened_ms"] is not None else int(filled_ms)
    if bar_ms is not None:
        pos["last_fill_bar_ms"] = int(bar_ms)
    conn.execute("UPDATE orders SET status='filled', filled_ms=? WHERE id=?", (int(filled_ms), int(order["id"])))


def funding_oracle_px(
    time_ms: int,
    *,
    perp_px: float,
    premium: Optional[float],
    oracle: Optional[pd.DataFrame] = None,
) -> Tuple[float, str]:
    """Oracle price a funding print settles on, and where it came from.

    In order: a recorded oracle price within 15 minutes of the print; the perp price divided by one plus the
    print's own premium over oracle; the perp price itself, labelled `mark_proxy` so it can be found later.
    """
    if oracle is not None and not oracle.empty:
        gap = (oracle["ts_ms"].astype("int64") - int(time_ms)).abs()
        i = int(gap.to_numpy().argmin())
        if int(gap.iloc[i]) <= ORACLE_MATCH_MS:
            return float(oracle["oracle_px"].iloc[i]), "oracle"
    if premium is not None and math.isfinite(float(premium)) and float(premium) > -1.0:
        return float(perp_px) / (1.0 + float(premium)), "premium"
    return float(perp_px), "mark_proxy"


def _accrue(
    conn: sqlite3.Connection,
    pos: Dict[str, Any],
    funding: pd.DataFrame,
    bars: pd.DataFrame,
    through_ms: int,
    oracle: Optional[pd.DataFrame] = None,
) -> None:
    """Charge each hourly print once: position size x oracle price x hourly rate."""
    if pos["opened_ms"] is None or funding.empty or float(pos["qty"]) <= 0.0:
        return
    side = str(pos["side"]) if pos["kind"] == "perp" else "carry"
    due = funding[(funding["time_ms"] > int(pos["opened_ms"])) & (funding["time_ms"] <= int(through_ms))]
    opens = bars["open_time_ms"].to_numpy(dtype="int64")
    premiums = due["premium"].tolist() if "premium" in due.columns else [None] * len(due)
    for t, rate, premium in zip(due["time_ms"], due["funding_rate"], premiums):
        perp_px = float(pos["entry_px"])
        if len(opens):
            i = int(opens.searchsorted(int(t), side="right")) - 1
            if i >= 0:
                perp_px = float(bars["open"].iloc[i])
        px, source = funding_oracle_px(int(t), perp_px=perp_px, premium=premium, oracle=oracle)
        qty = float(pos["qty"])
        usd = funding_payment_usd(side=side, position_size=qty, oracle_px=px, hourly_rate=float(rate))
        conn.execute(
            "INSERT OR IGNORE INTO funding_accruals(position_id, time_ms, rate, notional_usd, usd, oracle_px, px_source) "
            "VALUES (?,?,?,?,?,?,?)",
            (pos["id"], int(t), float(rate), qty * px, usd, px, source),
        )
    row = conn.execute("SELECT COALESCE(SUM(usd), 0) AS s FROM funding_accruals WHERE position_id=?", (pos["id"],)).fetchone()
    pos["funding_usd"] = float(row["s"])


def _expire_orders(conn: sqlite3.Connection, pos: Dict[str, Any], now_ms: int) -> None:
    conn.execute("UPDATE orders SET status='expired' WHERE position_id=? AND status='working'", (pos["id"],))
    if pos["status"] == "working":
        pos.update(status="cancelled", closed_ms=int(now_ms), exit_reason="UNFILLED")


def _close(
    conn: sqlite3.Connection,
    pos: Dict[str, Any],
    *,
    px: float,
    closed_ms: int,
    reason: str,
    maker: bool = False,
    spot_px: Optional[float] = None,
    gross_override: Optional[float] = None,
) -> None:
    qty = float(pos["qty"])
    if pos["kind"] == "carry":
        spot_exit = float(spot_px if spot_px is not None else 0.0)
        gross = -qty * (px - float(pos["entry_px"])) + float(pos["spot_qty"]) * (
            spot_exit - float(pos["spot_entry_px"] or 0.0)
        )
        fee = qty * px * float(pos["cost_half_frac"])
        pos["spot_exit_px"] = spot_exit
    else:
        gross = _sign(str(pos["side"])) * qty * (px - float(pos["entry_px"]))
        fee = qty * px * float(pos["maker_fee"] if maker else pos["taker_fee"])
    if gross_override is not None:
        gross, fee = gross_override, 0.0
    net = gross + float(pos["funding_usd"]) - float(pos["entry_fee_usd"]) - fee
    if pos.get("max_loss_usd") is not None:
        net = max(net, -float(pos["max_loss_usd"]))  # isolated margin: funding cannot take more than the stake
    filled_share = qty / float(pos["planned_qty"]) if float(pos["planned_qty"]) > 0 else 0.0
    risk = float(pos["planned_risk_usd"]) * filled_share
    pos.update(
        status="closed", closed_ms=int(closed_ms), exit_px=float(px), exit_reason=reason, exit_fee_usd=fee,
        gross_pnl_usd=gross, realized_pnl_usd=net, r_multiple=(net / risk if risk > 0.0 else None),
    )
    conn.execute("UPDATE orders SET status='expired' WHERE position_id=? AND status='working'", (pos["id"],))


def _bar_exit(pos: Mapping[str, Any], bar: Mapping[str, float], bar_ms: int) -> Optional[Dict[str, Any]]:
    """First exit triggered inside one bar, resolved against the trader when the order is ambiguous."""
    long = pos["side"] == "long"
    o, h, l = float(bar["open"]), float(bar["high"]), float(bar["low"])
    fill_bar = pos["last_fill_bar_ms"] is not None and int(pos["last_fill_bar_ms"]) == bar_ms
    slip = float(pos["exit_slippage_bps"]) / 10_000.0
    worse = (1.0 - slip) if long else (1.0 + slip)
    stop, liq, target = pos["stop_px"], pos["liq_px"], pos["target_px"]

    def through(level: float, px: float) -> bool:
        return px <= level if long else px >= level

    adverse = l if long else h
    if pos["time_exit_ms"] is not None and bar_ms >= int(pos["time_exit_ms"]) and not fill_bar:
        if not (liq is not None and through(float(liq), o)):
            return {"px": o * worse, "reason": "time_exit", "at_open": True, "maker": False}
    if liq is not None:
        liq_first = stop is None or (float(liq) >= float(stop) if long else float(liq) <= float(stop))
        if (liq_first and through(float(liq), adverse)) or (through(float(liq), o) and not fill_bar):
            return {"px": float(liq), "reason": "liquidation", "at_open": False, "maker": False}
    if stop is not None and through(float(stop), adverse):
        gapped = through(float(stop), o) and not fill_bar
        return {"px": (o if gapped else float(stop)) * worse, "reason": "stop_loss", "at_open": gapped, "maker": False}
    if target is not None and not fill_bar and (h > float(target) if long else l < float(target)):
        return {"px": float(target), "reason": "take_profit", "at_open": False, "maker": True}
    return None


def _process_perp(
    conn: sqlite3.Connection, pos: Dict[str, Any], bars: pd.DataFrame, bar_len: int, now_ms: int
) -> None:
    long = pos["side"] == "long"
    for bar in bars.to_dict("records"):
        t = int(bar["open_time_ms"])
        if pos["status"] == "working" or _orders(conn, int(pos["id"])):
            if t >= int(pos["orders_expire_ms"] or 0):
                _expire_orders(conn, pos, int(pos["orders_expire_ms"] or t))
                if pos["status"] == "cancelled":
                    return
            else:
                for order in _orders(conn, int(pos["id"])):
                    px = float(order["px"])
                    if float(bar["low"]) < px if long else float(bar["high"]) > px:
                        _fill(conn, pos, order, filled_ms=t + bar_len, fee_rate=float(pos["maker_fee"]), bar_ms=t)
        if pos["status"] == "open":
            hit = _bar_exit(pos, bar, t)
            fav = float(bar["high"]) if long else float(bar["low"])
            adv = float(bar["low"]) if long else float(bar["high"])
            e = float(pos["entry_px"])
            pos["mae_frac"] = min(float(pos["mae_frac"]), _sign(str(pos["side"])) * (adv - e) / e)
            pos["mfe_frac"] = max(float(pos["mfe_frac"]), _sign(str(pos["side"])) * (fav - e) / e)
            if hit is not None:
                pos["_exit"] = {**hit, "closed_ms": t if hit["at_open"] else t + bar_len}
                return
        pos["last_mark_px"] = float(bar["close"])
    if pos["status"] == "working" and now_ms >= int(pos["orders_expire_ms"] or 0):
        _expire_orders(conn, pos, int(pos["orders_expire_ms"] or now_ms))
    elif now_ms >= int(pos["orders_expire_ms"] or 0):
        conn.execute("UPDATE orders SET status='expired' WHERE position_id=? AND status='working'", (pos["id"],))


def _process_carry(pos: Dict[str, Any], bars: pd.DataFrame, bar_len: int) -> None:
    mult = float(pos["spot_qty"]) / float(pos["qty"]) if float(pos["qty"]) > 0 else 1.0
    for bar in bars.to_dict("records"):
        hi = float(bar["high"])
        if pos["liq_px"] is not None and hi >= float(pos["liq_px"]):
            liq = float(pos["liq_px"])
            # The short perp loses its whole margin; the spot leg is sold into the same price
            spot_gain = float(pos["spot_qty"]) * (liq / mult - float(pos["spot_entry_px"] or 0.0))
            pos["_exit"] = {
                "px": liq, "reason": "perp_liquidation", "maker": False, "spot_px": liq / mult,
                "gross": spot_gain - float(pos["margin_usd"]), "closed_ms": int(bar["open_time_ms"]) + bar_len,
            }
            return
        if pos["rebalance_px"] is not None and hi >= float(pos["rebalance_px"]):
            pos["needs_rebalance"] = 1
        pos["last_mark_px"] = float(bar["close"])


def process_book(
    candles_by_coin: Mapping[str, pd.DataFrame],
    funding_by_coin: Mapping[str, pd.DataFrame],
    *,
    now_ms: int,
    oracle_by_coin: Optional[Mapping[str, pd.DataFrame]] = None,
    db_path: str = DEFAULT_PAPER_DB_PATH,
) -> List[Dict[str, Any]]:
    """Advance every live position in every book through new candles and funding prints.

    Idempotent: a completed bar is applied once; a bar still forming is re-checked next time.
    Returns the desk and high-risk events (fills and exits) that happened in this pass.
    """
    events: List[Dict[str, Any]] = []
    with _connect(db_path, write=True) as conn:
        ids = [int(r["id"]) for r in conn.execute("SELECT id FROM positions WHERE status IN ('working','open') ORDER BY id")]
        for pid in ids:
            pos = _load(conn, pid)
            before = str(pos["status"])
            all_bars = candles_by_coin.get(str(pos["coin"]))
            if all_bars is None or all_bars.empty:
                continue  # without prices nothing may fill, expire or close
            all_bars = all_bars.sort_values("open_time_ms")
            times = all_bars["open_time_ms"].to_numpy()
            bar_len = int(times[1] - times[0]) if len(times) >= 2 else 900_000
            bars = all_bars[all_bars["open_time_ms"] >= int(pos["checked_through_ms"])]
            if pos["kind"] == "carry":
                _process_carry(pos, bars, bar_len)
            else:
                _process_perp(conn, pos, bars, bar_len, int(now_ms))

            exit_info = pos.pop("_exit", None)
            funding = funding_by_coin.get(str(pos["coin"]))
            if funding is not None and not funding.empty:
                _accrue(
                    conn, pos, funding, all_bars, int(exit_info["closed_ms"]) if exit_info else int(now_ms),
                    (oracle_by_coin or {}).get(str(pos["coin"])),
                )
            if exit_info is not None:
                gross: Optional[float] = exit_info.get("gross")
                if exit_info["reason"] == "liquidation":
                    gross = -float(pos["margin_usd"])
                _close(
                    conn, pos, px=float(exit_info["px"]), closed_ms=int(exit_info["closed_ms"]),
                    reason=str(exit_info["reason"]), maker=bool(exit_info["maker"]),
                    spot_px=exit_info.get("spot_px"), gross_override=gross,
                )
            done = bars[bars["open_time_ms"] + bar_len <= int(now_ms)]
            if not done.empty:
                pos["checked_through_ms"] = max(int(pos["checked_through_ms"]), int(done["open_time_ms"].iloc[-1]) + bar_len)
            if not bars.empty:
                pos["last_mark_ms"] = int(now_ms)
            _save(conn, pos)
            if pos["book"] in (BOOK_DESK, BOOK_HIGH_RISK) and pos["status"] != before:
                events.append({k: pos[k] for k in (
                    "id", "coin", "side", "kind", "status", "exit_reason", "realized_pnl_usd", "r_multiple", "entry_px",
                    "exit_px", "book",
                )})
    return events


def close_position(
    position_id: int,
    *,
    px: float,
    now_ms: int,
    spot_px: Optional[float] = None,
    reason: str = "manual",
    tag: Optional[str] = None,
    note: str = "",
    db_path: str = DEFAULT_PAPER_DB_PATH,
) -> Dict[str, Any]:
    """Close an open desk position at the given price (taker fee). A working ticket is cancelled instead."""
    if tag is not None and tag not in CLOSE_TAGS:
        raise PaperBookError(f"Unknown close tag {tag!r}.")
    with _connect(db_path, write=True) as conn:
        pos = _load(conn, position_id)
        if pos["book"] not in (BOOK_DESK, BOOK_HIGH_RISK):
            raise PaperBookError("Shadow positions are closed only by their registered rules.")
        if pos["status"] == "working":
            conn.execute("UPDATE orders SET status='expired' WHERE position_id=? AND status='working'", (pos["id"],))
            pos.update(status="cancelled", closed_ms=int(now_ms), exit_reason="CANCELLED")
        elif pos["status"] != "open":
            raise PaperBookError(f"Position #{position_id} is already {pos['status']}.")
        else:
            if not (px > 0.0):
                raise PaperBookError("A close needs a live price.")
            if pos["kind"] == "carry" and not (spot_px is not None and spot_px > 0.0):
                raise PaperBookError("Closing a carry needs the spot price as well as the perp price.")
            _close(conn, pos, px=float(px), closed_ms=int(now_ms), reason=reason, spot_px=spot_px)
        pos["close_tag"], pos["close_note"] = tag, note or None
        _save(conn, pos)
        pos.pop("ticket_json", None)
        return pos


def tag_position(position_id: int, tag: str, note: str, *, db_path: str = DEFAULT_PAPER_DB_PATH) -> None:
    if tag not in CLOSE_TAGS:
        raise PaperBookError(f"Unknown close tag {tag!r}; use one of {', '.join(CLOSE_TAGS)}.")
    with _connect(db_path, write=True) as conn:
        pos = _load(conn, position_id)
        if pos["book"] not in (BOOK_DESK, BOOK_HIGH_RISK):
            raise PaperBookError("Shadow positions are not tagged.")
        if pos["status"] != "closed":
            raise PaperBookError(f"Position #{position_id} is still {pos['status']}; tag it after it closes.")
        pos["close_tag"], pos["close_note"] = tag, note or None
        _save(conn, pos)


# ── Marks, equity and reporting ───────────────────────────────────────────

def mark_positions(
    marks: Mapping[str, float],
    *,
    spot_marks: Optional[Mapping[str, float]] = None,
    book: str = BOOK_DESK,
    db_path: str = DEFAULT_PAPER_DB_PATH,
) -> List[Dict[str, Any]]:
    """Working and open positions of one book with live PnL. A missing mark is flagged, never hidden."""
    out: List[Dict[str, Any]] = []
    for pos in list_positions(status=("working", "open"), book=book, db_path=db_path):
        live = marks.get(str(pos["coin"]))
        px = float(live) if live else float(pos["last_mark_px"] or pos["entry_px"])
        stale = not live
        qty, entry = float(pos["qty"]), float(pos["entry_px"])
        price_pnl = 0.0
        if pos["status"] == "open" and pos["kind"] == "carry":
            spot_live = (spot_marks or {}).get(str(pos["coin"]))
            spot = float(spot_live) if spot_live else float(pos["last_spot_px"] or pos["spot_entry_px"] or 0.0)
            stale = stale or not spot_live
            price_pnl = -qty * (px - entry) + float(pos["spot_qty"]) * (spot - float(pos["spot_entry_px"] or 0.0))
        elif pos["status"] == "open":
            price_pnl = _sign(str(pos["side"])) * qty * (px - entry)
        net = price_pnl + float(pos["funding_usd"]) - float(pos["entry_fee_usd"])
        if pos.get("max_loss_usd") is not None:
            net = max(net, -float(pos["max_loss_usd"]))
        risk = float(pos["planned_risk_usd"])
        liq = pos["liq_px"]
        pos.update(
            mark_px=px, mark_stale=stale, notional_usd=qty * px, unrealized_pnl_usd=price_pnl, net_pnl_usd=net,
            r_now=(net / risk if risk > 0.0 and pos["status"] == "open" else None),
            liq_dist_frac=(abs(px - float(liq)) / px if liq and px > 0 else None),
        )
        out.append(pos)
    return out


def _total_pnl(open_rows: Sequence[Mapping[str, Any]], db_path: str) -> float:
    closed = list_positions(status=("closed",), db_path=db_path)
    return sum(float(p["realized_pnl_usd"]) for p in closed) + sum(
        float(p["net_pnl_usd"]) for p in open_rows if p["status"] == "open"
    )


def book_state(
    profile: CryptoProfile,
    *,
    marks: Mapping[str, float],
    now_ms: int,
    spot_marks: Optional[Mapping[str, float]] = None,
    db_path: str = DEFAULT_PAPER_DB_PATH,
) -> BookState:
    """Equity, heat and daily PnL used to size the next ticket.

    Daily PnL is measured from the last mark of the previous UTC day, in PnL terms, so a bankroll
    change in Settings is not mistaken for a profit or a loss.
    """
    rows = mark_positions(marks, spot_marks=spot_marks, db_path=db_path)
    pnl = _total_pnl(rows, db_path)
    day = dt.datetime.fromtimestamp(now_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
    with _connect(db_path, write=True) as conn:
        today = conn.execute("SELECT open_pnl FROM equity_marks WHERE day_utc=?", (day,)).fetchone()
        if today is None:
            prev = conn.execute(
                "SELECT last_pnl FROM equity_marks WHERE day_utc<? ORDER BY day_utc DESC LIMIT 1", (day,)
            ).fetchone()
            opened = float(prev["last_pnl"]) if prev is not None else pnl
            conn.execute("INSERT INTO equity_marks VALUES (?,?,?,?)", (day, opened, pnl, int(now_ms)))
        else:
            opened = float(today["open_pnl"])
            conn.execute("UPDATE equity_marks SET last_pnl=?, updated_ms=? WHERE day_utc=?", (pnl, int(now_ms), day))
    exposures = tuple(
        OpenExposure(
            coin=str(p["coin"]),
            side=str(p["side"]),
            notional_usd=float(p["notional_usd"]) if p["status"] == "open" else float(p["planned_qty"]) * float(p["mark_px"]),
            risk_usd=float(p["planned_risk_usd"]),
        )
        for p in rows
    )
    return BookState(
        equity_usd=max(0.0, profile.bankroll_usd + pnl),
        open_risk_usd=sum(e.risk_usd for e in exposures),
        daily_pnl_usd=pnl - opened,
        exposures=exposures,
    )


def _r_stats(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    pnl = [float(p["realized_pnl_usd"]) for p in rows]
    rs = [float(p["r_multiple"]) for p in rows if p["r_multiple"] is not None]
    gains, losses = sum(x for x in pnl if x > 0), -sum(x for x in pnl if x < 0)
    return {
        "closed_trades": len(rows),
        "win_rate": sum(x > 0 for x in pnl) / len(pnl) if pnl else None,
        "realized_pnl_usd": sum(pnl),
        "avg_r": sum(rs) / len(rs) if rs else None,
        "profit_factor": gains / losses if losses > 0 else None,
        "fees_usd": sum(float(p["entry_fee_usd"]) + float(p["exit_fee_usd"]) for p in rows),
        "funding_usd": sum(float(p["funding_usd"]) for p in rows),
    }


def summarize(profile: CryptoProfile, *, db_path: str = DEFAULT_PAPER_DB_PATH) -> Dict[str, Any]:
    """Desk-book performance: R-multiples, costs, maker fill rate, per-playbook split, equity curve."""
    closed = sorted(list_positions(status=("closed",), db_path=db_path), key=lambda p: int(p["closed_ms"]))
    equity, peak, max_dd = profile.bankroll_usd, profile.bankroll_usd, 0.0
    curve: List[Dict[str, float]] = []
    for p in closed:
        equity += float(p["realized_pnl_usd"])
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak if peak > 0 else 0.0)
        curve.append({"time_ms": int(p["closed_ms"]), "equity_usd": equity})
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n, SUM(o.status='filled') AS f FROM orders o JOIN positions p ON p.id=o.position_id "
            "WHERE p.book=? AND o.status!='working'", (BOOK_DESK,),
        ).fetchone()
    placed, filled = int(row["n"] or 0), int(row["f"] or 0)
    return {
        **_r_stats(closed),
        "max_drawdown_frac": max_dd,
        "equity_curve": curve,
        "orders_placed": placed,
        "orders_filled": filled,
        "fill_rate": filled / placed if placed else None,
        "by_playbook": [
            {"playbook_id": pid, **_r_stats([p for p in closed if p["playbook_id"] == pid])}
            for pid in sorted({str(p["playbook_id"]) for p in closed})
        ],
        "by_tag": {
            tag: sum(p["close_tag"] == tag for p in closed) for tag in CLOSE_TAGS if any(p["close_tag"] == tag for p in closed)
        },
    }


def high_risk_summary(*, db_path: str = DEFAULT_PAPER_DB_PATH) -> Dict[str, Any]:
    """Results of the high-risk book on its own; never mixed with the desk's."""
    closed = list_positions(status=("closed",), book=BOOK_HIGH_RISK, db_path=db_path)
    return {**_r_stats(closed), "staked_usd": sum(float(p["max_loss_usd"] or 0.0) for p in closed)}


def logged_calls(week_ms: int, *, db_path: str = DEFAULT_PAPER_DB_PATH) -> set[str]:
    with _connect(db_path) as conn:
        return {str(r["coin"]) for r in conn.execute("SELECT coin FROM coin_calls WHERE week_ms=?", (int(week_ms),))}


def log_call(week_ms: int, call: CoinCall, *, db_path: str = DEFAULT_PAPER_DB_PATH) -> None:
    """Store a weekly call before its outcome exists. The first row of a week is kept."""
    with _connect(db_path, write=True) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO coin_calls VALUES (?,?,?,?,?,?,?,?)",
            (int(week_ms), call.coin, call.asof_ms, call.side, call.price, call.stop_px,
             call.odds.p_below if call.odds is not None else None, json.dumps(asdict(call), default=str)),
        )


def call_log_count(*, db_path: str = DEFAULT_PAPER_DB_PATH) -> int:
    """Counts only. Outcomes of the forward log stay unread until 2027-06-01 (moved from 2028-01-03 on 2026-12-16)."""
    with _connect(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) AS n FROM coin_calls").fetchone()["n"])


def shadow_progress(*, db_path: str = DEFAULT_PAPER_DB_PATH) -> Dict[str, Any]:
    """Counts only. Outcomes of the forward sample stay unread until the registered read date."""
    rows = list_positions(book=BOOK_SHADOW, db_path=db_path)
    per: Dict[str, Dict[str, int]] = {}
    for r in rows:
        d = per.setdefault(str(r["playbook_id"]), {"total": 0, "open": 0, "closed": 0, "unfilled": 0})
        d["total"] += 1
        d["open"] += r["status"] in ("working", "open")
        d["closed"] += r["status"] == "closed"
        d["unfilled"] += r["status"] == "cancelled"
    return {
        "total": len(rows),
        "open": sum(d["open"] for d in per.values()),
        "closed": sum(d["closed"] for d in per.values()),
        "unfilled": sum(d["unfilled"] for d in per.values()),
        "by_playbook": per,
    }


def export_tax_csv(path: str, *, db_path: str = DEFAULT_PAPER_DB_PATH) -> int:
    """One row per closed desk trade: cost, proceeds, fees and funding kept separate."""
    rows = sorted(list_positions(status=("closed",), db_path=db_path), key=lambda p: int(p["closed_ms"]))

    def iso(ms: Any) -> str:
        return dt.datetime.fromtimestamp(int(ms) / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    fields = [
        "id", "asset", "kind", "side", "acquired_utc", "disposed_utc", "quantity", "cost_usd", "proceeds_usd",
        "fees_usd", "funding_usd", "net_pnl_usd", "exit_reason", "playbook_id",
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for p in rows:
            qty = float(p["qty"])
            entry_val = qty * float(p["entry_px"])
            # Derived from booked gross PnL so a liquidation reconciles as well as a normal exit
            gross = float(p["gross_pnl_usd"])
            cost = entry_val if p["side"] == "long" else (
                float(p["spot_qty"]) * float(p["spot_entry_px"] or 0.0) if p["kind"] == "carry" else entry_val - gross
            )
            writer.writerow({
                "id": p["id"], "asset": p["coin"], "kind": p["kind"], "side": p["side"],
                "acquired_utc": iso(p["opened_ms"]), "disposed_utc": iso(p["closed_ms"]), "quantity": f"{qty:.10g}",
                "cost_usd": f"{cost:.2f}", "proceeds_usd": f"{cost + gross:.2f}",
                "fees_usd": f"{float(p['entry_fee_usd']) + float(p['exit_fee_usd']):.2f}",
                "funding_usd": f"{float(p['funding_usd']):.2f}", "net_pnl_usd": f"{float(p['realized_pnl_usd']):.2f}",
                "exit_reason": p["exit_reason"], "playbook_id": p["playbook_id"],
            })
    return len(rows)


__all__ = [
    "BOOK_DESK", "BOOK_HIGH_RISK", "BOOK_SHADOW", "CLOSE_TAGS", "DEFAULT_PAPER_DB_PATH", "PaperBookError", "book_state",
    "call_log_count", "close_position", "export_tax_csv", "log_call", "logged_calls", "high_risk_summary", "list_positions", "live_coins", "mark_positions", "open_shadow",
    "funding_oracle_px", "open_high_risk", "open_ticket", "process_book", "shadow_progress", "summarize", "tag_position",
]
