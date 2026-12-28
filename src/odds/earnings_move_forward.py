"""Forward study & live helper for earnings implied vs. historical moves.

Registration: docs/PREREG_EARNINGS_IMPLIED_MOVE_FORWARD_20261205.md.

Two halves kept strictly separate:
- `record` (nightly): scans archived option chains (`data/chain_archive.db`) for stocks with an
  upcoming earnings report (`archive_earnings`) inside the next 1-5 calendar days, computes the
  nearest post-earnings ATM straddle implied move (strict two-sided quotes; never fabricated),
  compares it against the stock's trailing 12 SEC 8-K item 2.02 reactions up to the origin, and
  appends immutable observations to `data/earnings_move_forward_log.jsonl`. Never reads future prices.
- `read` (2027-06-01 and later only): matches each logged observation with its realized SEC 8-K
  reaction move from `data/equity_ohlcv.db` and tests whether underpriced earnings (implied < median)
  exceed their priced move more often than fully priced earnings. Refuses before `READ_DATE`.

Also exposes `implied_earnings_move` and `earnings_move_comparison` for the live Odds screen
(labelled UNCHECKED until `READ_DATE`).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.chain_archive import daytime_symbols
from src.odds import equity_model as em
from src.odds.earnings import reaction_date, reaction_indices
from src.odds.pop_forward import ARCHIVE_DB, FUNDS, ReadLocked, _sec_accepted, is_session
from src.paths import repo_path

READ_DATE = dt.date(2027, 6, 1)
FIRST_DATE = dt.date(2026, 12, 7)
MIN_LEAD_DAYS = 1
MAX_LEAD_DAYS = 5
MAX_EXPIRY_AFTER_EARNINGS = 21
MIN_PAST_REACTIONS = 4
N_BOOT = 10_000
BOOT_SEED = 20261205
LOG = "data/earnings_move_forward_log.jsonl"
REGISTRATION = "docs/PREREG_EARNINGS_IMPLIED_MOVE_FORWARD_20261205.md"

AcceptedFor = Callable[[str], Optional[List[str]]]


def _ok(v: Any) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))


def implied_earnings_move(
    rows: Sequence[Mapping[str, Any]],
    origin: str,
    earnings_date: str,
) -> Optional[Dict[str, Any]]:
    """ATM straddle implied move for the nearest expiration on or after `earnings_date`.

    Requires valid two-sided quotes (`bid > 0`, `ask >= bid`) on both the call and put at the
    same strike nearest spot. Returns None when no clean straddle exists; never interpolates.
    """
    o = dt.date.fromisoformat(origin)
    ed = dt.date.fromisoformat(earnings_date)
    if ed <= o:
        return None

    exps = sorted({str(r["expiration"])[:10] for r in rows if r.get("expiration")})
    eligible = [
        e for e in exps
        if ed <= dt.date.fromisoformat(e) <= ed + dt.timedelta(days=MAX_EXPIRY_AFTER_EARNINGS)
        and dt.date.fromisoformat(e) > o
    ]
    if not eligible:
        return None
    exp = eligible[0]

    calls: Dict[float, Mapping[str, Any]] = {}
    puts: Dict[float, Mapping[str, Any]] = {}
    spot: Optional[float] = None
    for r in rows:
        if str(r.get("expiration") or "")[:10] != exp:
            continue
        if not (_ok(r.get("strike")) and _ok(r.get("bid")) and _ok(r.get("ask")) and _ok(r.get("spot"))):
            continue
        bid, ask, sp = float(r["bid"]), float(r["ask"]), float(r["spot"])
        if bid <= 0 or ask < bid or sp <= 0:
            continue
        strike = float(r["strike"])
        spot = sp
        kind = str(r.get("type") or "").lower()
        if kind == "call":
            calls[strike] = r
        elif kind == "put":
            puts[strike] = r

    common = sorted(set(calls) & set(puts))
    if not common or spot is None or spot <= 0:
        return None

    k = min(common, key=lambda s: (abs(s - spot), s))
    c, p = calls[k], puts[k]
    c_mid = 0.5 * (float(c["bid"]) + float(c["ask"]))
    p_mid = 0.5 * (float(p["bid"]) + float(p["ask"]))
    straddle_mid = c_mid + p_mid
    straddle_ask = float(c["ask"]) + float(p["ask"])
    straddle_bid = float(c["bid"]) + float(p["bid"])
    implied_pct = straddle_mid / spot
    if not math.isfinite(implied_pct) or implied_pct <= 0:
        return None
    spread_frac = (straddle_ask - straddle_bid) / straddle_mid if straddle_mid > 0 else 1.0
    return {
        "expiration": exp,
        "days_to_expiry": (dt.date.fromisoformat(exp) - o).days,
        "days_to_earnings": (ed - o).days,
        "strike": k,
        "spot": spot,
        "straddle_mid": round(straddle_mid, 4),
        "implied_move_pct": round(implied_pct, 6),
        "spread_frac": round(spread_frac, 4),
    }


def historical_earnings_stats(
    hist: pd.DataFrame,
    origin: str,
    accepted: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Trailing 12 SEC 8-K item 2.02 reaction moves strictly at or before `origin`."""
    df = hist[hist["date"] <= origin].reset_index(drop=True)
    if df.empty or str(df["date"].iloc[-1]) != origin:
        return None
    o = dt.date.fromisoformat(origin)
    past = [a for a in accepted if reaction_date(a) <= o]
    reacts = reaction_indices(df["date"].tolist(), past)
    rets = em.reaction_returns(df, len(df) - 1, reacts)
    if len(rets) < MIN_PAST_REACTIONS:
        return None
    abs_moves = np.abs(np.expm1(rets))
    return {
        "n_past": int(len(abs_moves)),
        "hist_median_pct": round(float(np.median(abs_moves)), 6),
        "hist_max_pct": round(float(np.max(abs_moves)), 6),
        "hist_mean_pct": round(float(np.mean(abs_moves)), 6),
    }


def earnings_move_comparison(
    ticker: str,
    *,
    next_earnings: Optional[dt.date],
    hist: pd.DataFrame,
    accepted: Sequence[str],
    asof: dt.date,
    archive_db: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Live Odds helper comparing latest archived straddle implied move vs. trailing 12 reports."""
    t = ticker.upper()
    if t in FUNDS or next_earnings is None or next_earnings <= asof:
        return None
    db_path = Path(archive_db or repo_path(ARCHIVE_DB))
    if not db_path.is_file():
        return None
    try:
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            snap_row = con.execute(
                "SELECT MAX(snap_date) FROM chain_snapshots WHERE symbol=? AND snap_date<=?",
                (t, asof.isoformat()),
            ).fetchone()
            if not snap_row or not snap_row[0]:
                return None
            snap_date = str(snap_row[0])
            if (asof - dt.date.fromisoformat(snap_date)).days > 5:
                return None
            cur = con.execute(
                "SELECT type, strike, expiration, bid, ask, spot FROM chain_snapshots "
                "WHERE symbol=? AND snap_date=?",
                (t, snap_date),
            )
            cols = [d[0] for d in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    except sqlite3.Error:
        return None

    imp = implied_earnings_move(rows, snap_date, next_earnings.isoformat())
    stats = historical_earnings_stats(hist, asof.isoformat(), accepted)
    if imp is None or stats is None:
        return None
    ratio = imp["implied_move_pct"] / stats["hist_median_pct"] if stats["hist_median_pct"] > 0 else None
    underpriced = bool(imp["implied_move_pct"] < stats["hist_median_pct"])
    return {
        "symbol": t,
        "snap_date": snap_date,
        "earnings_date": next_earnings.isoformat(),
        **imp,
        **stats,
        "implied_to_median": round(ratio, 3) if ratio is not None else None,
        "underpriced": underpriced,
        "status": "unchecked",
        "text": (
            f"Options price a ±{imp['implied_move_pct'] * 100:.1f}% move "
            f"(exp {imp['expiration']}); last {stats['n_past']} reports moved a median "
            f"{stats['hist_median_pct'] * 100:.1f}% (largest {stats['hist_max_pct'] * 100:.1f}%) [UNCHECKED]."
        ),
    }


def read_log(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path or repo_path(LOG))
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def record(
    today: Optional[dt.date] = None,
    *,
    archive_db: Optional[str] = None,
    ohlcv_db: Optional[str] = None,
    log_path: Optional[str] = None,
    accepted_for: Optional[AcceptedFor] = None,
) -> Dict[str, int]:
    """Append pre-earnings implied-vs-historical observations for archived sessions before `today`."""
    today = today or dt.date.today()
    adb = Path(archive_db or repo_path(ARCHIVE_DB))
    odb = ohlcv_db or repo_path(em.DEFAULT_DB)
    log = Path(log_path or repo_path(LOG))
    if not adb.is_file():
        return {"logged": 0, "skipped": 0, "waiting_sec": 0, "total": len(read_log(str(log)))}

    if accepted_for is None:
        accepted_for = _sec_accepted

    existing = {(r["symbol"], r["earnings_date"]) for r in read_log(str(log))}
    hist_cache: Dict[str, pd.DataFrame] = {}
    sec_cache: Dict[str, Optional[List[str]]] = {}
    daytime: Dict[str, set[str]] = {}
    new_rows: List[Dict[str, Any]] = []
    skipped = 0
    waiting_sec = 0

    with closing(sqlite3.connect(adb.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            events = con.execute(
                "SELECT symbol, snap_date, event_date FROM archive_earnings "
                "WHERE snap_date >= ? AND snap_date < ? ORDER BY snap_date, symbol",
                (FIRST_DATE.isoformat(), today.isoformat()),
            ).fetchall()
        except sqlite3.OperationalError:
            events = []

        for sym_raw, snap_raw, ev_raw in events:
            sym = str(sym_raw).upper()
            snap = str(snap_raw)[:10]
            ev = str(ev_raw)[:10] if ev_raw else ""
            if not ev or sym in FUNDS or (sym, ev) in existing:
                continue
            try:
                sd = dt.date.fromisoformat(snap)
                ed = dt.date.fromisoformat(ev)
            except ValueError:
                continue
            lead = (ed - sd).days
            if not is_session(sd) or not (MIN_LEAD_DAYS <= lead <= MAX_LEAD_DAYS):
                continue

            if snap not in daytime:
                daytime[snap] = daytime_symbols(con, snap)
            if sym in daytime[snap]:      # stored while the market was open, not that day's close
                continue

            if sym not in sec_cache:
                sec_cache[sym] = accepted_for(sym)
            acc = sec_cache[sym]
            if acc is None:
                waiting_sec += 1
                continue

            if sym not in hist_cache:
                hist_cache[sym] = em.load_history(sym, odb)
            stats = historical_earnings_stats(hist_cache[sym], snap, acc)
            if stats is None:
                skipped += 1
                continue

            cur = con.execute(
                "SELECT type, strike, expiration, bid, ask, spot FROM chain_snapshots "
                "WHERE symbol=? AND snap_date=?",
                (sym, snap),
            )
            cols = [d[0] for d in cur.description]
            chain_rows = [dict(zip(cols, r)) for r in cur.fetchall()]
            imp = implied_earnings_move(chain_rows, snap, ev)
            if imp is None:
                skipped += 1
                continue

            existing.add((sym, ev))
            new_rows.append({
                "symbol": sym,
                "origin": snap,
                "earnings_date": ev,
                **imp,
                **stats,
                "underpriced": bool(imp["implied_move_pct"] < stats["hist_median_pct"]),
                "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            })

    if new_rows:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    total = len(existing)
    return {"logged": len(new_rows), "skipped": skipped, "waiting_sec": waiting_sec, "total": total}


def counts(log_path: Optional[str] = None) -> Dict[str, Any]:
    rows = read_log(log_path)
    return {
        "registration": REGISTRATION,
        "read_date": READ_DATE.isoformat(),
        "observations": len(rows),
        "underpriced": sum(1 for r in rows if r.get("underpriced")),
        "symbols": len({r["symbol"] for r in rows}),
        "first_origin": min((r["origin"] for r in rows), default=None),
        "last_origin": max((r["origin"] for r in rows), default=None),
    }


def _cluster_diff_ci(
    dates: Sequence[str],
    exceeded: np.ndarray,
    underpriced: np.ndarray,
) -> Tuple[float, float, float]:
    """Difference in exceedance rate (underpriced - priced) with date-clustered bootstrap CI."""
    u_mask: np.ndarray = underpriced.astype(bool)
    p_mask = ~u_mask
    diff = float(np.mean(exceeded[u_mask]) - np.mean(exceeded[p_mask]))
    uniq = sorted(set(dates))
    by_day = {d: np.where(np.array(dates) == d)[0] for d in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    draws: List[float] = []
    for _ in range(N_BOOT):
        picked = rng.choice(len(uniq), size=len(uniq), replace=True)
        idx = np.concatenate([by_day[uniq[i]] for i in picked])
        u = u_mask[idx]
        p = ~u
        if np.any(u) and np.any(p):
            draws.append(float(np.mean(exceeded[idx][u]) - np.mean(exceeded[idx][p])))
    lo, hi = (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))) if draws else (math.nan, math.nan)
    return diff, lo, hi


def read(
    today: Optional[dt.date] = None,
    *,
    log_path: Optional[str] = None,
    ohlcv_db: Optional[str] = None,
    interim: bool = False,
) -> Dict[str, Any]:
    """Score logged observations against realized post-earnings moves. Locked until READ_DATE."""
    today = today or dt.date.today()
    if today < READ_DATE and not interim:      # interim: docs/AMENDMENT_SEQUENTIAL_READS_20261216.md
        raise ReadLocked(
            f"Earnings implied-move study is locked until {READ_DATE.isoformat()} "
            f"(today is {today.isoformat()}). Use counts() instead."
        )
    rows = read_log(log_path)
    odb = ohlcv_db or repo_path(em.DEFAULT_DB)
    hist_cache: Dict[str, pd.DataFrame] = {}
    resolved: List[Dict[str, Any]] = []
    unresolved = 0

    for r in rows:
        sym = str(r["symbol"])
        if sym not in hist_cache:
            hist_cache[sym] = em.load_history(sym, odb)
        df = hist_cache[sym]
        if df.empty:
            unresolved += 1
            continue
        dates = df["date"].tolist()
        origin = str(r["origin"])
        ed = str(r["earnings_date"])
        # Realized close-to-close move from origin to first session on or after earnings_date + 1 session
        # (covers both BMO reaction on ed and AMC reaction on the next session).
        after = [i for i, d in enumerate(dates) if d > ed]
        orig_idx = [i for i, d in enumerate(dates) if d == origin]
        if not orig_idx or not after:
            unresolved += 1
            continue
        i0 = orig_idx[0]
        i1 = after[0]
        c0 = float(df["close"].iloc[i0])
        c1 = float(df["close"].iloc[i1])
        if c0 <= 0 or c1 <= 0:
            unresolved += 1
            continue
        realized_pct = abs(c1 / c0 - 1.0)
        resolved.append({
            "symbol": sym,
            "earnings_date": ed,
            "underpriced": bool(r["underpriced"]),
            "implied_move_pct": float(r["implied_move_pct"]),
            "realized_move_pct": realized_pct,
            "exceeded": int(realized_pct > float(r["implied_move_pct"])),
        })

    under = [x for x in resolved if x["underpriced"]]
    over = [x for x in resolved if not x["underpriced"]]
    out: Dict[str, Any] = {
        "registration": REGISTRATION,
        "read_on": today.isoformat(),
        "resolved": len(resolved),
        "unresolved": unresolved,
        "underpriced_n": len(under),
        "priced_n": len(over),
        "underpriced_exceed_rate": float(np.mean([x["exceeded"] for x in under])) if under else None,
        "priced_exceed_rate": float(np.mean([x["exceeded"] for x in over])) if over else None,
    }
    if under and over:
        diff, lo, hi = _cluster_diff_ci(
            [x["earnings_date"] for x in resolved],
            np.array([x["exceeded"] for x in resolved], dtype=float),
            np.array([x["underpriced"] for x in resolved], dtype=bool),
        )
        out["exceed_rate_diff"] = round(diff, 4)
        out["diff_ci_95"] = [round(lo, 4), round(hi, 4)]
        out["passed"] = bool(lo > 0 and len(under) >= 25 and len(over) >= 25)
    else:
        out["exceed_rate_diff"] = None
        out["diff_ci_95"] = None
        out["passed"] = False
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "counts"
    if cmd == "counts":
        print(json.dumps(counts(), indent=2))
        return 0
    if cmd == "record":
        print(json.dumps(record(), indent=2))
        return 0
    if cmd == "read":
        try:
            print(json.dumps(read(), indent=2))
            return 0
        except ReadLocked as exc:
            print(str(exc), file=sys.stderr)
            return 2
    print("Usage: python -m src.odds.earnings_move_forward [counts|record|read]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
