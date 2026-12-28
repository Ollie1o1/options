"""Estimator for docs/PREREG_SCREENER_POP_FORWARD_20261204.md: are the screener's market-implied odds calibrated?

Two halves, kept apart on purpose:

- `record` (nightly, any time): for every ISO week from 2026-12-07 whose first archived session has passed, pick each
  symbol's registered put and write both stated probabilities (market `N(-d2)` and the history model) to a log. It
  reads quotes and stored prices up to the origin only. Nothing about the expiry is looked at.
- `read` (2027-06-01 and later only): joins each logged observation with the archived spot on its expiration date and
  scores both methods. Before the read date it refuses; `counts` gives counts only.

Details the registration left open, fixed here before the first origin existed (the registration's
"Estimator note"): an origin must be an NYSE session; the expiration is
chosen among those holding at least one put (ties: the nearer one), then the contract among that expiration's
qualifying puts; single stocks' past reactions are SEC 8-K item 2.02 filings at or before the origin and the coming
report is the archive's own earnings date as observed on the origin night, as the live screen does.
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
from scipy.stats import norm

from src.chain_archive import daytime_symbols
from src.odds import equity_model as em
from src.odds.earnings import reaction_date, reaction_indices
from src.odds.equity_study import ETFS
from src.paths import repo_path

READ_DATE = dt.date(2027, 6, 1)
FIRST_WEEK = dt.date(2026, 12, 7)
TARGET_DELTA = -0.25
TARGET_DAYS, MIN_DAYS, MAX_DAYS = 35, 25, 45
N_PATHS = 10_000
PRICE_WAIT_DAYS = 14         # a stored close missing for longer is logged as no history odds
N_BOOT, BOOT_SEED = 10_000, 20261204
ARCHIVE_DB = "data/chain_archive.db"
LOG = "data/pop_forward_log.jsonl"
FUNDS = frozenset(ETFS) | {"GDX", "XLC", "XLRE"}       # archived funds the check's list lacks: no earnings either way
REGISTRATION = "docs/PREREG_SCREENER_POP_FORWARD_20261204.md"

AcceptedFor = Callable[[str], Optional[List[str]]]     # SEC acceptance times, or None when unavailable tonight


class ReadLocked(RuntimeError):
    """The outcomes may not be read before READ_DATE."""


# ── Origins and contracts ────────────────────────────────────────────────

def is_session(d: dt.date) -> bool:
    return d.weekday() < 5 and d not in em.nyse_holidays(d.year)


def origin_weeks(snap_dates: Iterable[str], today: dt.date) -> Dict[Tuple[int, int], str]:
    """The first archived session of each ISO week from FIRST_WEEK, for sessions before `today` (complete)."""
    out: Dict[Tuple[int, int], str] = {}
    for s in sorted(set(snap_dates)):
        d = dt.date.fromisoformat(s)
        if d < FIRST_WEEK or d >= today or not is_session(d):
            continue
        iso = d.isocalendar()
        out.setdefault((iso[0], iso[1]), s)
    return out


def _ok(v: Any) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def pick_contract(puts: Sequence[Mapping[str, Any]], origin: str) -> Optional[Dict[str, Any]]:
    """The registered put: expiration nearest 35 calendar days (25-45, ties the nearer date), then the qualifying put
    (two-sided quote, an IV, a delta) nearest -0.25 delta (ties the higher strike). None when there is none."""
    o = dt.date.fromisoformat(origin)
    exps = sorted({str(p["expiration"])[:10] for p in puts if p.get("expiration")})
    days = {e: (dt.date.fromisoformat(e) - o).days for e in exps}
    allowed = [e for e in exps if MIN_DAYS <= days[e] <= MAX_DAYS]
    if not allowed:
        return None
    exp = min(allowed, key=lambda e: (abs(days[e] - TARGET_DAYS), days[e]))
    good = [p for p in puts if str(p["expiration"])[:10] == exp and _ok(p.get("bid")) and _ok(p.get("ask"))
            and p["bid"] > 0 and p["ask"] >= p["bid"] and _ok(p.get("iv")) and p["iv"] > 0 and _ok(p.get("delta"))
            and _ok(p.get("strike")) and _ok(p.get("spot")) and p["spot"] > 0]
    if not good:
        return None
    best = min(good, key=lambda p: (abs(p["delta"] - TARGET_DELTA), -p["strike"]))
    return {"contract": best["contract"], "expiration": exp, "days": days[exp], "strike": float(best["strike"]),
            "spot": float(best["spot"]), "iv": float(best["iv"]), "delta": float(best["delta"]),
            "bid": float(best["bid"]), "ask": float(best["ask"])}


def market_odds(spot: float, strike: float, iv: float, days: int) -> float:
    """The screener's style: chance of finishing below the strike, N(-d2), zero rate and dividends."""
    t = days / 365.0
    d2 = (math.log(spot / strike) - 0.5 * iv * iv * t) / (iv * math.sqrt(t))
    return float(norm.cdf(-d2))


# ── The history model at the origin ──────────────────────────────────────

def history_odds(ticker: str, hist: pd.DataFrame, origin: str, c: Mapping[str, Any], *,
                 accepted: Sequence[str] = (), next_earnings: Optional[str] = None,
                 n_paths: int = N_PATHS) -> Optional[Dict[str, Any]]:
    """Share of the registered model's paths finishing below strike/spot at the expiry session. Uses stored sessions
    up to the origin only; None when the origin session is not stored or the history is too short."""
    df = hist[hist["date"] <= origin].reset_index(drop=True)
    if df.empty or df["date"].iloc[-1] != origin:
        return None
    o, expiry = dt.date.fromisoformat(origin), dt.date.fromisoformat(c["expiration"])
    sessions = em.sessions_between(o, expiry)
    if not sessions:
        return None
    stock = ticker.upper() not in FUNDS
    past = [a for a in accepted if reaction_date(a) <= o] if stock else []
    reacts = reaction_indices(df["date"].tolist(), past)
    fut: Optional[int] = None
    if stock and next_earnings:
        ne = dt.date.fromisoformat(next_earnings)
        later = [i for i, s in enumerate(sessions) if s >= ne]
        if later and ne <= expiry:
            fut = later[0]
    fc = em.forecast(df, len(df) - 1, len(sessions), seed=em.seed_for(ticker, origin) + len(sessions),
                     n_paths=n_paths, reaction_idx=reacts, future_reaction=fut)
    if fc is None:
        return None
    level = math.log(c["strike"] / c["spot"])
    return {"p": float(np.mean(fc.paths.close[:, -1] < level)), "sessions": len(sessions),
            "earnings_inside": fut is not None, "jump": fc.jump_day is not None, "fallback": fc.fit.fallback}


# ── Recording (no outcomes) ──────────────────────────────────────────────

def _connect(path: str) -> sqlite3.Connection:
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def _puts(con: sqlite3.Connection, symbol: str, snap: str) -> List[Dict[str, Any]]:
    cur = con.execute("SELECT contract, strike, expiration, bid, ask, iv, delta, spot FROM chain_snapshots "
                      "WHERE symbol=? AND snap_date=? AND type='put'", (symbol, snap))
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def closing_quotes(con: sqlite3.Connection, snap: str) -> List[str]:
    """Symbols archived for `snap` after its close; quotes a daytime update stored are not that day's snapshot."""
    daytime = daytime_symbols(con, snap)
    return [r[0] for r in con.execute("SELECT DISTINCT symbol FROM chain_snapshots WHERE snap_date=? ORDER BY symbol", (snap,))
            if r[0] not in daytime]


def _earnings_on(con: sqlite3.Connection, symbol: str, snap: str) -> Optional[str]:
    try:
        r = con.execute("SELECT event_date FROM archive_earnings WHERE symbol=? AND snap_date=?", (symbol, snap)).fetchone()
    except sqlite3.OperationalError:
        return None
    return str(r[0])[:10] if r and r[0] else None


def read_log(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path or repo_path(LOG))
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def record(today: Optional[dt.date] = None, *, archive_db: Optional[str] = None, ohlcv_db: Optional[str] = None,
           log_path: Optional[str] = None, accepted_for: Optional[AcceptedFor] = None,
           n_paths: int = N_PATHS) -> Dict[str, int]:
    """Log every origin not yet logged. A stock whose SEC history is unavailable tonight is left for a later night."""
    today = today or dt.date.today()
    archive_db = archive_db or repo_path(ARCHIVE_DB)
    ohlcv_db = ohlcv_db or repo_path(em.DEFAULT_DB)
    log = Path(log_path or repo_path(LOG))
    if accepted_for is None:
        accepted_for = _sec_accepted
    have = {(r["origin"], r["symbol"]) for r in read_log(str(log))}
    new: List[Dict[str, Any]] = []
    counts = {"logged": 0, "no_contract": 0, "no_history": 0, "waiting_for_sec": 0, "waiting_for_prices": 0}
    with closing(_connect(archive_db)) as con:
        snaps = [r[0] for r in con.execute("SELECT DISTINCT snap_date FROM chain_snapshots") if closing_quotes(con, r[0])]
        for origin in origin_weeks(snaps, today).values():
            symbols = closing_quotes(con, origin)
            for sym in symbols:
                if (origin, sym) in have:
                    continue
                row: Dict[str, Any] = {"origin": origin, "symbol": sym, "fund": sym in FUNDS,
                                       "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
                c = pick_contract(_puts(con, sym, origin), origin)
                if c is None:
                    new.append({**row, "skip": "no_contract"})
                    counts["no_contract"] += 1
                    continue
                accepted: List[str] = []
                if sym not in FUNDS:
                    got = accepted_for(sym)
                    if got is None:
                        counts["waiting_for_sec"] += 1
                        continue
                    accepted = got
                ne = _earnings_on(con, sym, origin) if sym not in FUNDS else None
                hist = em.load_history(sym, ohlcv_db)
                stored = not hist.empty and bool((hist["date"] == origin).any())
                if not stored and (today - dt.date.fromisoformat(origin)).days <= PRICE_WAIT_DAYS:
                    counts["waiting_for_prices"] += 1      # the origin's close may still be refreshed
                    continue
                h = history_odds(sym, hist, origin, c, accepted=accepted, next_earnings=ne, n_paths=n_paths)
                row.update(c, market=market_odds(c["spot"], c["strike"], c["iv"], c["days"]), next_earnings=ne)
                if h is None:
                    row["history"] = None
                    counts["no_history"] += 1
                else:
                    row["history"] = h
                    counts["logged"] += 1
                new.append(row)
    if new:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as f:
            for r in new:
                f.write(json.dumps(r, sort_keys=True) + "\n")
    return counts


def _sec_accepted(symbol: str) -> Optional[List[str]]:
    from src.odds.service import earnings_history

    got, problem = earnings_history(symbol)
    return None if problem else got


# ── Counts (any time) and the read (2027-06-01 on) ───────────────────────

def counts(today: Optional[dt.date] = None, *, log_path: Optional[str] = None) -> Dict[str, Any]:
    """How much has been collected. No outcome is looked at."""
    today = today or dt.date.today()
    rows = read_log(log_path)
    obs = [r for r in rows if "skip" not in r]
    return {"origins": len({r["origin"] for r in rows}), "observations": len(obs),
            "with_history_odds": sum(1 for r in obs if r.get("history")),
            "no_contract": sum(1 for r in rows if r.get("skip") == "no_contract"),
            "expired": sum(1 for r in obs if r["expiration"] < today.isoformat()),
            "read_date": READ_DATE.isoformat()}


def outcomes(rows: Sequence[Mapping[str, Any]], archive_db: str) -> List[Optional[int]]:
    """1 when the archived spot on the expiration date is below the strike, 0 when not, None when not archived."""
    out: List[Optional[int]] = []
    with closing(_connect(archive_db)) as con:
        daytime = {day: daytime_symbols(con, day) for day in {r["expiration"] for r in rows}}
        for r in rows:
            if r["symbol"] in daytime[r["expiration"]]:      # a share price from midday is not the close
                out.append(None)
                continue
            got = con.execute("SELECT spot FROM chain_snapshots WHERE symbol=? AND snap_date=? AND spot IS NOT NULL "
                              "AND spot > 0 LIMIT 1", (r["symbol"], r["expiration"])).fetchone()
            out.append(None if got is None else int(float(got[0]) < float(r["strike"])))
    return out


def _boot_sums(week_ids: np.ndarray, *cols: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> List[np.ndarray]:
    k = int(week_ids.max()) + 1
    per = [np.bincount(week_ids, weights=c, minlength=k) for c in cols]
    idx = np.random.default_rng(seed).integers(0, k, size=(n_boot, k))
    return [p[idx].sum(axis=1) for p in per]


def _ci(x: np.ndarray) -> Tuple[float, float]:
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))


def reliability(p: np.ndarray, y: np.ndarray) -> List[Dict[str, Any]]:
    out = []
    for lo in range(0, 100, 10):
        m = (p >= lo / 100) & ((p < (lo + 10) / 100) if lo < 90 else (p <= 1.0))
        if m.any():
            out.append({"bucket": f"{lo}-{lo + 10}%", "n": int(m.sum()), "said": float(p[m].mean()),
                        "happened": float(y[m].mean())})
    return out


def score(rows: Sequence[Mapping[str, Any]], ys: Sequence[int]) -> Dict[str, Any]:
    """Both methods on the same observations (those with an outcome and both odds); intervals resample origin weeks."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    _, weeks = np.unique([r["origin"] for r in rows], return_inverse=True)
    y = np.asarray(ys, dtype=float)
    ones = np.ones(n)
    res: Dict[str, Any] = {"n": n, "weeks": int(weeks.max()) + 1, "share_below": float(y.mean())}
    briers = {}
    for name, p in (("market", np.array([r["market"] for r in rows])),
                    ("history", np.array([r["history"]["p"] for r in rows]))):
        s_p, s_y, s_n = _boot_sums(weeks, p, y, ones)
        gap = (s_y - s_p) / s_n
        b = (p - y) ** 2
        briers[name] = b
        res[name] = {"said": float(p.mean()), "gap_happened_minus_said": float(y.mean() - p.mean()),
                     "gap_ci": _ci(gap), "brier": float(b.mean()), "reliability": reliability(p, y)}
    s_m, s_h, s_n = _boot_sums(weeks, briers["market"], briers["history"], ones)
    res["brier_market_minus_history"] = {"value": float(briers["market"].mean() - briers["history"].mean()),
                                         "ci": _ci((s_m - s_h) / s_n)}
    return res


def read(today: Optional[dt.date] = None, *, archive_db: Optional[str] = None,
         log_path: Optional[str] = None) -> Dict[str, Any]:
    """The registered read. Refuses before READ_DATE."""
    today = today or dt.date.today()
    if today < READ_DATE:
        raise ReadLocked(f"The screener PoP forward study reads on {READ_DATE.isoformat()}; counts only until then.")
    rows = [r for r in read_log(log_path) if "skip" not in r and r["expiration"] < today.isoformat()]
    ys = outcomes(rows, archive_db or repo_path(ARCHIVE_DB))
    both = [(r, y) for r, y in zip(rows, ys) if y is not None and r.get("history")]
    out: Dict[str, Any] = {"registration": REGISTRATION, "read_on": today.isoformat(), "expired": len(rows),
                           "outcome_missing": sum(1 for y in ys if y is None),
                           "no_history_odds": sum(1 for r, y in zip(rows, ys) if y is not None and not r.get("history"))}
    for name, keep in (("all", lambda r: True), ("funds", lambda r: r["fund"]), ("stocks", lambda r: not r["fund"])):
        sel = [(r, y) for r, y in both if keep(r)]
        out[name] = score([r for r, _ in sel], [y for _, y in sel])
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "counts"
    if cmd == "record":
        print(json.dumps(record()))
    elif cmd == "counts":
        print(json.dumps(counts(), indent=1))
    elif cmd == "read":
        try:
            print(json.dumps(read(), indent=1))
        except ReadLocked as exc:
            print(exc)
            return 1
    else:
        print("usage: python -m src.odds.pop_forward [counts|record|read]")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FIRST_WEEK", "FUNDS", "READ_DATE", "ReadLocked", "counts", "history_odds", "market_odds", "origin_weeks",
    "outcomes", "pick_contract", "read", "read_log", "record", "reliability", "score",
]
