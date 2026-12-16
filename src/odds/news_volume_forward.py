"""Forward study, nightly archiver & live flag for unusual news headline volume.

Registration: docs/PREREG_NEWS_VOLUME_ODDS_FORWARD_20261205.md.

Counts headlines only and ignores sentiment (which already failed).
- `archive_universe_news`: nightly collector storing headlines into `data/news_archive.db`
  so a clean trailing 30-session per-symbol baseline accrues from 2026-12-07.
- `news_volume_state`: pure baseline check comparing today's deduplicated 24h headline count
  against the trailing 30-session median (requires >= 15 baseline sessions before flagging).
- `record`: logs nightly flagged/unflagged origins alongside the Odds 5-session 80%/95% ranges
  to `data/news_volume_forward_log.jsonl`. Never reads future prices.
- `read`: locked until `2027-06-01`. Compares 5-session 80% and 95% band breach rates between
  flagged and unflagged non-earnings days with date-clustered bootstrap CIs.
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

from src.news_archive import DEFAULT_DB as DEFAULT_NEWS_DB, archive_items
from src.odds import equity_model as em
from src.odds.pop_forward import FUNDS, ReadLocked, is_session
from src.paths import repo_path

READ_DATE = dt.date(2027, 6, 1)
FIRST_DATE = dt.date(2026, 12, 7)
BASELINE_SESSIONS = 30
MIN_BASELINE_SESSIONS = 15
RATIO_THRESHOLD = 3.0
MIN_HEADLINES = 5
HORIZON_SESSIONS = 5
N_PATHS = 5_000
N_BOOT = 10_000
BOOT_SEED = 20261206
LOG = "data/news_volume_forward_log.jsonl"
REGISTRATION = "docs/PREREG_NEWS_VOLUME_ODDS_FORWARD_20261205.md"

NewsFetcher = Callable[[str], Sequence[Any]]


def _default_fetcher(symbol: str) -> Sequence[Any]:
    from src.news_fetcher import fetch_news_and_events

    data = fetch_news_and_events(symbol, max_age_hours=36, max_headlines=30)
    return list(getattr(data, "items", ()) or ())


def archive_universe_news(
    symbols: Sequence[str],
    *,
    db_path: Optional[str] = None,
    fetcher: Optional[NewsFetcher] = None,
    now: Optional[dt.datetime] = None,
) -> Dict[str, int]:
    """Fetch and append deduplicated headlines for `symbols` into `data/news_archive.db`."""
    path = db_path or repo_path(DEFAULT_NEWS_DB)
    fetch = fetcher or _default_fetcher
    stamp = now or dt.datetime.now(dt.timezone.utc)
    inserted = 0
    failed = 0
    for sym in sorted({s.upper() for s in symbols if s}):
        try:
            items = fetch(sym)
            inserted += archive_items(items, sym, db_path=path, now=stamp)
        except Exception:  # noqa: BLE001 - best-effort per symbol
            failed += 1
    return {"symbols": len(set(symbols)), "inserted": inserted, "failed": failed}


def daily_headline_counts(
    symbol: str,
    *,
    db_path: Optional[str] = None,
) -> Dict[str, int]:
    """Deduplicated headline counts per UTC publish date (falling back to archived date)."""
    path = Path(db_path or repo_path(DEFAULT_NEWS_DB))
    if not path.is_file():
        return {}
    counts_by_day: Dict[str, int] = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            rows = con.execute(
                "SELECT CASE WHEN length(published) >= 10 THEN substr(published, 1, 10) "
                "ELSE substr(archived_at, 1, 10) END AS day, COUNT(*) "
                "FROM news_archive WHERE upper(symbol) = ? GROUP BY day",
                (symbol.upper(),),
            ).fetchall()
        except sqlite3.OperationalError:
            return {}
    for day, cnt in rows:
        if day and len(str(day)) == 10:
            counts_by_day[str(day)] = int(cnt)
    return counts_by_day


def news_volume_state(
    counts_by_day: Mapping[str, int],
    asof: dt.date,
    *,
    baseline_days: int = BASELINE_SESSIONS,
    min_baseline_days: int = MIN_BASELINE_SESSIONS,
    ratio_threshold: float = RATIO_THRESHOLD,
    min_headlines: int = MIN_HEADLINES,
) -> Dict[str, Any]:
    """Classify headline volume on `asof` against trailing archived days strictly before `asof`."""
    asof_s = asof.isoformat()
    today_count = int(counts_by_day.get(asof_s, 0))
    prior_days = sorted(d for d in counts_by_day if d < asof_s)[-baseline_days:]
    if len(prior_days) < min_baseline_days:
        return {
            "asof": asof_s,
            "count_24h": today_count,
            "baseline_days": len(prior_days),
            "baseline_median": None,
            "ratio": None,
            "flagged": False,
            "ready": False,
            "status": "warming_up",
            "text": None,
        }
    vals = [float(counts_by_day[d]) for d in prior_days]
    med = float(np.median(vals))
    denom = max(med, 1.0)
    ratio = today_count / denom
    flagged = bool(today_count >= min_headlines and ratio >= ratio_threshold)
    text = (
        f"About {ratio:.1f}x the usual news today ({today_count} headlines vs median {med:.0f}); "
        f"ranges may be too narrow [UNCHECKED]."
        if flagged else None
    )
    return {
        "asof": asof_s,
        "count_24h": today_count,
        "baseline_days": len(prior_days),
        "baseline_median": round(med, 2),
        "ratio": round(ratio, 3),
        "flagged": flagged,
        "ready": True,
        "status": "flagged" if flagged else "normal",
        "text": text,
    }


def live_news_volume_warning(
    symbol: str,
    asof: dt.date,
    *,
    db_path: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Offline lookup of today's news-volume state from `data/news_archive.db` for Odds display."""
    counts_by_day = daily_headline_counts(symbol, db_path=db_path)
    if not counts_by_day:
        return None
    state = news_volume_state(counts_by_day, asof)
    return state if state["flagged"] else None


def read_log(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path or repo_path(LOG))
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


# Amendment 2026-12-16, before any observation was logged (docs/PREREG_NEWS_VOLUME_ODDS_FORWARD_20261205.md): the 16
# selector stocks gave too few stock-sessions to reach 30 flagged in months. Added: the other 24 stocks the nightly chain
# archive records, then the 60 most traded other stocks in data/equity_ohlcv.db (median close x volume over the 60
# sessions to 2026-12-15, at least 252 sessions of history, funds and the second Alphabet class left out). Frozen.
ADDED_20261216: Tuple[str, ...] = (
    "ARM", "CAT", "COIN", "COST", "CRWD", "CVX", "GE", "GEV", "HOOD", "INTC", "LLY", "MPC", "MRVL", "MU", "ORCL",
    "PANW", "PLTR", "SHOP", "SOFI", "TSM", "UBER", "WFC", "WMT", "XOM",
    "LITE", "NBIS", "DELL", "STX", "AMAT", "MRNA", "LRCX", "WDC", "BRK-B", "ASML", "MSTR", "CSCO", "JNJ", "TXN",
    "COHR", "QCOM", "KLAC", "CRM", "KO", "APP", "NOW", "PG", "ABBV", "HD", "ADI", "IREN", "TMO", "SNOW", "MRK", "MCD",
    "BA", "PEP", "ANET", "VRT", "ACN", "ALAB", "C", "IBM", "AMGN", "NET", "SMCI", "BKNG", "MS", "GLW", "NXPI", "APH",
    "MPWR", "VLO", "VZ", "LIN", "INTU", "TJX", "T", "DIS", "NEE", "PM", "ETN", "CIEN", "RKLB", "ADBE",
)


def _study_symbols(ohlcv_db: str) -> List[str]:
    from src.selector_study.db import AGREED_SYMBOLS

    return sorted(set(AGREED_SYMBOLS) | set(ADDED_20261216))


def record(
    today: Optional[dt.date] = None,
    *,
    symbols: Optional[Sequence[str]] = None,
    news_db: Optional[str] = None,
    ohlcv_db: Optional[str] = None,
    log_path: Optional[str] = None,
    fetcher: Optional[NewsFetcher] = None,
    fetch_headlines: bool = True,
    n_paths: int = N_PATHS,
) -> Dict[str, int]:
    """Archive tonight's headlines and log 5-session Odds bands for each ready symbol."""
    today = today or dt.date.today()
    ndb = news_db or repo_path(DEFAULT_NEWS_DB)
    odb = ohlcv_db or repo_path(em.DEFAULT_DB)
    log = Path(log_path or repo_path(LOG))
    syms = list(symbols) if symbols is not None else _study_symbols(odb)

    arch = {"symbols": len(syms), "inserted": 0, "failed": 0}
    if fetch_headlines:
        arch = archive_universe_news(syms, db_path=ndb, fetcher=fetcher)

    if today < FIRST_DATE or not is_session(today):
        return {
            "archived": arch["inserted"],
            "fetch_failed": arch["failed"],
            "logged": 0,
            "warming_up": 0,
            "total": len(read_log(str(log))),
        }

    existing = {(r["symbol"], r["origin"]) for r in read_log(str(log))}
    origin = today.isoformat()
    new_rows: List[Dict[str, Any]] = []
    warming = 0

    for sym in sorted({s.upper() for s in syms if s}):
        if (sym, origin) in existing or sym in FUNDS:
            continue
        counts_by_day = daily_headline_counts(sym, db_path=ndb)
        state = news_volume_state(counts_by_day, today)
        if not state["ready"]:
            warming += 1
            continue
        hist = em.load_history(sym, odb)
        df = hist[hist["date"] <= origin].reset_index(drop=True)
        if df.empty or str(df["date"].iloc[-1]) != origin:
            continue
        fc = em.forecast(df, len(df) - 1, HORIZON_SESSIONS, seed=em.seed_for(sym, origin) + HORIZON_SESSIONS,
                         n_paths=n_paths)
        if fc is None:
            continue
        end_log = fc.paths.close[:, -1]
        b80 = [float(np.quantile(end_log, 0.10)), float(np.quantile(end_log, 0.90))]
        b95 = [float(np.quantile(end_log, 0.025)), float(np.quantile(end_log, 0.975))]
        existing.add((sym, origin))
        new_rows.append({
            "symbol": sym,
            "origin": origin,
            "count_24h": state["count_24h"],
            "baseline_median": state["baseline_median"],
            "ratio": state["ratio"],
            "flagged": state["flagged"],
            "band80_log": [round(b80[0], 6), round(b80[1], 6)],
            "band95_log": [round(b95[0], 6), round(b95[1], 6)],
            "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        })

    if new_rows:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {
        "archived": arch["inserted"],
        "fetch_failed": arch["failed"],
        "logged": len(new_rows),
        "warming_up": warming,
        "total": len(existing),
    }


def counts(log_path: Optional[str] = None) -> Dict[str, Any]:
    rows = read_log(log_path)
    return {
        "registration": REGISTRATION,
        "read_date": READ_DATE.isoformat(),
        "observations": len(rows),
        "flagged": sum(1 for r in rows if r.get("flagged")),
        "symbols": len({r["symbol"] for r in rows}),
        "first_origin": min((r["origin"] for r in rows), default=None),
        "last_origin": max((r["origin"] for r in rows), default=None),
    }


def _cluster_breach_diff(
    dates: Sequence[str],
    breached: np.ndarray,
    flagged: np.ndarray,
) -> Tuple[float, float, float]:
    f_mask: np.ndarray = flagged.astype(bool)
    u_mask = ~f_mask
    diff = float(np.mean(breached[f_mask]) - np.mean(breached[u_mask]))
    uniq = sorted(set(dates))
    by_day = {d: np.where(np.array(dates) == d)[0] for d in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    draws: List[float] = []
    for _ in range(N_BOOT):
        picked = rng.choice(len(uniq), size=len(uniq), replace=True)
        idx = np.concatenate([by_day[uniq[i]] for i in picked])
        fm = f_mask[idx]
        um = ~fm
        if np.any(fm) and np.any(um):
            draws.append(float(np.mean(breached[idx][fm]) - np.mean(breached[idx][um])))
    lo, hi = (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))) if draws else (math.nan, math.nan)
    return diff, lo, hi


def read(
    today: Optional[dt.date] = None,
    *,
    log_path: Optional[str] = None,
    ohlcv_db: Optional[str] = None,
    interim: bool = False,
) -> Dict[str, Any]:
    """Compare 5-session band breach rates on flagged vs. unflagged days. Locked until READ_DATE."""
    today = today or dt.date.today()
    if today < READ_DATE and not interim:      # interim: docs/AMENDMENT_SEQUENTIAL_READS_20261216.md
        raise ReadLocked(
            f"News-volume Odds study is locked until {READ_DATE.isoformat()} "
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
        matches = [i for i, d in enumerate(dates) if d == origin]
        if not matches or matches[0] + HORIZON_SESSIONS >= len(df):
            unresolved += 1
            continue
        i0 = matches[0]
        i1 = i0 + HORIZON_SESSIONS
        c0 = float(df["close"].iloc[i0])
        c1 = float(df["close"].iloc[i1])
        if c0 <= 0 or c1 <= 0:
            unresolved += 1
            continue
        ret = math.log(c1 / c0)
        lo80, hi80 = float(r["band80_log"][0]), float(r["band80_log"][1])
        lo95, hi95 = float(r["band95_log"][0]), float(r["band95_log"][1])
        resolved.append({
            "origin": origin,
            "flagged": bool(r["flagged"]),
            "breach80": int(ret < lo80 or ret > hi80),
            "breach95": int(ret < lo95 or ret > hi95),
        })

    fl = [x for x in resolved if x["flagged"]]
    un = [x for x in resolved if not x["flagged"]]
    out: Dict[str, Any] = {
        "registration": REGISTRATION,
        "read_on": today.isoformat(),
        "resolved": len(resolved),
        "unresolved": unresolved,
        "flagged_n": len(fl),
        "unflagged_n": len(un),
        "flagged_breach80": float(np.mean([x["breach80"] for x in fl])) if fl else None,
        "unflagged_breach80": float(np.mean([x["breach80"] for x in un])) if un else None,
        "flagged_breach95": float(np.mean([x["breach95"] for x in fl])) if fl else None,
        "unflagged_breach95": float(np.mean([x["breach95"] for x in un])) if un else None,
    }
    if fl and un:
        dates_s = [x["origin"] for x in resolved]
        fl_arr = np.array([x["flagged"] for x in resolved], dtype=bool)
        d80, lo80, hi80 = _cluster_breach_diff(dates_s, np.array([x["breach80"] for x in resolved], dtype=float), fl_arr)
        d95, lo95, hi95 = _cluster_breach_diff(dates_s, np.array([x["breach95"] for x in resolved], dtype=float), fl_arr)
        out["breach80_diff"] = round(d80, 4)
        out["breach80_ci_95"] = [round(lo80, 4), round(hi80, 4)]
        out["breach95_diff"] = round(d95, 4)
        out["breach95_ci_95"] = [round(lo95, 4), round(hi95, 4)]
        out["passed"] = bool(lo80 > 0 and len(fl) >= 30)
    else:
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
    print("Usage: python -m src.odds.news_volume_forward [counts|record|read]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
