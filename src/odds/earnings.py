"""Earnings reaction sessions from SEC 8-K item 2.02 filings (registered in the equity odds check).

A company files an 8-K with item 2.02 ("Results of Operations") when it reports. Its acceptance time says whether
the report came out before the close (the market reacts that session) or after it (the next session). Uses the
repo's polite EDGAR client (`src.insider.edgar`), which identifies itself with the operator's own contact setting.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
CUTOFF_HOUR = 16
FIRST_YEAR = 2013
Fetch = Callable[[str], Any]


def _edgar_json(url: str) -> Any:
    from src.insider import edgar

    return edgar._get(url).json()


def filings_202(cik: int, *, fetch: Fetch = _edgar_json, first_year: int = FIRST_YEAR) -> List[str]:
    """Acceptance times (ISO, UTC) of 8-K filings carrying item 2.02, newest pages first until `first_year`."""
    base = "https://data.sec.gov/submissions/"
    root = fetch(f"{base}CIK{int(cik):010d}.json")
    pages = [root["filings"]["recent"]] + [fetch(base + f["name"]) for f in root["filings"].get("files", [])
                                           if str(f.get("filingTo", "9999"))[:4] >= str(first_year)]
    out: List[str] = []
    for p in pages:
        for form, items, acc in zip(p.get("form", []), p.get("items", []), p.get("acceptanceDateTime", [])):
            if form == "8-K" and "2.02" in str(items) and str(acc)[:4] >= str(first_year):
                out.append(str(acc))
    return sorted(set(out))


def reaction_date(accepted_utc: str) -> dt.date:
    """The calendar date the market reacts from: the filing's New York date if before 16:00, else the day after.
    The caller moves a non-session date to the next session."""
    t = dt.datetime.fromisoformat(accepted_utc.replace("Z", "+00:00")).astimezone(NY)
    return t.date() if t.hour < CUTOFF_HOUR else t.date() + dt.timedelta(days=1)


def reaction_indices(session_dates: Sequence[str], accepted: Sequence[str]) -> List[int]:
    """Indices into `session_dates` (ISO, ascending) of the reaction sessions: the first session on or after each
    reaction date."""
    import bisect

    out = []
    for a in accepted:
        i = bisect.bisect_left(list(session_dates), reaction_date(a).isoformat())
        if i < len(session_dates):
            out.append(i)
    return sorted(set(out))


def load_or_fetch(tickers: Sequence[str], path: str, *, cik_for: Optional[Callable[[str], Optional[int]]] = None,
                  fetch: Fetch = _edgar_json, max_age_days: Optional[float] = None) -> Dict[str, List[str]]:
    """Acceptance times per ticker, saved to `path`. A saved file is reused (when younger than `max_age_days`)."""
    p = Path(path)
    have: Dict[str, Any] = {}
    if p.exists():
        have = json.loads(p.read_text(encoding="utf-8"))
        age_days = (time.time() - float(have.get("_fetched", 0))) / 86_400
        if max_age_days is not None and age_days > max_age_days:
            have = {}
    if cik_for is None:
        from src.insider.edgar import cik_for as _cik

        cik_for = _cik
    changed = False
    for t in tickers:
        if t in have:
            continue
        cik = cik_for(t)
        have[t] = [] if cik is None else filings_202(int(cik), fetch=fetch)
        changed = True
    if changed:
        have.setdefault("_fetched", time.time())
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(have, indent=0), encoding="utf-8")
    return {t: list(have.get(t, [])) for t in tickers}


__all__ = ["CUTOFF_HOUR", "filings_202", "load_or_fetch", "reaction_date", "reaction_indices"]
