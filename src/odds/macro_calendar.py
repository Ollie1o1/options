"""Historical & forward macro release calendar (FOMC, CPI, NFP, PCE) and market-structure dates.

Primary macro events (FOMC, CPI, NFP):
- Historical release dates (1994-2026): fetched once from official sources —
  Federal Reserve historical FOMC schedules (`federalreserve.gov`) and FRED's official
  release-dates archive (`api.stlouisfed.org/fred/release/dates`, release_id 10 = CPI,
  50 = Employment Situation / NFP, 54 = Personal Income and Outlays / PCE) — and persisted
  to `data/calendars/macro_releases.json` for deterministic offline replay and tests.
- Forward dates (2026-2027): merged with verified schedules from `src/macro_analyzer.py`.

Deterministic market-structure dates (no network needed):
- Monthly equity OpEx & Quad Witching (3rd Friday of each month).
- VIX options expiry (Wednesday 30 calendar days before next month's 3rd Friday).
- Deribit monthly & quarterly crypto options expiries (last Friday of each month, 08:00 UTC).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from src.macro_analyzer import _DEFAULT_EVENTS
from src.paths import load_project_env, repo_path

CALENDAR_FILE = "data/calendars/macro_releases.json"
PRIMARY_KINDS: Tuple[str, ...] = ("FOMC", "CPI", "NFP")
FRED_RELEASE_IDS: Dict[str, int] = {
    "CPI": 10,   # Consumer Price Index
    "NFP": 50,   # Employment Situation
    "PCE": 54,   # Personal Income and Outlays
}
FRED_RELEASE_DATES_URL = (
    "https://api.stlouisfed.org/fred/release/dates"
    "?release_id={rid}&api_key={key}&file_type=json&include_release_dates_with_no_data=true"
    "&realtime_start=1993-01-01&limit=10000"
)
FED_HIST_URL = "https://www.federalreserve.gov/monetarypolicy/fomchistorical{year}.htm"
FED_CURR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
TIMEOUT_S = 15

TextFetcher = Callable[[str], str]


@dataclass(frozen=True)
class CalendarEvent:
    date: str          # YYYY-MM-DD
    kind: str          # FOMC, CPI, NFP, PCE, OPEX, QUAD_WITCH, VIX_EXP, DERIBIT_MONTHLY, DERIBIT_QUARTERLY
    label: str
    category: str      # "macro" | "structure"

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def _default_get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "options-desk-calendar/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.read().decode("utf-8", errors="replace")


# ── Deterministic market-structure dates ─────────────────────────────────

def third_friday(year: int, month: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (4 - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 14)


def last_friday(year: int, month: int) -> dt.date:
    next_m = dt.date(year + (month // 12), (month % 12) + 1, 1)
    last_day = next_m - dt.timedelta(days=1)
    return last_day - dt.timedelta(days=(last_day.weekday() - 4) % 7)


def structure_events_between(
    start: dt.date,
    end: dt.date,
    *,
    asset_class: str = "equity",
) -> List[CalendarEvent]:
    """Deterministic OpEx / VIX-expiry (equity) or Deribit expiry (crypto) dates in (start, end]."""
    out: List[CalendarEvent] = []
    if end <= start:
        return out
    y, m = start.year, start.month
    # Scan one month past end to cover VIX expiry looking ahead to next month's 3rd Friday.
    end_limit = dt.date(end.year + (end.month // 12), (end.month % 12) + 1, 1)
    while dt.date(y, m, 1) <= end_limit:
        if asset_class == "crypto":
            lf = last_friday(y, m)
            if start < lf <= end:
                qtr = m in (3, 6, 9, 12)
                out.append(CalendarEvent(
                    date=lf.isoformat(),
                    kind="DERIBIT_QUARTERLY" if qtr else "DERIBIT_MONTHLY",
                    label="Deribit quarterly expiry (08:00 UTC)" if qtr else "Deribit monthly expiry (08:00 UTC)",
                    category="structure",
                ))
        else:
            tf = third_friday(y, m)
            if start < tf <= end:
                qtr = m in (3, 6, 9, 12)
                out.append(CalendarEvent(
                    date=tf.isoformat(),
                    kind="QUAD_WITCH" if qtr else "OPEX",
                    label="Quad witching OpEx" if qtr else "Monthly options expiry (OpEx)",
                    category="structure",
                ))
            vix_exp = tf - dt.timedelta(days=30)
            if start < vix_exp <= end:
                out.append(CalendarEvent(
                    date=vix_exp.isoformat(),
                    kind="VIX_EXP",
                    label="VIX options/futures expiry",
                    category="structure",
                ))
        y, m = y + (m // 12), (m % 12) + 1
    return sorted(out, key=lambda e: (e.date, e.kind))


# ── Official Federal Reserve & FRED parsers ──────────────────────────────

_MONTH_NUM: Dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

# Matches historical Fed pages ("January 31-February 1 Meeting - 1995", "March 22 Meeting - 1994",
# "May 16, 2000", "January 27-28, 2015", etc.)
_FED_MEETING_HDR_RE = re.compile(
    r"(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+(\d{1,2})(?:\s*[-–]\s*(?:(January|February|March|April|May|June|July|August|September|October|November|December)\s+)?(\d{1,2}))?"
    r"\s+Meeting\s*[-–]\s*(\d{4})",
    flags=re.IGNORECASE,
)


def parse_fed_historical_html(html: str, expected_year: int) -> List[str]:
    """Extract scheduled FOMC decision dates (final day of each meeting) from a Fed historical page."""
    dates: Set[str] = set()
    # Clean HTML entities and tags so spacing is predictable.
    clean = re.sub(r"&ndash;|&mdash;|&#8211;|&#8212;", "-", html)
    clean = re.sub(r"<[^>]+>", " ", clean)
    clean = re.sub(r"\s+", " ", clean)
    for m in _FED_MEETING_HDR_RE.finditer(clean):
        m1, d1, m2, d2, yr_s = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        yr = int(yr_s)
        if yr != expected_year:
            continue
        month_end = _MONTH_NUM[(m2 or m1).lower()]
        day_end = int(d2 or d1)
        try:
            dates.add(dt.date(yr, month_end, day_end).isoformat())
        except ValueError:
            continue
    return sorted(dates)


def parse_fed_calendars_html(html: str) -> List[str]:
    """Extract FOMC decision dates from the current multi-year `fomccalendars.htm` page."""
    dates: Set[str] = set()
    clean = re.sub(r"&ndash;|&mdash;|&#8211;|&#8212;", "-", html)
    # Split by year panels ("2024 FOMC Meetings", "2025 FOMC Meetings", etc.)
    sections = re.split(r"(\b20\d{2}\s+FOMC\s+Meetings\b)", clean)
    for idx in range(1, len(sections) - 1, 2):
        yr_m = re.search(r"20\d{2}", sections[idx])
        if not yr_m:
            continue
        yr = int(yr_m.group(0))
        body = sections[idx + 1]
        # Each meeting row has fomc-meeting__month and fomc-meeting__date divs.
        row_re = re.compile(
            r'fomc-meeting__month[^>]*>\s*<strong[^>]*>([^<]+)</strong>.*?'
            r'fomc-meeting__date[^>]*>([^<]+)<',
            flags=re.IGNORECASE | re.DOTALL,
        )
        for rm in row_re.finditer(body):
            m_txt = rm.group(1).strip()
            d_txt = rm.group(2).strip()
            if "unscheduled" in d_txt.lower() or "cancelled" in d_txt.lower():
                continue
            # Month may be "Jan/Feb" or "April" or "Oct/Nov".
            m_parts = [p.strip() for p in re.split(r"[/\-]", m_txt) if p.strip()]
            d_nums = re.findall(r"\d{1,2}", d_txt)
            if not m_parts or not d_nums:
                continue
            end_m_key = m_parts[-1].lower().rstrip(".")
            end_m = _MONTH_NUM.get(end_m_key)
            if not end_m:
                continue
            end_d = int(d_nums[-1])
            try:
                dates.add(dt.date(yr, end_m, end_d).isoformat())
            except ValueError:
                continue
    return sorted(dates)


def parse_fred_release_dates(raw_json: str, *, min_year: int = 1994) -> List[str]:
    """Parse FRED `release/dates` JSON response into sorted YYYY-MM-DD strings."""
    payload = json.loads(raw_json)
    dates: Set[str] = set()
    for row in payload.get("release_dates", []):
        d = str(row.get("date") or "")[:10]
        if len(d) == 10 and int(d[:4]) >= min_year:
            try:
                dt.date.fromisoformat(d)
                dates.add(d)
            except ValueError:
                continue
    return sorted(dates)


def refresh_calendar(
    *,
    output_path: Optional[str] = None,
    get_text: Optional[TextFetcher] = None,
    fred_api_key: Optional[str] = None,
    start_year: int = 1994,
    fed_hist_end_year: int = 2020,
) -> Dict[str, Any]:
    """Fetch official FOMC + FRED CPI/NFP/PCE historical release dates and save versioned JSON."""
    load_project_env()
    getter = get_text or _default_get_text
    key = fred_api_key if fred_api_key is not None else os.environ.get("FRED_API_KEY", "").strip()

    fomc_dates: Set[str] = set()
    fed_errors: List[str] = []
    for yr in range(start_year, fed_hist_end_year + 1):
        try:
            html = getter(FED_HIST_URL.format(year=yr))
            fomc_dates.update(parse_fed_historical_html(html, yr))
        except Exception as exc:  # noqa: BLE001
            fed_errors.append(f"{yr}:{type(exc).__name__}")
    try:
        curr_html = getter(FED_CURR_URL)
        fomc_dates.update(parse_fed_calendars_html(curr_html))
    except Exception as exc:  # noqa: BLE001
        fed_errors.append(f"current:{type(exc).__name__}")

    series_dates: Dict[str, Set[str]] = {"FOMC": fomc_dates, "CPI": set(), "NFP": set(), "PCE": set()}
    fred_errors: List[str] = []
    if key:
        for name, rid in FRED_RELEASE_IDS.items():
            try:
                raw = getter(FRED_RELEASE_DATES_URL.format(rid=rid, key=urllib.parse.quote(key)))
                series_dates[name].update(parse_fred_release_dates(raw, min_year=start_year))
            except Exception as exc:  # noqa: BLE001
                fred_errors.append(f"{name}:{type(exc).__name__}")
    else:
        fred_errors.append("missing_FRED_API_KEY")

    # Merge fallback forward dates from src/macro_analyzer.py only for years absent from official feeds.
    official_years = {k: {x[:4] for x in v} for k, v in series_dates.items()}
    for ev in _DEFAULT_EVENTS:
        kind = str(ev.get("name") or "").upper()
        d = str(ev.get("date") or "")[:10]
        if kind in series_dates and len(d) == 10 and d[:4] not in official_years[kind]:
            series_dates[kind].add(d)

    events_sorted: Dict[str, List[str]] = {k: sorted(v) for k, v in series_dates.items()}
    payload: Dict[str, Any] = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "sources": {
            "FOMC": "federalreserve.gov fomchistoricalYYYY.htm + fomccalendars.htm + macro_analyzer.py",
            "CPI": "FRED release/dates release_id=10 + macro_analyzer.py",
            "NFP": "FRED release/dates release_id=50 + macro_analyzer.py",
            "PCE": "FRED release/dates release_id=54",
        },
        "events": events_sorted,
        "errors": {"fed": fed_errors, "fred": fred_errors},
    }
    out = Path(output_path or repo_path(CALENDAR_FILE))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "path": str(out),
        "counts": {k: len(v) for k, v in events_sorted.items()},
        "ranges": {
            k: ([v[0], v[-1]] if v else [None, None])
            for k, v in events_sorted.items()
        },
        "errors": payload["errors"],
    }


# ── Offline lookup API ───────────────────────────────────────────────────

def load_calendar(path: Optional[str] = None) -> Dict[str, List[str]]:
    """Load macro release dates from disk, falling back to verified `_DEFAULT_EVENTS` if missing."""
    p = Path(path or repo_path(CALENDAR_FILE))
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            ev = data.get("events")
            if isinstance(ev, dict):
                return {str(k).upper(): [str(d)[:10] for d in v] for k, v in ev.items() if isinstance(v, list)}
        except (OSError, ValueError):
            pass
    fallback: Dict[str, List[str]] = {"FOMC": [], "CPI": [], "NFP": [], "PCE": []}
    for row in _DEFAULT_EVENTS:
        k = str(row.get("name") or "").upper()
        if k in fallback:
            fallback[k].append(str(row["date"])[:10])
    return {k: sorted(set(v)) for k, v in fallback.items()}


def macro_dates_by_kind(
    kinds: Sequence[str] = PRIMARY_KINDS,
    *,
    calendar_path: Optional[str] = None,
) -> Dict[str, Set[str]]:
    cal = load_calendar(calendar_path)
    return {k.upper(): set(cal.get(k.upper(), ())) for k in kinds}


def macro_dates_set(
    kinds: Sequence[str] = PRIMARY_KINDS,
    *,
    calendar_path: Optional[str] = None,
) -> Set[str]:
    by_k = macro_dates_by_kind(kinds, calendar_path=calendar_path)
    out: Set[str] = set()
    for s in by_k.values():
        out.update(s)
    return out


def events_in_window(
    start: dt.date,
    end: dt.date,
    *,
    asset_class: str = "equity",
    include_pce: bool = True,
    include_structure: bool = True,
    calendar_path: Optional[str] = None,
) -> List[CalendarEvent]:
    """All scheduled macro and market-structure events strictly in (start, end]."""
    if end <= start:
        return []
    cal = load_calendar(calendar_path)
    kinds = ("FOMC", "CPI", "NFP", "PCE") if include_pce else PRIMARY_KINDS
    labels = {
        "FOMC": "FOMC rate decision",
        "CPI": "US CPI inflation release",
        "NFP": "US jobs report (NFP)",
        "PCE": "US PCE inflation release",
    }
    s_iso, e_iso = start.isoformat(), end.isoformat()
    out: List[CalendarEvent] = []
    for k in kinds:
        for d in cal.get(k, ()):
            if s_iso < d <= e_iso:
                out.append(CalendarEvent(date=d, kind=k, label=labels[k], category="macro"))
    if include_structure:
        out.extend(structure_events_between(start, end, asset_class=asset_class))
    return sorted(out, key=lambda e: (e.date, 0 if e.category == "macro" else 1, e.kind))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--refresh" in args:
        print(json.dumps(refresh_calendar(), indent=2))
        return 0
    cal = load_calendar()
    print(json.dumps({k: {"count": len(v), "first": v[0] if v else None, "last": v[-1] if v else None} for k, v in cal.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
