"""Primary-Source Official US Policy & Regulatory Feed (`src/alpha/policy_feed.py`).

100% free, keyless US Federal Register JSON API (`federalregister.gov/api/v1/documents.json`):
  - Presidential Executive Orders & Proclamations
  - Commerce / BIS export controls & USTR tariff notices
  - SEC & CFTC crypto/market structure rulemaking
  - Treasury & Energy policy actions

Tracks exact `publication_date`, `comments_close_on`, and `effective_on` dates so the
Catalyst Thesis Engine can size option horizons (60-90+ DTE) past real statutory deadlines.
Offline-safe on render via `data/policy_feed.json`; refreshed explicitly or by nightly capture.
Evidence label: CONTEXT / UNCHECKED.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.alpha.macro_plumbing import classify_policy_theme
from src.paths import repo_path

DEFAULT_POLICY_CACHE = "data/policy_feed.json"
FED_REGISTER_URL = "https://www.federalregister.gov/api/v1/documents.json"

MARKET_AGENCIES: Tuple[str, ...] = (
    "executive-office-of-the-president",
    "securities-and-exchange-commission",
    "commodity-futures-trading-commission",
    "bureau-of-industry-and-security",
    "trade-representative-office-of-united-states",
    "treasury-department",
    "energy-department",
    "federal-reserve-system",
)

POLICY_KEYWORDS: Tuple[str, ...] = (
    "tariff", "export control", "semiconductor", "china", "sanction", "crypto", "digital asset",
    "bitcoin", "stablecoin", "exchange-traded", "etf", "oil", "crude", "energy", "lng",
    "interest rate", "capital requirement", "bank", "tax", "trade", "customs", "duty",
    "artificial intelligence", "defense", "pharmaceutical", "drug pricing", "opec",
)


@dataclass(frozen=True)
class PolicyDocument:
    document_number: str
    title: str
    doc_type: str
    agency: str
    theme: str
    publication_date: str
    effective_on: Optional[str] = None
    comments_close_on: Optional[str] = None
    days_to_milestone: Optional[int] = None
    milestone_label: str = ""
    abstract: str = ""
    html_url: str = ""
    source: str = "US Federal Register"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PolicyFeedSnapshot:
    updated_at: str = ""
    documents: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "PolicyFeedSnapshot":
        return cls(
            updated_at=str(raw.get("updated_at") or ""),
            documents=list(raw.get("documents") or []),
            errors=list(raw.get("errors") or []),
        )


def _fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "options-desk-policy/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def build_federal_register_url(*, lookback_days: int = 21, per_page: int = 40, today: Optional[dt.date] = None) -> str:
    ref = today or dt.date.today()
    since = (ref - dt.timedelta(days=max(1, int(lookback_days)))).isoformat()
    params: List[Tuple[str, str]] = [
        ("per_page", str(per_page)),
        ("order", "newest"),
        ("conditions[publication_date][gte]", since),
    ]
    for ag in MARKET_AGENCIES:
        params.append(("conditions[agencies][]", ag))
    for fl in (
        "document_number", "title", "type", "abstract", "publication_date",
        "effective_on", "comments_close_on", "html_url", "agencies",
    ):
        params.append(("fields[]", fl))
    return f"{FED_REGISTER_URL}?{urllib.parse.urlencode(params)}"


def parse_federal_register_documents(
    payload: Mapping[str, Any],
    *,
    today: Optional[dt.date] = None,
    limit: int = 12,
) -> List[PolicyDocument]:
    """Filter raw Federal Register JSON response to market-relevant policy/regulatory documents."""
    ref = today or dt.date.today()
    results = payload.get("results") if isinstance(payload, Mapping) else None
    if not isinstance(results, Sequence):
        return []

    out: List[PolicyDocument] = []
    seen: set[str] = set()
    for row in results:
        if not isinstance(row, Mapping):
            continue
        doc_num = str(row.get("document_number") or "").strip()
        title = str(row.get("title") or "").strip()
        abstract = str(row.get("abstract") or "").strip()
        if not doc_num or not title or doc_num in seen:
            continue
        haystack = f" {title.lower()} {abstract.lower()} "
        doc_type = str(row.get("type") or "").strip()
        is_presidential = "presidential" in doc_type.lower() or "executive order" in haystack
        if not is_presidential and not any(kw in haystack for kw in POLICY_KEYWORDS):
            continue
        seen.add(doc_num)

        agencies = row.get("agencies")
        agency_name = "US Federal Government"
        if isinstance(agencies, list) and agencies:
            first_ag = agencies[0]
            if isinstance(first_ag, Mapping) and first_ag.get("name"):
                agency_name = str(first_ag["name"]).strip()

        pub_date = str(row.get("publication_date") or "")[:10]
        eff_on = str(row.get("effective_on") or "")[:10] or None
        comm_on = str(row.get("comments_close_on") or "")[:10] or None

        days_to: Optional[int] = None
        milestone_lbl = ""
        for lbl, d_str in (("Effective", eff_on), ("Comments close", comm_on)):
            if d_str and len(d_str) == 10:
                try:
                    delta = (dt.date.fromisoformat(d_str) - ref).days
                    if -3 <= delta <= 180:
                        days_to = delta
                        milestone_lbl = f"{lbl} {d_str}"
                        break
                except ValueError:
                    pass

        theme = classify_policy_theme(f"{title} {abstract[:200]}")
        if theme == "macro_other" and ("securities and exchange" in agency_name.lower() or "commodity futures" in agency_name.lower()):
            theme = "crypto_policy" if ("crypto" in haystack or "digital" in haystack or "bitcoin" in haystack) else "fiscal_policy"
        elif theme == "macro_other" and "industry and security" in agency_name.lower():
            theme = "trade_tariffs"

        out.append(
            PolicyDocument(
                document_number=doc_num,
                title=title[:140],
                doc_type=doc_type or "Notice",
                agency=agency_name[:60],
                theme=theme,
                publication_date=pub_date,
                effective_on=eff_on,
                comments_close_on=comm_on,
                days_to_milestone=days_to,
                milestone_label=milestone_lbl,
                abstract=abstract[:260],
                html_url=str(row.get("html_url") or ""),
            )
        )

    out.sort(
        key=lambda d: (
            0 if (d.days_to_milestone is not None and 0 <= d.days_to_milestone <= 60) else 1,
            d.days_to_milestone if d.days_to_milestone is not None else 999,
            d.publication_date,
        )
    )
    return out[:limit]


def load_policy_feed(cache_path: str = DEFAULT_POLICY_CACHE) -> PolicyFeedSnapshot:
    """Instant offline read of cached Federal Register policy notices."""
    full = Path(repo_path(cache_path))
    if not full.is_file():
        return PolicyFeedSnapshot()
    try:
        raw = json.loads(full.read_text(encoding="utf-8"))
        return PolicyFeedSnapshot.from_dict(raw) if isinstance(raw, Mapping) else PolicyFeedSnapshot()
    except (OSError, ValueError):
        return PolicyFeedSnapshot()


def refresh_policy_feed(
    *,
    cache_path: str = DEFAULT_POLICY_CACHE,
    fetcher: Optional[Callable[[str], str]] = None,
    lookback_days: int = 21,
    today: Optional[dt.date] = None,
) -> PolicyFeedSnapshot:
    """Fetch fresh Federal Register policy/regulatory filings and write atomically to cache."""
    prior = load_policy_feed(cache_path=cache_path)
    get = fetcher or _fetch_text
    snap = PolicyFeedSnapshot(updated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    try:
        url = build_federal_register_url(lookback_days=lookback_days, today=today)
        raw = json.loads(get(url))
        docs = parse_federal_register_documents(raw, today=today)
        snap.documents = [d.to_dict() for d in docs]
    except Exception as exc:
        snap.errors.append(f"federal_register: {exc}")
        if prior.documents:
            snap.documents = list(prior.documents)

    full = Path(repo_path(cache_path))
    full.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(full) + ".tmp")
    tmp.write_text(json.dumps(snap.to_dict(), indent=2), encoding="utf-8")
    os.replace(tmp, full)
    return snap


__all__ = [
    "DEFAULT_POLICY_CACHE",
    "PolicyDocument",
    "PolicyFeedSnapshot",
    "build_federal_register_url",
    "load_policy_feed",
    "parse_federal_register_documents",
    "refresh_policy_feed",
]
