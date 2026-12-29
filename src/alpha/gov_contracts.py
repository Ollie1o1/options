"""Free, keyless US Federal Contract Awards scanner (`api.usaspending.gov` -> `data/gov_contracts.db`).

Tracks large prime federal awards (DoD, NASA, DOE, HHS, etc.) mapped strictly via
`configs/gov_contractor_map.json` (never fuzzy-guessed; unresolved recipients are counted and dropped).
Zero-network on read; refreshes explicitly via `opt alpha contracts --refresh`.
Evidence label: WATCHLIST (untested operational catalyst overlay).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import urllib.request
from contextlib import closing
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.paths import repo_path

DEFAULT_CONTRACTS_DB = "data/gov_contracts.db"
DEFAULT_CONTRACTOR_MAP = "configs/gov_contractor_map.json"
USASPENDING_SEARCH_URL = "https://api.usaspending.gov/api/v2/search/spending_by_award/"
DEFAULT_MIN_AWARD_USD = 25_000_000.0
LARGE_AWARD_USD = 100_000_000.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS gov_contracts (
    award_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    recipient_name TEXT NOT NULL,
    agency TEXT NOT NULL,
    award_amount_usd REAL NOT NULL,
    action_date TEXT NOT NULL,
    description TEXT NOT NULL,
    source TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gov_contracts_tk_dt ON gov_contracts (ticker, action_date DESC);
CREATE INDEX IF NOT EXISTS idx_gov_contracts_amt ON gov_contracts (award_amount_usd DESC);
"""


@dataclass(frozen=True)
class GovContractAward:
    award_id: str
    ticker: str
    recipient_name: str
    agency: str
    award_amount_usd: float
    action_date: str
    description: str
    source: str = "USAspending.gov"
    fetched_at: str = ""
    evidence_label: str = "WATCHLIST"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def ensure_contracts_db(db_path: str = DEFAULT_CONTRACTS_DB) -> str:
    full = repo_path(db_path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with closing(sqlite3.connect(full)) as con:
        con.executescript(_SCHEMA)
        con.commit()
    return full


def load_contractor_map(map_path: str = DEFAULT_CONTRACTOR_MAP) -> Dict[str, List[str]]:
    full = repo_path(map_path)
    if not os.path.exists(full):
        return {}
    try:
        with open(full, encoding="utf-8") as fh:
            raw = json.load(fh)
        c = raw.get("contractors") if isinstance(raw, dict) else {}
        if not isinstance(c, dict):
            return {}
        return {
            str(tk).upper().strip(): [str(p).upper().strip() for p in pats if str(p).strip()]
            for tk, pats in c.items()
            if str(tk).strip() and isinstance(pats, list)
        }
    except (OSError, ValueError):
        return {}


def resolve_contractor_ticker(recipient_name: str, contractor_map: Dict[str, List[str]]) -> Optional[str]:
    """Strictly match recipient legal name against `contractor_map`; returns None if unmapped."""
    rec = (recipient_name or "").upper().strip()
    if not rec:
        return None
    for tk, patterns in contractor_map.items():
        for pat in patterns:
            if pat and pat in rec:
                return tk
    return None


def _post_json(url: str, payload: Dict[str, Any], timeout: int = 30) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "options-desk-contracts/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}


def parse_usaspending_results(
    payload: Dict[str, Any],
    contractor_map: Dict[str, List[str]],
    *,
    fetched_at: Optional[str] = None,
    min_award_usd: float = DEFAULT_MIN_AWARD_USD,
) -> Tuple[List[GovContractAward], int]:
    """Parse USAspending search results into resolved `GovContractAward` rows + unresolved count."""
    now_ts = fetched_at or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = payload.get("results") if isinstance(payload, dict) else []
    if not isinstance(rows, list):
        return [], 0
    out: List[GovContractAward] = []
    unresolved = 0
    seen: set[str] = set()
    for r in rows:
        if not isinstance(r, dict):
            continue
        rec_name = str(r.get("Recipient Name") or "").strip()
        try:
            amt = float(r.get("Award Amount") or 0.0)
        except (TypeError, ValueError):
            continue
        if amt < min_award_usd:
            continue
        tk = resolve_contractor_ticker(rec_name, contractor_map)
        if not tk:
            unresolved += 1
            continue
        aid = str(r.get("Award ID") or r.get("generated_internal_id") or "").strip()
        action_date = str(r.get("Start Date") or r.get("Last Modified Date") or "")[:10]
        if not aid:
            aid = f"{tk}:{action_date}:{int(amt)}"
        if aid in seen or not action_date:
            continue
        seen.add(aid)
        agency = str(r.get("Awarding Agency") or "US Federal").strip()
        desc = str(r.get("Description") or "").strip()[:140]
        out.append(
            GovContractAward(
                award_id=aid,
                ticker=tk,
                recipient_name=rec_name[:80],
                agency=agency[:60],
                award_amount_usd=round(amt, 2),
                action_date=action_date,
                description=desc,
                fetched_at=now_ts,
            )
        )
    return out, unresolved


def save_gov_contracts(awards: Sequence[GovContractAward], db_path: str = DEFAULT_CONTRACTS_DB) -> int:
    if not awards:
        ensure_contracts_db(db_path)
        return 0
    full = ensure_contracts_db(db_path)
    with closing(sqlite3.connect(full)) as con:
        con.executemany(
            "INSERT OR REPLACE INTO gov_contracts "
            "(award_id, ticker, recipient_name, agency, award_amount_usd, action_date, description, source, fetched_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    a.award_id, a.ticker, a.recipient_name, a.agency,
                    a.award_amount_usd, a.action_date, a.description, a.source, a.fetched_at,
                )
                for a in awards
            ],
        )
        con.commit()
    return len(awards)


def refresh_gov_contracts(
    *,
    lookback_days: int = 30,
    min_award_usd: float = DEFAULT_MIN_AWARD_USD,
    db_path: str = DEFAULT_CONTRACTS_DB,
    map_path: str = DEFAULT_CONTRACTOR_MAP,
    poster: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Fetch recent prime federal awards >= `min_award_usd` from USAspending.gov."""
    ref = today or dt.date.today()
    start = (ref - dt.timedelta(days=max(1, int(lookback_days)))).isoformat()
    end = ref.isoformat()
    cmap = load_contractor_map(map_path)
    post = poster or _post_json
    payload = {
        "fields": [
            "Award ID", "Recipient Name", "Start Date", "Award Amount",
            "Awarding Agency", "Description", "generated_internal_id",
        ],
        "filters": {
            "award_type_codes": ["A", "B", "C", "D"],
            "time_period": [{"start_date": start, "end_date": end}],
            "award_amounts": [{"lower_bound": float(min_award_usd)}],
        },
        "page": 1,
        "limit": 100,
        "sort": "Award Amount",
        "order": "desc",
    }
    errors: List[str] = []
    awards: List[GovContractAward] = []
    unresolved = 0
    try:
        resp = post(USASPENDING_SEARCH_URL, payload)
        awards, unresolved = parse_usaspending_results(resp, cmap, min_award_usd=min_award_usd)
    except Exception as exc:
        errors.append(str(exc))
    saved = save_gov_contracts(awards, db_path=db_path)
    return {"saved": saved, "unresolved_count": unresolved, "errors": errors, "awards": [a.to_dict() for a in awards]}


def load_gov_contracts(
    *,
    db_path: str = DEFAULT_CONTRACTS_DB,
    max_age_days: int = 45,
    limit: int = 40,
    today: Optional[dt.date] = None,
) -> List[GovContractAward]:
    full = repo_path(db_path)
    if not os.path.exists(full):
        return []
    ref = today or dt.date.today()
    cutoff = (ref - dt.timedelta(days=max(1, int(max_age_days)))).isoformat()
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            con.row_factory = sqlite3.Row
            rows = con.execute(
                "SELECT * FROM gov_contracts WHERE action_date >= ? "
                "ORDER BY award_amount_usd DESC, action_date DESC LIMIT ?",
                (cutoff, int(limit)),
            ).fetchall()
        return [
            GovContractAward(
                award_id=str(r["award_id"]),
                ticker=str(r["ticker"]).upper(),
                recipient_name=str(r["recipient_name"]),
                agency=str(r["agency"]),
                award_amount_usd=float(r["award_amount_usd"]),
                action_date=str(r["action_date"]),
                description=str(r["description"]),
                source=str(r["source"]),
                fetched_at=str(r["fetched_at"]),
            )
            for r in rows
        ]
    except sqlite3.Error:
        return []


def load_ticker_gov_contracts(
    ticker: str,
    *,
    db_path: str = DEFAULT_CONTRACTS_DB,
    max_age_days: int = 45,
    today: Optional[dt.date] = None,
) -> List[GovContractAward]:
    sym = ticker.upper().strip()
    if not sym:
        return []
    return [a for a in load_gov_contracts(db_path=db_path, max_age_days=max_age_days, limit=200, today=today) if a.ticker == sym]


__all__ = [
    "DEFAULT_CONTRACTOR_MAP",
    "DEFAULT_CONTRACTS_DB",
    "GovContractAward",
    "LARGE_AWARD_USD",
    "ensure_contracts_db",
    "load_contractor_map",
    "load_gov_contracts",
    "load_ticker_gov_contracts",
    "parse_usaspending_results",
    "refresh_gov_contracts",
    "resolve_contractor_ticker",
    "save_gov_contracts",
]
