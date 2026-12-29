"""Congressional STOCK Act Cluster Overlay (`data/congress.db`).

Strict hygiene rule: individual politician disclosures are lagged 30-45 days and noisy, so
single-member trades are stored for auditability but NEVER surfaced as signals. Only clusters
of >= 2 distinct members buying the same ticker within 45 days emit a `CONGRESS_CLUSTER`
WATCHLIST signal (paired with committee/policy theme tags).
Zero-network on read.
"""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.paths import repo_path

DEFAULT_CONGRESS_DB = "data/congress.db"
CLUSTER_MIN_MEMBERS = 2

_SCHEMA = """
CREATE TABLE IF NOT EXISTS congress_trades (
    trade_id TEXT PRIMARY KEY,
    ticker TEXT NOT NULL,
    member_name TEXT NOT NULL,
    chamber TEXT NOT NULL,
    committee TEXT NOT NULL DEFAULT '',
    tx_type TEXT NOT NULL,         -- 'PURCHASE' | 'SALE'
    tx_date TEXT NOT NULL,
    disclosure_date TEXT NOT NULL,
    amount_low_usd REAL NOT NULL DEFAULT 0,
    amount_high_usd REAL NOT NULL DEFAULT 0,
    source TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_congress_tk_dt ON congress_trades (ticker, disclosure_date DESC);
"""


@dataclass(frozen=True)
class CongressCluster:
    ticker: str
    member_count: int
    members: Tuple[str, ...]
    committees: Tuple[str, ...]
    latest_disclosure_date: str
    latest_tx_date: str
    est_min_usd: float
    signal_label: str = "CONGRESS_CLUSTER"
    evidence_label: str = "WATCHLIST"
    source: str = "STOCK Act PTR"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["members"] = list(self.members)
        d["committees"] = list(self.committees)
        return d


def ensure_congress_db(db_path: str = DEFAULT_CONGRESS_DB) -> str:
    full = repo_path(db_path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with closing(sqlite3.connect(full)) as con:
        con.executescript(_SCHEMA)
        con.commit()
    return full


def save_congress_trades(rows: Sequence[Dict[str, Any]], db_path: str = DEFAULT_CONGRESS_DB) -> int:
    full = ensure_congress_db(db_path)
    if not rows:
        return 0
    clean = []
    for r in rows:
        tk = str(r.get("ticker") or "").upper().strip()
        member = str(r.get("member_name") or "").strip()
        tx_date = str(r.get("tx_date") or "")[:10]
        disc_date = str(r.get("disclosure_date") or tx_date)[:10]
        tx_type = str(r.get("tx_type") or "").upper().strip()
        if not tk or not member or not disc_date or tx_type not in ("PURCHASE", "SALE"):
            continue
        tid = str(r.get("trade_id") or f"{tk}:{member}:{tx_type}:{tx_date}:{disc_date}")
        clean.append((
            tid, tk, member, str(r.get("chamber") or ""), str(r.get("committee") or ""),
            tx_type, tx_date, disc_date,
            float(r.get("amount_low_usd") or 0.0), float(r.get("amount_high_usd") or 0.0),
            str(r.get("source") or "STOCK Act PTR"),
        ))
    if not clean:
        return 0
    with closing(sqlite3.connect(full)) as con:
        con.executemany(
            "INSERT OR REPLACE INTO congress_trades "
            "(trade_id, ticker, member_name, chamber, committee, tx_type, tx_date, disclosure_date, "
            " amount_low_usd, amount_high_usd, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            clean,
        )
        con.commit()
    return len(clean)


def scan_congress_clusters(
    *,
    db_path: str = DEFAULT_CONGRESS_DB,
    window_days: int = 45,
    min_members: int = CLUSTER_MIN_MEMBERS,
    ticker: Optional[str] = None,
    today: Optional[dt.date] = None,
) -> List[CongressCluster]:
    """Return tickers with >= `min_members` distinct politicians buying within `window_days`."""
    full = repo_path(db_path)
    if not os.path.exists(full):
        return []
    ref = today or dt.date.today()
    cutoff = (ref - dt.timedelta(days=max(1, int(window_days)))).isoformat()
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            con.row_factory = sqlite3.Row
            if ticker:
                rows = con.execute(
                    "SELECT * FROM congress_trades WHERE ticker = ? AND tx_type = 'PURCHASE' AND disclosure_date >= ?",
                    (ticker.upper().strip(), cutoff),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM congress_trades WHERE tx_type = 'PURCHASE' AND disclosure_date >= ?",
                    (cutoff,),
                ).fetchall()
    except sqlite3.Error:
        return []

    grouped: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        tk = str(r["ticker"]).upper()
        slot = grouped.setdefault(tk, {"members": set(), "comms": set(), "disc": "", "tx": "", "min_usd": 0.0})
        slot["members"].add(str(r["member_name"]))
        if r["committee"]:
            slot["comms"].add(str(r["committee"]))
        if str(r["disclosure_date"]) > slot["disc"]:
            slot["disc"] = str(r["disclosure_date"])
        if str(r["tx_date"]) > slot["tx"]:
            slot["tx"] = str(r["tx_date"])
        slot["min_usd"] += float(r["amount_low_usd"] or 0.0)

    out: List[CongressCluster] = []
    for tk, info in grouped.items():
        if len(info["members"]) < min_members:
            continue
        out.append(
            CongressCluster(
                ticker=tk,
                member_count=len(info["members"]),
                members=tuple(sorted(info["members"])),
                committees=tuple(sorted(info["comms"])),
                latest_disclosure_date=info["disc"],
                latest_tx_date=info["tx"],
                est_min_usd=round(float(info["min_usd"]), 0),
            )
        )
    out.sort(key=lambda c: (-c.member_count, -c.est_min_usd, c.ticker))
    return out


__all__ = [
    "CLUSTER_MIN_MEMBERS",
    "CongressCluster",
    "DEFAULT_CONGRESS_DB",
    "ensure_congress_db",
    "save_congress_trades",
    "scan_congress_clusters",
]
