"""Curated SEC 13F-HR Institutional Crowding & Low-Turnover Superinvestor Tracker (`data/inst_13f.db`).

Two deliberate uses that survive the 45-day 13F reporting lag:
  1. `CROWDED_HF_RISK`: >= 4 multi-manager/HF pods holding the same equity -> deleveraging tail-risk warning.
  2. `SUPERINVESTOR_DISCOUNT`: low-turnover fundamental fund holds/initiated the stock AND current spot is
     at or below the quarter's average price (so you are not paying a stale 45d markup).

100% free SEC EDGAR XML parser (DTD/XXE hardened). Zero-network on read.
Evidence label: WATCHLIST (descriptive positioning context).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sqlite3
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.paths import repo_path

DEFAULT_13F_DB = "data/inst_13f.db"
DEFAULT_13F_FUNDS = "configs/inst_13f_funds.json"
CROWDING_MIN_FUNDS = 4

_SCHEMA = """
CREATE TABLE IF NOT EXISTS inst_13f_holdings (
    cik INTEGER NOT NULL,
    fund_name TEXT NOT NULL,
    bucket TEXT NOT NULL,         -- 'crowding' | 'superinvestor'
    period_end TEXT NOT NULL,
    filed_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    issuer TEXT NOT NULL,
    cusip TEXT NOT NULL,
    value_usd REAL NOT NULL,
    shares REAL NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (cik, period_end, cusip)
);
CREATE INDEX IF NOT EXISTS idx_13f_ticker_bucket ON inst_13f_holdings (ticker, bucket, period_end DESC);
"""


@dataclass(frozen=True)
class Inst13FSignal:
    ticker: str
    signal_label: str              # "CROWDED_HF_RISK" | "SUPERINVESTOR_DISCOUNT" | "SUPERINVESTOR_HOLD"
    crowding_count: int
    superinvestor_count: int
    superinvestors: Tuple[str, ...]
    latest_period_end: str
    latest_filed_date: str
    est_entry_price: Optional[float]
    current_spot: Optional[float]
    discount_pct: Optional[float]
    evidence_label: str = "WATCHLIST"
    source: str = "SEC EDGAR 13F-HR"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["superinvestors"] = list(self.superinvestors)
        return d


def ensure_13f_db(db_path: str = DEFAULT_13F_DB) -> str:
    full = repo_path(db_path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with closing(sqlite3.connect(full)) as con:
        con.executescript(_SCHEMA)
        con.commit()
    return full


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _child_text(node: ET.Element, name: str) -> str:
    target = name.lower()
    for el in node.iter():
        if _strip_ns(el.tag).lower() == target and el.text:
            return el.text.strip()
    return ""


def parse_13f_infotable(xml_text: str) -> List[Dict[str, Any]]:
    """Parse SEC 13F-HR informationTable XML into equity-only holdings (excludes Put/Call option lines).

    Hardened against DTD/XXE. Never raises; malformed XML returns [].
    """
    if not xml_text or "<!DOCTYPE" in xml_text or "<!ENTITY" in xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except (ET.ParseError, ValueError, TypeError):
        return []

    by_cusip: Dict[str, Dict[str, Any]] = {}
    for el in root.iter():
        if _strip_ns(el.tag).lower() != "infotable":
            continue
        put_call = _child_text(el, "putCall").upper()
        if put_call in ("PUT", "CALL"):
            continue
        cusip = _child_text(el, "cusip").upper()
        issuer = _child_text(el, "nameOfIssuer")
        if not cusip or not issuer:
            continue
        try:
            # Post-2023 SEC 13F values are reported in whole USD (older filings were in $1000s;
            # callers comparing price use shares & OHLCV or value/shares ratio cleanly).
            val = float(_child_text(el, "value") or 0.0)
            sh = float(_child_text(el, "sshPrnamt") or 0.0)
        except ValueError:
            continue
        if sh <= 0 or val <= 0:
            continue
        cur = by_cusip.get(cusip)
        if cur is None:
            by_cusip[cusip] = {"issuer": issuer, "cusip": cusip, "value_usd": val, "shares": sh}
        else:
            cur["value_usd"] += val
            cur["shares"] += sh
    return list(by_cusip.values())


def _norm_company(name: str) -> str:
    s = re.sub(r"[^A-Z0-9 ]+", " ", (name or "").upper())
    s = re.sub(r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|LTD|LIMITED|PLC|NV|SA|CLASS [A-Z]|CL [A-Z]|COM|NEW|HOLDINGS|GROUP)\b", " ", s)
    return " ".join(s.split())


def resolve_issuer_ticker(issuer: str, name_to_ticker: Dict[str, str]) -> Optional[str]:
    norm = _norm_company(issuer)
    if not norm:
        return None
    return name_to_ticker.get(norm)


def save_13f_holdings(
    *,
    cik: int,
    fund_name: str,
    bucket: str,
    period_end: str,
    filed_date: str,
    rows: Sequence[Dict[str, Any]],
    db_path: str = DEFAULT_13F_DB,
) -> int:
    full = ensure_13f_db(db_path)
    now_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    to_save = [r for r in rows if r.get("ticker")]
    if not to_save:
        return 0
    with closing(sqlite3.connect(full)) as con:
        con.executemany(
            "INSERT OR REPLACE INTO inst_13f_holdings "
            "(cik, fund_name, bucket, period_end, filed_date, ticker, issuer, cusip, value_usd, shares, fetched_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    int(cik), fund_name, bucket, period_end[:10], filed_date[:10],
                    str(r["ticker"]).upper(), str(r["issuer"])[:80], str(r["cusip"]),
                    float(r["value_usd"]), float(r["shares"]), now_ts,
                )
                for r in to_save
            ],
        )
        con.commit()
    return len(to_save)


def _quarter_avg_and_spot(ticker: str, period_end: str, ohlcv_db: str = "data/equity_ohlcv.db") -> Tuple[Optional[float], Optional[float]]:
    full = repo_path(ohlcv_db)
    if not os.path.exists(full):
        return None, None
    try:
        pe = dt.date.fromisoformat(period_end[:10])
    except ValueError:
        return None, None
    q_start = (pe - dt.timedelta(days=92)).isoformat()
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            q_rows = con.execute(
                "SELECT close FROM ohlcv WHERE ticker = ? AND date >= ? AND date <= ?",
                (ticker.upper(), q_start, pe.isoformat()),
            ).fetchall()
            spot_row = con.execute(
                "SELECT close FROM ohlcv WHERE ticker = ? ORDER BY date DESC LIMIT 1",
                (ticker.upper(),),
            ).fetchone()
        q_closes = [float(r[0]) for r in q_rows if r[0] is not None and float(r[0]) > 0]
        q_avg = round(sum(q_closes) / len(q_closes), 2) if q_closes else None
        spot = round(float(spot_row[0]), 2) if spot_row and spot_row[0] is not None and float(spot_row[0]) > 0 else None
        return q_avg, spot
    except sqlite3.Error:
        return None, None


def scan_13f_signals(
    *,
    db_path: str = DEFAULT_13F_DB,
    ohlcv_db: str = "data/equity_ohlcv.db",
    symbols: Optional[Sequence[str]] = None,
    crowding_min: int = CROWDING_MIN_FUNDS,
    limit: int = 40,
) -> List[Inst13FSignal]:
    """Zero-network scan of stored 13F holdings for HF crowding warnings and superinvestor discounts."""
    full = repo_path(db_path)
    if not os.path.exists(full):
        return []
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            con.row_factory = sqlite3.Row
            # Only inspect each fund's latest stored period_end
            latest_q = con.execute(
                "SELECT cik, MAX(period_end) AS mx FROM inst_13f_holdings GROUP BY cik"
            ).fetchall()
            if not latest_q:
                return []
            latest_map = {int(r["cik"]): str(r["mx"]) for r in latest_q}
            if symbols:
                syms_u = [s.upper().strip() for s in symbols if s.strip()]
                ph = ",".join("?" * len(syms_u))
                rows = con.execute(
                    f"SELECT cik, fund_name, bucket, period_end, filed_date, ticker FROM inst_13f_holdings "
                    f"WHERE ticker IN ({ph})",
                    syms_u,
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT cik, fund_name, bucket, period_end, filed_date, ticker FROM inst_13f_holdings"
                ).fetchall()
    except sqlite3.Error:
        return []

    by_tk: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        cik = int(r["cik"])
        pe = str(r["period_end"])
        if latest_map.get(cik) != pe:
            continue
        tk = str(r["ticker"]).upper()
        slot = by_tk.setdefault(tk, {"crowd": set(), "super": set(), "pe": pe, "filed": str(r["filed_date"])})
        if str(r["bucket"]) == "crowding":
            slot["crowd"].add(str(r["fund_name"]))
        elif str(r["bucket"]) == "superinvestor":
            slot["super"].add(str(r["fund_name"]))
        if pe > slot["pe"]:
            slot["pe"] = pe
        if str(r["filed_date"]) > slot["filed"]:
            slot["filed"] = str(r["filed_date"])

    out: List[Inst13FSignal] = []
    for tk, info in by_tk.items():
        n_crowd = len(info["crowd"])
        supers = tuple(sorted(info["super"]))
        n_super = len(supers)
        if n_crowd < crowding_min and n_super == 0:
            continue
        est_px, spot = _quarter_avg_and_spot(tk, info["pe"], ohlcv_db=ohlcv_db)
        disc_pct: Optional[float] = None
        if est_px and spot and est_px > 0:
            disc_pct = round((spot / est_px - 1.0) * 100.0, 1)
        if n_crowd >= crowding_min:
            lbl = "CROWDED_HF_RISK"
        elif n_super >= 1 and disc_pct is not None and disc_pct <= 0.0:
            lbl = "SUPERINVESTOR_DISCOUNT"
        else:
            lbl = "SUPERINVESTOR_HOLD"
        out.append(
            Inst13FSignal(
                ticker=tk,
                signal_label=lbl,
                crowding_count=n_crowd,
                superinvestor_count=n_super,
                superinvestors=supers,
                latest_period_end=info["pe"],
                latest_filed_date=info["filed"],
                est_entry_price=est_px,
                current_spot=spot,
                discount_pct=disc_pct,
            )
        )

    order = {"CROWDED_HF_RISK": 0, "SUPERINVESTOR_DISCOUNT": 1, "SUPERINVESTOR_HOLD": 2}
    out.sort(key=lambda s: (order.get(s.signal_label, 9), -s.crowding_count, -s.superinvestor_count, s.ticker))
    return out[: int(limit)]


def refresh_13f_store(
    *,
    funds_path: str = DEFAULT_13F_FUNDS,
    db_path: str = DEFAULT_13F_DB,
    getter: Optional[Callable[[str], str]] = None,
) -> Dict[str, Any]:
    """Fetch latest SEC EDGAR 13F-HR XML for curated funds in `configs/inst_13f_funds.json`."""
    from src.insider import edgar

    full_cfg = repo_path(funds_path)
    if not os.path.exists(full_cfg):
        return {"saved": 0, "funds_checked": 0, "unresolved_count": 0, "errors": ["missing inst_13f_funds.json"]}
    cfg = json.loads(open(full_cfg, encoding="utf-8").read())

    def _fetch_text(url: str) -> str:
        if getter is not None:
            return getter(url)
        return str(edgar._get(url, timeout=25).text)

    # Build strict normalized company-name -> ticker map from SEC company_tickers.json
    name_to_tk: Dict[str, str] = {}
    try:
        raw_t = json.loads(_fetch_text("https://www.sec.gov/files/company_tickers.json"))
        if isinstance(raw_t, dict):
            for v in raw_t.values():
                if isinstance(v, dict) and v.get("ticker") and v.get("title"):
                    nk = _norm_company(str(v["title"]))
                    if nk and nk not in name_to_tk:
                        name_to_tk[nk] = str(v["ticker"]).upper()
    except Exception:
        pass

    saved = 0
    checked = 0
    unresolved = 0
    errors: List[str] = []

    for bucket in ("crowding", "superinvestor"):
        for fund in cfg.get(bucket) or []:
            cik = int(fund["cik"])
            fname = str(fund["name"])
            try:
                sub = json.loads(_fetch_text(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
                rec = (sub.get("filings") or {}).get("recent") or {}
                forms = rec.get("form") or []
                idx = next((i for i, f in enumerate(forms) if f == "13F-HR"), None)
                if idx is None:
                    continue
                acc = str((rec.get("accessionNumber") or [""])[idx])
                filed = str((rec.get("filingDate") or [""])[idx])[:10]
                period = str((rec.get("reportDate") or [filed])[idx])[:10] or filed
                acc_clean = acc.replace("-", "")
                idx_json = json.loads(
                    _fetch_text(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_clean}/index.json")
                )
                items = ((idx_json.get("directory") or {}).get("item") or [])
                xml_name = next(
                    (
                        str(it.get("name"))
                        for it in items
                        if str(it.get("name") or "").lower().endswith(".xml")
                        and "primary" not in str(it.get("name") or "").lower()
                    ),
                    None,
                )
                if not xml_name:
                    continue
                xml_txt = _fetch_text(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc_clean}/{xml_name}")
                parsed = parse_13f_infotable(xml_txt)
                resolved: List[Dict[str, Any]] = []
                for row in parsed:
                    tk = resolve_issuer_ticker(str(row["issuer"]), name_to_tk)
                    if tk:
                        row["ticker"] = tk
                        resolved.append(row)
                    else:
                        unresolved += 1
                saved += save_13f_holdings(
                    cik=cik, fund_name=fname, bucket=bucket,
                    period_end=period, filed_date=filed, rows=resolved, db_path=db_path,
                )
                checked += 1
            except Exception as exc:
                errors.append(f"{fname}: {exc}")

    return {"saved": saved, "funds_checked": checked, "unresolved_count": unresolved, "errors": errors}


__all__ = [
    "CROWDING_MIN_FUNDS",
    "DEFAULT_13F_DB",
    "DEFAULT_13F_FUNDS",
    "Inst13FSignal",
    "ensure_13f_db",
    "parse_13f_infotable",
    "refresh_13f_store",
    "resolve_issuer_ticker",
    "save_13f_holdings",
    "scan_13f_signals",
]
