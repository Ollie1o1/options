"""Equity Odds event, catalyst, news-volume, and chain-microstructure warning flags.

Pure/offline-first context layer wired into `src/odds/service.py` and rendered on
`opt odds stock` and Decision Hub Evaluate. Never fabricates missing feeds and never
makes unrequested live network calls when `OPTIONS_ODDS_OFFLINE=1`.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.odds import earnings_move_forward as emf
from src.odds import macro_calendar as mc
from src.odds import news_volume_forward as nvf
from src.odds import vol_context_archive as vca
from src.odds.pop_forward import ARCHIVE_DB, FUNDS
from src.paths import repo_path

CACHE_DIR = "data/odds_cache"
MATERIAL_8K_MAX_AGE_S = 24 * 3600
MATERIAL_LOOKBACK_DAYS = 30
IV_INVERSION_THRESHOLD = 1.25
HTB_BORROW_THRESHOLD = 0.08     # conservative 8%/yr floor to stay above ordinary dividend yields
HY_OAS_STRESS_THRESHOLD = 5.0   # 500 bps HY OAS

# Bellwether -> peer tickers and sector ETFs whose moves often co-jump on the bellwether's report.
BELLWETHER_PEERS: Dict[str, Tuple[str, ...]] = {
    "NVDA": ("SMH", "SOXX", "AMD", "MU", "AVGO", "TSM", "MRVL", "INTC", "ARM", "QQQ", "XLK"),
    "AAPL": ("QQQ", "XLK", "SWKS", "QRVO", "AVGO"),
    "MSFT": ("QQQ", "XLK", "CRM", "NOW", "ORCL", "SNOW"),
    "GOOGL": ("QQQ", "XLC", "META", "TTD"),
    "META": ("QQQ", "XLC", "SNAP", "PINS", "GOOGL"),
    "AMZN": ("QQQ", "XLY", "WMT", "SHOP", "TGT"),
    "JPM": ("XLF", "KRE", "BAC", "C", "WFC", "GS", "MS"),
    "XOM": ("XLE", "XOP", "CVX", "COP", "SLB", "OXY"),
    "LLY": ("XLV", "XBI", "NVO", "ABBV", "JNJ", "MRK"),
    "UNH": ("XLV", "CI", "HUM", "CVS", "ELV"),
}

MATERIAL_8K_ITEMS: Dict[str, Tuple[str, str]] = {
    "4.02": ("warning", "accounting non-reliance (8-K 4.02)"),
    "1.01": ("context", "material definitive agreement / M&A (8-K 1.01)"),
    "2.01": ("context", "acquisition/disposition completion (8-K 2.01)"),
    "5.02": ("context", "executive/director departure (8-K 5.02)"),
}
DILUTION_FORMS = frozenset({"424B5", "S-3", "S-3ASR"})


def _offline() -> bool:
    return os.environ.get("OPTIONS_ODDS_OFFLINE") == "1"


def parse_material_filings(
    submissions: Mapping[str, Any],
    asof: dt.date,
    *,
    lookback_days: int = MATERIAL_LOOKBACK_DAYS,
) -> List[Dict[str, str]]:
    """Extract recent non-earnings material SEC 8-K items and shelf/offering forms from EDGAR submissions."""
    recent = (submissions.get("filings") or {}).get("recent") or {}
    forms = recent.get("form") or []
    dates = recent.get("filingDate") or []
    items_list = recent.get("items") or []
    cutoff = (asof - dt.timedelta(days=lookback_days)).isoformat()
    asof_s = asof.isoformat()
    hits: List[Dict[str, str]] = []
    seen: set[Tuple[str, str]] = set()

    for idx, form_raw in enumerate(forms):
        fdate = str(dates[idx])[:10] if idx < len(dates) else ""
        if not fdate or fdate < cutoff or fdate > asof_s:
            continue
        form = str(form_raw or "").upper().strip()
        if form in DILUTION_FORMS:
            key = (form, fdate)
            if key not in seen:
                seen.add(key)
                hits.append({
                    "date": fdate,
                    "kind": form,
                    "severity": "warning",
                    "description": f"equity offering / shelf filing ({form})",
                })
        elif form == "8-K":
            raw_items = items_list[idx] if idx < len(items_list) else ()
            if isinstance(raw_items, str):
                parsed_items = [x.strip() for x in raw_items.split(",")]
            else:
                parsed_items = [str(x).strip() for x in (raw_items or ())]
            for code in parsed_items:
                if code in MATERIAL_8K_ITEMS:
                    sev, desc = MATERIAL_8K_ITEMS[code]
                    key = (f"8K-{code}", fdate)
                    if key not in seen:
                        seen.add(key)
                        hits.append({"date": fdate, "kind": f"8-K {code}", "severity": sev, "description": desc})
    return sorted(hits, key=lambda x: x["date"], reverse=True)


def _cached_material_filings(ticker: str, asof: dt.date) -> List[Dict[str, str]]:
    if ticker.upper() in FUNDS or _offline():
        return []
    cache_path = Path(repo_path(f"{CACHE_DIR}/edgar_material_{ticker.upper()}.json"))
    try:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if time.time() - float(cached.get("fetched", 0)) < MATERIAL_8K_MAX_AGE_S:
                return parse_material_filings(cached.get("submissions") or {}, asof)
        from src.insider import edgar

        cik = edgar.cik_for(ticker.upper())
        if cik is None:
            return []
        subs = edgar._get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json").json()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps({"fetched": time.time(), "submissions": {"filings": {"recent": (subs.get("filings") or {}).get("recent") or {}}}}),
            encoding="utf-8",
        )
        return parse_material_filings(subs, asof)
    except Exception:  # noqa: BLE001 - best-effort overlay
        return []


def bellwether_earnings_in_window(
    ticker: str,
    asof: dt.date,
    end_date: dt.date,
    *,
    archive_db: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Check local `archive_earnings` for sector bellwethers reporting inside (asof, end_date]."""
    t = ticker.upper()
    leaders = [ldr for ldr, peers in BELLWETHER_PEERS.items() if t in peers and t != ldr]
    if not leaders:
        return []
    adb = Path(archive_db or repo_path(ARCHIVE_DB))
    if not adb.is_file():
        return []
    out: List[Dict[str, str]] = []
    s_iso, e_iso = asof.isoformat(), end_date.isoformat()
    try:
        with closing(sqlite3.connect(adb.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            for ldr in leaders:
                row = con.execute(
                    "SELECT event_date FROM archive_earnings WHERE symbol=? AND snap_date<=? "
                    "ORDER BY snap_date DESC LIMIT 1",
                    (ldr, s_iso),
                ).fetchone()
                if row and row[0]:
                    ev = str(row[0])[:10]
                    if s_iso < ev <= e_iso:
                        out.append({"bellwether": ldr, "date": ev})
    except sqlite3.Error:
        return []
    return sorted(out, key=lambda x: (x["date"], x["bellwether"]))


def pdufa_in_window(
    ticker: str,
    asof: dt.date,
    end_date: dt.date,
    *,
    catalyst_db: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Offline lookup of stored FDA PDUFA dates inside (asof, end_date] from local catalyst store."""
    t = ticker.upper()
    if t in FUNDS:
        return []
    db_path = Path(catalyst_db or repo_path("data/catalyst.db"))
    if not db_path.is_file():
        return []
    s_iso, e_iso = asof.isoformat(), end_date.isoformat()
    out: List[Dict[str, str]] = []
    try:
        with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
            if "pdufa" in tables:
                rows = con.execute(
                    "SELECT pdufa_date, drug FROM pdufa WHERE upper(ticker)=? AND pdufa_date>? AND pdufa_date<=?",
                    (t, s_iso, e_iso),
                ).fetchall()
                for d, drug in rows:
                    out.append({"date": str(d)[:10], "drug": str(drug or "FDA decision")})
    except sqlite3.Error:
        return []
    return out


def build_equity_context_flags(
    ticker: str,
    *,
    asof: dt.date,
    end_date: dt.date,
    hist: pd.DataFrame,
    accepted: Sequence[str] = (),
    next_earnings: Optional[dt.date] = None,
    next_ex_div: Optional[dt.date] = None,
    calendar_path: Optional[str] = None,
    archive_db: Optional[str] = None,
    news_db: Optional[str] = None,
    vol_db: Optional[str] = None,
    catalyst_db: Optional[str] = None,
    material_filings: Optional[Sequence[Mapping[str, str]]] = None,
) -> Dict[str, Any]:
    """Assemble all non-directional event, news-volume, and microstructure flags for an equity Odds query."""
    t = ticker.upper()
    flags: List[Dict[str, Any]] = []
    lines: List[str] = []

    # 1. Macro & market-structure events inside window + Kalshi uncertainty context
    events = mc.events_in_window(asof, end_date, asset_class="equity", calendar_path=calendar_path)
    mkt_ctx = vca.latest_market_context(vol_db)
    macro_ev = [e for e in events if e.category == "macro"]
    struct_ev = [e for e in events if e.category == "structure"]
    if macro_ev:
        desc = ", ".join(f"{e.kind} on {e.date}" for e in macro_ev)
        extra = ""
        if mkt_ctx:
            if any(e.kind == "FOMC" for e in macro_ev) and mkt_ctx.get("fomc_max_prob") is not None:
                mp = float(mkt_ctx["fomc_max_prob"])
                stance = "contested" if mp < 0.75 else "mostly priced in"
                extra = f" (Kalshi top outcome {mp * 100:.0f}% — {stance})"
            elif any(e.kind == "CPI" for e in macro_ev) and mkt_ctx.get("cpi_max_prob") is not None:
                mp = float(mkt_ctx["cpi_max_prob"])
                extra = f" (Kalshi CPI top bracket {mp * 100:.0f}%)"
        txt = f"Macro calendar: this window spans {desc}{extra} [DISPLAY FLAG]."
        flags.append({"id": "macro_event", "severity": "info", "events": [e.to_dict() for e in macro_ev], "text": txt})
        lines.append(txt)
    if struct_ev:
        desc = ", ".join(f"{e.label} ({e.date})" for e in struct_ev)
        txt = f"Market structure: {desc} falls inside this window [CONTEXT]."
        flags.append({"id": "structure_event", "severity": "info", "events": [e.to_dict() for e in struct_ev], "text": txt})
        lines.append(txt)

    # 2. Earnings implied vs. historical move check (Claude Phase 2 display)
    earnings_in_window = bool(next_earnings is not None and asof < next_earnings <= end_date)
    earn_cmp = (
        emf.earnings_move_comparison(
            t, next_earnings=next_earnings, hist=hist, accepted=accepted, asof=asof, archive_db=archive_db
        )
        if earnings_in_window else None
    )
    if earn_cmp:
        flags.append({"id": "earnings_implied_vs_past", "severity": "warning" if earn_cmp["underpriced"] else "info",
                      "data": earn_cmp, "text": earn_cmp["text"]})
        lines.append(f"Earnings pricing: {earn_cmp['text']}")

    # 3. News headline volume spike (Claude Phase 3 display)
    news_warn = nvf.live_news_volume_warning(t, asof, db_path=news_db)
    if news_warn and news_warn.get("text"):
        txt = f"Warning: {news_warn['text']}"
        flags.append({"id": "news_volume", "severity": "warning", "data": news_warn, "text": txt})
        lines.append(txt)

    # 4. Ex-dividend date inside window
    if next_ex_div is not None and asof < next_ex_div <= end_date:
        txt = (
            f"Ex-dividend on {next_ex_div.isoformat()} falls inside this window: expect a mechanical "
            "open drop and short-call early-assignment risk [CONTEXT]."
        )
        flags.append({"id": "ex_dividend", "severity": "info", "date": next_ex_div.isoformat(), "text": txt})
        lines.append(txt)

    # 5. PDUFA binary FDA date inside window
    pdufas = pdufa_in_window(t, asof, end_date, catalyst_db=catalyst_db)
    if pdufas:
        desc = ", ".join(f"{p['drug']} on {p['date']}" for p in pdufas)
        txt = f"Warning: FDA PDUFA catalyst ({desc}) falls inside this window — binary gap risk outside normal GARCH ranges [CONTEXT]."
        flags.append({"id": "pdufa", "severity": "warning", "events": pdufas, "text": txt})
        lines.append(txt)

    # 6. Recent non-earnings material SEC 8-Ks and offering filings
    filings = list(material_filings) if material_filings is not None else _cached_material_filings(t, asof)
    for f in filings[:3]:
        prefix = "Warning: " if f.get("severity") == "warning" else "SEC filing: "
        txt = f"{prefix}recent {f['description']} filed {f['date']} — normal return distribution may not apply [CONTEXT]."
        flags.append({"id": "material_sec_filing", "severity": f.get("severity", "info"), "filing": dict(f), "text": txt})
        lines.append(txt)

    # 7. Sector bellwether sympathy earnings
    bellwethers = bellwether_earnings_in_window(t, asof, end_date, archive_db=archive_db)
    if bellwethers:
        desc = ", ".join(f"{b['bellwether']} on {b['date']}" for b in bellwethers)
        txt = f"Sector bellwether: {desc} reports inside this window (sympathy move risk for {t}) [CONTEXT]."
        flags.append({"id": "bellwether_earnings", "severity": "info", "events": bellwethers, "text": txt})
        lines.append(txt)

    # 8. Chain-derived microstructure flags (from nightly vol_context_archive.db)
    sym_ctx = vca.latest_symbol_chain_structure(t, vol_db)
    if sym_ctx:
        ratio = sym_ctx.get("iv_term_ratio")
        if ratio is not None and float(ratio) >= IV_INVERSION_THRESHOLD and not earnings_in_window:
            txt = (
                f"Warning: front IV is {float(ratio):.2f}x back IV with no earnings in this window — "
                "options market is pricing an unscheduled catalyst [UNCHECKED]."
            )
            flags.append({"id": "unexplained_event_vol", "severity": "warning", "iv_term_ratio": float(ratio), "text": txt})
            lines.append(txt)
        borrow = sym_ctx.get("implied_borrow_ann")
        if borrow is not None and float(borrow) >= HTB_BORROW_THRESHOLD:
            txt = (
                f"Warning: put-call parity implies ~{float(borrow) * 100:.1f}%/yr borrow/carry — "
                "hard-to-borrow / squeeze-tail risk [UNCHECKED]."
            )
            flags.append({"id": "hard_to_borrow", "severity": "warning", "implied_borrow_ann": float(borrow), "text": txt})
            lines.append(txt)
        gex = sym_ctx.get("net_gex_usd")
        if gex is not None:
            regime = "negative net dealer GEX (moves tend to amplify)" if float(gex) < 0 else "positive net dealer GEX (moves tend to dampen)"
            flip = sym_ctx.get("gex_flip_price")
            flip_txt = f", gamma flip near ${float(flip):,.2f}" if flip else ""
            txt = f"Dealer gamma: {regime}{flip_txt} [CONTEXT]."
            flags.append({"id": "dealer_gex", "severity": "info", "net_gex_usd": float(gex), "gex_flip_price": flip, "text": txt})
            lines.append(txt)

    # 9. Market-wide vol-curve & credit stress
    if mkt_ctx:
        vtr = mkt_ctx.get("vix_term_ratio")
        hy = mkt_ctx.get("hy_oas")
        if vtr is not None and float(vtr) > 1.0:
            txt = (
                f"Warning: VIX curve is inverted (VIX9D/VIX3M = {float(vtr):.2f}x) — "
                "near-term stress regime where GARCH ranges can lag [CONTEXT]."
            )
            flags.append({"id": "vix_backwardation", "severity": "warning", "vix_term_ratio": float(vtr), "text": txt})
            lines.append(txt)
        if hy is not None and float(hy) >= HY_OAS_STRESS_THRESHOLD:
            txt = f"Credit stress: US HY OAS at {float(hy):.2f}% — cross-asset tail correlation tends to rise [CONTEXT]."
            flags.append({"id": "credit_stress", "severity": "warning", "hy_oas": float(hy), "text": txt})
            lines.append(txt)

    return {
        "flags": flags,
        "lines": lines,
        "earnings_comparison": earn_cmp,
        "macro_events": [e.to_dict() for e in macro_ev],
        "structure_events": [e.to_dict() for e in struct_ev],
    }
