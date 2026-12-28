"""The Evidence Card: one ticker, every serious question, every fact with its source and date.

Layered on the existing `TickerDossier` (`src/radar/dossier.py`) — it adds the
sector context from the board, the peer strip, which lenses list the ticker,
an explicit verdict, and a provenance table so a reader can see where each
number came from and how old it is.

Verdict vocabulary (deliberately not buy/sell):
  TESTED SETUP        a PROVEN/PROMISING playbook fired and nothing flags it
  SETUP + WARNINGS    a playbook fired, but a landmine/regime warning applies
  AVOID FOR NOW       no setup, and a measured negative or imminent event applies
  NO TESTED SETUP     context only — nothing with evidence behind it is active
"""
from __future__ import annotations

import datetime as dt
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.paths import repo_path
from src.radar.schema import RadarSnapshot, TickerDossier
from .lenses import LensResult, lens_hit_sides, lens_hits
from .peers import PeerStrip, peer_strip
from .sectors import SectorBoard, SectorRow

OhlcvMap = Dict[str, Tuple[List[str], np.ndarray, np.ndarray]]

VERDICT_STYLE = {
    "TESTED SETUP": "green",
    "SETUP + WARNINGS": "amber",
    "AVOID FOR NOW": "red",
    "NO TESTED SETUP": "grey",
}


@dataclass
class Provenance:
    section: str
    source: str
    as_of: Optional[str]
    note: str = ""
    age_days: Optional[int] = None


@dataclass
class EvidenceCard:
    ticker: str
    built_at: str
    verdict: str
    verdict_style: str
    reasons: List[str]
    warnings: List[str]
    dossier: TickerDossier
    sector: Optional[SectorRow]
    peers: PeerStrip
    lens_hits: List[Tuple[str, str]] = field(default_factory=list)
    provenance: List[Provenance] = field(default_factory=list)
    prob_label: str = ""
    fit: Optional[Any] = None          # portfolio_fit.PortfolioFit when holdings were supplied
    sec_quality: Optional[Dict[str, Any]] = None
    finra_flow: Optional[Dict[str, Any]] = None
    insider: Optional[Dict[str, Any]] = None
    edgar_landmines: List[Dict[str, Any]] = field(default_factory=list)
    option_flow_overlay: Optional[Dict[str, Any]] = None
    gov_contracts: List[Dict[str, Any]] = field(default_factory=list)
    inst_13f: Optional[Dict[str, Any]] = None
    supply_chain: List[Dict[str, Any]] = field(default_factory=list)
    congress: Optional[Dict[str, Any]] = None
    # "bull" | "bear" | "neutral" | "risk", one per entry of `reasons` / `lens_hits`: which way that line points
    reason_sides: List[str] = field(default_factory=list)
    lens_sides: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ticker": self.ticker, "built_at": self.built_at,
            "verdict": self.verdict, "verdict_style": self.verdict_style,
            "reasons": list(self.reasons), "warnings": list(self.warnings),
            "dossier": self.dossier.to_dict(),
            "sector": self.sector.to_dict() if self.sector else None,
            "peers": self.peers.to_dict(),
            "lens_hits": [list(x) for x in self.lens_hits],
            "reason_sides": list(self.reason_sides), "lens_sides": list(self.lens_sides),
            "provenance": [asdict(p) for p in self.provenance],
            "prob_label": self.prob_label,
            "portfolio_fit": self.fit.to_dict() if self.fit is not None else None,
            "sec_quality": dict(self.sec_quality) if self.sec_quality else None,
            "finra_flow": dict(self.finra_flow) if self.finra_flow else None,
            "insider": dict(self.insider) if self.insider else None,
            "edgar_landmines": [dict(x) for x in self.edgar_landmines],
            "option_flow_overlay": dict(self.option_flow_overlay) if self.option_flow_overlay else None,
            "gov_contracts": [dict(x) for x in self.gov_contracts],
            "inst_13f": dict(self.inst_13f) if self.inst_13f else None,
            "supply_chain": [dict(x) for x in self.supply_chain],
            "congress": dict(self.congress) if self.congress else None,
        }


_SIDE_OF_DIRECTION = {"LONG": "bull", "SHORT": "bear"}


def _age(as_of: Optional[str], today: dt.date) -> Optional[int]:
    if not as_of:
        return None
    try:
        return (today - dt.date.fromisoformat(str(as_of)[:10])).days
    except ValueError:
        return None


def _mtime_date(path: str) -> Optional[str]:
    full = repo_path(path)
    if not os.path.exists(full):
        return None
    return dt.datetime.fromtimestamp(os.path.getmtime(full)).date().isoformat()


def probability_label(dos: TickerDossier) -> str:
    """Say plainly whether the ±5% odds are market-implied or a model."""
    if dos.rnd_prob_up_5pct is None:
        return "unavailable"
    if dos.rnd_source not in ("lognormal", "", None) and dos.chain_source != "rv_proxy":
        return f"market-implied ({dos.rnd_source} density from {dos.chain_source} chain, {dos.chain_as_of or '?'})"
    basis = "ATM IV" if dos.atm_iv is not None else "20d realized vol"
    return f"MODEL, not market-implied (lognormal on {basis})"


def build_evidence_card(
    ticker: str,
    *,
    ohlcv: OhlcvMap,
    board: SectorBoard,
    lens_results: Sequence[LensResult] = (),
    snapshot: Optional[RadarSnapshot] = None,
    dossier: Optional[TickerDossier] = None,
    ohlcv_db: str = "data/equity_ohlcv.db",
    cache_path: str = "data/radar_cache.json",
    chain_db: str = "data/chain_archive.db",
    estimates_as_of: Optional[str] = None,
    with_peer_iv: bool = True,
    today: Optional[dt.date] = None,
    holdings: Optional[Sequence[Any]] = None,
) -> EvidenceCard:
    sym = ticker.upper().strip()
    today = today or dt.date.today()
    if dossier is None:
        from src.radar.dossier import build_dossier

        dossier = build_dossier(sym, ohlcv_db=ohlcv_db, cache_path=cache_path, chain_db=chain_db, fetch_chain=False)
    sector_row = board.row(dossier.sector_etf) if dossier.sector_etf else board.row(sym)
    if sector_row is not None and dossier.sector_etf:
        dossier.sector_posture = sector_row.posture
    strip = peer_strip(sym, ohlcv, chain_db=chain_db, with_iv=with_peer_iv)
    hits = lens_hits(sym, lens_results)
    hit_sides = lens_hit_sides(sym, lens_results)

    # ── verdict ──
    setups = [s for s in dossier.active_signals
              if s.evidence_tier in ("VALIDATED", "LEAD") and "TESTED_ON_SPY_ONLY" not in s.risk_flags]
    warnings: List[str] = []
    avoid: List[str] = []
    if dossier.days_to_earnings is not None and dossier.days_to_earnings <= 7:
        avoid.append(f"Earnings in {dossier.days_to_earnings}d ({dossier.earnings_date}) — gap risk")
    if dossier.post_earnings_crash_flag:
        avoid.append("Post-earnings breakdown in the last 20 sessions (measured -1.16% vs SPY after)")
    if sector_row is not None and sector_row.posture == "AVOID" and sector_row.etf != sym:
        avoid.append(f"Sector {sector_row.etf} has a regime-gated BEARISH Outlook call")
    if dossier.dist_sma200_pct is not None and dossier.dist_sma200_pct < 0:
        warnings.append("Below its 200-day average")
    for rf in dossier.risk_flags or []:
        rf_s = str(rf)
        if rf_s.startswith("STALE_PRICES("):
            warnings.append(f"Stored daily prices are stale ({rf_s[13:-1]}) — refresh prices before acting on levels/stops")
        elif rf_s.startswith("CHAIN_SPOT_DRIFT("):
            warnings.append(f"Newer option chain shows material price move ({rf_s[17:-1]}) vs stored OHLCV close")
    spy_tuple = ohlcv.get("SPY")
    if spy_tuple is not None and len(spy_tuple[1]) >= 200:
        sc = np.asarray(spy_tuple[1], dtype=float)
        if sc[-1] < float(np.mean(sc[-200:])) and any(s.playbook_id == "equity_pullback" for s in setups):
            warnings.append("SPY below its 200d: uptrend pullbacks lost money in 2018 and 2022")
    reasons = [f"{_tier_word(s.evidence_tier)} · {s.playbook_label}: {s.setup_summary}" for s in setups]
    reason_sides = [_SIDE_OF_DIRECTION.get(str(s.direction).upper(), "neutral") for s in setups]
    if setups and not (avoid or warnings):
        verdict = "TESTED SETUP"
    elif setups:
        verdict = "SETUP + WARNINGS"
    elif avoid:
        verdict = "AVOID FOR NOW"
    else:
        verdict = "NO TESTED SETUP"
        reasons = ["No PROVEN or PROMISING playbook is active for this ticker; everything below is context."]
        reason_sides = ["neutral"]
        if sector_row is not None and sector_row.weight > 0 and sector_row.etf != sym:
            reasons.append(
                f"Its sector ETF {sector_row.etf} IS held by the PROVEN rotation ({sector_row.weight*100:.0f}% this "
                f"month) — owning {sector_row.etf} is the tested way to hold this exposure."
            )
            reason_sides.append("bull")
    warnings = avoid + warnings

    # ── provenance ──
    prov: List[Provenance] = []
    last_bar = str(ohlcv[sym][0][-1]) if sym in ohlcv and ohlcv[sym][0] else None
    spy_bar = str(spy_tuple[0][-1]) if spy_tuple is not None and spy_tuple[0] else None
    prov.append(Provenance("Price, trend, levels, RV", f"{os.path.basename(ohlcv_db)} (Yahoo, adjusted)", last_bar,
                           "behind SPY's last bar" if last_bar and spy_bar and last_bar < spy_bar else ""))
    prov.append(Provenance("Sector posture & rank", "outlook/vm_rotation.py", board.as_of,
                           "VALIDATED ordering"))
    prov.append(Provenance("Peers", "126d return correlation", last_bar, strip.method))
    prov.append(Provenance(
        "Options IV / skew", os.path.basename(chain_db) if dossier.chain_source != "rv_proxy" else "none — not in chain archive",
        dossier.chain_as_of, "" if dossier.chain_source == "rv_proxy" else dossier.chain_source))
    prov.append(Provenance("±5% odds (30d)", "computed", dossier.chain_as_of or last_bar, probability_label(dossier)))
    prov.append(Provenance("Earnings date", "dolt_options.db earnings_cal", _mtime_date("data/dolt_options.db"),
                           f"next {dossier.earnings_date}" if dossier.earnings_date else "none upcoming on file"))
    prov.append(Provenance("Estimate revisions", "estimates_archive.db eps_revisions", estimates_as_of,
                           "TESTING — readout >= 2027-01-15"))
    if dossier.analyst_actions:
        prov.append(Provenance("Analyst actions", "estimates_archive.db analyst_actions",
                               dossier.analyst_actions[0].get("date"), "tested NULL as a signal (2026-10-14)"))
    if dossier.headlines:
        prov.append(Provenance("Headlines", "news_archive.db", dossier.headlines[0].get("date"),
                               "context; news types tested NULL"))
    if dossier.kalshi_macro:
        prov.append(Provenance("Macro odds", "predmarkets.db (Kalshi)", _mtime_date("data/predmarkets.db")))
    gen = snapshot.generated_at[:10] if snapshot is not None else None
    prov.append(Provenance("Active playbook signals", os.path.basename(cache_path), gen or _mtime_date(cache_path),
                           "Radar snapshot"))
    fit: Optional[Any] = None
    if holdings is not None:
        from src.outlook.backtest import DEFAULT_UNIVERSE
        from src.radar.scanners import get_sector_etf

        from .portfolio_fit import portfolio_fit

        fit = portfolio_fit(sym, holdings=holdings, ohlcv=ohlcv, sector_of=get_sector_etf,
                            universe=DEFAULT_UNIVERSE)
        srcs = sorted({h.source for h in holdings}) or ["none recorded"]
        prov.append(Provenance("Portfolio fit", "own_picks.db · longterm.db · sleeve targets", last_bar,
                               "holdings: " + ", ".join(srcs)))
    # Cached zero-network SEC XBRL quality & FINRA short/ATS flow context
    sec_quality: Optional[Dict[str, Any]] = None
    try:
        import sqlite3
        from src.alpha.edgar_events import DEFAULT_FUNDAMENTALS_DB

        sf_path = repo_path(DEFAULT_FUNDAMENTALS_DB)
        if os.path.exists(sf_path):
            con = sqlite3.connect(f"file:{sf_path}?mode=ro", uri=True)
            con.row_factory = sqlite3.Row
            try:
                row = con.execute(
                    "SELECT filed_date, period_end, net_buyback_pct, gross_profit_assets_pct, fcf_assets_pct "
                    "FROM sec_fundamentals WHERE ticker = ? ORDER BY period_end DESC LIMIT 1",
                    (sym,),
                ).fetchone()
                if row is not None:
                    sec_quality = dict(row)
                    prov.append(
                        Provenance(
                            "SEC XBRL quality",
                            "sec_fundamentals.db (EDGAR XBRL)",
                            str(sec_quality.get("filed_date") or ""),
                            "WATCHLIST (Study 2D top-20 FAIL vs EW_UNIV; anti-dilution context)",
                        )
                    )
            finally:
                con.close()
    except Exception:
        sec_quality = None

    finra_flow_rec: Optional[Dict[str, Any]] = None
    try:
        from src.finra_flow import DEFAULT_DB as DEFAULT_FINRA_DB, scan_finra_flow_signals

        if os.path.exists(repo_path(DEFAULT_FINRA_DB)):
            sigs = scan_finra_flow_signals(symbols=[sym], limit=1)
            if sigs:
                finra_flow_rec = sigs[0].to_dict()
                prov.append(
                    Provenance(
                        "FINRA short/ATS flow",
                        "finra_flow.db (FINRA RegSHO/ATS)",
                        str(finra_flow_rec.get("trade_date") or ""),
                        "WATCHLIST context only",
                    )
                )
    except Exception:
        finra_flow_rec = None

    # Cached zero-network SEC Form 4 insider rollup, EDGAR landmines, & chain-derived borrow/skew velocity
    insider_rec: Optional[Dict[str, Any]] = None
    try:
        from src.insider.store import DEFAULT_INSIDER_DB, load_ticker_insider

        insider_rec = load_ticker_insider(sym, db_path=DEFAULT_INSIDER_DB, today=today)
        if insider_rec is not None:
            prov.append(
                Provenance(
                    "Insider filings",
                    "insider_store.db (SEC Form 4)",
                    str(insider_rec.get("latest_filed_date") or insider_rec.get("as_of") or ""),
                    "WATCHLIST — opportunistic open-market buys (10b5-1 excluded)",
                )
            )
    except Exception:
        insider_rec = None

    edgar_lm_recs: List[Dict[str, Any]] = []
    try:
        from src.alpha.edgar_events import LANDMINE_DESC, load_ticker_edgar_landmines

        lm_evs = load_ticker_edgar_landmines(sym, today=today)
        if lm_evs:
            edgar_lm_recs = [e.to_dict() for e in lm_evs]
            prov.append(
                Provenance(
                    "EDGAR landmine filings",
                    "edgar_events.db (SEC EFTS)",
                    str(lm_evs[0].filed_date),
                    "Factual SEC filing risk flags",
                )
            )
            high_sev = {"RESTATEMENT_8K_402", "AUDITOR_CHANGE_8K_401", "EXEC_DEPARTURE_8K_502", "DILUTION_424B5", "MERGER_ARB_DEAL"}
            for ev in lm_evs[:3]:
                if ev.event_type in high_sev:
                    msg = f"{LANDMINE_DESC.get(ev.event_type, ev.event_type)} ({ev.filed_date})"
                    if msg not in warnings:
                        warnings.append(msg)
                        if verdict == "TESTED SETUP":
                            verdict = "SETUP + WARNINGS"
    except Exception:
        edgar_lm_recs = []

    opt_flow_rec: Optional[Dict[str, Any]] = None
    try:
        from src.alpha.options_for_shares import scan_option_signals_for_shares

        if os.path.exists(repo_path(chain_db)):
            opt_sigs = scan_option_signals_for_shares(chain_db=chain_db, symbols=(sym,))
            if opt_sigs:
                osig = opt_sigs[0]
                opt_flow_rec = osig.to_dict()
                if osig.htb_flag and osig.implied_borrow_pct is not None:
                    htb_msg = (
                        f"Options imply elevated short borrow (~{osig.implied_borrow_pct:.1f}%/yr) "
                        "— hard-to-borrow / squeeze & gap risk"
                    )
                    if htb_msg not in warnings:
                        warnings.append(htb_msg)
                        if verdict == "TESTED SETUP":
                            verdict = "SETUP + WARNINGS"
    except Exception:
        opt_flow_rec = None

    # Phase 3 cached zero-network overlays: Federal contracts, 13F crowding/superinvestors, supply-chain lag, Congress clusters
    gov_contract_recs: List[Dict[str, Any]] = []
    try:
        from src.alpha.gov_contracts import load_ticker_gov_contracts

        gc_rows = load_ticker_gov_contracts(sym, max_age_days=45, today=today)
        if gc_rows:
            gov_contract_recs = [a.to_dict() for a in gc_rows[:3]]
            prov.append(Provenance("Federal contract awards", "gov_contracts.db (USAspending.gov)", gc_rows[0].action_date, "WATCHLIST"))
    except Exception:
        gov_contract_recs = []

    inst_13f_rec: Optional[Dict[str, Any]] = None
    try:
        from src.alpha.inst_13f import scan_13f_signals

        i_rows = scan_13f_signals(symbols=(sym,), ohlcv_db=ohlcv_db, limit=1)
        if i_rows:
            inst_13f_rec = i_rows[0].to_dict()
            prov.append(Provenance("Institutional 13F", "inst_13f.db (SEC 13F-HR)", i_rows[0].latest_filed_date, "WATCHLIST"))
            if i_rows[0].signal_label == "CROWDED_HF_RISK":
                c_msg = f"High multi-manager hedge-fund crowding ({i_rows[0].crowding_count} tracked funds) — deleveraging gap risk"
                if c_msg not in warnings:
                    warnings.append(c_msg)
    except Exception:
        inst_13f_rec = None

    supply_chain_recs: List[Dict[str, Any]] = []
    try:
        from src.alpha.supply_chain import scan_supply_chain_lead_lag

        sc_rows = scan_supply_chain_lead_lag(ohlcv_db=ohlcv_db, supplier_filter=sym)
        if sc_rows:
            supply_chain_recs = [s.to_dict() for s in sc_rows[:3]]
            prov.append(Provenance("Supply-chain lead-lag", "supply_chain_links.json + equity_ohlcv.db", sc_rows[0].as_of, "WATCHLIST"))
    except Exception:
        supply_chain_recs = []

    congress_rec: Optional[Dict[str, Any]] = None
    try:
        from src.alpha.congress import scan_congress_clusters

        cg_rows = scan_congress_clusters(ticker=sym, today=today)
        if cg_rows:
            congress_rec = cg_rows[0].to_dict()
            prov.append(Provenance("Congressional cluster", "congress.db (STOCK Act PTR)", cg_rows[0].latest_disclosure_date, "WATCHLIST"))
    except Exception:
        congress_rec = None

    for p in prov:
        p.age_days = _age(p.as_of, today)

    return EvidenceCard(
        ticker=sym,
        built_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        verdict=verdict, verdict_style=VERDICT_STYLE[verdict],
        reasons=reasons, warnings=warnings, dossier=dossier, sector=sector_row, peers=strip,
        lens_hits=hits, provenance=prov, prob_label=probability_label(dossier), fit=fit,
        sec_quality=sec_quality, finra_flow=finra_flow_rec,
        insider=insider_rec, edgar_landmines=edgar_lm_recs, option_flow_overlay=opt_flow_rec,
        gov_contracts=gov_contract_recs, inst_13f=inst_13f_rec, supply_chain=supply_chain_recs, congress=congress_rec,
        reason_sides=reason_sides, lens_sides=[hit_sides.get(h, "neutral") for h in hits],
    )


def _tier_word(tier: str) -> str:
    return {"VALIDATED": "PROVEN", "LEAD": "PROMISING"}.get(tier, tier)


__all__ = ["EvidenceCard", "Provenance", "build_evidence_card", "probability_label", "VERDICT_STYLE"]
