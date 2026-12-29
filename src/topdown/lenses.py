"""Discovery lenses — "why look here?" — each labelled with what tested it.

A lens is a transparent question with an evidence label, never a hidden score:

  PROVEN      passed a preregistered out-of-sample test (configs/playbooks.json VALIDATED)
  PROMISING   passed part of one; read its caveat (LEAD)
  TESTING     registered test, readout not yet due — a watchlist until then
  WATCHLIST   descriptive overlay with no test yet (CONTEXT playbooks)
  CONTEXT     plain description; nothing in this repo tested it as a signal
  AVOID       a measured negative, or event risk you should not hold through

`NULL_LEDGER` lists ideas that WERE tested here and failed, so they can't be
re-presented as discovery lenses by accident.
"""
from __future__ import annotations

import os
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.paths import repo_path
from src.radar.schema import RadarSnapshot
from src.radar.scanners import get_sector_etf
from .sectors import SectorBoard, _is_fund

OhlcvMap = Dict[str, Tuple[List[str], np.ndarray, np.ndarray]]

LABEL_OF_TIER = {
    "VALIDATED": "PROVEN", "LEAD": "PROMISING", "CONTEXT": "WATCHLIST",
    "RESEARCH": "TESTING", "CLOSED": "RETIRED",
}


@dataclass(frozen=True)
class Lens:
    id: str
    title: str
    question: str
    label: str          # PROVEN | PROMISING | TESTING | WATCHLIST | CONTEXT | AVOID
    evidence: str       # one sourced sentence: what was measured, and the caveat
    source: str         # doc / file that backs `evidence`
    sort_note: str      # how rows are ordered, in words


@dataclass
class LensRow:
    ticker: str
    sector_etf: Optional[str]
    why: str
    metric_label: str = ""
    metric: Optional[float] = None
    flags: Tuple[str, ...] = ()
    as_of: Optional[str] = None
    playbook_id: Optional[str] = None
    evidence_label: Optional[str] = None
    side: str = "neutral"              # which way being listed points: "bull" | "bear" | "neutral" | "risk" (either way)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["flags"] = list(self.flags)
        return d


@dataclass
class LensResult:
    lens: Lens
    rows: List[LensRow] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"lens": asdict(self.lens), "rows": [r.to_dict() for r in self.rows], "note": self.note}


@dataclass
class LensContext:
    ohlcv: OhlcvMap
    board: SectorBoard
    snapshot: Optional[RadarSnapshot] = None
    earnings_days: Dict[str, int] = field(default_factory=dict)
    crash_flags: Dict[str, str] = field(default_factory=dict)
    rev_breadth: Dict[str, float] = field(default_factory=dict)
    rev_as_of: Optional[str] = None
    chain_db: str = "data/chain_archive.db"
    edgar_db: str = "data/edgar_events.db"

    @property
    def spy_above_200d(self) -> Optional[bool]:
        if "SPY" not in self.ohlcv or len(self.ohlcv["SPY"][1]) < 200:
            return None
        c = np.asarray(self.ohlcv["SPY"][1], dtype=float)
        return bool(c[-1] > float(np.mean(c[-200:])))


LENSES: Tuple[Lens, ...] = (
    Lens("core_rotation", "Core ETF rotation (TFSA sleeve)",
         "Which sector/asset ETFs does the validated rotation hold this month?", "PROVEN",
         "Top-3 Outlook ETFs, vol-scaled: Sharpe 0.82 vs SPY 0.69 and MaxDD -17% vs -55% (2006-26). "
         "The drawdown cut is robust; the Sharpe edge's CI still spans zero.",
         "docs/RESULT_VOL_MANAGED_OUTLOOK_20261124.md", "Outlook rank"),
    Lens("pullbacks", "Uptrend pullbacks (shares)",
         "Which stocks in long-term uptrends just had a sharp short-term dip?", "PROMISING",
         "Holdout PF 1.23-1.43 at 10 bps, but no excess over SPY and it LOST in 2018 and 2022. "
         "Shares only; fails at 20 bps.",
         "docs/RESULT_EQUITY_PULLBACKS_20261124.md", "Radar order (tier, confluence, friction)"),
    Lens("etf_spreads", "ETF option spreads (limit orders only)",
         "Which 60-120 DTE ETF put spreads and ETF bear calls are live?", "PROMISING",
         "Wide SPY Bull Put passed only at k<=0.35 limit fills (PF 2.41); never at market. Bear Calls' "
         "profit was a mid-exit figure (crossed PF 1.19) — forward readout >= 2027-01-20.",
         "docs/RESULT_ODX_WIDE_60_120_20261124.md", "Radar order"),
    Lens("leaders", "Sector leaders (12-1 momentum)",
         "Inside the top-ranked sectors, which stocks have the strongest 12-1 month trend?", "CONTEXT",
         "Untested here for share returns. 12-1 momentum is a documented anomaly (Jegadeesh-Titman 1993) "
         "that crashes after bear markets (Daniel-Moskowitz 2016); 1-month strength tends to reverse, "
         "so this never sorts on 21-day returns.",
         "src/outlook/factors.py (factor definitions)", "12-1 month return, high to low"),
    Lens("revisions", "Analyst estimate revisions",
         "Where are analysts raising estimates across firms (30-day breadth)?", "TESTING",
         "Registered test (Arm B) reads out >= 2027-01-15; until then this is a watchlist, not a signal. "
         "Upgrade/downgrade actions alone tested NULL (+0.02% [-0.16, +0.17]).",
         "docs/PREREG_PEAD_AND_REVISIONS_20261124.md", "30d revision breadth, high to low"),
    Lens("insiders", "Insider cluster buys",
         "Where are several insiders buying on the open market?", "WATCHLIST",
         "Descriptive SEC Form 4 overlay; the backtest corpus is still pending.",
         "configs/playbooks.json (insider_cluster)", "Radar order"),
    Lens("opt_skew", "Option-implied flow -> shares",
         "Where do archived option IV spreads or put smirks flag informed flow to trade in shares?", "WATCHLIST",
         "Cremers-Weinbaum (2010) ATM call-put IV spread & Xing-Zhang-Zhao (2010) put smirk from archived CBOE chains; "
         "harvest in $0-commission TFSA shares rather than paying wide option spreads. OOS preregistration pending.",
         "src/alpha/options_for_shares.py (data/chain_archive.db)", "Bullish flow first, then CW IV spread"),
    Lens("edgar_events", "SEC EDGAR forced-flow & buybacks",
         "Which companies filed Form 10 spinoffs, 5-day 13D activist stakes, or net XBRL share buybacks?", "WATCHLIST",
         "Free point-in-time SEC EDGAR events targeting forced institutional selling (spinoffs), 5-day activist catalysts "
         "(13D), and net share reduction after SBC dilution. Unexhausted literature; OOS backtest pending.",
         "src/alpha/edgar_events.py (data/edgar_events.db)", "Most recent SEC filing date first"),
    Lens("edgar_quality", "SEC XBRL Anti-Dilution & Profitability",
         "Which liquid companies shrink net share count (after SBC) with high GP/A — and which are heavy diluters?", "WATCHLIST",
         "Study 2D (2016-26, 286 issuers) CLOSED all 3 top-20 alpha arms vs survivorship-controlled EW_UNIV; "
         "bottom-quintile heavy diluters trailed by -2.02%/yr. Kept strictly as anti-dilution WATCHLIST context.",
         "docs/RESULT_EDGAR_QUALITY_BUYBACKS_20261127.md", "Net buyback yield + GP/A + FCF/Assets"),
    Lens("holdings", "Your holdings: buy zones & covered calls",
         "Which of your holdings are near your buy zone, or can write a covered call?", "WATCHLIST",
         "Deterministic proximity to the zones in longterm_plan.json; not a forecast.",
         "longterm_plan.json", "Radar order"),
    Lens("landmines", "Landmines — avoid or size down",
         "Which names carry a measured negative or an imminent event?", "AVOID",
         "Post-earnings breakdowns (-5% on 2x volume) lagged SPY by -1.16% [-2.19, -0.19] over 20-40d in both "
         "halves. Earnings within 7 days is gap risk, not a forecast.",
         "docs/RESULT_PEAD_EQUITY_20261124.md", "Crash flags first, then days to earnings"),
)

LENS_BY_ID: Dict[str, Lens] = {lz.id: lz for lz in LENSES}

# Which way being on a list points, for lists that only point one way; the others say it per row.
LENS_SIDE: Dict[str, str] = {
    "core_rotation": "bull", "pullbacks": "bull", "leaders": "bull", "revisions": "bull", "insiders": "bull",
    "edgar_quality": "bull", "holdings": "neutral",
}

# Short tag shown on a ticker that a lens lists (coloured by the lens's label).
LENS_TAG: Dict[str, str] = {
    "core_rotation": "CORE", "pullbacks": "PULL", "etf_spreads": "SPRD", "leaders": "LEAD",
    "revisions": "REV", "insiders": "INS", "opt_skew": "OPT", "edgar_events": "EDG",
    "edgar_quality": "QUAL", "holdings": "HOLD", "landmines": "MINE",
}
LENS_TAG_MEANING: Dict[str, str] = {
    "CORE": "core rotation", "PULL": "uptrend pullback", "SPRD": "ETF option spread", "LEAD": "sector leader",
    "REV": "estimate revisions", "INS": "insider cluster", "OPT": "option-implied skew",
    "EDG": "SEC EDGAR event", "QUAL": "SEC buyback/quality", "HOLD": "your holding", "MINE": "landmine",
}

# Tested here and failed. (idea, result, date, source)
NULL_LEDGER: Tuple[Tuple[str, str, str, str], ...] = (
    ("Analyst upgrades/downgrades -> next 2 sessions", "NULL: +0.02% [-0.16, +0.17], n=6,366", "2026-10-14",
     "docs/RESEARCH_FINDINGS.md"),
    ("News event types -> direction", "NULL: +0.15% [-0.41, +0.67] at 2 sessions", "2026-10-14",
     "docs/RESEARCH_FINDINGS.md"),
    ("Earnings-surprise drift", "Real (+0.14%) but ~5x below the options cost hurdle", "2026-10-14",
     "docs/RESEARCH_FINDINGS.md"),
    ("Post-earnings drift (PEAD), 20-40d", "+0.04% excess vs SPY, n=614", "2026-11-24",
     "docs/RESULT_PEAD_EQUITY_20261124.md"),
    ("Non-earnings volume breakouts", "Failed Bonferroni at 5/10/20d on both universes", "2026-11-24",
     "docs/RESULT_NON_EARNINGS_BREAKOUT_20261124.md"),
    ("Pre-earnings run-up (T-10 to T-1)", "-0.01% excess vs SPY (shares)", "2026-11-24",
     "docs/RESULT_PRE_EARNINGS_RUNUP_20261124.md"),
    ("Funded-biotech pre-catalyst run-up", "-0.32% excess vs XBI", "2026-11-24",
     "docs/RESULT_BIOTECH_RUNUP_20261124.md"),
    ("Squeeze momentum (path-managed)", "All arms' CIs span zero", "2026-11-24",
     "docs/RESULT_SQUEEZE_PATH_EQUITY_20261124.md"),
    ("Peer moves -> next-week direction", "NOT_ESTABLISHED", "2026-11-24", "docs/discovery/research_20261124.json"),
    ("VIX -> next-week market direction", "NOT_ESTABLISHED", "2026-11-24", "docs/discovery/research_20261124.json"),
    ("Outlook composite on single names", "NULL: residualized holdout t=0.45", "2026-09-05",
     "docs/OUTLOOK_FEATURE_RESULT_20260905.md"),
    ("Buying options for a 1-3 day swing", "Loses ~8% of premium in 2 sessions, mostly the spread", "2026-10-13",
     "docs/RESEARCH_FINDINGS.md"),
    ("0DTE, 1-7d, 8-30d, 31-60d & 120-240d short premium", "CLOSED on OPRA: 0DTE/1-7d lose money despite 76-81% win rate", "2026-11-27",
     "docs/RESULT_DTE_CURVE_AND_0DTE_OPRA_20261127.md"),
    ("Non-SPY 60-120d O1 spreads (TLT, QQQ, IWM)", "CLOSED on 11yr OPRA (2015-26): SPY remains sole O1 lead", "2026-11-28",
     "docs/RESULT_OPRA_10YR_TLT_QQQ_IWM_20261127.md"),
    ("EDGAR top-20 buyback / GP/A alpha sleeve", "CLOSED: all 3 arms failed vs survivorship-controlled EW_UNIV", "2026-11-27",
     "docs/RESULT_EDGAR_QUALITY_BUYBACKS_20261127.md"),
    ("Late-day fade & premarket/gap share rules", "CLOSED: late-day fade failed opposite sign (-2.60 bps/d)", "2026-11-27",
     "docs/RESULT_INTRADAY_LATE_DAY_AND_OPEN_20261127.md"),
    ("VM Outlook v2 (23-ETF / inv-vol / intra-mo / HAR vol)", "CLOSED: live RV20 16-ETF sleeve unchanged", "2026-11-27",
     "docs/RESULT_VM_OUTLOOK_V2_20261127.md"),
    ("Pullback stock picks vs uptrending same-sector peers", "NULL: -0.01% [-0.19, +0.17] vs uptrend peers", "2026-11-28",
     "docs/RESULT_PULLBACK_PEERS_20261128.md"),
    ("~90d vs ~30d call over same 1-week window", "NULL: +0.59% [-2.96, +4.35] per dollar paid", "2026-11-28",
     "docs/RESULT_LATER_EXPIRY_20261128.md"),
)


# ── helpers ──────────────────────────────────────────────────────────────────


def latest_estimates_snapshot(db_path: str = "data/estimates_archive.db") -> Optional[str]:
    full = repo_path(db_path)
    if not os.path.exists(full):
        return None
    try:
        con = sqlite3.connect(f"file:{full}?mode=ro", uri=True)
        try:
            row = con.execute(
                "SELECT MAX(snap_date) FROM estimate_snapshots WHERE dataset = 'eps_revisions'"
            ).fetchone()
        finally:
            con.close()
        return str(row[0])[:10] if row and row[0] else None
    except sqlite3.Error:
        return None


def _opp_rows(ctx: LensContext, playbooks: Sequence[str]) -> List[LensRow]:
    snap = ctx.snapshot
    if snap is None:
        return []
    out: List[LensRow] = []
    for o in snap.opportunities:
        if o.playbook_id not in playbooks:
            continue
        data_date = (
            o.extra.get("snap_date")
            or o.extra.get("data_date")
            or o.extra.get("seen_date")
            or o.extra.get("scan_date")
        )
        if o.playbook_id == "equity_pullback":
            data_date = data_date or snap.ohlcv_as_of
        data_date = data_date or o.as_of
        label = LABEL_OF_TIER.get(o.evidence_tier)
        if o.playbook_id == "equity_pullback" and o.evidence_tier == "CONTEXT":
            label = "CONTEXT"
        if "TESTED_ON_SPY_ONLY" in o.risk_flags:
            label = "WATCHLIST"
        out.append(LensRow(
            ticker=o.ticker, sector_etf=get_sector_etf(o.ticker),
            why=o.setup_summary, metric_label="", flags=tuple(o.risk_flags),
            as_of=str(data_date)[:10] if data_date else None, playbook_id=o.playbook_id,
            evidence_label=label, side={"LONG": "bull", "SHORT": "bear"}.get(str(o.direction).upper(), "neutral"),
        ))
    return out


def _posture(ctx: LensContext, sec: Optional[str]) -> Optional[str]:
    if not sec:
        return None
    row = ctx.board.row(sec)
    return row.posture if row else None


# ── lens runners ─────────────────────────────────────────────────────────────


def _core_rotation(ctx: LensContext) -> LensResult:
    res = LensResult(LENS_BY_ID["core_rotation"])
    for r in ctx.board.rows:
        if r.weight > 0:
            res.rows.append(LensRow(
                ticker=r.etf, sector_etf=r.etf,
                why=f"Outlook #{r.rank} · weight {r.weight*100:.0f}% · {r.drivers or 'composite ' + str(r.score)}",
                metric_label="weight %", metric=round(r.weight * 100.0, 1), as_of=ctx.board.as_of,
                playbook_id="vol_managed_outlook",
            ))
    if ctx.board.sleeve_cash is not None:
        res.note = (f"Cash/T-bills {ctx.board.sleeve_cash*100:.0f}% · vol scale {ctx.board.sleeve_scale:.2f} "
                    f"(basket RV20 {(ctx.board.basket_rv20 or 0)*100:.1f}%). Rebalance monthly.")
    return res


def _pullbacks(ctx: LensContext) -> LensResult:
    res = LensResult(LENS_BY_ID["pullbacks"])
    for row in _opp_rows(ctx, ("equity_pullback",)):
        post = _posture(ctx, row.sector_etf)
        flags = list(row.flags)
        if post == "FAVOR":
            row.why = f"[sector {row.sector_etf} held by sleeve] " + row.why
        elif post == "AVOID":
            flags.append(f"AVOID_SEC:{row.sector_etf}")
        row.flags = tuple(dict.fromkeys(flags))
        res.rows.append(row)
    if ctx.spy_above_200d is False:
        res.note = "SPY is below its 200-day average: this playbook lost money in the 2018 and 2022 bear years."
    if ctx.snapshot is None:
        res.note = "No Radar snapshot cached — press Refresh."
    return res


def _etf_spreads(ctx: LensContext) -> LensResult:
    res = LensResult(LENS_BY_ID["etf_spreads"])
    res.rows = _opp_rows(ctx, ("etf_wide_spread", "etf_bear_call"))
    if not res.rows:
        res.note = "None cached. Live quotes: [o] in the TUI or `opt radar --live-options` (market hours)."
    return res


def _leaders(ctx: LensContext, *, top_sectors: int = 5, limit: int = 25, extended_pct: float = 15.0) -> LensResult:
    res = LensResult(LENS_BY_ID["leaders"])
    from .sectors import sector_members

    ranked = [r for r in ctx.board.rows if r.rank is not None and r.etf in _sector_etfs()]
    chosen = [r.etf for r in sorted(ranked, key=lambda r: r.rank or 99)[:top_sectors]]
    seen: Dict[str, LensRow] = {}
    for sec in chosen:
        sec_row = ctx.board.row(sec)
        sec_rank = sec_row.rank if sec_row is not None else "?"
        for sym in sector_members(sec, ctx.ohlcv):
            if sym in seen:
                continue
            ds, cs, _ = ctx.ohlcv[sym]
            c = np.asarray(cs, dtype=float)
            if len(c) < 253:
                continue
            m12 = float(c[-22] / c[-253] - 1.0)
            s200 = float(np.mean(c[-200:]))
            s50 = float(np.mean(c[-50:]))
            if m12 <= 0 or c[-1] <= s200:
                continue
            ext = (c[-1] / s50 - 1.0) * 100.0
            flags: List[str] = []
            if ext > extended_pct:
                flags.append(f"EXTENDED:+{ext:.0f}%>50d")
            if sym in ctx.crash_flags:
                flags.append(ctx.crash_flags[sym])
            if ctx.earnings_days.get(sym, 99) <= 7:
                flags.append(f"EARN:{ctx.earnings_days[sym]}d")
            seen[sym] = LensRow(
                ticker=sym, sector_etf=sec,
                why=f"12-1m {m12*100:+.0f}% · {((c[-1]/s200)-1)*100:+.0f}% vs 200d · in #{sec_rank} {sec}",
                metric_label="12-1m %", metric=round(m12 * 100.0, 1), flags=tuple(flags), as_of=str(ds[-1]),
            )
    res.rows = sorted(seen.values(), key=lambda r: -(r.metric or 0.0))[:limit]
    res.note = f"Universe: archived names in the top-{top_sectors} Outlook sectors ({', '.join(chosen)}), above their 200d, 12-1m > 0."
    if ctx.spy_above_200d is False:
        res.note += " SPY is below its 200d — momentum has historically crashed in rebounds after bear markets."
    return res


def _sector_etfs() -> frozenset:
    from .sectors import _SECTOR_ETFS

    return _SECTOR_ETFS


def _revisions(ctx: LensContext, *, threshold: float = 0.35, limit: int = 25) -> LensResult:
    res = LensResult(LENS_BY_ID["revisions"])
    for sym, b in sorted(ctx.rev_breadth.items(), key=lambda kv: -kv[1]):
        if b < threshold or _is_fund(sym):
            continue
        res.rows.append(LensRow(
            ticker=sym, sector_etf=get_sector_etf(sym),
            why=f"30d estimate-revision breadth {b:+.2f} (share of up-minus-down revisions)",
            metric_label="breadth", metric=round(b, 3), as_of=ctx.rev_as_of,
        ))
        if len(res.rows) >= limit:
            break
    if not ctx.rev_breadth:
        res.note = "No revision breadth available from data/estimates_archive.db."
    return res


def _insiders(ctx: LensContext) -> LensResult:
    res = LensResult(LENS_BY_ID["insiders"])
    rows: List[LensRow] = []
    seen: set[str] = set()
    # Primary: persistent opportunistic Form 4 store (`data/insider_store.db`)
    try:
        from src.insider.store import load_insider_rollups

        for r in load_insider_rollups(min_score=0.5, limit=25):
            tk = str(r.get("ticker") or "").upper()
            if not tk or tk in seen:
                continue
            seen.add(tk)
            n_b = int(r.get("n_opportunistic_buyers") or r.get("n_buyers") or 0)
            val = float(r.get("buy_value") or 0.0)
            bits = [f"{r.get('label', 'INSIDER')} · {n_b} buyer{'s' if n_b != 1 else ''} · ${val:,.0f}"]
            flags: List[str] = [f"INSIDERx{n_b}"] if n_b >= 2 else []
            if r.get("has_c_suite"):
                bits.append("CEO/CFO")
                flags.append("C_SUITE_BUY")
            if r.get("median_stake_increase_pct") is not None:
                bits.append(f"+{float(r['median_stake_increase_pct']):.0f}% stake")
            if r.get("dist_52w_high_pct") is not None and float(r["dist_52w_high_pct"]) <= -15.0:
                bits.append(f"{float(r['dist_52w_high_pct']):.0f}% vs 52w hi")
            rows.append(
                LensRow(
                    ticker=tk,
                    sector_etf=get_sector_etf(tk),
                    why=" · ".join(bits),
                    metric_label="buy $",
                    metric=round(val, 0),
                    flags=tuple(flags),
                    as_of=str(r.get("latest_filed_date") or r.get("as_of") or "")[:10] or None,
                    playbook_id="insider_cluster",
                    side="bull",
                )
            )
    except Exception:
        pass
    for opp_row in _opp_rows(ctx, ("insider_cluster",)):
        if opp_row.ticker not in seen:
            seen.add(opp_row.ticker)
            rows.append(opp_row)
    res.rows = rows
    if not rows:
        res.note = "No cached opportunistic insider buys yet — run `opt alpha insiders --refresh`."
    return res


def _opt_skew(ctx: LensContext, *, limit: int = 20) -> LensResult:
    from src.alpha.options_for_shares import scan_option_signals_for_shares

    res = LensResult(LENS_BY_ID["opt_skew"])
    sigs = scan_option_signals_for_shares(chain_db=ctx.chain_db)
    if not sigs:
        res.note = "No archived option chains in data/chain_archive.db — run `opt alpha archive-chains`."
        return res
    interesting = [
        s for s in sigs
        if s.signal_label != "NEUTRAL" or s.htb_flag or s.skew_velocity_label != "NONE"
    ]
    chosen = interesting[:limit] if interesting else [s for s in sigs if s.cw_iv_spread_vp is not None][:10]
    for s in chosen:
        cw = f"{s.cw_iv_spread_vp:+.2f}vp" if s.cw_iv_spread_vp is not None else "—"
        sm = f"{s.put_smirk_vp:+.2f}vp" if s.put_smirk_vp is not None else "—"
        gx = f"GEX {s.net_gex_m:+.1f}M" if s.net_gex_m is not None else ""
        br = f"Borrow ~{s.implied_borrow_pct:.1f}%" if s.htb_flag and s.implied_borrow_pct is not None else ""
        vl = s.skew_velocity_label if s.skew_velocity_label != "NONE" else ""
        flags: List[str] = []
        if s.signal_label == "CRASH_SMIRK_AVOID":
            flags.append("CRASH_SMIRK_AVOID")
        if s.gex_regime == "NEGATIVE_GEX":
            flags.append("NEG_GEX")
        if s.htb_flag:
            flags.append("HTB_IMPLIED_BORROW")
        if s.skew_velocity_label != "NONE":
            flags.append(s.skew_velocity_label)
        why_parts = [f"{s.signal_label} · CW spread {cw} · Put smirk {sm}"]
        if gx:
            why_parts.append(gx)
        if br:
            why_parts.append(br)
        if vl:
            why_parts.append(vl)
        row_side = {"BULL_FLOW_SHARES": "bull", "CRASH_SMIRK_AVOID": "bear"}.get(s.signal_label, "neutral")
        if row_side == "neutral":
            if s.skew_velocity_label == "CALL_SKEW_SURGE":
                row_side = "bull"
            elif s.skew_velocity_label == "PUT_SMIRK_SURGE":
                row_side = "bear"
            elif s.htb_flag or s.skew_velocity_label == "TERM_INVERT_NON_EARNINGS":
                row_side = "risk"
        res.rows.append(
            LensRow(
                ticker=s.ticker,
                sector_etf=get_sector_etf(s.ticker),
                why=" · ".join(why_parts),
                metric_label="CW spread vp",
                metric=s.cw_iv_spread_vp,
                flags=tuple(flags),
                as_of=s.snap_date,
                side=row_side,
            )
        )
    if not interesting:
        res.note = "No extreme skew triggers today; showing top archived names by Cremers-Weinbaum IV spread."
    return res


def _edgar_events(ctx: LensContext, *, limit: int = 25) -> LensResult:
    from src.alpha.edgar_events import load_cached_edgar_events

    res = LensResult(LENS_BY_ID["edgar_events"])
    evs = load_cached_edgar_events(db_path=ctx.edgar_db, limit=limit)
    for e in evs:
        if not e.ticker:
            continue
        res.rows.append(
            LensRow(
                ticker=e.ticker,
                sector_etf=get_sector_etf(e.ticker),
                why=f"[{e.event_type}] {e.summary} · seen {e.fetched_at[:10]}",
                metric_label="metric",
                metric=e.metric_value,
                flags=(),
                as_of=e.filed_date,
            )
        )
    if not evs:
        res.note = "No cached SEC EDGAR events yet — run `opt alpha edgar --refresh` (free SEC API)."
    elif not res.rows:
        res.note = "Cached filings exist without a resolved ticker. See the raw EDGAR event list in Lab."
    return res


def _edgar_quality(ctx: LensContext, *, limit: int = 25) -> LensResult:
    from src.alpha.edgar_events import load_quality_buyback_leaders

    res = LensResult(LENS_BY_ID["edgar_quality"])
    rows = load_quality_buyback_leaders(limit=limit)
    for r in rows:
        tk = str(r.get("ticker") or "").upper()
        if not tk:
            continue
        bb = r.get("net_buyback_pct")
        gpa = r.get("gross_profit_assets_pct")
        fcf = r.get("fcf_assets_pct")
        parts = [f"Net buyback {float(bb):+.1f}%" if bb is not None else "Net buyback —"]
        if gpa is not None:
            parts.append(f"GP/A {float(gpa):.1f}%")
        if fcf is not None:
            parts.append(f"FCF/A {float(fcf):.1f}%")
        res.rows.append(
            LensRow(
                ticker=tk,
                sector_etf=get_sector_etf(tk),
                why=" · ".join(parts),
                metric_label="buyback %",
                metric=float(bb) if bb is not None else None,
                flags=(),
                as_of=str(r.get("filed_date") or "")[:10] or None,
            )
        )
    if not res.rows:
        res.note = "No cached SEC fundamentals yet — run `opt alpha fundamentals --refresh` (free SEC XBRL)."
    return res


def _holdings(ctx: LensContext) -> LensResult:
    res = LensResult(LENS_BY_ID["holdings"])
    res.rows = _opp_rows(ctx, ("holdings_buy_zone", "covered_call_holdings"))
    if not res.rows:
        res.note = "Nothing near a buy zone (zones live in longterm_plan.json)."
    return res


def _landmines(ctx: LensContext, *, earn_days: int = 7) -> LensResult:
    res = LensResult(LENS_BY_ID["landmines"])
    rows: List[LensRow] = []
    for sym, flag in ctx.crash_flags.items():
        rows.append(LensRow(ticker=sym, sector_etf=get_sector_etf(sym),
                            why=f"{flag}: post-earnings breakdown (measured -1.16% vs SPY after)",
                            metric_label="kind", metric=0.0, flags=(flag,), side="bear"))
    for sym, d in ctx.earnings_days.items():
        if d <= earn_days and sym in ctx.ohlcv and sym not in ctx.crash_flags:
            rows.append(LensRow(ticker=sym, sector_etf=get_sector_etf(sym),
                                why=f"Earnings in {d} day(s): gap risk — don't hold a swing or short premium through it",
                                metric_label="days", metric=float(d), flags=(f"EARN:{d}d",), side="risk"))
    # SEC EDGAR structural landmine filings (4.02 restatement, 4.01 auditor, 5.02 C-suite exit, 424B5 ATM dilution, deal cap)
    try:
        from src.alpha.edgar_events import LANDMINE_DESC, load_edgar_landmines

        seen_lm = {r.ticker for r in rows}
        for ev in load_edgar_landmines(db_path=ctx.edgar_db, max_age_days=45, limit=20):
            sym = ev.ticker.upper()
            if not sym or sym in seen_lm:
                continue
            if ctx.ohlcv and sym not in ctx.ohlcv:
                continue
            seen_lm.add(sym)
            rows.append(
                LensRow(
                    ticker=sym,
                    sector_etf=get_sector_etf(sym),
                    why=f"{LANDMINE_DESC.get(ev.event_type, ev.event_type)} ({ev.filed_date})",
                    metric_label="filing",
                    metric=1.0,
                    flags=(ev.event_type,),
                    side="risk" if ev.event_type in ("MERGER_ARB_DEAL", "FORM_144_SALE", "SHELF_S3") else "bear",
                    as_of=ev.filed_date,
                )
            )
    except Exception:
        pass
    # Study 2D anti-dilution landmine overlay (Q1 heavy diluters trailed EW_UNIV by -2.02%/yr)
    try:
        from src.alpha.edgar_events import load_heavy_diluters

        seen_lm = {r.ticker for r in rows}
        for drow in load_heavy_diluters(max_buyback_pct=-3.0, limit=15):
            sym = str(drow.get("ticker") or "").upper()
            if not sym or sym in seen_lm or sym not in ctx.ohlcv:
                continue
            bb = float(drow.get("net_buyback_pct") or 0.0)
            rows.append(
                LensRow(
                    ticker=sym,
                    sector_etf=get_sector_etf(sym),
                    why=f"Heavy share dilution ({bb:+.1f}%/yr net share count) — Study 2D Q1 diluters trailed -2.0%/yr",
                    metric_label="dilut%",
                    metric=abs(bb),
                    flags=("HIGH_DILUTION",),
                    side="bear",
                    as_of=str(drow.get("filed_date") or "")[:10] or None,
                )
            )
    except Exception:
        pass
    res.rows = sorted(rows, key=lambda r: (r.metric_label != "kind", r.metric_label == "dilut%", r.metric or 0.0, r.ticker))
    return res


_RUNNERS: Dict[str, Callable[[LensContext], LensResult]] = {
    "core_rotation": _core_rotation, "pullbacks": _pullbacks, "etf_spreads": _etf_spreads,
    "leaders": _leaders, "revisions": _revisions, "insiders": _insiders,
    "opt_skew": _opt_skew, "edgar_events": _edgar_events, "edgar_quality": _edgar_quality,
    "holdings": _holdings, "landmines": _landmines,
}


def build_context(ohlcv: OhlcvMap, board: SectorBoard, snapshot: Optional[RadarSnapshot] = None,
                  *, estimates_db: str = "data/estimates_archive.db",
                  chain_db: str = "data/chain_archive.db",
                  edgar_db: str = "data/edgar_events.db") -> LensContext:
    """Collect the shared inputs once (earnings, crash flags, revision breadth). Failure-isolated."""
    from src.radar.scanners import (
        _load_latest_rev_breadth,
        _load_recent_post_earnings_crashes,
        _load_upcoming_earnings_map,
    )

    ctx = LensContext(ohlcv=ohlcv, board=board, snapshot=snapshot, chain_db=chain_db, edgar_db=edgar_db)
    try:
        ctx.earnings_days = {k: int(v) for k, v in (_load_upcoming_earnings_map() or {}).items()}
    except Exception:
        pass
    try:
        ctx.crash_flags = dict(_load_recent_post_earnings_crashes(ohlcv) or {})
    except Exception:
        pass
    try:
        ctx.rev_breadth = {k: float(v) for k, v in (_load_latest_rev_breadth(db_path=estimates_db) or {}).items()}
        ctx.rev_as_of = latest_estimates_snapshot(estimates_db)
    except Exception:
        pass
    return ctx


def run_lens(lens_id: str, ctx: LensContext) -> LensResult:
    fn = _RUNNERS.get(lens_id)
    if fn is None:
        raise KeyError(f"unknown lens {lens_id!r}; choose from {', '.join(_RUNNERS)}")
    try:
        return fn(ctx)
    except Exception as exc:  # one broken input must not blank the whole hub
        return LensResult(LENS_BY_ID[lens_id], note=f"unavailable: {str(exc)[:80]}")


def run_lenses(ctx: LensContext, ids: Optional[Sequence[str]] = None) -> List[LensResult]:
    return [run_lens(i, ctx) for i in (ids or [lz.id for lz in LENSES])]


def lens_hits(ticker: str, results: Sequence[LensResult]) -> List[Tuple[str, str]]:
    """[(lens title, label)] for every lens that lists `ticker`."""
    sym = ticker.upper()
    return list(dict.fromkeys(
        (r.lens.title, x.evidence_label or r.lens.label)
        for r in results for x in r.rows if x.ticker == sym
    ))


def lens_hit_sides(ticker: str, results: Sequence[LensResult]) -> Dict[Tuple[str, str], str]:
    """{(lens title, label): side} for the entries of `lens_hits`; "neutral" when one lens lists it both ways."""
    sym = ticker.upper()
    out: Dict[Tuple[str, str], str] = {}
    for r in results:
        for x in r.rows:
            if x.ticker != sym:
                continue
            key = (r.lens.title, x.evidence_label or r.lens.label)
            side = LENS_SIDE.get(r.lens.id) or x.side
            out[key] = side if out.get(key, side) == side else "neutral"
    return out


def tags_by_ticker(results: Sequence[LensResult]) -> Dict[str, List[Tuple[str, str]]]:
    """{ticker: [(short tag, label), ...]} across all lens results, in lens order."""
    out: Dict[str, List[Tuple[str, str]]] = {}
    for r in results:
        tag = LENS_TAG.get(r.lens.id, r.lens.id.upper())
        for x in r.rows:
            lst = out.setdefault(x.ticker, [])
            tagged = (tag, x.evidence_label or r.lens.label)
            if tagged not in lst:
                lst.append(tagged)
    return out


__all__ = [
    "LABEL_OF_TIER", "LENS_TAG", "LENS_TAG_MEANING", "tags_by_ticker", "Lens", "LensRow", "LensResult", "LensContext", "LENSES", "LENS_BY_ID", "NULL_LEDGER",
    "build_context", "run_lens", "run_lenses", "lens_hits", "lens_hit_sides", "latest_estimates_snapshot",
]
