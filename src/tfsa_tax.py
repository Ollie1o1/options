"""Canadian Wealthsimple TFSA Tax-Drag Calculator, ETF Equivalents & CRA Safety Meter (`src/tfsa_tax.py`).

Two Canadian-specific TFSA realities that directly improve net compounding:
  1. **15% IRS US Dividend Withholding Tax:** Unlike an RRSP (treaty-exempt), US-listed
     equity/sector ETF dividends paid into a Canadian TFSA suffer a non-recoverable 15%
     IRS withholding tax. Capital gains and covered-call/long-option gains are 0% taxed.
     Comparing US ETFs against Canadian swap/total-return or T-bill equivalents (`UBIL.U`,
     `CASH.TO`, `CBIL.TO`, `HXS`, `HXQ`, CDRs in `cdr_map.json`) quantifies the exact drag.
  2. **CRA "Carrying on a Business" Safety Guard:** Frequent short-term trading inside a TFSA
     risks CRA re-characterizing tax-free gains as 100% taxable business income. Monitoring
     annual trade count, average holding period, short-term (<5d) turnover, and annual TFSA
     contribution room keeps the account safely in investor territory.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.paths import repo_path

US_DIVIDEND_WITHHOLDING_RATE = 0.15
WS_CAD_FX_FEE_RATE = 0.015
WS_PREMIUM_FREE_USD_THRESHOLD = 100_000.0
# Dollars traded a year per dollar held, buys plus sells: VM_OUTLOOK_TOP3 over 2006-2026
# (reports/backtest_vol_managed_outlook_20261124.json, extended_2006_2026.stats.VM_OUTLOOK_TOP3.ann_turnover).
SLEEVE_ANNUAL_TURNOVER = 7.2266
# SPDR Select Sector ETFs (XL*) go ex-dividend quarterly near the 3rd Monday of Mar/Jun/Sep/Dec.
_SPDR_QUARTERLY_ETFS = frozenset({"XLE", "XLP", "XLU", "XLRE", "XLV", "XLF", "XLI", "XLB", "XLK", "XLY", "XLC"})


def estimate_wealthsimple_fx_economics(
    *,
    account_usd: float,
    rebalance_turnover_usd: float,
    ws_usd_account: bool = True,
    ws_usd_monthly_fee_usd: float = 10.0,
    fx_fee_rate: float = WS_CAD_FX_FEE_RATE,
    rebalances_per_year: int = 12,
    annual_turnover_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Compare Wealthsimple USD account ($10/mo, $0 at $100k+) vs 1.5% CAD FX fee on a year's turnover.

    Pass `annual_turnover_usd` when it is known. Without it one rebalance is multiplied out to a year, which
    overstates the year when that rebalance is the first deployment and understates it in a quiet month.
    """
    acct = max(0.0, float(account_usd))
    this_rebal = max(0.0, float(rebalance_turnover_usd))
    per_year = max(1, int(rebalances_per_year))
    annual_turnover = max(0.0, float(annual_turnover_usd)) if annual_turnover_usd is not None else this_rebal * per_year
    turn = annual_turnover / per_year
    cad_fx_this_rebal = round(this_rebal * fx_fee_rate, 2)
    cad_fx_annual = round(annual_turnover * fx_fee_rate, 2)
    premium_free = acct >= WS_PREMIUM_FREE_USD_THRESHOLD
    usd_sub_monthly = 0.0 if premium_free else max(0.0, float(ws_usd_monthly_fee_usd))
    usd_sub_annual = round(usd_sub_monthly * 12.0, 2)
    breakeven_monthly_turn = round(usd_sub_monthly / fx_fee_rate, 2) if fx_fee_rate > 0 else 0.0
    annual_savings = round(cad_fx_annual - usd_sub_annual, 2)
    active_annual_cost = usd_sub_annual if ws_usd_account else cad_fx_annual
    mode_label = (
        "Wealthsimple USD (Premium $0/mo)"
        if (ws_usd_account and premium_free)
        else (f"Wealthsimple USD (${usd_sub_monthly:.0f}/mo)" if ws_usd_account else "Wealthsimple CAD (1.5% FX/leg)")
    )
    if ws_usd_account:
        verdict = (
            f"USD account saves ~${annual_savings:,.0f}/yr vs 1.5% CAD FX (est. ${cad_fx_annual:,.0f}/yr FX vs ${usd_sub_annual:,.0f}/yr sub)."
            if annual_savings >= 0
            else f"At this turnover (${turn:,.0f}/mo < ${breakeven_monthly_turn:,.0f}/mo breakeven), USD sub (${usd_sub_annual:,.0f}/yr) exceeds CAD FX (${cad_fx_annual:,.0f}/yr) by ${abs(annual_savings):,.0f}/yr."
        )
    else:
        verdict = (
            f"CAD 1.5% FX costs ~${cad_fx_this_rebal:,.2f} this rebalance (~${cad_fx_annual:,.0f}/yr); switching to $10/mo USD account saves ~${annual_savings:,.0f}/yr."
            if annual_savings > 0
            else f"CAD 1.5% FX (~${cad_fx_this_rebal:,.2f} this rebalance, ~${cad_fx_annual:,.0f}/yr) is cheaper than $10/mo USD sub at low turnover."
        )
    return {
        "mode": mode_label,
        "ws_usd_account": bool(ws_usd_account),
        "premium_free_tier": premium_free,
        "usd_sub_annual_usd": usd_sub_annual,
        "cad_fx_this_rebalance_usd": cad_fx_this_rebal,
        "cad_fx_annual_est_usd": cad_fx_annual,
        "annual_savings_usd": annual_savings,
        "breakeven_monthly_turnover_usd": breakeven_monthly_turn,
        "active_annual_cost_usd": active_annual_cost,
        "verdict": verdict,
    }


def check_ex_div_wht_warnings(
    buy_orders_usd: Dict[str, float],
    *,
    account_type: str = "tfsa",
    today: Optional[dt.date] = None,
) -> List[Dict[str, Any]]:
    """Warn when buying high-yield US ETFs inside a TFSA right around quarterly ex-dividend windows."""
    if str(account_type or "tfsa").lower() != "tfsa":
        return []
    cur = today or dt.date.today()
    # SPDR quarterly ex-dividend dates cluster around day 14..24 of Mar/Jun/Sep/Dec.
    in_spdr_window = cur.month in (3, 6, 9, 12) and 10 <= cur.day <= 24
    warnings: List[Dict[str, Any]] = []
    for tk, usd in sorted(buy_orders_usd.items()):
        sym = str(tk).upper().strip()
        amt = float(usd or 0.0)
        if amt <= 0:
            continue
        info = ETF_YIELD_ESTIMATES.get(sym)
        if not info or not info.get("us_withholding"):
            continue
        y_pct = float(info.get("yield_pct") or 0.0)
        if y_pct < 2.0:
            continue
        qtr_wht_usd = round(amt * (y_pct / 100.0 / 4.0) * US_DIVIDEND_WITHHOLDING_RATE, 2)
        annual_wht_usd = round(amt * (y_pct / 100.0) * US_DIVIDEND_WITHHOLDING_RATE, 2)
        imminent = in_spdr_window and sym in _SPDR_QUARTERLY_ETFS
        if imminent:
            note = (
                f"{sym} (~{y_pct:.1f}% yield) is in its quarterly Mar/Jun/Sep/Dec ex-div window — "
                f"buying before ex-div triggers ~${qtr_wht_usd:.2f} instant 15% US WHT (alt: {info.get('cad_alt', '—')})."
            )
            warnings.append({
                "ticker": sym,
                "imminent_ex_div": True,
                "est_yield_pct": y_pct,
                "quarterly_wht_usd": qtr_wht_usd,
                "annual_wht_usd": annual_wht_usd,
                "cad_alternative": str(info.get("cad_alt") or "—"),
                "note": note,
            })
        elif annual_wht_usd >= 5.0:
            warnings.append({
                "ticker": sym,
                "imminent_ex_div": False,
                "est_yield_pct": y_pct,
                "quarterly_wht_usd": qtr_wht_usd,
                "annual_wht_usd": annual_wht_usd,
                "cad_alternative": str(info.get("cad_alt") or "—"),
                "note": f"{sym} (~{y_pct:.1f}% yield) incurs ~${annual_wht_usd:.2f}/yr 15% US dividend WHT in TFSA (alt: {info.get('cad_alt', '—')}).",
            })
    return warnings

# Approximate trailing annual dividend yields for common TFSA Core ETFs & T-bill ETFs
# (descriptive estimates used to quantify 15% IRS withholding drag in a TFSA).
ETF_YIELD_ESTIMATES: Dict[str, Dict[str, Any]] = {
    "SGOV": {"yield_pct": 4.3, "us_withholding": False, "note": "US T-bill interest (portfolio-interest exempt / 0% WHT on qualified interest distributions; verify broker slip)", "cad_alt": "UBIL.U / CBIL.TO / CASH.TO"},
    "BIL":  {"yield_pct": 4.3, "us_withholding": False, "note": "US T-bill interest (typically 0% WHT; verify broker slip)", "cad_alt": "UBIL.U / CBIL.TO"},
    "CBIL.TO": {"yield_pct": 3.4, "us_withholding": False, "note": "Canadian T-bill ETF (0% US WHT, CAD)", "cad_alt": "CASH.TO"},
    "CASH.TO": {"yield_pct": 3.5, "us_withholding": False, "note": "Canadian HISA ETF (0% US WHT, CAD)", "cad_alt": "CBIL.TO"},
    "UBIL.U": {"yield_pct": 4.2, "us_withholding": False, "note": "Canadian-domiciled USD T-bill ETF (0% US WHT, USD)", "cad_alt": "SGOV"},
    "SPY":  {"yield_pct": 1.25, "us_withholding": True, "note": "15% WHT on ~1.25% div = ~19 bps/yr drag", "cad_alt": "HXS.TO / VFV.TO"},
    "QQQ":  {"yield_pct": 0.60, "us_withholding": True, "note": "15% WHT on ~0.60% div = ~9 bps/yr drag (minimal)", "cad_alt": "HXQ.TO / QQC.TO"},
    "IWM":  {"yield_pct": 1.35, "us_withholding": True, "note": "15% WHT on ~1.35% div = ~20 bps/yr drag", "cad_alt": "—"},
    "XLK":  {"yield_pct": 0.65, "us_withholding": True, "note": "Low dividend (~10 bps/yr drag)", "cad_alt": "—"},
    "XLF":  {"yield_pct": 1.55, "us_withholding": True, "note": "Moderate dividend (~23 bps/yr drag)", "cad_alt": "ZEB.TO (CAD banks)"},
    "XLE":  {"yield_pct": 3.25, "us_withholding": True, "note": "High dividend (~49 bps/yr TFSA drag)", "cad_alt": "XEG.TO (CAD energy, 0% US WHT)"},
    "XLV":  {"yield_pct": 1.55, "us_withholding": True, "note": "Moderate dividend (~23 bps/yr drag)", "cad_alt": "—"},
    "XLI":  {"yield_pct": 1.40, "us_withholding": True, "note": "Moderate dividend (~21 bps/yr drag)", "cad_alt": "—"},
    "XLP":  {"yield_pct": 2.65, "us_withholding": True, "note": "Higher dividend (~40 bps/yr TFSA drag)", "cad_alt": "—"},
    "XLY":  {"yield_pct": 0.75, "us_withholding": True, "note": "Low dividend (~11 bps/yr drag)", "cad_alt": "—"},
    "XLU":  {"yield_pct": 3.10, "us_withholding": True, "note": "High dividend (~47 bps/yr TFSA drag)", "cad_alt": "ZUT.TO (CAD util, 0% US WHT)"},
    "XLB":  {"yield_pct": 1.90, "us_withholding": True, "note": "Moderate dividend (~29 bps/yr drag)", "cad_alt": "—"},
    "XLRE": {"yield_pct": 3.40, "us_withholding": True, "note": "High REIT dividend (~51 bps/yr TFSA drag)", "cad_alt": "XRE.TO (CAD REIT)"},
    "XLC":  {"yield_pct": 0.90, "us_withholding": True, "note": "Low dividend (~14 bps/yr drag)", "cad_alt": "—"},
    "SMH":  {"yield_pct": 0.50, "us_withholding": True, "note": "Very low dividend (~8 bps/yr drag)", "cad_alt": "—"},
    "GLD":  {"yield_pct": 0.00, "us_withholding": False, "note": "No dividend (0% WHT drag)", "cad_alt": "PHYS.TO"},
    "SLV":  {"yield_pct": 0.00, "us_withholding": False, "note": "No dividend (0% WHT drag)", "cad_alt": "PSLV.TO"},
    "TLT":  {"yield_pct": 4.20, "us_withholding": False, "note": "US Treasury interest (typically portfolio-interest exempt)", "cad_alt": "ZTL.TO"},
}


def load_cdr_map(path: str = "cdr_map.json") -> Dict[str, str]:
    full = Path(repo_path(path))
    if not full.is_file():
        return {}
    try:
        raw = json.loads(full.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {str(k).upper(): str(v).upper() for k, v in raw.items() if not str(k).startswith("_")}
    except (OSError, ValueError):
        pass
    return {}


@dataclass(frozen=True)
class TaxDragRow:
    ticker: str
    position_usd: float
    est_yield_pct: float
    withholding_bps: float
    annual_drag_usd: float
    cad_alternative: str
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TfsaSafetyReport:
    account_type: str
    total_tax_drag_usd_yr: float
    weighted_tax_drag_bps: float
    tax_drag_rows: List[TaxDragRow] = field(default_factory=list)
    trades_ytd: int = 0
    closed_trades_ytd: int = 0
    avg_hold_days: Optional[float] = None
    short_hold_trades_lt5d: int = 0
    cra_status: str = "SAFE_INVESTOR"   # "SAFE_INVESTOR" | "WATCH_CADENCE" | "HIGH_TURNOVER_RISK"
    cra_notes: List[str] = field(default_factory=list)
    room_cad: Optional[float] = None
    contributed_ytd_cad: float = 0.0
    room_remaining_cad: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "tax_drag_rows": [r.to_dict() for r in self.tax_drag_rows],
        }


def estimate_tfsa_tax_drag(
    allocations_usd: Dict[str, float],
    *,
    cdr_map: Optional[Dict[str, str]] = None,
) -> Tuple[List[TaxDragRow], float, float]:
    """Compute per-ticker and total annual 15% US dividend withholding drag inside a Canadian TFSA."""
    cdrs = cdr_map if cdr_map is not None else load_cdr_map()
    rows: List[TaxDragRow] = []
    total_usd = 0.0
    total_drag = 0.0

    for tk, val in sorted(allocations_usd.items(), key=lambda x: -x[1]):
        sym = str(tk).upper().strip()
        pos_usd = max(0.0, float(val or 0.0))
        if not sym or pos_usd <= 0:
            continue
        total_usd += pos_usd
        info = ETF_YIELD_ESTIMATES.get(sym)
        if info is not None:
            y_pct = float(info["yield_pct"])
            applies = bool(info["us_withholding"])
            alt = str(info.get("cad_alt") or cdrs.get(sym) or "—")
            note = str(info.get("note") or "")
        else:
            is_cad = sym.endswith(".TO") or sym.endswith(".NE") or sym.endswith(".V")
            y_pct = 1.2 if not is_cad else 2.0
            applies = not is_cad
            alt = cdrs.get(sym, "—")
            note = (
                "Canadian-listed (0% US WHT)"
                if is_cad
                else (f"Est. US equity (~1.2% div · CDR alt: {alt})" if alt != "—" else "Est. US equity (~1.2% div · 15% WHT)")
            )

        drag_bps = round(y_pct * US_DIVIDEND_WITHHOLDING_RATE * 100.0, 1) if applies else 0.0
        drag_usd = round(pos_usd * (drag_bps / 10000.0), 2)
        total_drag += drag_usd
        rows.append(
            TaxDragRow(
                ticker=sym,
                position_usd=round(pos_usd, 2),
                est_yield_pct=y_pct,
                withholding_bps=drag_bps,
                annual_drag_usd=drag_usd,
                cad_alternative=alt,
                note=note,
            )
        )

    weighted_bps = round((total_drag / total_usd) * 10000.0, 1) if total_usd > 0 else 0.0
    return rows, round(total_drag, 2), weighted_bps


def compute_tfsa_safety_report(
    *,
    profile: Any,
    core_allocation: Sequence[Dict[str, Any]] = (),
    equity_picks: Sequence[Dict[str, Any]] = (),
    today: Optional[dt.date] = None,
) -> TfsaSafetyReport:
    """Build complete Canadian TFSA tax-drag + CRA turnover + contribution-room safety report."""
    now_d = today or dt.date.today()
    year_prefix = f"{now_d.year}-"

    # 1. Estimate USD allocations for tax-drag calculation
    alloc_usd: Dict[str, float] = {}
    acct_usd = float(getattr(profile, "tfsa_usd", 5000.0) or 5000.0)
    cash_etf = str(getattr(profile, "cash_etf", "SGOV") or "SGOV").upper()
    for c in core_allocation or []:
        tk = str(c.get("ticker") or "").upper()
        w = float(c.get("target_weight") or 0.0)
        if not tk or w <= 0:
            continue
        eff_tk = cash_etf if tk == "CASH" else tk
        alloc_usd[eff_tk] = alloc_usd.get(eff_tk, 0.0) + acct_usd * w
    for p in equity_picks or []:
        if str(p.get("status") or "").upper() == "OPEN":
            tk = str(p.get("ticker") or "").upper()
            px = float(p.get("current_price") or p.get("entry_price") or 0.0)
            sh = float(p.get("shares") or 0.0)
            if tk and px > 0 and sh > 0:
                # Avoid double-counting ETFs already sized inside core_allocation
                if tk in alloc_usd:
                    alloc_usd[tk] = max(alloc_usd[tk], px * sh)
                else:
                    alloc_usd[tk] = px * sh

    drag_rows, total_drag, weighted_bps = estimate_tfsa_tax_drag(alloc_usd)

    # 2. CRA activity / holding-period turnover telemetry (YTD)
    trades_ytd = 0
    closed_ytd = 0
    hold_days: List[int] = []
    short_lt5d = 0
    for p in equity_picks or []:
        d_ent = str(p.get("date") or "")[:10]
        if d_ent.startswith(year_prefix):
            trades_ytd += 1
        st = str(p.get("status") or "").upper()
        d_ex = str(p.get("exit_date") or "")[:10]
        if st == "CLOSED" and (d_ent.startswith(year_prefix) or d_ex.startswith(year_prefix)):
            closed_ytd += 1
            try:
                days = max(0, (dt.date.fromisoformat(d_ex) - dt.date.fromisoformat(d_ent)).days)
                hold_days.append(days)
                if days < 5:
                    short_lt5d += 1
            except ValueError:
                pass

    avg_hold = round(sum(hold_days) / len(hold_days), 1) if hold_days else None
    notes: List[str] = []
    cra_status = "SAFE_INVESTOR"

    if trades_ytd >= 60 or (closed_ytd >= 10 and short_lt5d / max(closed_ytd, 1) >= 0.50):
        cra_status = "HIGH_TURNOVER_RISK"
        notes.append(
            f"High short-term cadence ({trades_ytd} YTD trades, {short_lt5d} closed <5d) — CRA can audit frequent TFSA trading as business income."
        )
    elif trades_ytd >= 25 or (avg_hold is not None and avg_hold < 14.0 and closed_ytd >= 5):
        cra_status = "WATCH_CADENCE"
        notes.append(
            f"Moderate TFSA turnover ({trades_ytd} YTD trades, avg hold {avg_hold}d) — prefer monthly VM_OUTLOOK rotation & 20–90d thesis holds."
        )
    else:
        notes.append(
            f"Investor-grade TFSA cadence ({trades_ytd} YTD trades) — low turnover protects tax-free status."
        )

    if weighted_bps >= 25.0:
        notes.append(
            f"Est. 15% IRS US dividend withholding drag: ~${total_drag:,.2f}/yr ({weighted_bps:.0f} bps). High-yield US ETFs (XLE/XLP/XLU/XLRE) lose ~40–50 bps/yr in a TFSA."
        )
    else:
        notes.append(
            f"Low US dividend tax drag (~${total_drag:,.2f}/yr · {weighted_bps:.0f} bps). Capital gains & covered calls stay 0% taxed."
        )

    room_cad = getattr(profile, "tfsa_room_cad", None)
    contrib_cad = float(getattr(profile, "tfsa_contributed_ytd_cad", 0.0) or 0.0)
    rem_cad = round(max(0.0, float(room_cad) - contrib_cad), 2) if room_cad is not None else None
    if rem_cad is not None and rem_cad < 500.0:
        notes.append(f"TFSA contribution room nearly full (${rem_cad:,.0f} CAD remaining) — avoid 1%/mo CRA over-contribution penalty!")

    return TfsaSafetyReport(
        account_type=str(getattr(profile, "account_type", "tfsa") or "tfsa"),
        total_tax_drag_usd_yr=total_drag,
        weighted_tax_drag_bps=weighted_bps,
        tax_drag_rows=drag_rows,
        trades_ytd=trades_ytd,
        closed_trades_ytd=closed_ytd,
        avg_hold_days=avg_hold,
        short_hold_trades_lt5d=short_lt5d,
        cra_status=cra_status,
        cra_notes=notes,
        room_cad=float(room_cad) if room_cad is not None else None,
        contributed_ytd_cad=round(contrib_cad, 2),
        room_remaining_cad=rem_cad,
    )
