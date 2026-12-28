"""Curated liquid equity + ETF universe builder for `data/equity_ohlcv.db` expansion.

Expands the default 62-symbol OHLCV archive to ~220+ highly liquid US equities and ETFs
(DV20 >> $50M) plus all symbols in `config.json` watchlists, `longterm_plan.json`, and
`src/data_fetching.py::SECTOR_MAP` so `equity_pullback`, `vol_managed_outlook`, and
`holdings_buy_zone` scan a broad, clean, cost-surviving market without illiquid junk.
"""
from __future__ import annotations

import json
import os
from typing import Any, List, Optional, Sequence

from src.paths import repo_path

CORE_ETFS: Sequence[str] = (
    # Broad indices & factors
    "SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "RSP", "MDY", "IJR", "QQQM",
    "MTUM", "QUAL", "VLUE", "USMV", "SCHD", "VIG", "VTV", "VUG",
    # SPDR Sectors, Semis & Thematic Industry ETFs
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLB", "XLU", "XLRE", "XLC",
    "SMH", "SOXX", "IGV", "XBI", "IBB", "KRE", "KBE", "XHB", "XRT", "ITA", "XME", "XOP",
    "OIH", "URA", "COPX", "PAVE", "JETS", "ARKK", "HACK", "CIBR", "VNQ", "TAN", "LIT",
    # Commodities, Bonds & International
    "GLD", "SLV", "GDX", "GDXJ", "USO", "UNG", "DBC", "TLT", "IEF", "SHY", "SGOV", "BIL",
    "HYG", "LQD", "JNK", "AGG", "BND", "TIP",
    "EFA", "EEM", "FXI", "KWEB", "MCHI", "EWJ", "EWZ", "INDA", "EWT", "EWY", "EWG", "EWU", "EWC",
    # Cross-asset rotation gauges for `opt discover` (src/topdown/macro.py ROTATION_PAIRS)
    "SPHB", "SPLV", "CPER", "UUP",
    # Canadian TFSA 0%-US-WHT / CAD-hedged ETFs (Wealthsimple native CAD / TSX)
    "XEQT.TO", "VFV.TO", "XIC.TO", "XEG.TO", "ZEB.TO", "ZUT.TO", "XRE.TO", "CBIL.TO", "HXQ.TO", "PHYS.TO",
)

LIQUID_MEGA_LARGE_CAPS: Sequence[str] = (
    # Tech, Semis, AI Infrastructure & Hardware
    "AAPL", "MSFT", "NVDA", "AVGO", "AMD", "ORCL", "CRM", "ADBE", "CSCO", "ACN",
    "IBM", "INTU", "QCOM", "TXN", "AMAT", "MU", "LRCX", "KLAC", "ADI", "SNPS",
    "CDNS", "NOW", "PANW", "CRWD", "FTNT", "ANET", "PLTR", "APP", "DELL", "HPE",
    "INTC", "MRVL", "NXPI", "ON", "MCHP", "SMCI", "SNOW", "DDOG", "ZS", "NET",
    "SHOP", "TEAM", "WDAY", "HUBS", "ARM", "TSM", "ASML", "RMBS", "RGTI",
    "MPWR", "TER", "SWKS", "QRVO", "ENTG", "WOLF", "ALAB", "CLS", "FN", "COHR",
    "LITE", "CIEN", "GLW", "APH", "TEL", "KEYS", "TRMB", "TDY", "FSLR", "ENPH",
    "STX", "WDC", "NTAP", "PSTG", "HPQ", "MSI", "GRMN", "JNPR", "FFIV", "AKAM",
    "OKTA", "S", "CYBR", "MDB", "CFLT", "ESTC", "GTLB", "IOT", "MNDY", "DOCU",
    "TWLO", "PATH", "U", "TTD", "TYL", "FICO", "GDDY", "GEN", "EPAM", "CTSH",
    "IT", "VRSN", "CDW", "JBL", "FLEX", "SANM", "IONQ", "QBTS", "NBIS", "IREN",
    # Comm Services, Media, Internet & Consumer Discretionary
    "GOOGL", "META", "NFLX", "DIS", "TMUS", "VZ", "T", "CMCSA", "SPOT", "RBLX",
    "RDDT", "PINS", "SNAP", "MTCH", "EA", "TTWO", "LYV", "WBD", "FOXA", "OMC",
    "IPG", "CHTR", "NWSA", "NYT", "ROKU", "DUOL", "BABA", "JD", "PDD", "BIDU",
    "SE", "MELI", "NU", "GRAB", "CPNG",
    "AMZN", "TSLA", "HD", "LOW", "MCD", "SBUX", "NKE", "BKNG", "TJX", "ROST",
    "CMG", "MAR", "HLT", "ABNB", "UBER", "DASH", "LYFT", "RCL", "CCL", "NCLH",
    "GM", "F", "LULU", "DECK", "ORLY", "AZO", "TGT", "DG", "DLTR", "RIVN",
    "LCID", "DKNG", "CVNA", "KMX", "AN", "EXPE", "TRIP", "WYNN", "LVS", "MGM",
    "CZR", "DRI", "YUM", "DPZ", "CAVA", "BROS", "WING", "SHAK", "TXRH", "EAT",
    "DHI", "LEN", "PHM", "NVR", "TOL", "BLDR", "POOL", "TSCO", "BBY", "ULTA",
    "WSM", "RH", "TPR", "RL", "PVH", "BIRK", "ONON", "CROX", "SKX", "HAS",
    "MAT", "GME", "CHWY", "ETSY", "W", "EBAY", "M", "KSS", "ANF", "GAP",
    "BURL", "FIVE", "OLLI", "AAP", "GPC", "APTV", "BWA", "LEA", "LKQ", "WHR",
    # Financials, Capital Markets, Insurers & Fintech
    "BRK-B", "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW", "AXP",
    "V", "MA", "PYPL", "COF", "USB", "PNC", "TFC", "SPGI", "ICE", "CME",
    "MCO", "CB", "PGR", "TRV", "AIG", "MET", "PRU", "MMC", "AON", "KKR",
    "APO", "BX", "ARES", "CG", "OWL", "TPG", "COIN", "HOOD", "SOFI", "XYZ",
    "FI", "FIS", "AFRM", "UPST", "TOST", "BILL", "FOUR", "GPN", "CPAY", "SYF",
    "ALLY", "FITB", "HBAN", "KEY", "RF", "CFG", "MTB", "STT", "BK", "NTRS",
    "AMP", "RJF", "SF", "LPLA", "IBKR", "NDAQ", "CBOE", "MKTX", "MSCI", "FDS",
    "EFX", "TRU", "ALL", "AFL", "HIG", "PFG", "LNC", "CINF", "WRB", "BRO",
    "AJG", "WTW", "ACGL", "EG", "RGA", "GL", "TROW", "IVZ", "BEN", "MSTR",
    "MARA", "RIOT", "CLSK", "HUT", "RY", "TD", "BMO", "BNS", "CM", "MFC", "SLF",
    # Healthcare, Pharma, Medtech & Biotech
    "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR", "PFE", "AMGN",
    "ISRG", "SYK", "BSX", "MDT", "GILD", "VRTX", "REGN", "BMY", "CVS", "CI",
    "ELV", "HUM", "HCA", "MCK", "COR", "CAH", "ZTS", "BDX", "EW", "DXCM",
    "IDXX", "MRNA", "NVO", "AZN", "SNY", "GSK", "BIIB", "ILMN", "A", "IQV",
    "MTD", "WAT", "PKI", "RVTY", "HOLX", "ALGN", "PODD", "INSP", "GEHC", "BAX",
    "ZBH", "STE", "RMD", "WST", "COO", "TFX", "SOLV", "CNC", "MOH", "DVA",
    "UHS", "THC", "LH", "DGX", "VTRS", "EXAS", "NTRA", "CRSP", "NTLA", "BEAM",
    "ALNY", "ARGX", "PCVX", "VKTX", "SRPT", "NBIX", "INCY", "EXEL", "BMRN",
    "UTHR", "HALO", "HIMS", "OSCR", "DOCS", "VEEV",
    # Industrials, Aerospace, Defense, Space & Electrical Infrastructure
    "GE", "CAT", "RTX", "HON", "UNP", "ETN", "DE", "BA", "LMT", "NOC",
    "GD", "UPS", "FDX", "CSX", "NSC", "WM", "RSG", "PH", "ITW", "EMR",
    "TT", "CARR", "URI", "PWR", "TDG", "GWW", "FAST", "DAL", "UAL", "AAL",
    "LUV", "GEV", "VRT", "LHX", "HII", "LDOS", "SAIC", "KTOS", "AVAV", "RKLB",
    "ASTS", "LUNR", "AXON", "HEI", "HWM", "TXT", "CW", "BWXT", "EME", "FIX",
    "MTZ", "J", "ACM", "FLR", "XYL", "DOV", "ROK", "AME", "IR", "OTIS",
    "JCI", "LII", "WSO", "SWK", "SNA", "CMI", "PCAR", "OSK", "AGCO", "WAB",
    "ODFL", "JBHT", "SAIA", "XPO", "CHRW", "EXPD", "KNX", "R", "CSGP", "CTAS",
    "CPRT", "VRSK", "BR", "ADP", "PAYX", "DAY", "LDOS", "GPN", "VLTO", "PNR",
    "NDSN", "IEX", "HUBB", "AOS", "MAS", "ALLE", "FBIN", "TREX", "GNRC", "SYM",
    # Consumer Staples & Agribusiness
    "WMT", "COST", "PG", "KO", "PEP", "PM", "MO", "MDLZ", "CL", "KMB",
    "GIS", "KR", "SYY", "STZ", "KHC", "MNST", "CELH", "BF-B", "TAP", "DEO",
    "HSY", "MKC", "CPB", "CAG", "SJM", "HRL", "TSN", "BG", "ADM", "DAR",
    "CHD", "CLX", "EL", "KVUE", "WBA", "SFM", "CASY", "BJ", "USFD", "PFGC",
    "LW", "POST", "ELF",
    # Energy, Oil/Gas, Refining, LNG & Uranium
    "XOM", "CVX", "COP", "EOG", "SLB", "MPC", "PSX", "VLO", "OXY", "WMB",
    "KMI", "OKE", "HAL", "BKR", "DVN", "FANG", "CTRA", "TRGP", "LNG", "EQT",
    "AR", "RRC", "PR", "MTDR", "CHRD", "SM", "APA", "NOV", "FTI", "WFRD",
    "VAL", "RIG", "TDW", "PBF", "DINO", "DTM", "EPD", "ET", "MPLX", "PAA",
    "CCJ", "UEC", "NXE", "DNN", "CNQ", "SU", "CVE", "ENB", "TRP",
    # Materials, Chemicals, Steel, Copper & Precious Metals
    "LIN", "SHW", "APD", "ECL", "FCX", "NEM", "NUE", "DD", "DOW", "VMC", "MLM",
    "STLD", "CLF", "RS", "CMC", "AA", "CENX", "SCCO", "TECK", "RIO", "BHP",
    "VALE", "GOLD", "AEM", "WPM", "FNV", "RGLD", "PAAS", "AG", "HL", "KGC",
    "ALB", "SQM", "MP", "CF", "MOS", "NTR", "CTVA", "FMC", "PPG", "RPM",
    "LYB", "EMN", "CE", "WLK", "IFF", "ALB", "BALL", "PKG", "IP", "AMCR", "AVY",
    # Utilities, Nuclear/Power & REITs / Data Centers
    "NEE", "SO", "DUK", "CEG", "VST", "TLN", "AEP", "SRE", "D", "EXC", "XEL", "PCG",
    "EIX", "ED", "PEG", "WEC", "ES", "ETR", "FE", "PPL", "AEE", "CMS", "DTE",
    "CNP", "ATO", "NI", "NRG", "AES", "AWK", "OKLO", "SMR",
    "PLD", "AMT", "EQIX", "WELL", "SPG", "O", "PSA", "DLR", "CCI", "VICI",
    "SBAC", "IRM", "AVB", "EQR", "ESS", "MAA", "UDR", "INVH", "AMH", "SUI",
    "EXR", "CUBE", "BXP", "VNO", "SLG", "KIM", "REG", "FRT", "ADC", "NNN",
    "STAG", "REXR", "EGP", "FR", "VTR", "DOC", "OHI", "HST", "RHP", "WY", "CBRE",
)


# Known acquired/delisted/renamed tickers (through Dec 2026) that should not waste Yahoo fetch slots.
# Historical bars already in data/equity_ohlcv.db (e.g. AES, VAL) are preserved for survivorship hygiene,
# while nightly refreshes skip them rather than tripping partial-replacement or stale-stub guards.
_DELISTED_OR_ACQUIRED = frozenset({
    "MRO", "PXD", "HES", "DFS", "FISV", "ANSS", "K", "PARA", "WBA", "ATVI", "SQ", "WRK", "CTLT", "GPS",
    "JNPR", "IPG", "SKX", "PKI", "FI", "CFLT", "CYBR", "DAY", "EXAS", "HOLX",
    # Late-2026 delistings/acquisitions where Yahoo stopped serving full history and returned only 1-2 terminal bars:
    "AES", "VAL", "ROKU", "KVUE", "WBD", "QRVO", "EQR", "EA",
    "MKTX",     # bought by Intercontinental Exchange, closed 2026-12-18
})
DELISTED_OR_ACQUIRED = _DELISTED_OR_ACQUIRED


def build_expanded_universe(
    *,
    config_path: str = "config.json",
    plan_path: str = "longterm_plan.json",
    extra_symbols: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return a clean, deduplicated, sorted list of ~250+ liquid stocks & ETFs."""
    syms = set(CORE_ETFS) | set(LIQUID_MEGA_LARGE_CAPS)

    # Include all watchlists & archive symbols from config.json
    full_cfg = repo_path(config_path)
    if os.path.exists(full_cfg):
        try:
            with open(full_cfg, encoding="utf-8") as fh:
                cfg = json.load(fh)
            for wl in (cfg.get("watchlists") or {}).values():
                if isinstance(wl, list):
                    syms.update(str(s).upper().strip() for s in wl if s)
            for s in (cfg.get("data_archive") or {}).get("symbols") or []:
                syms.add(str(s).upper().strip())
            for s in (cfg.get("breakout") or {}).get("universe") or []:
                syms.add(str(s).upper().strip())
        except Exception:
            pass

    # Include all tickers from longterm_plan.json so buy zones always have OHLCV coverage
    full_plan = repo_path(plan_path)
    if os.path.exists(full_plan):
        try:
            with open(full_plan, encoding="utf-8") as fh:
                plan = json.load(fh)
            for item in plan.get("names") or []:
                tk = str(item.get("ticker") or "").upper().strip()
                if tk:
                    syms.add(tk)
        except Exception:
            pass

    # Include full SECTOR_MAP tickers
    try:
        from src.data_fetching import SECTOR_MAP

        syms.update(str(k).upper().strip() for k in SECTOR_MAP.keys() if k)
    except Exception:
        pass

    if extra_symbols:
        syms.update(str(s).upper().strip() for s in extra_symbols if s)

    # Filter out obviously invalid/empty or known delisted tokens
    clean = sorted(
        s for s in syms
        if s and s not in _DELISTED_OR_ACQUIRED and all(ch.isalnum() or ch in ("-", ".") for ch in s)
    )
    return clean


def build_dynamic_hotlist(
    *,
    limit: int = 40,
    occ_db: str = "data/occ_oi.db",
    finra_db: str = "data/finra_flow.db",
    edgar_db: str = "data/edgar_events.db",
    radar_cache: str = "data/radar_cache.json",
) -> List[str]:
    """Promote high-activity US tickers dynamically from OCC UOA (~4,000+ optionable names),
    FINRA Reg SHO / dark-pool flow, SEC EDGAR catalysts, and Unified Radar setups (zero network)."""
    out: List[str] = []
    seen: set[str] = set()

    def _add(raw: Any) -> None:
        sym = str(raw or "").upper().strip()
        if (
            not sym
            or sym in seen
            or sym in _DELISTED_OR_ACQUIRED
            or len(sym) > 6
            or not all(ch.isalnum() or ch in ("-", ".") for ch in sym)
            or "." in sym
        ):
            return
        seen.add(sym)
        out.append(sym)

    # 1. Unified Radar active opportunities
    try:
        rc = repo_path(radar_cache)
        if os.path.exists(rc):
            with open(rc, encoding="utf-8") as fh:
                raw_rc = json.load(fh)
            for opp in (raw_rc.get("opportunities") or [])[:20]:
                if isinstance(opp, dict):
                    _add(opp.get("ticker"))
    except Exception:
        pass

    # 2. OCC market-wide options volume / OI surges (scans ~4,000+ US optionable names)
    try:
        from src.occ_archive import scan_occ_uoa

        for u in scan_occ_uoa(db_path=occ_db, limit=25):
            _add(getattr(u, "symbol", None))
    except Exception:
        pass

    # 3. FINRA daily Reg SHO & ATS dark-pool anomalies
    try:
        from src.finra_flow import scan_finra_flow_signals

        for f in scan_finra_flow_signals(db_path=finra_db, limit=20):
            if getattr(f, "signal_label", "NEUTRAL") != "NEUTRAL":
                _add(getattr(f, "symbol", None))
    except Exception:
        pass

    # 4. Recent SEC EDGAR catalysts (spinoffs, 13D activists, 8-K guidance raises)
    try:
        from src.alpha.edgar_events import load_cached_edgar_events

        for ev in load_cached_edgar_events(db_path=edgar_db, limit=20):
            if getattr(ev, "event_type", "") in ("SPINOFF_10", "ACTIVIST_13D", "GUIDANCE_RAISE_8K"):
                _add(getattr(ev, "ticker", None))
    except Exception:
        pass

    return out[: max(1, int(limit))]
