"""Report cards: what history measured for each kind of line and setup, in one place.

Every entry is filled from a registered study's result doc and kept in step with it (as `levels_screen.EVIDENCE` is
for the daily levels study). Until a study is read its entries say UNTESTED (or UNCHECKED for the session odds model),
and the plan card shows the no-lean and break-even numbers only.

Grades: UNCHECKED, UNTESTED, NO DIFFERENCE, LEAD, FAILED, VALIDATED. History never earns more than LEAD for an edge;
VALIDATED is used only for move-size calibration, as `crypto-odds-calibration` was.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

EDGE_GRADES = ("LEAD", "VALIDATED")


def _untested(label: str, study: str, sentence: str) -> Dict[str, Any]:
    return {"grade": "UNTESTED", "label": label, "n": None, "effect": None, "low": None, "high": None,
            "unit": None, "study": study, "as_of": None, "sentence": sentence}


_LEVELS = "crypto-intraday-levels"


def _facet(finding: str, read: str, effect: Optional[float] = None, low: Optional[float] = None,
           high: Optional[float] = None, t: Optional[float] = None, n: Optional[int] = None) -> Dict[str, Any]:
    return {"finding": finding, "read": read, "effect": effect, "low": low, "high": high, "t": t, "n": n,
            "unit": "percentage points vs other prices"}


def _line(grade: str, label: str, *, touch: Dict[str, Any], hold: Dict[str, Any], sentence: str) -> Dict[str, Any]:
    lead = next((f for f in (touch, hold) if f["finding"] not in ("NO DIFFERENCE",) and f["read"] == "holdout"), None)
    return {"grade": grade, "label": label, "n": (lead or hold)["n"], "effect": (lead or hold)["effect"],
            "low": (lead or hold)["low"], "high": (lead or hold)["high"], "unit": "percentage points vs other prices",
            "study": _LEVELS, "as_of": "2026-12-10", "sentence": sentence, "touch": touch, "hold": hold,
            "finding": lead["finding"] if lead else "NO DIFFERENCE"}

CARDS: Dict[str, Dict[str, Any]] = {
    "session_odds": {
        "grade": "FAILED", "label": "Session odds (4h to 7 days, move size only)", "n": 1842, "effect": -0.04,
        "low": None, "high": None, "unit": "80% band coverage minus 80%, BTC 24h", "study": "crypto-session-odds-calibration",
        "as_of": "2026-12-10",
        "sentence": "Failed its 2020-2026 check: ranges too narrow (80% bands held 71-78% at 1-3 days, 95% bands about "
                    "90%), and small touch chances came true 2-3 times as often as stated. Read its odds as rough.",
    },
    # crypto-intraday-levels: docs/RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md (holdout 2022-07..2023-05, read once).
    # Effects are percentage points against other prices at the same model distance; LEAD is history only.
    "line:day_hl": _line(
        "LEAD", "Previous day high / low",
        touch=_facet("NO DIFFERENCE", "not carried to the holdout"),
        hold=_facet("BREAKS", "holdout", -5.70, -8.70, -2.71, -3.73, 9117),
        sentence="Once touched, yesterday's high or low was broken by a quarter-ATR 5.7 points more often than other "
                 "prices (2022-23 holdout, range 2.7 to 8.7): a stop just beyond it is hit more often, not less."),
    "line:week_hl": _line(
        "NO DIFFERENCE", "Previous week high / low",
        touch=_facet("NO DIFFERENCE", "not carried to the holdout"),
        hold=_facet("NO DIFFERENCE", "holdout", -6.96, -14.65, 0.73, -1.77, 1627),
        sentence="Last week's highs and lows were not reliably different from other prices once touched (2022-23)."),
    "line:swing_1h": _line(
        "NO DIFFERENCE", "1h swing high / low",
        touch=_facet("NO DIFFERENCE", "not carried to the holdout"),
        hold=_facet("NO DIFFERENCE", "holdout", -1.97, -4.35, 0.42, -1.61, 20270),
        sentence="1-hour swing highs and lows behaved like other prices (2022-23 holdout)."),
    "line:equal_1h": _line(
        "LEAD", "Equal 1h highs / lows",
        touch=_facet("DRAW", "holdout", 6.45, 4.94, 7.96, 8.36, 26540),
        hold=_facet("NO DIFFERENCE", "holdout", -4.28, -7.31, -1.26, -2.78, 9658),
        sentence="Equal 1-hour highs and lows were reached within 24 hours 6.5 points more often than other prices "
                 "at the same distance (2022-23 holdout, 4.9 to 8.0); once touched they did not hold better."),
    "line:round": _line(
        "LEAD", "Round number",
        touch=_facet("DRAW", "holdout", 4.18, 2.99, 5.38, 6.88, 29240),
        hold=_facet("NO DIFFERENCE", "holdout", -3.84, -6.54, -1.14, -2.79, 16021),
        sentence="Round numbers were reached within 24 hours 4.2 points more often than other prices at the same "
                 "distance (2022-23 holdout, 3.0 to 5.4); once touched they did not hold better."),
    "line:est_liq": _line(
        "LEAD", "Estimated liquidation cluster (Binance model)",
        touch=_facet("DRAW", "holdout", 3.47, 2.73, 4.20, 9.21, 104434),
        hold=_facet("NO DIFFERENCE", "not carried to the holdout"),
        sentence="Estimated liquidation clusters were reached within 24 hours 3.5 points more often than other prices "
                 "at the same distance (2022-23 holdout, 2.7 to 4.2); once touched they did not hold or break "
                 "differently."),
    "line:daily_key": {
        "grade": "NO DIFFERENCE", "label": "Daily key high / low (swings, month, equal)", "n": 35000,
        "effect": 0.0017, "low": None, "high": None, "unit": "touch excess vs volatility", "study": "crypto-levels",
        "as_of": "2026-12-08",
        "sentence": "Daily key highs and lows were touched as often as volatility alone says and did not turn price "
                    "back more often than other prices (2023-24 check).",
    },
    "line:hl_liq": _untested("Hyperliquid liquidation cluster (measured positions)", "crypto-liq-map-forward",
                             "Forward check reads on 2027-06-01; no history exists for the real map."),
    "setup:sweep_reclaim": {
        "grade": "FAILED", "label": "Sweep and reclaim (15m)", "n": 13544, "effect": -0.283, "low": None,
        "high": None, "unit": "R a trade after costs (discovery)", "study": _LEVELS, "as_of": "2026-12-10",
        "sentence": "Failed: the 15-minute sweep-and-reclaim rule lost 0.28R a trade after costs on 2020-22 (13,544 "
                    "trades) and 0.30R on the 2022-23 holdout, worse than the same rule on random prices.",
    },
    "setup:cascade": {
        "grade": "NO DIFFERENCE", "label": "After a liquidation cascade (15m)", "n": 527, "effect": -0.18,
        "low": None, "high": None, "unit": "4h return in sigma, signed by the cascade (discovery)", "study": _LEVELS,
        "as_of": "2026-12-10",
        "sentence": "After liquidation cascades price neither kept going nor snapped back reliably over the next 4 "
                    "hours (2020-23).",
    },
}

_UNKNOWN = _untested("Unmeasured setup", "", "This kind of setup has not been measured.")


def lookup(key: Optional[str]) -> Dict[str, Any]:
    """The card for `key`, or an UNTESTED placeholder for no key or an unknown one."""
    if key and key in CARDS:
        card = dict(CARDS[key], key=key)
        card.setdefault("finding", card["grade"])
        return card
    return dict(_UNKNOWN, key=key, finding="UNTESTED")


def has_edge(card: Dict[str, Any]) -> bool:
    """Only a measured *setup* (a rule with entries and exits) can lift the risk cap. A line's grade describes how
    price behaves around it (touched more, breaks more), which informs where a stop sits but is not a trade's edge."""
    return str(card.get("key") or "").startswith("setup:") and str(card.get("grade")) in EDGE_GRADES
