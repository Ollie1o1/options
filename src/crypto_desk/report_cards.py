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

CARDS: Dict[str, Dict[str, Any]] = {
    "session_odds": {
        "grade": "FAILED", "label": "Session odds (4h to 7 days, move size only)", "n": 1842, "effect": -0.04,
        "low": None, "high": None, "unit": "80% band coverage minus 80%, BTC 24h", "study": "crypto-session-odds-calibration",
        "as_of": "2026-12-10",
        "sentence": "Failed its 2020-2026 check: ranges too narrow (80% bands held 71-78% at 1-3 days, 95% bands about "
                    "90%), and small touch chances came true 2-3 times as often as stated. Read its odds as rough.",
    },
    "line:day_hl": _untested("Previous day high / low", _LEVELS, "Not yet measured at 15-minute resolution."),
    "line:week_hl": _untested("Previous week high / low", _LEVELS, "Not yet measured at 15-minute resolution."),
    "line:swing_1h": _untested("1h swing high / low", _LEVELS, "Not yet measured at 15-minute resolution."),
    "line:equal_1h": _untested("Equal 1h highs / lows", _LEVELS, "Not yet measured at 15-minute resolution."),
    "line:round": _untested("Round number", _LEVELS, "Not yet measured at 15-minute resolution."),
    "line:est_liq": _untested("Estimated liquidation cluster (Binance model)", _LEVELS,
                              "Not yet measured at 15-minute resolution."),
    "line:daily_key": {
        "grade": "NO DIFFERENCE", "label": "Daily key high / low (swings, month, equal)", "n": 35000,
        "effect": 0.0017, "low": None, "high": None, "unit": "touch excess vs volatility", "study": "crypto-levels",
        "as_of": "2026-12-08",
        "sentence": "Daily key highs and lows were touched as often as volatility alone says and did not turn price "
                    "back more often than other prices (2023-24 check).",
    },
    "line:hl_liq": _untested("Hyperliquid liquidation cluster (measured positions)", "crypto-liq-map-forward",
                             "Forward check reads on 2027-06-01; no history exists for the real map."),
    "setup:sweep_reclaim": _untested("Sweep and reclaim (15m)", _LEVELS, "Not yet measured."),
    "setup:cascade": _untested("After a liquidation cascade (15m)", _LEVELS, "Not yet measured."),
}

_UNKNOWN = _untested("Unmeasured setup", "", "This kind of setup has not been measured.")


def lookup(key: Optional[str]) -> Dict[str, Any]:
    """The card for `key`, or an UNTESTED placeholder for no key or an unknown one."""
    if key and key in CARDS:
        return dict(CARDS[key], key=key)
    return dict(_UNKNOWN, key=key)


def has_edge(card: Dict[str, Any]) -> bool:
    """Only a measured *setup* (a rule with entries and exits) can lift the risk cap. A line's grade describes how
    price behaves around it (touched more, breaks more), which informs where a stop sits but is not a trade's edge."""
    return str(card.get("key") or "").startswith("setup:") and str(card.get("grade")) in EDGE_GRADES
