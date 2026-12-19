"""Evidence registry: what registered test, if any, stands behind each Decision Hub pick source.

Every status here is read from `configs/research_ledger.json` at call time; nothing in this module types
"PROVEN" by hand. A source with no mapped study, a study missing from the ledger, or an unreadable ledger is
UNTESTED. The registry fails closed: when it cannot show evidence, it reports none.

`check_idea` also asks whether an idea is the tested rule itself (same asset class, symbol and side). A Bitcoin
short is not the Bitcoin long that passed, and QQQ is not the SPY-only O1 spread.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from src.paths import repo_path

DEFAULT_LEDGER = "configs/research_ledger.json"
PROVEN_STATUSES: frozenset[str] = frozenset({"VALIDATED", "LEAD"})
_RANK: Dict[str, int] = {"VALIDATED": 0, "LEAD": 1}       # anything else is weaker than a LEAD
_LABEL: Dict[str, str] = {"VALIDATED": "PROVEN", "LEAD": "PROMISING", "CLOSED": "CLOSED", "NULL": "CLOSED"}


@dataclass(frozen=True)
class SignalSpec:
    id: str
    title: str
    ledger_ids: Tuple[str, ...]
    asset_class: str                      # "equity" | "crypto" | "any"
    symbols: Optional[Tuple[str, ...]]    # None: any symbol the source itself produces
    directions: Tuple[str, ...]
    real_money: bool                      # False: the desk that trades it is paper only
    note: str
    vehicles: Optional[Tuple[str, ...]] = None   # Decision Hub vehicle ids the test covers; None: any


SIGNALS: Dict[str, SignalSpec] = {s.id: s for s in (
    SignalSpec("core_sleeve", "Core ETF sleeve (VM_OUTLOOK_TOP3)", ("vol-managed-outlook",), "equity", None, ("bull",),
               True, "Monthly volatility-managed sector rotation in the TFSA.", ("shares",)),
    SignalSpec("equity_pullback", "Uptrend pullbacks (shares)", ("equity-pullbacks",), "equity", None, ("bull",),
               True, "Positive holdout return, but no excess over SPY on the same days.", ("shares",)),
    SignalSpec("spy_o1_bull_put", "SPY 60-120 DTE 5%-wide bull put (O1)", ("options-dte-o1",), "equity", ("SPY",),
               ("bull",), True, "Taxable account only; passed only at limit fills k <= 0.35.", ("bull_put_spread",)),
    SignalSpec("btc_trend_long", "Bitcoin long trend lean", ("crypto-btc-trend",), "crypto", ("BTC",), ("bull",),
               False, "Passed on 2014-2019 data only; the crypto desk is paper only.", ("spot_1x", "hl_perp")),
    SignalSpec("eth_trend_long", "ETH long trend lean", ("crypto-eth-trend",), "crypto", ("ETH",), ("bull",),
               False, "Passed on 2016-2019 data only; the crypto desk is paper only.", ("spot_1x", "hl_perp")),
    SignalSpec("crypto_funding_carry", "Spot-perp funding carry", ("crypto-playbooks",), "crypto", None, ("bull",),
               False, "Positive only if every order fills passively; the registered test failed."),
    SignalSpec("equity_lens_confluence", "Multi-lens confluence (shares)", (), "equity", None, ("bull",),
               False, "No registered test; combining features did not beat single features (ensemble, NULL)."),
    SignalSpec("crypto_compass_confluence", "Evidence-compass confluence (crypto)", (), "crypto", None,
               ("bull", "bear"), False, "No registered test; the momentum, washout and squeeze playbooks failed."),
    SignalSpec("my_idea", "Your own idea", (), "any", None, ("bull", "bear"), True,
               "No registered test covers an arbitrary idea."),
)}

_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}


def load_ledger(path: Optional[str] = None) -> Dict[str, Any]:
    """The research ledger as a dict, or {} when it is missing or unreadable (callers then see UNTESTED)."""
    full = path if (path and os.path.isabs(path)) else repo_path(path or DEFAULT_LEDGER)
    try:
        mtime = os.path.getmtime(full)
    except OSError:
        return {}
    hit = _cache.get(full)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    try:
        with open(full, encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("studies"), list):
        return {}
    _cache[full] = (mtime, data)
    return data


def _spec(signal_id: Optional[str]) -> Optional[SignalSpec]:
    return SIGNALS.get(str(signal_id or "").strip().lower())


def signal_status(signal_id: str, *, ledger: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Ledger status of the weakest study behind `signal_id`; UNTESTED when there is none to read."""
    spec = _spec(signal_id)
    led = load_ledger() if ledger is None else ledger
    by_id = {str(s.get("id")): s for s in (led.get("studies") or []) if isinstance(s, Mapping)}
    status, finding = "UNTESTED", ""
    if spec is not None and spec.ledger_ids:
        found = [by_id[lid] for lid in spec.ledger_ids if lid in by_id]
        if len(found) == len(spec.ledger_ids):
            weakest = max(found, key=lambda f: _RANK.get(str(f.get("status")), 9))
            status = str(weakest.get("status") or "UNTESTED")
            finding = str(weakest.get("finding") or "")
    return {
        "signal_id": spec.id if spec is not None else str(signal_id or ""),
        "title": spec.title if spec is not None else "Unknown source",
        "status": status,
        "label": _LABEL.get(status, "UNPROVEN"),
        "proven": status in PROVEN_STATUSES,
        "real_money": bool(spec.real_money) if spec is not None else False,
        "ledger_ids": list(spec.ledger_ids) if spec is not None else [],
        "finding": finding or (spec.note if spec is not None else "No registered test covers this source."),
    }


def label_for(signal_id: str, *, ledger: Optional[Mapping[str, Any]] = None) -> str:
    return str(signal_status(signal_id, ledger=ledger)["label"])


def check_idea(
    signal_id: Optional[str],
    *,
    asset_class: str,
    symbol: str,
    direction: str,
    vehicle_id: Optional[str] = None,
    current_symbols: Optional[Sequence[str]] = None,
    ledger: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Is this exact idea (asset class, symbol, side, vehicle) a tested rule, and may it hold real money?"""
    sid = str(signal_id or "my_idea").strip().lower()
    out = signal_status(sid, ledger=ledger)
    spec = _spec(sid)
    ac, sym, side = str(asset_class).lower(), str(symbol).strip().upper(), str(direction).lower()
    if spec is None:
        matches, why = False, "Unknown pick source."
    elif spec.asset_class not in ("any", ac):
        matches, why = False, f"{spec.title} was tested on {spec.asset_class}, not {ac}."
    elif spec.symbols is not None and sym not in spec.symbols:
        matches, why = False, f"{spec.title} was tested on {', '.join(spec.symbols)} only, not {sym}."
    elif side not in spec.directions:
        matches, why = False, f"{spec.title} was tested {'/'.join(spec.directions)} only, not {side}."
    elif vehicle_id is not None and spec.vehicles is not None and str(vehicle_id) not in spec.vehicles:
        matches, why = False, (
            f"{spec.title} was tested with {', '.join(spec.vehicles).replace('_', ' ')} only, "
            f"not {str(vehicle_id).replace('_', ' ')}."
        )
    elif current_symbols is not None and sym not in {str(c).strip().upper() for c in current_symbols}:
        matches, why = False, f"{sym} is not a current {spec.title} pick; the test backs the picks the rule makes."
    else:
        matches, why = True, ""
    ok = bool(out["proven"]) and matches and bool(out["real_money"])
    if ok:
        reason = f"{out['title']}: {out['status']} in the research ledger."
    elif not out["proven"]:
        reason = f"No passed test: {out['title']} is {out['status']}. {out['finding']}".strip()
    elif not matches:
        reason = why
    else:
        reason = f"{out['title']} is {out['status']}, but its desk is paper only."
    return {**out, "matches": matches, "ok_for_real_money": ok, "reason": reason}


__all__ = [
    "DEFAULT_LEDGER", "PROVEN_STATUSES", "SIGNALS", "SignalSpec", "check_idea", "label_for", "load_ledger",
    "signal_status",
]
