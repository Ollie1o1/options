"""Pure Form 4 XML parsing — no I/O, fixture-testable."""
from __future__ import annotations

import datetime as dt
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Set


def _text(node: ET.Element, path: str) -> str:
    el = node.find(path)
    return (el.text or "").strip() if el is not None and el.text else ""


def _flag(node: ET.Element, path: str) -> bool:
    return _text(node, path).lower() in ("1", "true")


def _float_or_none(raw: str) -> Optional[float]:
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def classify_role(
    *,
    is_officer: bool,
    is_director: bool,
    is_ten_pct: bool,
    officer_title: str,
) -> str:
    """Normalize SEC reportingOwnerRelationship into a small, verifiable role tier."""
    title = (officer_title or "").upper()
    if is_officer or title:
        if re.search(r"\b(CEO|CHIEF EXECUTIVE|CFO|CHIEF FINANCIAL|PRINCIPAL EXECUTIVE|PRINCIPAL FINANCIAL)\b", title):
            return "CEO_CFO"
        if re.search(r"\b(PRESIDENT|COO|CHIEF OPERATING|GENERAL COUNSEL|CHIEF LEGAL|CHAIR|CHAIRMAN)\b", title):
            return "EXEC"
        if is_officer:
            return "OFFICER"
    if is_director:
        return "DIRECTOR"
    if is_ten_pct:
        return "TEN_PCT"
    return "OTHER"


def _footnote_10b5_1_ids(root: ET.Element) -> Set[str]:
    """Return footnote IDs whose text indicates a Rule 10b5-1 trading plan."""
    out: Set[str] = set()
    for fn in root.findall("footnotes/footnote"):
        fid = (fn.attrib.get("id") or "").strip()
        txt = "".join(fn.itertext()).lower()
        if fid and ("10b5-1" in txt or "10b5–1" in txt):
            out.add(fid)
    return out


def _tx_has_10b5_1(tx: ET.Element, doc_10b5_1: bool, fn_ids: Set[str]) -> bool:
    if doc_10b5_1:
        return True
    if not fn_ids:
        return False
    for ref in tx.findall(".//footnoteId"):
        if (ref.attrib.get("id") or "").strip() in fn_ids:
            return True
    return False


def _parse_date(s: str) -> Optional[dt.date]:
    try:
        return dt.date.fromisoformat(s[:10])
    except ValueError:
        return None


def parse_form4(xml_text: str, *, filed_date: str = "") -> List[Dict[str, Any]]:
    """Form 4 XML → list of parsed transactions.

    Returns non-derivative rows plus Table II option exercise-and-hold (`M_HOLD`)
    rows when an insider exercises options without an offsetting same-filing sale.
    Never raises; malformed or DTD/ENTITY documents return [].
    """
    # XML hardening without a new dependency: legitimate Form 4 XML carries no
    # DTD, so any entity/DOCTYPE declaration is rejected outright (blocks
    # billion-laughs / XXE vectors; stdlib etree already never fetches
    # external entities).
    if not xml_text or "<!DOCTYPE" in xml_text or "<!ENTITY" in xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except (ET.ParseError, ValueError, TypeError):
        return []

    owners = []
    for ro in root.findall("reportingOwner"):
        is_off = _flag(ro, "reportingOwnerRelationship/isOfficer")
        is_dir = _flag(ro, "reportingOwnerRelationship/isDirector")
        is_10 = _flag(ro, "reportingOwnerRelationship/isTenPercentOwner")
        title = _text(ro, "reportingOwnerRelationship/officerTitle")
        owners.append({
            "owner": _text(ro, "reportingOwnerId/rptOwnerName"),
            "is_officer": is_off,
            "is_director": is_dir,
            "is_ten_pct": is_10,
            "officer_title": title,
            "role_tier": classify_role(
                is_officer=is_off, is_director=is_dir, is_ten_pct=is_10, officer_title=title
            ),
        })
    who: Dict[str, Any] = owners[0] if owners else {
        "owner": "", "is_officer": False, "is_director": False,
        "is_ten_pct": False, "officer_title": "", "role_tier": "OTHER",
    }

    doc_10b5_1 = _flag(root, "aff10b5One")
    fn_10b5_1 = _footnote_10b5_1_ids(root)
    filed_clean = (filed_date or "")[:10]

    out: List[Dict[str, Any]] = []
    disposals: List[tuple[Optional[dt.date], float]] = []

    for tx in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        try:
            shares = float(_text(tx, "transactionAmounts/transactionShares/value") or 0)
            price = float(_text(tx, "transactionAmounts/transactionPricePerShare/value") or 0)
        except ValueError:
            continue
        code = _text(tx, "transactionCoding/transactionCode")
        tx_date = _text(tx, "transactionDate/value")[:10]
        shares_post = _float_or_none(_text(tx, "postTransactionAmounts/sharesOwnedFollowingTransaction/value"))
        stake_inc: Optional[float] = None
        if code == "P" and shares > 0 and shares_post is not None and shares_post >= shares:
            prior = shares_post - shares
            if prior > 0:
                stake_inc = round((shares / prior) * 100.0, 2)
            else:
                stake_inc = 100.0
        is_plan = _tx_has_10b5_1(tx, doc_10b5_1, fn_10b5_1)
        if code in ("S", "F", "D") and shares > 0:
            disposals.append((_parse_date(tx_date), shares))
        out.append({
            **who,
            "code": code,
            "shares": shares,
            "price": price,
            "value": shares * price,
            "date": tx_date,
            "filed_date": filed_clean,
            "is_10b5_1": is_plan,
            "shares_post": shares_post,
            "stake_increase_pct": stake_inc,
            "is_derivative": False,
        })

    # Table II: derivative exercises (code M) where the insider held the shares instead of selling
    for dtx in root.findall("derivativeTable/derivativeTransaction"):
        code = _text(dtx, "transactionCoding/transactionCode")
        if code != "M":
            continue
        try:
            shares = float(
                _text(dtx, "underlyingSecurity/underlyingSecurityShares/value")
                or _text(dtx, "transactionAmounts/transactionShares/value")
                or 0
            )
            price = float(_text(dtx, "conversionOrExercisePrice/value") or 0)
        except ValueError:
            continue
        if shares <= 0:
            continue
        tx_date = _text(dtx, "transactionDate/value")[:10]
        tx_dt = _parse_date(tx_date)
        sold_near = 0.0
        for d_dt, d_sh in disposals:
            if tx_dt is not None and d_dt is not None and abs((d_dt - tx_dt).days) <= 3:
                sold_near += d_sh
            elif tx_dt is None or d_dt is None:
                sold_near += d_sh
        if sold_near >= 0.5 * shares:
            continue
        is_plan = _tx_has_10b5_1(dtx, doc_10b5_1, fn_10b5_1)
        out.append({
            **who,
            "code": "M_HOLD",
            "shares": shares,
            "price": price,
            "value": shares * price,
            "date": tx_date,
            "filed_date": filed_clean,
            "is_10b5_1": is_plan,
            "shares_post": None,
            "stake_increase_pct": None,
            "is_derivative": True,
        })

    return out
