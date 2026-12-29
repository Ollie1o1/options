"""Both sides of one idea: what points up, what points down, what can hurt either way, and what was not checked.

One shape for stocks (`stock_sides`, here) and coins (`src/crypto_desk/coin_sides.py`), drawn by `SIDES_JS` in
`src/both_sides_ui.py` on the Ticker card, the Coin page and Evaluate, and by `text_lines` in the terminal.

Three rules keep it honest:

* A sign says which way it points, never how likely that is. The counts are counts, and signs that come from the
  same information (price trend, say) are reported as one kind.
* Whether a sign has been tested is read from `configs/research_ledger.json`, never written in the sentence. A
  running study shows only that it is running.
* A missing input is listed under "Not checked". It is never filled in, and never counts for either side.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

UP, DOWN = "up", "down"

# Ledger status -> (plain label, tone). Tones: good, part, none, bad, fact.
_TEST: Dict[str, Tuple[str, str]] = {
    "VALIDATED": ("Passed its test", "good"),
    "LEAD": ("Passed part of its test", "part"),
    "LOCKED": ("Test still running", "none"),
    "INCONCLUSIVE": ("Test could not tell", "none"),
    "NULL": ("Tested, no effect", "bad"),
    "CLOSED": ("Failed its test", "bad"),
}
_UNTESTED = ("Not tested here", "none")
_WEAKEST = ("CLOSED", "NULL", "INCONCLUSIVE", "LOCKED", "LEAD", "VALIDATED")

COUNT_NOTE = ("These are counts, not odds. More signs on one side does not make that side more likely, "
              "and signs from the same information repeat each other.")


def tested(*study_ids: str, ledger: Optional[Mapping[str, Any]] = None, only: str = "") -> Dict[str, Any]:
    """The weakest ledger status behind a sign, in plain words. `only` narrows a pass to what was really tested."""
    if ledger is None:
        from src.decision_hub.evidence import load_ledger

        ledger = load_ledger()
    by_id = {str(s.get("id")): str(s.get("status") or "") for s in (ledger.get("studies") or []) if isinstance(s, Mapping)}
    found = [by_id[i] for i in study_ids if i in by_id]
    status = next((w for w in _WEAKEST if w in found), "") if found and len(found) == len(study_ids) else ""
    label, tone = _TEST.get(status, _UNTESTED)
    if only and tone in ("good", "part"):
        label, tone = only, "none"
    return {"label": label, "tone": tone, "studies": list(study_ids) if status else []}


def tested_null(idea: str) -> Dict[str, Any]:
    """An idea in the Discover page's list of dead ends (`lenses.NULL_LEDGER`), matched on its exact title."""
    from src.topdown.lenses import NULL_LEDGER

    if any(row[0] == idea for row in NULL_LEDGER):
        return {"label": "Tested, no effect", "tone": "bad", "studies": []}
    return {"label": _UNTESTED[0], "tone": _UNTESTED[1], "studies": []}


FACT: Dict[str, Any] = {"label": "Fact", "tone": "fact", "studies": []}


def fin(x: Any) -> Optional[float]:
    """A finite number, or None. Booleans and text are not numbers."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def sign(text: str, why: str, kind: str, test: Mapping[str, Any]) -> Dict[str, Any]:
    return {"text": text, "why": why, "kind": kind, "test": dict(test)}


def reading(name: str, value: str, meaning: str, points: str, trap: str, test: Mapping[str, Any]) -> Dict[str, Any]:
    """One indicator: its value, what it means in words, which way it points, and how it misleads."""
    return {"name": name, "value": value, "meaning": meaning, "points": points, "trap": trap, "test": dict(test)}


def choice(title: str, fits: str, plus: str, minus: str, test: Mapping[str, Any], *, link: str = "",
           blocked: str = "") -> Dict[str, Any]:
    """One thing the user could do. `blocked` says why this account cannot do it; such a choice carries no link."""
    return {"title": title, "fits": fits, "plus": plus, "minus": minus, "test": dict(test),
            "link": "" if blocked else link, "blocked": blocked}


def _n(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _kinds(signs: Sequence[Mapping[str, Any]]) -> int:
    return len({str(s["kind"]) for s in signs})


def assemble(*, subject: str, desk: str, up: List[Dict[str, Any]], down: List[Dict[str, Any]],
             either: List[Dict[str, Any]], gaps: List[Dict[str, Any]], indicators: List[Dict[str, Any]],
             choices: List[Dict[str, Any]], more: str) -> Dict[str, Any]:
    """The finished panel, with its one-line summary."""
    passed = [s for s in up + down if s["test"]["tone"] in ("good", "part")]
    parts = []
    for word, signs in ((UP, up), (DOWN, down)):
        if signs:
            verb = "points" if len(signs) == 1 else "point"
            kinds = _kinds(signs)
            same = f" (all from {_n(kinds, 'kind', 'kinds')} of information)" if len(signs) > kinds else ""
            parts.append(f"{_n(len(signs), 'sign', 'signs')} {verb} {word}{same}")
    if not parts:
        headline = f"Nothing measured here points either way for {subject}."
    elif len(parts) == 2:
        headline = f"{parts[0]}, {parts[1]}."
    else:
        headline = f"{parts[0]}, none the other way."
    if not up + down:
        proof = "There is no sign here to act on."
    elif not passed:
        proof = "None of them has passed a test here, so none is a reason to trade by itself."
    else:
        n_up = sum(1 for s in passed if s in up)
        way = "up" if n_up == len(passed) else "down" if n_up == 0 else "in both directions"
        proof = f"{_n(len(passed), 'sign has', 'signs have')} passed at least part of a test here, pointing {way}."
    return {"subject": subject, "desk": desk, "headline": headline, "proof": proof, "note": COUNT_NOTE,
            "up": up, "down": down, "either": either, "gaps": gaps, "indicators": indicators,
            "choices": choices, "more": more}


def _evaluate(symbol: str, asset: str, direction: str, days: int, vehicle: str) -> str:
    return f"/decide#tab=evaluate&symbol={symbol}&asset={asset}&dir={direction}&days={days}&vehicle={vehicle}"


# ── Stocks ────────────────────────────────────────────────────────────────

# Discover list label -> plain words for a sign that comes from being on it.
_LENS_TEST = {"PROVEN": "VALIDATED", "PROMISING": "LEAD", "TESTING": "LOCKED"}
_JUMP_SHARE = 0.35             # one day carrying this much of a month's movement is called out


# Which information a list is built from, so that it is not counted as a second kind.
_LENS_KIND = {
    "pullbacks": "price trend", "leaders": "price trend", "revisions": "analysts",
    "core_rotation": "sector", "opt_skew": "option prices", "insiders": "insiders",
    "edgar_events": "company filings",
}


def _lens_ids() -> Dict[str, str]:
    from src.topdown.lenses import LENSES

    return {spec.title: spec.id for spec in (LENSES.values() if isinstance(LENSES, Mapping) else LENSES)}


def _pct(x: float, d: int = 0) -> str:
    return f"{abs(x):.{d}f}%"


def _level(x: Mapping[str, Any]) -> str:
    """"50d MA" -> "its 50-day average"; the first name when one price carries several."""
    name = str(x.get("label") or "the next level").split("/")[0].strip()
    return "its " + re.sub(r"(\d+)d\b", r"\1-day", name).replace("MA", "average")


def jump_check(closes: Sequence[Any], window: int = 21) -> Optional[Dict[str, float]]:
    """The biggest one-day move in the last `window` sessions, its share of the movement, and volatility without it."""
    c = [v for v in (fin(x) for x in closes) if v is not None and v > 0]
    if len(c) < window or len(c) != len(closes):
        return None
    rets = [math.log(b / a) for a, b in zip(c[-window:-1], c[-window + 1:])]
    total = sum(r * r for r in rets)
    if total <= 0:
        return None
    big = max(rets, key=abs)
    rest = [r for r in rets if r is not big]
    mean = sum(rest) / len(rest)
    return {"move_pct": (math.exp(big) - 1.0) * 100.0, "share": big * big / total,
            "rest_vol_pct": math.sqrt(sum((r - mean) ** 2 for r in rest) / (len(rest) - 1) * 252.0) * 100.0}


def worst_day(closes: Sequence[Any]) -> Optional[float]:
    """The largest one-day fall in the stored window, in percent (a negative number)."""
    c = [v for v in (fin(x) for x in closes) if v is not None and v > 0]
    if len(c) < 40 or len(c) != len(closes):
        return None
    low = min(b / a - 1.0 for a, b in zip(c[:-1], c[1:])) * 100.0
    return low if low < 0 else None


def stock_sides(card: Mapping[str, Any], *, account_type: str = "tfsa",
                ledger: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Both sides for one stock or ETF, from an evidence card (`EvidenceCard.to_dict()`). No network."""
    d: Mapping[str, Any] = card.get("dossier") or {}
    tk = str(card.get("ticker") or d.get("ticker") or "").upper()
    if ledger is None:
        from src.decision_hub.evidence import load_ledger

        ledger = load_ledger()

    def t(*ids: str, only: str = "") -> Dict[str, Any]:
        return tested(*ids, ledger=ledger, only=only)

    none = t()
    analyst_null = tested_null("Analyst upgrades/downgrades -> next 2 sessions")
    news_null = tested_null("News event types -> direction")
    swing_loses = tested_null("Buying options for a 1-3 day swing")
    if swing_loses["tone"] == "bad":
        swing_loses["label"] = "Lost money in its test"
    up: List[Dict[str, Any]] = []
    down: List[Dict[str, Any]] = []
    either: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    ind: List[Dict[str, Any]] = []

    # ── Price trend
    sma200, mom = fin(d.get("dist_sma200_pct")), fin(d.get("mom_12_1_pct"))
    m1, sma50 = fin(d.get("chg_21d_pct")), fin(d.get("dist_sma50_pct"))
    rv = fin(d.get("rv_20_ann"))
    quiet = max(1.0, rv / math.sqrt(12.0) / 3.0) if rv is not None else 1.0      # a third of a normal month is noise
    for val, floor, rise, fall, why in (
        (sma200, 1.0, "{} above its 200-day average", "{} below its 200-day average",
         "The long trend. It turns late: price has usually moved a long way before it crosses."),
        (mom, 1.0, "Up {} over the past year, leaving out the last month", "Down {} over the past year, leaving out the last month",
         "Strong years tend to be followed by strong months across many stocks. For one stock it says little."),
        (m1, quiet, "Up {} over the last month", "Down {} over the last month",
         "The recent direction. It comes from the same prices as the longer trend, so it is not a second opinion."),
    ):
        if val is not None and abs(val) >= floor:
            (up if val > 0 else down).append(sign((rise if val > 0 else fall).format(_pct(val)), why, "price trend", none))
    if sma200 is not None:
        ind.append(reading("200-day average", f"{sma200:+.1f}%", "Above its long trend" if sma200 > 0 else "Below its long trend",
                           UP if sma200 > 0 else DOWN, "Late at turning points, and wrong again and again when price goes sideways.", none))
    else:
        gaps.append({"what": "Long trend", "why": "Fewer than 200 days of prices are stored for this ticker."})
    if sma50 is not None:
        ind.append(reading("50-day average", f"{sma50:+.1f}%", "Above its medium trend" if sma50 > 0 else "Below its medium trend",
                           UP if sma50 > 0 else DOWN, "Comes from the same prices as the 200-day average, so it is not a second opinion.", none))
    if mom is not None:
        ind.append(reading("12-month move, without the last month", f"{mom:+.1f}%", "A strong year" if mom > 0 else "A weak year",
                           UP if mom > 0 else DOWN, "Works across a basket of stocks, if at all. One company can break it with one report.", none))

    # ── Short-term stretch
    rsi2, rsi14 = fin(d.get("rsi_2")), fin(d.get("rsi_14"))
    hits = list(zip(card.get("lens_hits") or [], card.get("lens_sides") or []))
    pullback = any("pullback" in str(h[0]).lower() and s == "bull" for h, s in hits)
    if rsi2 is not None:
        if rsi2 <= 10:
            mean_, trap = "Sold hard in the last few days", ("In a rising stock this has been a place to buy. In a falling one it usually "
                                                             "just means it is falling.")
        elif rsi2 >= 90:
            mean_, trap = "Bought hard in the last few days", "Strong stocks can stay like this for weeks. It is not a reason to sell."
        else:
            mean_, trap = "No extreme", "Between 10 and 90 it says nothing. Do not read a direction into it."
        ind.append(reading("RSI(2), the last few days", f"{rsi2:.0f} of 100", mean_, UP if pullback and rsi2 <= 10 else "", trap,
                           t("equity-pullbacks") if pullback else none))
        if rsi2 <= 10 and sma200 is not None and sma200 < 0:
            either.append(sign("Sold hard for days, inside a falling trend",
                               "It looks like a cheap entry. The version that passed part of a test needs the stock above its 200-day average, and this one is not.",
                               "short-term", none))
        elif rsi2 >= 90:
            either.append(sign("Already jumped in the last few days",
                               "Buying now means paying after the move. A pause or a dip is normal and does not mean the trend is over.", "short-term", none))
    if rsi14 is not None:
        ind.append(reading("RSI(14), the last few weeks", f"{rsi14:.0f} of 100",
                           "Stretched up" if rsi14 >= 70 else "Stretched down" if rsi14 <= 30 else "No extreme", "",
                           "“Overbought” is not a sell signal. The strongest stocks spend months above 70.", none))

    # ── Lists it is on, unless the figure behind the list is already a sign of its own
    breadth, posture = fin(d.get("rev_breadth_30d")), str(d.get("sector_posture") or (card.get("sector") or {}).get("posture") or "")
    ins_card: Optional[Mapping[str, Any]] = card.get("insider") if isinstance(card.get("insider"), Mapping) else None
    has_insider_sign = bool(ins_card and str(ins_card.get("label") or "NONE") in ("CLUSTER BUY", "NOTABLE BUY", "EXERCISE HOLD"))
    said = (
        ({"revisions"} if breadth is not None and abs(breadth) >= 0.2 else set())
        | ({"core_rotation"} if posture == "FAVOR" else set())
        | ({"leaders"} if mom is not None and mom >= 1.0 else set())
        | ({"insiders"} if has_insider_sign else set())
    )
    lens_id = _lens_ids()
    for h, side in hits:
        name, lab = (str(h[0]), str(h[1])) if isinstance(h, (list, tuple)) and len(h) > 1 else (str(h), "")
        if side not in ("bull", "bear", "risk") or lens_id.get(name) in said:
            continue
        status = _LENS_TEST.get(lab.upper(), "")
        label, tone = _TEST.get(status, _UNTESTED)
        row = sign(f"On the “{name}” list", "A Discover list picked it today. Open Discover to see the rule behind the list.",
                   _LENS_KIND.get(lens_id.get(name, ""), f"list: {name}"), {"label": label, "tone": tone, "studies": []})
        (up if side == "bull" else down if side == "bear" else either).append(row)
    if d.get("post_earnings_crash_flag"):
        down.append(sign("Fell sharply after its last earnings report", "Stocks that broke down on earnings lagged the market over the next month in past data here.",
                         "earnings", none))

    # ── SEC Form 4 insider buys (multi-month equity context; 10b5-1 excluded)
    if ins_card is not None:
        ins_label = str(ins_card.get("label") or "NONE")
        ins_val = fin(ins_card.get("buy_value")) or 0.0
        n_buy = int(ins_card.get("n_opportunistic_buyers") or ins_card.get("n_buyers") or 0)
        stake_inc = fin(ins_card.get("median_stake_increase_pct"))
        c_suite = bool(ins_card.get("has_c_suite"))
        dd_52 = fin(ins_card.get("dist_52w_high_pct"))
        if ins_label in ("CLUSTER BUY", "NOTABLE BUY"):
            role_txt = "including CEO/CFO" if c_suite else "by officers or directors"
            extra_bits = []
            if stake_inc is not None:
                extra_bits.append(f"median +{stake_inc:.0f}% stake increase")
            if dd_52 is not None and dd_52 <= -15.0:
                extra_bits.append(f"{abs(dd_52):.0f}% off its 52-week high")
            extra_tail = f" ({', '.join(extra_bits)})" if extra_bits else ""
            up.append(sign(
                f"{_n(n_buy, 'insider', 'insiders')} bought ${ins_val:,.0f} on the open market in 90 days ({role_txt}){extra_tail}",
                "Rule 10b5-1 scheduled plans are excluded. Insider buying is a slow multi-month equity signal (useful for shares, "
                "LEAPS, or avoiding bearish bets), not a short-term option timing trigger.",
                "insiders", none,
            ))
            ind.append(reading(
                "Opportunistic insider buys, 90 days",
                f"{n_buy} buyer{'s' if n_buy != 1 else ''}, ${ins_val:,.0f}",
                "Cluster buy" if ins_label == "CLUSTER BUY" else "Notable executive buy",
                UP,
                "Slow signal (3–12 months); insiders are often early and buy well before a bottom.",
                none,
            ))
        elif ins_label == "EXERCISE HOLD":
            eh_n = int(ins_card.get("exercise_hold_buyers") or 1)
            up.append(sign(
                f"{_n(eh_n, 'insider', 'insiders')} exercised options and held the shares in the last 90 days",
                "Holding after exercise instead of immediately selling suggests willingness to stay exposed, though it is weaker than cash open-market cluster buying.",
                "insiders", none,
            ))
    elif "insider" in card and tk and str(d.get("sector_etf") or "") and (card.get("sector") or {}).get("etf") != tk:
        gaps.append({"what": "Insider filings", "why": "No cached SEC Form 4 scan on file for this ticker."})

    # ── SEC EDGAR structural landmines & corporate-action overhangs
    lm_rows = [x for x in (card.get("edgar_landmines") or []) if isinstance(x, Mapping)]
    for ev in lm_rows[:3]:
        etype = str(ev.get("event_type") or "")
        fdate = str(ev.get("filed_date") or "")
        if etype == "RESTATEMENT_8K_402":
            down.append(sign(f"Accounting non-reliance / restatement filed ({fdate})",
                             "Form 8-K Item 4.02 means prior financials can no longer be relied on; carries severe gap and tail risk.",
                             "company filings", FACT))
        elif etype == "AUDITOR_CHANGE_8K_401":
            down.append(sign(f"Auditor resignation or dismissal filed ({fdate})",
                             "Form 8-K Item 4.01 signals governance or accounting friction.",
                             "company filings", FACT))
        elif etype == "EXEC_DEPARTURE_8K_502":
            down.append(sign(f"CEO or CFO departure filed ({fdate})",
                             "Form 8-K Item 5.02 leadership exit adds execution uncertainty and overnight gap risk.",
                             "company filings", FACT))
        elif etype == "DILUTION_424B5":
            down.append(sign(f"Active equity offering / ATM dilution filing ({fdate})",
                             "Form 424B5 allows shares to be sold into rallies, acting as supply overhang on shares and long calls.",
                             "company filings", FACT))
        elif etype == "MERGER_ARB_DEAL":
            either.append(sign(f"Active merger or tender-offer filing ({fdate})",
                               "Deal terms usually cap upside near the offer price and crush option implied volatility.",
                               "company filings", FACT))
        elif etype == "FORM_144_SALE":
            either.append(sign(f"Notice of proposed restricted-stock sale filed ({fdate})",
                               "Form 144 precedes large insider sales; watch for near-term supply overhang.",
                               "company filings", FACT))
        elif etype == "SHELF_S3":
            either.append(sign(f"Equity shelf registration filed ({fdate})",
                               "Form S-3 enables future share issuance; not immediate dilution, but worth checking before buying long calls.",
                               "company filings", FACT))

    # ── Phase 3 alt-data context (federal contracts, 13F positioning, supply-chain lag, Congress clusters)
    gc_rows = [x for x in (card.get("gov_contracts") or []) if isinstance(x, Mapping)]
    if gc_rows:
        tot_gc = sum(fin(x.get("award_amount_usd")) or 0.0 for x in gc_rows)
        ag = str(gc_rows[0].get("agency") or "US Federal")
        if tot_gc > 0:
            up.append(sign(
                f"Won ${tot_gc / 1e6:,.1f}M in recent federal contracts ({ag})",
                "Large federal awards can support multi-week backlog repricing, especially on mid-cap contractors; check size relative to annual revenue.",
                "gov contracts", none,
            ))
    i13f: Optional[Mapping[str, Any]] = card.get("inst_13f") if isinstance(card.get("inst_13f"), Mapping) else None
    if i13f is not None:
        ilbl = str(i13f.get("signal_label") or "")
        if ilbl == "CROWDED_HF_RISK":
            nc = int(i13f.get("crowding_count") or 0)
            either.append(sign(
                f"Held by {nc} tracked multi-manager hedge funds (13F crowding)",
                "Heavy hedge-fund overlap raises the risk of sharp forced-deleveraging gaps during market stress.",
                "institutional", none,
            ))
        elif ilbl == "SUPERINVESTOR_DISCOUNT":
            sups = ", ".join(str(x) for x in (i13f.get("superinvestors") or [])[:2])
            disc = fin(i13f.get("discount_pct"))
            disc_txt = f" ({abs(disc):.0f}% below their quarter average)" if disc is not None else ""
            up.append(sign(
                f"Held by low-turnover fund {sups or 'superinvestor'}{disc_txt}",
                "13F filings are 45 days delayed; trading below the fund's quarter-average price avoids paying a stale markup, suited to shares rather than short-dated options.",
                "institutional", none,
            ))
    sc_rows = [x for x in (card.get("supply_chain") or []) if isinstance(x, Mapping)]
    if sc_rows:
        top_sc = sc_rows[0]
        cust = str(top_sc.get("customer") or "")
        c5 = fin(top_sc.get("customer_5d_pct"))
        gap = fin(top_sc.get("lag_gap_pct"))
        lbl_sc = str(top_sc.get("signal_label") or "")
        if cust and c5 is not None and gap is not None:
            (up if lbl_sc == "SUPPLY_CHAIN_LEAD_BULL" else down).append(sign(
                f"Major customer {cust} moved {c5:+.1f}% in 5 days while this supplier lagged by {gap:.1f} pts",
                "Customer–supplier economic links sometimes reprice with a lag, though company-specific news can break the link.",
                "supply chain", none,
            ))
    cg: Optional[Mapping[str, Any]] = card.get("congress") if isinstance(card.get("congress"), Mapping) else None
    if cg is not None and int(cg.get("member_count") or 0) >= 2:
        nm = int(cg.get("member_count") or 0)
        up.append(sign(
            f"{nm} members of Congress disclosed purchases within 45 days",
            "STOCK Act disclosures lag 30–45 days; cluster overlap is descriptive context only, not a short-term options trigger.",
            "congress", none,
        ))

    # ── Analysts
    if breadth is not None:
        share = (1.0 + breadth) / 2.0 * 100.0
        test = t("pead-and-revisions")
        if abs(breadth) >= 0.2:
            (up if breadth > 0 else down).append(sign(
                f"{share if breadth > 0 else 100 - share:.0f}% of analysts' estimate changes this month were {'raises' if breadth > 0 else 'cuts'}",
                "Estimates follow the news, so part of this is usually in the price already.", "analysts", test))
        ind.append(reading("Profit estimate changes, 30 days", f"{share:.0f}% raises", "Being raised" if breadth >= 0.2 else "Being cut" if breadth <= -0.2 else "Mixed",
                           UP if breadth >= 0.2 else DOWN if breadth <= -0.2 else "", "Analysts change their numbers together, and often after the price has moved.", test))
    else:
        gaps.append({"what": "Profit estimate changes", "why": "Too few analyst estimates are stored for this ticker."})
    acts = [a for a in (d.get("analyst_actions") or []) if isinstance(a, Mapping)]
    downs = [a for a in acts if str(a.get("action") or "").lower() == "down"]
    ups = [a for a in acts if str(a.get("action") or "").lower() == "up"]
    cuts = [a for a in acts if (fin(a.get("prior_pt")) or 0.0) > 0 and 0.0 < (fin(a.get("current_pt")) or 0.0) < (fin(a.get("prior_pt")) or 0.0)]
    raises = [a for a in acts if (fin(a.get("prior_pt")) or 0.0) > 0 and (fin(a.get("current_pt")) or 0.0) > (fin(a.get("prior_pt")) or 0.0)]
    last_act = max((str(a.get("date") or "") for a in acts), default="")
    for a, b, grade, target, bucket in ((downs, cuts, "downgrade", "price target cut", down), (ups, raises, "upgrade", "price target raise", up)):
        bits = ([_n(len(a), grade, grade + "s")] if a else []) + ([_n(len(b), target, target + "s")] if b else [])
        if bits:
            bucket.append(sign(f"{' and '.join(bits)} in the latest analyst notes (last {last_act})",
                               "These made no difference to the next two days when tested here. They explain the mood, not the next move.", "analysts", analyst_null))

    # ── News tone
    tones = [v for v in (fin(h.get("sentiment")) for h in (d.get("headlines") or []) if isinstance(h, Mapping)) if v is not None]
    if tones:
        avg = sum(tones) / len(tones)
        ind.append(reading("Tone of recent headlines", f"{sum(1 for v in tones if v > 0)} good, {sum(1 for v in tones if v < 0)} bad of {len(tones)}",
                           "Mostly good news" if avg >= 0.25 else "Mostly bad news" if avg <= -0.25 else "Mixed or neutral", "",
                           "A machine scored the words. Good news on a falling stock is common, and the price moves first.", news_null))

    # ── Sector
    sec: Mapping[str, Any] = card.get("sector") or {}
    etf = str(sec.get("etf") or d.get("sector_etf") or "")
    fund = t("vol-managed-outlook", only="" if etf == tk else "Passed for the fund only")
    if etf and posture in ("FAVOR", "AVOID"):
        (up if posture == "FAVOR" else down).append(sign(
            f"Its sector fund {etf} is {'one of the funds the monthly rotation holds' if posture == 'FAVOR' else 'rated weak by the monthly rotation'}" if etf != tk
            else f"{'Held' if posture == 'FAVOR' else 'Rated weak'} by the monthly fund rotation",
            f"The rotation was tested on funds, not on single stocks. Owning {etf} is the tested way to have this." if etf != tk
            else "It decides once a month. It says nothing about the next few days.", "sector", fund))
    rs = fin(sec.get("rs_63d_pct"))
    if etf and rs is not None:
        ind.append(reading(f"Sector {etf} against the market, 3 months", f"{rs:+.1f} points", "Ahead of the market" if rs > 0 else "Behind the market",
                           UP if rs > 0 else DOWN, "A leading sector can be the crowded one. Peer moves did not predict the next week here.",
                           t("sector-relative-forward")))
    standing = ((card.get("peers") or {}).get("standing") or {}).get("ret_63d_pct")
    if standing and re.fullmatch(r"\d+/\d+", str(standing)):
        pos, of = (int(x) for x in str(standing).split("/"))
        ind.append(reading("Rank among similar stocks, 3 months", f"{pos} of {of}", "Among the strongest" if pos <= of / 3 else "Among the weakest" if pos > of * 2 / 3 else "In the middle",
                           "", "Picking the best of a group did no better than the group when tested here.", t("pullback-peers")))

    # ── What option prices say
    iv, ratio = fin(d.get("atm_iv")), fin(d.get("iv_vs_rv_ratio"))
    move = fin(d.get("implied_move_1s_pct"))
    real_chain = str(d.get("chain_source") or "rv_proxy") != "rv_proxy" and iv is not None and iv > 0
    closes = list(d.get("closes_60d") or [])
    jump = jump_check(closes)
    one_day = jump if jump is not None and jump["share"] >= _JUMP_SHARE else None
    if real_chain and iv is not None:
        if ratio is not None and rv is not None:
            cheap, dear = ratio <= 0.9, ratio >= 1.15
            word = "cheap" if cheap else "expensive" if dear else "fairly priced"
            if cheap and one_day is not None:
                fair = one_day["rest_vol_pct"]
                tail = "and then they are not cheap at all" if iv >= fair else "and they are still cheaper than that"
                either.append(sign(
                    "Options look cheap, but one day explains much of it",
                    f"One move of {one_day['move_pct']:+.0f}% makes up {one_day['share'] * 100:.0f}% of the last month's movement. Without that day the stock "
                    f"moved at {fair:.0f}% a year and options charge {iv:.0f}%, {tail}.", "option prices", FACT))
            elif cheap or dear:
                either.append(sign(
                    f"Options are {word} against how much it has moved",
                    f"They charge for {iv:.0f}% a year; the last month moved at {rv:.0f}%. That "
                    f"{'helps a buyer of options' if cheap else 'works against a buyer of options and for a seller'}. It says nothing about up or down.",
                    "option prices", FACT))
            ind.append(reading("Option price against real movement", f"{iv:.0f}% against {rv:.0f}%", f"Options look {word}", "",
                               "Says nothing about direction. Cheap options usually mean the market expects a quieter month than the last one.", none))
        if move is not None and move > 0:
            days = round((move / iv) ** 2 * 365.0)
            ind.append(reading("Expected move from option prices", f"±{move:.0f}% in {days} days", "Two times out of three it should end inside this", "",
                               "One time in three it ends outside. It is a price people pay, not a forecast.", none))
        pu, pd_ = fin(d.get("rnd_prob_up_5pct")), fin(d.get("rnd_prob_dn_5pct"))
        if pu is not None and pd_ is not None:
            gap = (pu - pd_) * 100.0
            say = "about the same chance either way" if abs(gap) < 5 else f"a {'rise' if gap > 0 else 'fall'} as somewhat more likely"
            ind.append(reading("Chance of a 5% move in a month, from option prices", f"{pu * 100:.0f}% up, {pd_ * 100:.0f}% down", f"The market sees {say}", "",
                               "Includes the premium people pay for insurance, so it leans towards falls.", none))
        skew = fin(d.get("skew_25d_vp"))
        if skew is not None:
            ind.append(reading("Price of insurance against a fall", f"{skew:+.1f} points", "Puts cost more than calls" if skew > 0 else "Calls cost more than puts", "",
                               "Puts nearly always cost more. It is normal, not a warning." if skew > 0 else "Unusual: buyers are chasing a rise, and they are paying up for it.", none))
    else:
        gaps.append({"what": "Option prices", "why": "No stored option quotes for this ticker, so cost and expected move cannot be judged. Look at a live chain before buying an option."})

    # ── Chain-derived borrow rate & non-earnings skew velocity (same `option prices` kind)
    oflow: Optional[Mapping[str, Any]] = card.get("option_flow_overlay") if isinstance(card.get("option_flow_overlay"), Mapping) else None
    if oflow is not None:
        imp_borrow = fin(oflow.get("implied_borrow_pct"))
        if bool(oflow.get("htb_flag")) and imp_borrow is not None:
            either.append(sign(
                f"Option prices imply hard-to-borrow short fee (~{imp_borrow:.1f}% a year)",
                "Derived from put–call parity after trailing dividends. High borrow reflects heavy short demand and increases squeeze and gap risk either way.",
                "option prices", FACT,
            ))
            ind.append(reading("Implied short borrow rate", f"{imp_borrow:.1f}% / yr", "Hard to borrow", "",
                               "Can be distorted by sudden special dividends or wide spreads; treat as a crowding warning, not a direction forecast.", FACT))
        vel_lbl = str(oflow.get("skew_velocity_label") or "NONE")
        if vel_lbl == "CALL_SKEW_SURGE":
            d_cw = fin(oflow.get("cw_spread_delta_5d"))
            up.append(sign(
                f"Call prices jumped relative to puts over 5 sessions ({d_cw:+.1f} vol pts, outside earnings)" if d_cw is not None else "Call prices jumped relative to puts over 5 sessions (outside earnings)",
                "Rapid call-skew repricing outside earnings can reflect informed positioning or takeover chatter, but chasing elevated IV hurts option buyers.",
                "option prices", none,
            ))
        elif vel_lbl == "PUT_SMIRK_SURGE":
            d_sm = fin(oflow.get("smirk_delta_5d"))
            down.append(sign(
                f"Downside put skew surged over 5 sessions ({d_sm:+.1f} vol pts, outside earnings)" if d_sm is not None else "Downside put skew surged over 5 sessions (outside earnings)",
                "Institutional hedgers suddenly paying up for 25-delta downside protection outside earnings is a caution sign.",
                "option prices", none,
            ))
        elif vel_lbl == "TERM_INVERT_NON_EARNINGS":
            d_tm = fin(oflow.get("term_slope_delta_5d"))
            either.append(sign(
                f"Near-term option volatility inverted sharply ({d_tm:+.1f} vol pts, outside earnings)" if d_tm is not None else "Near-term option volatility inverted sharply (outside earnings)",
                "Front-month IV rising well above back months without scheduled earnings usually means the market expects an imminent binary event.",
                "option prices", none,
            ))

    # ── Things that can hurt either way
    dte = d.get("days_to_earnings")
    if isinstance(dte, int) and not isinstance(dte, bool) and dte >= 0:
        if dte <= 45:
            either.append(sign(f"Earnings in {_n(dte, 'day', 'days')} ({d.get('earnings_date')})",
                               "The price can jump past any stop overnight. Options lose value the morning after, even when you got the direction right.", "earnings", FACT))
    elif tk and str(d.get("sector_etf") or "") and etf != tk:
        gaps.append({"what": "Next earnings date", "why": "Not on file. Check the company's site before you hold anything over a month, above all an option."})
    if rv is not None and rv > 0:
        vol = one_day["rest_vol_pct"] if one_day is not None else rv
        day = vol / math.sqrt(252.0)
        low = worst_day(closes)
        tail = f" Its worst day in the last three months was {low:.0f}%, and a stop does not protect you from a jump like that overnight." if low is not None and low <= -2 * day else ""
        either.append(sign(f"A normal day is a move of about {day:.1f}%", f"A stop closer than that gets hit by noise.{tail}", "size of moves", FACT))
        ind.append(reading("How much it moves, last 20 days", f"{rv:.0f}% a year", f"About {rv / math.sqrt(252.0):.1f}% on a normal day", "",
                           "Looks backwards. It is lowest just before things change.", none))
    res, sup = [x for x in (d.get("resistances") or []) if isinstance(x, Mapping)], [x for x in (d.get("supports") or []) if isinstance(x, Mapping)]
    ru, rd = fin(res[0].get("pct")) if res else None, fin(sup[0].get("pct")) if sup else None
    if ru is not None and rd is not None and ru > 0 > rd:
        to_high, to_low = ru * 100.0, -rd * 100.0
        away = [f"{x:.{0 if x >= 3 else 1}f}% {w} to {_level(lv)}" for x, w, lv in ((to_high, "up", res[0]), (to_low, "down", sup[0])) if x >= 0.5]
        at = [f"right at {_level(lv)}" for x, lv in ((to_high, res[0]), (to_low, sup[0])) if x < 0.5]
        head = ", ".join(at + away)
        either.append(sign(head[0].upper() + head[1:],
                           "From here there is " + ("more room down than up to the levels people watch." if to_low > to_high * 1.2 else "more room up than down to the levels people watch." if to_high > to_low * 1.2 else "about as much room each way.")
                           + " They are where others look, not walls.", "levels", none))
    macro = str(d.get("next_macro_event") or "none")
    got = re.match(r"(.+?) (\d{4}-\d{2}-\d{2}) \((\d+)d\)", macro)
    if got:
        names = {"NFP": "The US jobs report", "CPI": "US inflation figures", "FOMC": "The US interest rate decision"}
        either.append(sign(f"{names.get(got.group(1), got.group(1))} in {_n(int(got.group(3)), 'day', 'days')} ({got.group(2)})",
                           "It can move the whole market at once. Such days moved it only a little more than other days when measured here, so it is a date to know, not a reason to act.", "calendar", FACT))
    fit: Mapping[str, Any] = card.get("portfolio_fit") or {}
    # A sleeve target is what the rule would hold, not something bought (`portfolio_fit.is_target_only`).
    owned = {str(h.get("ticker") or "").upper() for h in (fit.get("holdings") or [])
             if isinstance(h, Mapping) and "(target)" not in str(h.get("source") or "").lower()}
    note = str(d.get("open_position_note") or "")
    held = tk in owned
    corr = [(str(c[0]), fin(c[1])) for c in (fit.get("correlations") or [])
            if isinstance(c, (list, tuple)) and len(c) > 1 and str(c[0]).upper() in owned - {tk}]
    close = [(n, r) for n, r in corr if r is not None and r >= 0.7]
    if held:
        either.append(sign("You already own this", "Buying more puts more of your money in one place.", "your account", FACT))
    elif note.startswith("Open in "):
        either.append(sign("There is already an open trade in this", f"It is {note[0].lower()}{note[1:]}. A second one adds to the same bet.", "your account", FACT))
    elif note:
        either.append(sign("Open trades in the same sector", f"{note}. One bad day for the sector hits all of them.", "your account", FACT))
    if close:
        either.append(sign(f"Moves with what you own: {', '.join(n for n, _ in close[:3])}",
                           f"It moved together with {close[0][0]} ({close[0][1]:.2f} out of 1). Holding both is closer to one big position than to two.", "your account", FACT))
    tfsa = str(account_type).lower() == "tfsa"
    cdr = d.get("cdr_ticker")
    either.append(sign("Priced in US dollars", "If the Canadian dollar rises, you lose part of the gain, and the other way round."
                       + (f" A version hedged into Canadian dollars trades in Canada ({cdr} CDR)." if cdr else ""), "currency", FACT))

    choices = _stock_choices(tk, etf=etf, posture=posture, tfsa=tfsa, held=held, has_options=real_chain,
                             pullback=pullback, t=t, swing=swing_loses, none=none, fund=fund)
    return assemble(subject=tk, desk="stocks", up=up, down=down, either=either, gaps=gaps, indicators=ind, choices=choices,
                    more=f"/desk#tab=card&ticker={tk}")


def _stock_choices(tk: str, *, etf: str, posture: str, tfsa: bool, held: bool, has_options: bool, pullback: bool, t: Any,
                   swing: Mapping[str, Any], none: Mapping[str, Any], fund: Mapping[str, Any]) -> List[Dict[str, Any]]:
    no_opt = "" if has_options else "No stored option quotes for this ticker."
    out = [
        choice("Wait", "The signs disagree, or nothing here has passed a test.", "Costs nothing, and the setup may come back at a better price.",
               "You can miss a move.", none),
        choice("Buy the shares", "You think it rises over weeks and can sit through a dip.", "No expiry and a small cost to trade. You can wait out a bad week.",
               "Ties up the most money, and you carry the whole fall.", t("equity-pullbacks") if pullback else none,
               link=_evaluate(tk, "equity", "bull", 10, "shares")),
        choice("Buy a call", "You expect a rise soon, and a bigger one than the option already charges for.", "The most you can lose is what you paid.",
               "It loses value every day. Held one to three days, the average option bought here lost money, mostly to the gap between buying and selling prices.",
               swing, link=_evaluate(tk, "equity", "bull", 10, "long_option_90d"), blocked=no_opt),
        choice("Buy a put", "You expect a fall soon." + (" In a TFSA this is the only direct way to gain from one." if tfsa else ""), "The most you can lose is what you paid.",
               "Falls are often fast and short, and puts usually cost more than calls.", swing,
               link=_evaluate(tk, "equity", "bear", 10, "long_option_90d"), blocked=no_opt),
    ]
    if etf and etf != tk:
        out.append(choice(f"Buy the sector fund {etf} instead", "You like the industry more than this one company.", "One bad report cannot sink you."
                          + (" The monthly rotation holds it now." if posture == "FAVOR" else ""), "You give up the extra gain if this company is the winner.", fund,
                          link=_evaluate(etf, "equity", "bull", 20, "shares")))
    out.append(choice("Sell a call against shares you own", "You own 100 shares and expect it to go nowhere.", "You are paid now, whatever happens.",
                      "Your gain is capped and the fall is still yours. Simply holding did better in the test here.", t("covered-call-tfsa-dolt"),
                      blocked="" if held else "Needs 100 shares you already own."))
    out.append(choice("An option spread", "You want to pay less, or be paid, for a view with a fixed worst case.", "Cheaper than one option, with a known largest loss.",
                      "Two contracts mean paying the price gap twice. Only one version, on SPY, has passed part of a test.",
                      t("options-dte-o1") if tk == "SPY" else none, link=_evaluate(tk, "equity", "bull", 30, "debit_vertical"),
                      blocked="Not allowed in a TFSA." if tfsa else no_opt))
    if held and has_options:
        out.append(choice("Protect what you own with a put", "You want to keep the shares through something risky.", "Sets a floor under your loss until it expires.",
                          "It is insurance: most of the time you pay and do not use it.", none, link=_evaluate(tk, "equity", "bear", 30, "long_option_90d")))
    return out


def discover_signs(row: Mapping[str, Any], *, ledger: Optional[Mapping[str, Any]] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Short plain reasons each way for one Discover table row, from the figures already in that row.

    `passed` marks a sign that passed at least part of a test for this very ticker, as on the card.
    """
    up: List[Dict[str, Any]] = []
    down: List[Dict[str, Any]] = []
    watch: List[Dict[str, Any]] = []

    def say(text: str, *study: str) -> Dict[str, Any]:
        return {"text": text, "passed": bool(study) and tested(*study, ledger=ledger)["tone"] in ("good", "part")}

    sma, mom, d5 = fin(row.get("dist_sma200_pct")), fin(row.get("mom_12_1_pct")), fin(row.get("chg_5d_pct"))
    if sma is not None and abs(sma) >= 1:
        (up if sma > 0 else down).append(say(f"{_pct(sma, 1)} {'above' if sma > 0 else 'below'} its 200-day average"))
    if mom is not None and abs(mom) >= 1:
        (up if mom > 0 else down).append(say(f"{'up' if mom > 0 else 'down'} {_pct(mom, 1)} over the past year, leaving out the last month"))
    posture, etf = str(row.get("sector_posture") or ""), str(row.get("sector_etf") or "")
    if posture in ("FAVOR", "AVOID"):
        word = "held" if posture == "FAVOR" else "rated weak"
        own = etf == str(row.get("ticker") or "")
        (up if posture == "FAVOR" else down).append(say(f"{word} by the monthly fund rotation", "vol-managed-outlook") if own
                                                    else say(f"its sector fund {etf} is {word} by the monthly rotation"))
    tags, flags = row.get("tags") or [], [str(f) for f in (row.get("flags") or [])]
    if "PULLBACK" in tags:
        up.append(say("dip in a rising trend: made money in its test, but no more than SPY did", "equity-pullbacks"))
    if sma is not None and sma < 0 and (fin(row.get("rsi_2")) or 100.0) <= 15:
        watch.append(say("sold hard inside a falling trend, which is not the tested dip"))
    pos = fin(row.get("pos_52w_pct"))
    if pos is not None and pos >= 95 and d5 is not None and d5 >= 5:
        watch.append(say(f"at its one-year high after rising {d5:.1f}% in 5 days"))
    for f in flags:
        got = re.match(r"EARN:(\d+)d", f)
        if got:
            watch.append(say(f"earnings in {_n(int(got.group(1)), 'day', 'days')}"))
        elif f not in ("BELOW_200D", "AVOID_SEC"):
            watch.append(say(f.replace("_", " ").lower()))
    if "HOT_FLOW" in tags:
        watch.append(say("unusual option trading, which does not say which way"))
    return {"up": up, "down": down, "watch": watch}


# ── Terminal ──────────────────────────────────────────────────────────────

def text_lines(s: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """The panel as (style, line) pairs for the terminal. Styles: head, up, down, warn, dim, plain."""
    out: List[Tuple[str, str]] = [("head", str(s["headline"])), ("plain", str(s["proof"])), ("dim", str(s["note"]))]
    for title, key, style in (("Points up", UP, "up"), ("Points down", DOWN, "down"), ("Easy to miss, whichever way it goes", "either", "warn")):
        out.append(("head", title))
        out += [(style, f"  {x['text']}  [{x['test']['label']}]") if i == 0 else ("dim", f"      {x['why']}") for x in s[key] for i in (0, 1)] or [("dim", "  Nothing found.")]
    if s["gaps"]:
        out.append(("head", "Not checked"))
        out += [("warn", f"  {g['what']}: {g['why']}") for g in s["gaps"]]
    out.append(("head", "What you could do"))
    for c in s["choices"]:
        out.append(("plain", f"  {c['title']}  [{c['blocked'] or c['test']['label']}]"))
        out.append(("dim", f"      Fits if: {c['fits']} For: {c['plus']} Against: {c['minus']}"))
    return out


def terminal_panel(s: Mapping[str, Any], *, up: str, down: str, warn: str) -> Any:
    """`text_lines` as one Rich panel, in the calling screen's own colours."""
    from rich.console import Group
    from rich.padding import Padding
    from rich.panel import Panel
    from rich.text import Text

    styles = {"head": "bold", "up": up, "down": down, "warn": warn, "dim": "dim", "plain": ""}
    rows = [Padding(Text(line.lstrip(), style=styles[style]), (1 if style == "head" and i else 0, 0, 0, len(line) - len(line.lstrip())))
            for i, (style, line) in enumerate(text_lines(s))]
    return Panel(Group(*rows), title=f"Both sides of {s['subject']}", title_align="left", border_style="dim")


__all__ = ["COUNT_NOTE", "DOWN", "FACT", "UP", "assemble", "choice", "discover_signs", "fin", "jump_check", "reading", "sign",
           "stock_sides", "tested", "terminal_panel", "tested_null", "text_lines", "worst_day"]
