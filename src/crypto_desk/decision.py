"""Pre-mortem and verdict for every scanned candidate: ACTIONABLE, WATCH or PASS, with the exact reason.

"Assume this trade lost money. Why?" Each failure mode is tested and answered as a hard fail or a warning. A hard fail
makes the candidate a PASS. A warning caps it at WATCH. A check that cannot be made is a warning, never an all-clear.

ACTIONABLE also needs evidence: a registered test that reached LEAD or VALIDATED. A clean setup from an unproven rule
is a WATCH, because nothing measured says it earns anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import pandas as pd

from src.crypto_desk.features import BookFeatures, book_features
from src.crypto_desk.hyperliquid import L2BookSnapshot, PerpAssetContext
from src.crypto_desk.scanners import (
    BtcRegimeGate,
    CarryOpportunity,
    DeskScanBundle,
    LeverageShout,
    drop_incomplete_bars,
    regime_action,
)
from src.crypto_desk.research_gate import GATE
from src.crypto_desk.staging import HARD_GATES, OpenExposure

ACTIONABLE, WATCH, PASS = "ACTIONABLE", "WATCH", "PASS"
VERDICTS: Tuple[str, ...] = (ACTIONABLE, WATCH, PASS)
PROVEN_TIERS: frozenset[str] = frozenset({"LEAD", "VALIDATED"})

MAX_SLIPPAGE_BPS: float = 5.0            # crossing the target size, from the top five book levels
MAX_SPREAD_BPS: float = 10.0
WARN_SPREAD_BPS: float = 5.0
MIN_VOLUME_USD: float = 10_000_000.0
WARN_VOLUME_USD: float = 25_000_000.0
HIGH_CORRELATION: float = 0.70           # 30 daily returns against Bitcoin
CORRELATION_DAYS: int = 30

# Scanner gates that only say something is unknown or unconfirmed. Every other gate is a hard fail.
_WARN_GATES: frozenset[str] = frozenset({
    "SKEW_NOT_CONFIRMED", "SKEW_UNKNOWN", "FUNDING_STABILITY_UNKNOWN", "NO_L2_BOOK", "NEGATIVE_BASIS_ENTRY",
})


@dataclass(frozen=True)
class Flag:
    code: str
    level: str                           # fail / warn
    text: str


@dataclass(frozen=True)
class Decision:
    verdict: str
    coin: str
    side: str                            # long / short / carry
    playbook_id: str
    tier: str
    tested: bool
    thesis: str
    edge: str
    invalidation: str
    flags: Tuple[Flag, ...]
    edge_value: Optional[float]          # net EV per $1 at risk, or net return on carry capital
    regime_priority: bool

    @property
    def reason(self) -> str:
        """Why it was downgraded: the first decisive flag."""
        return self.flags[0].text if self.flags else ""


def btc_correlation(
    candles: Optional[pd.DataFrame], btc: Optional[pd.DataFrame], *, asof_ms: int, days: int = CORRELATION_DAYS
) -> Optional[float]:
    """Correlation of completed daily returns, on days both traded. None unless the whole window is there."""
    if candles is None or btc is None or candles.empty or btc.empty:
        return None
    series = []
    for df in (candles, btc):
        done = drop_incomplete_bars(df, asof_ms)
        s = pd.Series(pd.to_numeric(done["close"]).to_numpy(dtype=float), index=done["open_time_ms"].astype("int64"))
        series.append(s[~s.index.duplicated(keep="last")].sort_index())
    both = pd.concat(series, axis=1, join="inner").tail(days + 1)
    if len(both) < days + 1:
        return None
    ret = both.pct_change().dropna()
    if not bool((ret.std() > 0.0).all()):            # a price that never moved has no correlation
        return None
    value = float(ret.iloc[:, 0].corr(ret.iloc[:, 1]))
    return value if math.isfinite(value) else None


# ── Pre-mortem ────────────────────────────────────────────────────────────

def _liquidity_flags(asset: PerpAssetContext, book: Optional[BookFeatures], side: str) -> List[Flag]:
    out: List[Flag] = []
    if book is None:
        out.append(Flag("BOOK_UNREAD", "warn", "The order book could not be read, so exit cost is unknown."))
    else:
        size = f"${book.target_notional_usd:,.0f}"
        slip = book.slippage_bps("long" if side == "long" else "short")
        if slip is None:
            out.append(Flag("THIN_BOOK", "fail", f"The top five book levels cannot fill {size}."))
        elif slip > MAX_SLIPPAGE_BPS:
            out.append(Flag("HIGH_SLIPPAGE", "fail", f"Crossing {size} costs {slip:.1f} bps of slippage (limit {MAX_SLIPPAGE_BPS:.0f})."))
        if book.spread_bps is None:
            out.append(Flag("SPREAD_UNKNOWN", "warn", "The bid-ask spread is unknown."))
        elif book.spread_bps > MAX_SPREAD_BPS:
            out.append(Flag("EXTREME_SPREAD", "fail", f"The spread is {book.spread_bps:.1f} bps (limit {MAX_SPREAD_BPS:.0f})."))
        elif book.spread_bps > WARN_SPREAD_BPS:
            out.append(Flag("WIDE_SPREAD", "warn", f"The spread is {book.spread_bps:.1f} bps."))
    vlm = asset.day_ntl_vlm
    if not vlm >= MIN_VOLUME_USD:
        out.append(Flag("LOW_VOLUME", "fail", f"Only ${vlm / 1e6:.1f}M traded in 24h (limit ${MIN_VOLUME_USD / 1e6:.0f}M)."))
    elif vlm < WARN_VOLUME_USD:
        out.append(Flag("MODEST_VOLUME", "warn", f"${vlm / 1e6:.1f}M traded in 24h is modest."))
    return out


def _regime_flags(
    gate: BtcRegimeGate, side: str, playbook_id: str, corr: Optional[float], exposures: Sequence[OpenExposure]
) -> List[Flag]:
    """Directional trades only: a delta-neutral carry has no Bitcoin direction to be wrong about."""
    if side == "carry":
        return []
    out: List[Flag] = []
    if gate.state == "unknown":
        out.append(Flag("REGIME_UNKNOWN", "warn", "The Bitcoin regime is unknown."))
    elif regime_action(gate, playbook_id) == "suppress":
        out.append(Flag("BTC_TREND_EXPANSION", "fail", f"{gate.text}. Fades are suppressed."))
    against = (side == "short" and gate.direction == "up") or (side == "long" and gate.direction == "down")
    if corr is None:
        out.append(Flag("CORRELATION_UNKNOWN", "warn", "Too little history to measure correlation with Bitcoin."))
    elif corr >= HIGH_CORRELATION:
        if against:
            level = "fail" if gate.state == "trend_expansion" else "warn"
            out.append(Flag("AGAINST_BTC", level, f"{corr:.2f} correlated with Bitcoin, and the trade is against its trend."))
        held = [e.coin for e in exposures if e.side == side]
        if held:
            out.append(Flag("CORRELATED_BOOK", "warn", f"{corr:.2f} correlated with Bitcoin, and you are already {side} {', '.join(held[:3])}."))
    return out


def _gate_flags(gates: Sequence[str], gate_text: Mapping[str, str], *, untested_edge: bool) -> List[Flag]:
    out: List[Flag] = []
    for g in gates:
        code = g.split(" ", 1)[0]
        text = gate_text.get(code, g.replace("_", " ").capitalize())
        if code == "NEGATIVE_NET_EV" and untested_edge:
            # With no measured edge the assumed edge is zero, so EV is minus the costs by construction
            out.append(Flag("EDGE_UNMEASURED", "warn", "No test has measured a price edge, so expected value is only the costs."))
            continue
        level = "warn" if code in _WARN_GATES and code not in HARD_GATES else "fail"
        out.append(Flag(code, level, text))
    return out


def _evidence_flag(tier: str, tested: bool) -> List[Flag]:
    if tier in PROVEN_TIERS or tier == "DEAD":       # DEAD already carries STRATEGY_DEAD
        return []
    return [Flag(
        "NOT_PROVEN", "warn",
        "Its registered test did not separate the edge from noise." if tested else "No registered test has measured this rule.",
    )]


def _finish(flags: Sequence[Flag]) -> Tuple[Flag, ...]:
    """One row per code, hard fails first, and a failed strategy before any other reason."""
    unique: Dict[str, Flag] = {}
    for f in flags:
        kept = unique.get(f.code)
        if kept is None or (kept.level == "warn" and f.level == "fail"):
            unique[f.code] = f
    return tuple(sorted(unique.values(), key=lambda f: (f.level != "fail", f.code != "STRATEGY_DEAD", f.code not in HARD_GATES)))


def verdict_for(flags: Sequence[Flag], tier: str) -> str:
    if any(f.level == "fail" for f in flags):
        return PASS
    return ACTIONABLE if not flags and tier in PROVEN_TIERS else WATCH


# ── Candidates ────────────────────────────────────────────────────────────

def _px(x: float) -> str:
    return f"${x:,.2f}" if x >= 1000 else f"${x:,.5g}"


def _money(x: float) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.2f}"


def decide_shout(
    s: LeverageShout, asset: PerpAssetContext, *, book: Optional[BookFeatures], gate: BtcRegimeGate, corr: Optional[float], tested: bool,
    exposures: Sequence[OpenExposure], gate_text: Mapping[str, str],
) -> Decision:
    plan, ev = s.sizing_plan, s.net_ev
    maker = s.order_mode != "taker"
    net = ev.maker_net_ev_usd if maker else ev.taker_net_ev_usd
    risk = plan.notional_usd * plan.effective_stop_loss_frac
    per = net / risk if risk > 0.0 and math.isfinite(net) else None
    unmeasured = not tested and s.expected_move_frac == 0.0
    flags = _finish([
        *_gate_flags(s.gates, gate_text, untested_edge=unmeasured), *_liquidity_flags(asset, book, s.side),
        *_regime_flags(gate, s.side, s.playbook_id, corr, exposures), *_evidence_flag(s.validation_status, tested),
    ])
    how = "resting" if maker else "crossing"
    edge = (f"edge unmeasured; {how} costs {_money(net)}" if unmeasured else
            f"{_money(net)} net {how}" + (f", {_money(per)} per $1 risked" if per is not None else ""))
    exit_plan = s.metrics.get("exit_plan") or {}
    inv = f"{'below' if s.side == 'long' else 'above'} {_px(s.stop_px)} ({s.stop_dist_frac * 100:.1f}%)"
    if exit_plan.get("time_exit_hours"):
        inv += f", or after {float(exit_plan['time_exit_hours']):.0f}h"
    return Decision(
        verdict_for(flags, s.validation_status), s.coin, s.side, s.playbook_id, s.validation_status, tested, s.rationale,
        edge, inv, flags, per, regime_action(gate, s.playbook_id) == "prioritize",
    )


def decide_carry(
    o: CarryOpportunity, asset: PerpAssetContext, *, book: Optional[BookFeatures], gate: BtcRegimeGate, tested: bool,
    gate_text: Mapping[str, str],
) -> Decision:
    flags = list(_gate_flags(o.gates, gate_text, untested_edge=False)) + _liquidity_flags(asset, book, "carry")
    pred, now = o.predicted_hl_funding_hourly, o.current_funding_hourly
    if pred is None:
        flags.append(Flag("PREDICTION_UNKNOWN", "warn", "Predicted funding is unavailable, so decay cannot be ruled out."))
    elif now > 0.0 and pred < 0.8 * now:
        flags.append(Flag("FUNDING_DECAYING", "fail", f"Predicted funding is {pred / now * 100:.0f}% of the current rate."))
    done = _finish([*flags, *_evidence_flag(o.validation_status, tested)])
    be = f"{o.breakeven_hours:.0f}h" if math.isfinite(o.breakeven_hours) else "never"
    liq = f", or the perp rises {o.perp_short_liq_dist_frac * 75:.0f}%" if o.perp_short_liq_dist_frac else ""
    hedge = o.spot_pair if o.spot_venue_tag == "HL_NATIVE_SPOT" else "spot on another venue"
    return Decision(
        verdict_for(done, o.validation_status), o.coin, "carry", o.playbook_id, o.validation_status, tested,
        f"Funding pays {now * 876_000:+.0f}% a year; hedged with {hedge} at {o.perp_leverage:.1f}x",
        f"{o.capital_adjusted_apr * 100:+.1f}% a year net on capital, break-even {be}",
        f"net yield under {o.tbill_hurdle_apr * 100:.1f}%{liq}", done, o.capital_adjusted_apr,
        regime_action(gate, o.playbook_id) == "prioritize",
    )


def _rank(d: Decision) -> Tuple[Any, ...]:
    """Verdict, then evidence, then fewer flags, then regime fit. Edge orders only like with like."""
    tier = {"VALIDATED": 0, "LEAD": 1, "SPECULATIVE": 2, "DEAD": 3}.get(d.tier, 2)
    return (
        VERDICTS.index(d.verdict), tier, not d.tested, len(d.flags), not d.regime_priority, d.side == "carry",
        -(d.edge_value if d.edge_value is not None and math.isfinite(d.edge_value) else -math.inf), d.coin, d.playbook_id,
    )


def build_board(
    bundle: DeskScanBundle, assets: Mapping[str, PerpAssetContext], *, scoreboard: Sequence[Mapping[str, Any]],
    correlations: Mapping[str, Optional[float]], exposures: Sequence[OpenExposure], gate_text: Mapping[str, str],
    books: Mapping[str, L2BookSnapshot], closed_research: Optional[Mapping[str, str]] = None,
) -> List[Decision]:
    """Every candidate, ranked. Slippage is measured for the size each one would actually trade. A playbook whose
    test is closed stays on the board as a pass."""
    tested = {str(r["strategy_id"]) for r in scoreboard}
    out: List[Decision] = []
    candidates: List[Union[LeverageShout, CarryOpportunity]] = [*bundle.directional, *bundle.carry]
    for c in candidates:
        size = c.sizing_plan.notional_usd if isinstance(c, LeverageShout) else c.notional_usd
        book = book_features(books.get(c.coin), size) if size > 0.0 else None
        ok = c.playbook_id in tested
        if isinstance(c, LeverageShout):
            out.append(decide_shout(
                c, assets[c.coin], book=book, gate=bundle.btc_gate, corr=correlations.get(c.coin), tested=ok,
                exposures=exposures, gate_text=gate_text,
            ))
        else:
            out.append(decide_carry(c, assets[c.coin], book=book, gate=bundle.btc_gate, tested=ok, gate_text=gate_text))
    for i, d in enumerate(out):
        if d.playbook_id in (closed_research or {}):
            flag = Flag(GATE, "fail", gate_text.get(GATE, "Its test is closed."))
            out[i] = replace(d, verdict=PASS, flags=(flag, *d.flags))
    return sorted(out, key=_rank)


def board_payload(rows: Sequence[Decision], labels: Mapping[str, str]) -> Dict[str, Any]:
    n = {v: sum(d.verdict == v for d in rows) for v in VERDICTS}
    if n[ACTIONABLE]:
        head = f"{n[ACTIONABLE]} actionable, {n[WATCH]} to watch."
    elif n[WATCH]:
        head = f"Nothing is actionable. {n[WATCH]} to watch."
    else:
        head = "Nothing is actionable and nothing is worth watching."
    return {
        "headline": head, "counts": n,
        "rows": [
            {
                "verdict": d.verdict, "coin": d.coin, "side": d.side, "playbook_id": d.playbook_id,
                "playbook": labels.get(d.playbook_id, d.playbook_id), "tier": d.tier, "tested": d.tested,
                "thesis": d.thesis, "edge": d.edge, "invalidation": d.invalidation, "reason": d.reason,
                "flags": [{"code": f.code, "level": f.level, "text": f.text} for f in d.flags],
                "regime_priority": d.regime_priority,
            }
            for d in rows
        ],
    }


__all__ = [
    "ACTIONABLE", "Decision", "Flag", "MAX_SLIPPAGE_BPS", "PASS", "VERDICTS", "WATCH", "board_payload",
    "btc_correlation", "build_board", "decide_carry", "decide_shout", "verdict_for",
]
