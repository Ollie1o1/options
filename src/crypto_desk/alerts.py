"""Action-only crypto alerts for `opt notify --crypto` (Discord embed plus one desktop toast).

Signals ping only when they are actionable and their playbook is at least a LEAD. Account-safety
alerts (liquidation distance, missing stops) always ping, with a cooldown per alert and level.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.crypto_desk.live import PLAYBOOK_LABELS, DeskSnapshot
from src.crypto_desk.paper_book import BOOK_HIGH_RISK
from src.crypto_desk.staging import signed_usd
from src.notifications import COLOR_BAD, COLOR_INFO, COLOR_WARN, AlertEvent
from src.paths import repo_path

DEFAULT_CRYPTO_STATE_PATH = "data/crypto_notify_state.json"
_COOLDOWN_SEC: Dict[str, float] = {"CRITICAL": 3600.0, "WARN": 6 * 3600.0, "INFO": 24 * 3600.0}
_PING_TIERS: frozenset[str] = frozenset({"LEAD", "VALIDATED"})
_EXIT_WORDS: Dict[str, str] = {
    "stop_loss": "stopped out", "take_profit": "hit its target", "time_exit": "closed by the clock",
    "liquidation": "was liquidated", "perp_liquidation": "lost its perp leg to liquidation", "manual": "closed",
}


def _px(x: float) -> str:
    return f"${x:,.2f}" if x >= 1000 else f"${x:,.5g}"


def detect_crypto_events(snap: DeskSnapshot) -> List[AlertEvent]:
    """Events that need a human, most urgent first."""
    out: List[AlertEvent] = []
    for p in snap.wallet.positions:
        name = f"{p.coin} {p.side}"
        if "STOP_BEYOND_LIQ" in p.flags:
            out.append(AlertEvent(
                f"stop_beyond_liq:{p.coin}", "CRITICAL", "STOP_BEYOND_LIQ", f"{name}: stop sits past liquidation",
                "The stop cannot trigger before the position is liquidated. Move it or add margin.", "opt crypto wallet",
            ))
        if p.alert_level in ("CRITICAL", "DANGER", "WATCH") and p.liq_dist_frac is not None:
            out.append(AlertEvent(
                f"liq:{p.coin}:{p.alert_level}", "WARN" if p.alert_level == "WATCH" else "CRITICAL", "LIQ_PROXIMITY",
                f"{name}: {p.alert_level.lower()} liquidation distance",
                f"Liquidation {_px(p.liq_px or 0.0)} is {p.liq_dist_frac * 100:.1f}% away at {p.leverage:g}x.",
                "opt crypto wallet",
            ))
        if "NO_STOP" in p.flags or "PARTIAL_STOP" in p.flags:
            cover = "has no stop" if "NO_STOP" in p.flags else f"stop covers {p.stop_coverage_frac * 100:.0f}%"
            out.append(AlertEvent(
                f"nostop:{p.coin}", "WARN", "NO_STOP", f"{name} {cover}",
                f"${p.value_usd:,.0f} position at {p.leverage:g}x.", "opt crypto wallet",
            ))
    limit = -snap.profile.bankroll_usd * snap.profile.daily_loss_limit_pct / 100.0
    if snap.book_state.daily_pnl_usd <= limit:
        day = dt.datetime.fromtimestamp(snap.asof_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        out.append(AlertEvent(
            f"daily_loss:{day}", "CRITICAL", "DAILY_LOSS", "Daily loss limit reached",
            f"Today {signed_usd(snap.book_state.daily_pnl_usd)} against a {signed_usd(limit, 0)} limit. New tickets are blocked.",
            "opt crypto book",
        ))
    for e in snap.paper_events:
        if e["status"] != "closed":
            continue
        r = f" ({float(e['r_multiple']):+.1f}R)" if e.get("r_multiple") is not None else ""
        bet = e.get("book") == BOOK_HIGH_RISK
        out.append(AlertEvent(
            f"paper_exit:{e['id']}", "WARN", "PAPER_EXIT",
            f"{'High-risk paper' if bet else 'Paper'} {e['coin']} {e['side']} {_EXIT_WORDS.get(str(e['exit_reason']), str(e['exit_reason']))}",
            f"Result {signed_usd(float(e['realized_pnl_usd']))}{r}. Tag it while you remember why.",
            "opt crypto high-risk" if bet else "opt crypto book",
        ))
    carry_now = {o.coin: o for o in snap.bundle.funding_carry}
    for row in snap.paper_rows:
        if row.get("kind") != "carry" or row.get("status") != "open":
            continue
        coin = str(row["coin"])
        if row.get("needs_rebalance"):
            out.append(AlertEvent(
                f"carry_margin:{row['id']}", "CRITICAL", "CARRY_MARGIN", f"{coin} carry needs perp margin",
                f"Price passed {_px(float(row['rebalance_px'] or 0.0))}; add margin or cut both legs.", "opt crypto book",
            ))
        asset = snap.assets.get(coin)
        opp = carry_now.get(coin)
        flipped = asset is not None and asset.funding_hourly <= 0.0
        if flipped or (opp is not None and opp.auto_exit_triggered):
            why = opp.auto_exit_reason if opp is not None and opp.auto_exit_reason else "funding is no longer positive"
            out.append(AlertEvent(
                f"carry_exit:{row['id']}", "WARN", "CARRY_EXIT", f"Unwind the {coin} carry", str(why), "opt crypto book"
            ))
    if snap.macro.posture == "HEDGED_ONLY":
        out.append(AlertEvent(
            "macro:HEDGED_ONLY", "WARN", "MACRO", "Macro throttle: hedged only",
            "; ".join(snap.macro.reasons) or "Macro event risk.", "opt crypto scan",
        ))
    for s in (*snap.bundle.oi_washout, *snap.bundle.neg_funding_squeeze, *snap.bundle.xsect_momentum):
        if s.actionable and s.validation_status in _PING_TIERS:
            out.append(AlertEvent(
                f"signal:{s.playbook_id}:{s.coin}:{s.side}", "INFO", "SIGNAL",
                f"{PLAYBOOK_LABELS.get(s.playbook_id, s.playbook_id)}: {s.coin} {s.side} {s.suggested_leverage:.1f}x",
                f"Entry {_px(s.entry_px)}, stop {_px(s.stop_px)} ({s.stop_dist_frac * 100:.1f}%), liq {_px(s.liq_px)}, "
                f"net EV {signed_usd(s.net_ev.maker_net_ev_usd)}. {s.validation_status}.",
                "opt crypto scan",
            ))
    for o in snap.bundle.funding_carry:
        if o.actionable and o.validation_status in _PING_TIERS:
            out.append(AlertEvent(
                f"signal:{o.playbook_id}:{o.coin}", "INFO", "SIGNAL", f"Funding carry: {o.coin}",
                f"Net {o.capital_adjusted_apr * 100:+.1f}% APR on capital, breakeven {o.breakeven_hours:.0f}h. "
                f"{o.validation_status}.", "opt crypto scan",
            ))
    rank = {"CRITICAL": 0, "WARN": 1, "INFO": 2}
    return sorted(out, key=lambda e: rank[e.severity])


# ── Cooldown state ────────────────────────────────────────────────────────

def load_state(path: str = DEFAULT_CRYPTO_STATE_PATH) -> Dict[str, Any]:
    try:
        raw = json.loads(Path(repo_path(path)).read_text(encoding="utf-8"))
        return {"sent": {str(k): float(v) for k, v in (raw.get("sent") or {}).items()}}
    except (OSError, ValueError, TypeError, AttributeError):
        return {"sent": {}}


def save_state(state: Dict[str, Any], path: str = DEFAULT_CRYPTO_STATE_PATH) -> None:
    full = Path(repo_path(path))
    full.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(full) + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, full)


def filter_new(events: Sequence[AlertEvent], state: Dict[str, Any], *, now: float) -> List[AlertEvent]:
    sent = state.get("sent") or {}
    return [e for e in events if now - float(sent.get(e.key, float("-inf"))) >= _COOLDOWN_SEC[e.severity]]


def mark_sent(events: Sequence[AlertEvent], state: Dict[str, Any], *, now: float) -> None:
    sent = state.setdefault("sent", {})
    for e in events:
        sent[e.key] = now
    for key in [k for k, t in sent.items() if now - float(t) > 30 * 86_400.0]:
        del sent[key]


# ── Message builders ──────────────────────────────────────────────────────

def build_crypto_embed(events: Sequence[AlertEvent]) -> Dict[str, Any]:
    worst = {e.severity for e in events}
    color = COLOR_BAD if "CRITICAL" in worst else COLOR_WARN if "WARN" in worst else COLOR_INFO
    return {
        "title": f"Crypto Desk · {len(events)} alert{'s' if len(events) != 1 else ''}",
        "color": color,
        "fields": [
            {"name": f"[{e.category}] {e.title}", "value": f"{e.body}\n`{e.cli_cmd}`", "inline": False}
            for e in events[:8]
        ],
        "footer": {"text": "Option B crypto desk · paper and read-only wallet · no orders are placed"},
    }


def summarize_toast(events: Sequence[AlertEvent]) -> Optional[Tuple[str, str, bool]]:
    """One `(subtitle, body, sound)` toast, or None when nothing is urgent."""
    urgent = [e for e in events if e.severity in ("CRITICAL", "WARN")]
    if not urgent:
        return None
    more = f" (+{len(urgent) - 1} more)" if len(urgent) > 1 else ""
    return urgent[0].title[:80], (urgent[0].body + more)[:160], urgent[0].severity == "CRITICAL"


__all__ = [
    "DEFAULT_CRYPTO_STATE_PATH", "build_crypto_embed", "detect_crypto_events", "filter_new", "load_state", "mark_sent",
    "save_state", "summarize_toast",
]
