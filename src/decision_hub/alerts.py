"""Opt-in Open-Position Alert Sender for `/decide` Decision Journal.

Reuses the Discord / Telegram webhook plumbing in `src.trade_alerts` (`channels`, `broadcast`)
and NEVER fires automatically unless explicitly invoked by the operator via API or CLI:

    python -m src.decision_hub.alerts --dry-run
    python -m src.decision_hub.alerts --send
"""
from __future__ import annotations

import argparse
from typing import Any, Dict, List, Mapping, Optional, Sequence

from src import trade_alerts as ta


def format_open_position_alerts(
    alerts: Sequence[Mapping[str, Any]],
    *,
    max_items: int = 10,
) -> str:
    """Format Action Required alerts into a concise plain-text message for Discord / Telegram."""
    if not alerts:
        return "Decision Hub: no open-position Action Required alerts right now."
    n_crit = sum(1 for a in alerts if str(a.get("severity") or "").upper() == "CRITICAL")
    n_warn = sum(1 for a in alerts if str(a.get("severity") or "").upper() == "WARN")
    header = (
        f"Decision Hub — {len(alerts)} Open-Position Action Alert(s) "
        f"({n_crit} critical, {n_warn} warn):"
    )
    lines: List[str] = [header]
    for al in list(alerts)[:max_items]:
        sev = str(al.get("severity") or "INFO").upper()
        sym = str(al.get("symbol") or "?")
        lbl = str(al.get("label") or al.get("code") or "ALERT")
        det = str(al.get("detail") or "")
        lines.append(f"  [{sev}] {sym} — {lbl}: {det}")
    if len(alerts) > max_items:
        lines.append(f"  ... +{len(alerts) - max_items} more in /decide -> My Scorecard")
    return "\n".join(lines)


def send_open_position_alerts(
    alerts: Sequence[Mapping[str, Any]],
    *,
    dry_run: bool = False,
    chans: Optional[Dict[str, Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Opt-in broadcast of open-position alerts to configured Discord/Telegram webhooks."""
    urgent = [a for a in alerts if str(a.get("severity") or "").upper() in ("CRITICAL", "WARN", "INFO")]
    message = format_open_position_alerts(urgent)
    if not urgent:
        return {
            "sent": False,
            "dry_run": bool(dry_run),
            "alert_count": 0,
            "channels_sent": [],
            "message": message,
            "note": "No open-position alerts active.",
        }
    if dry_run:
        return {
            "sent": False,
            "dry_run": True,
            "alert_count": len(urgent),
            "channels_sent": [],
            "message": message,
            "note": "Dry run only; nothing transmitted.",
        }
    resolved_chans = ta.channels() if chans is None else chans
    if not resolved_chans:
        return {
            "sent": False,
            "dry_run": False,
            "alert_count": len(urgent),
            "channels_sent": [],
            "message": message,
            "note": "No Discord or Telegram webhook configured in .env.",
        }
    ok = ta.broadcast(resolved_chans, message)
    return {
        "sent": bool(ok),
        "dry_run": False,
        "alert_count": len(urgent),
        "channels_sent": ok,
        "message": message,
        "note": f"Sent to: {', '.join(ok)}." if ok else "Webhook delivery failed; check server log.",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Opt-in Decision Hub open-position alerts.")
    ap.add_argument("--dry-run", action="store_true", help="Format and print alerts without sending.")
    ap.add_argument("--send", action="store_true", help="Actually transmit alerts via configured webhooks.")
    args = ap.parse_args()

    ta.load_env()
    from src.decision_hub.engine import DecisionHub

    hub = DecisionHub()
    alerts = hub.open_position_alerts()
    res = send_open_position_alerts(alerts, dry_run=(not args.send or args.dry_run))
    print(res["message"])
    print(f"[decision-alerts] {res['note']}")


if __name__ == "__main__":
    main()


__all__ = ["format_open_position_alerts", "send_open_position_alerts"]
