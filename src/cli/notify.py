"""`opt notify` — Discord Rich Embeds + Zero-Clutter Single-Slot macOS Alerts."""
from __future__ import annotations

import datetime as dt
import json
import os
from typing import Any, Dict

import click

from src.notifications import (
    DEFAULT_STATE_PATH,
    append_alert_log,
    build_events_embed,
    build_morning_embed,
    build_options_embed,
    detect_action_events,
    evaluate_deadman_switch,
    filter_good_option_alerts,
    filter_unsent_events,
    format_status_pill,
    load_notify_state,
    save_notify_state,
    send_desktop_notification,
    send_discord_embed,
    summarize_for_macos,
)
from src.paths import load_project_env
from src.tui.state import DeskDataProvider


@click.command("notify")
@click.option("--morning", is_flag=True, help="Send the daily Morning Desk Dispatch to Discord (+ macOS only if exits/issues).")
@click.option("--brief", is_flag=True, help="With --morning: print the five-line market and studies brief.")
@click.option("--options", "send_options", is_flag=True, help="Send top `[7] OPTIONS` setups (Bull Puts, TFSA Long Calls/Puts, etc.) to Discord.")
@click.option("--strategy", default="all", show_default=True, help="Strategy filter for --options (all, bull_put, long_call, long_put, calendar, iron_condor).")
@click.option("--live", is_flag=True, help="With --options: pull live Yahoo option chains across all 60 ETFs & leaders.")
@click.option("--tickers", default="", help="With --options: comma-separated tickers (leave blank for full 60-ticker market scan).")
@click.option("--session", default="auto", show_default=True, type=click.Choice(["auto", "morning", "midday", "afternoon", "manual"], case_sensitive=False), help="With --options: session framing for the Discord brief.")
@click.option("--only-if-good", is_flag=True, help="With --options: only ping Discord when setups pass the liquidity, cost, and event screen.")
@click.option("--check", is_flag=True, help="Check for new action-only events (open pick exits, clean TFSA setups, stale pipes).")
@click.option("--pill", is_flag=True, help="Print compact 1-line status pill for macOS menu bar / prompt.")
@click.option("--test-macos", "--test-desktop", "test_macos", is_flag=True, help="Send one clean test desktop notification (macOS / Windows Toast).")
@click.option("--test-discord", is_flag=True, help="Send one test Bloomberg embed to DISCORD_WEBHOOK_URL.")
@click.option("--crypto", is_flag=True, help="Scan the Option B crypto desk and alert only on liquidation risk, exits and LEAD signals.")
@click.option("--o1-window", "o1_window", is_flag=True, help="H4-window SPY O1 Limit-Fill Coach (k=0.00/0.20/0.35 ladder + 15m markout check).")
@click.option("--dry-run", is_flag=True, help="Preview payloads without sending or advancing dedupe state.")
@click.option("--refresh", is_flag=True, help="Refresh local radar before checking.")
@click.pass_context
def notify_cmd(
    ctx: click.Context,
    morning: bool,
    brief: bool,
    send_options: bool,
    strategy: str,
    live: bool,
    tickers: str,
    session: str,
    only_if_good: bool,
    check: bool,
    pill: bool,
    test_macos: bool,
    test_discord: bool,
    crypto: bool,
    o1_window: bool,
    dry_run: bool,
    refresh: bool,
) -> None:
    """Push Discord rich embeds, quiet single-slot macOS notifications, or a 1-line status pill."""
    load_project_env()
    use_json = bool((ctx.obj or {}).get("json"))

    if test_macos:
        ok, backend = send_desktop_notification(
            "Options Desk",
            "Zero-clutter alerts active — banners only fire on open-pick exits or broken pipes.",
            subtitle="Test Notification",
            sound=False,
        )
        out = {"ok": ok, "backend": backend}
        click.echo(json.dumps(out, indent=2) if use_json else f"{'✓' if ok else '✗'} Desktop notification ({backend})")
        return

    if test_discord:
        embed = {
            "title": "Options Desk · Discord Channel Connected",
            "color": 0x5EC98D,
            "description": "Morning Dispatches & action-only TFSA exit/setup alerts are armed. Live execution remains OFF.",
            "footer": {"text": "Run `opt notify --morning` anytime to send a full brief."},
        }
        if dry_run:
            click.echo(json.dumps(embed, indent=2))
            return
        if not os.environ.get("DISCORD_WEBHOOK_URL", "").strip():
            click.echo("✗ DISCORD_WEBHOOK_URL is not set in .env — add it and re-run.", err=True)
            raise SystemExit(1)
        ok = send_discord_embed(embed)
        click.echo("✓ Test embed sent to Discord." if ok else "✗ Discord webhook post failed.")
        if not ok:
            raise SystemExit(1)
        return

    if crypto:
        _notify_crypto(dry_run=dry_run, use_json=use_json)
        return

    if o1_window:
        from src.o1_fill_coach import build_o1_coach_embed, build_o1_fill_coach_ticket

        ticket = build_o1_fill_coach_ticket(live=live)
        embed = build_o1_coach_embed(ticket)
        if dry_run:
            click.echo(json.dumps({"ticket": ticket, "discord_embed": embed}, indent=2))
            return
        if not ticket.get("should_alert"):
            msg = f"Quiet: outside H4 OPRA window ({ticket.get('next_window_et')}) and 0 pending 15m markouts."
            click.echo(json.dumps({"sent": False, "reason": msg, "ticket": ticket}, indent=2) if use_json else msg)
            return
        sent = send_discord_embed(embed)
        out = {"sent": sent, "ticket": ticket}
        click.echo(json.dumps(out, indent=2) if use_json else ("✓ O1 Fill Coach embed sent to Discord." if sent else "✗ Discord post failed (check DISCORD_WEBHOOK_URL)."))
        return

    if send_options:
        from src.data_quality import holiday_calendar_covers, is_trading_day
        from src.tui.options_engine import scan_options_desk

        today_d = dt.date.today()
        market_closed = holiday_calendar_covers(today_d.year) and not is_trading_day(today_d)
        if market_closed and only_if_good and session.lower() in ("midday", "afternoon"):
            out_hol: Dict[str, Any] = {
                "mode": "options",
                "session": session,
                "only_if_good": True,
                "scanned": 0,
                "count": 0,
                "skipped_quiet": True,
                "market_closed": True,
                "discord_sent": False,
                "note": f"US market closed ({today_d.isoformat()}) — intraday sweep skipped",
                "dry_run": dry_run,
            }
            if use_json or dry_run:
                click.echo(json.dumps(out_hol, indent=2, default=str))
            else:
                click.echo(f"· Quiet: US market closed ({today_d.isoformat()}) — intraday options sweep skipped")
            if not morning and not check:
                return
        else:
            sym_list = [s.strip().upper() for s in tickers.split(",") if s.strip()] or None
            pulse: Dict[str, Any] = {}
            rows, note = scan_options_desk(
                strategy=strategy,
                symbols=sym_list,
                live=live,
                pulse_out=pulse,
            )
            if market_closed:
                note = f"US Market Closed (prior close quotes) · {note}"
            selected_rows = filter_good_option_alerts(rows) if only_if_good else rows
            if only_if_good and not selected_rows:
                out_quiet: Dict[str, Any] = {
                    "mode": "options",
                    "session": session,
                    "only_if_good": True,
                    "scanned": len(rows),
                    "count": 0,
                    "skipped_quiet": True,
                    "discord_sent": False,
                    "note": note,
                    "coverage": pulse.get("coverage", []),
                    "dry_run": dry_run,
                }
                if use_json or dry_run:
                    click.echo(json.dumps(out_quiet, indent=2, default=str))
                else:
                    click.echo(f"· Quiet: 0/{len(rows)} setups cleared --only-if-good filter (Discord skipped)")
                if not morning and not check:
                    return
            else:
                embed_note = (
                    f"Signal-only filter: {len(selected_rows)}/{len(rows)} candidate(s) passed the screen · {note}"
                    if only_if_good
                    else note
                )
                title_prefix = "Options Desk · Passed Screen" if only_if_good else "Options Desk · Top Setups"
                embed = build_options_embed(
                    selected_rows,
                    note=embed_note,
                    strategy=strategy,
                    title_prefix=title_prefix,
                    session=session,
                    market_pulse=pulse or None,
                    all_rows=rows,
                )
                out_opt: Dict[str, Any] = {
                    "mode": "options",
                    "session": session,
                    "only_if_good": only_if_good,
                    "scanned": len(rows),
                    "count": len(selected_rows),
                    "note": embed_note,
                    "coverage": pulse.get("coverage", []),
                    "dry_run": dry_run,
                    "discord_embed": embed,
                }
                if not dry_run:
                    out_opt["discord_sent"] = send_discord_embed(embed)
                if use_json or dry_run:
                    click.echo(json.dumps(out_opt, indent=2, default=str))
                else:
                    ok_o = out_opt.get("discord_sent")
                    click.echo(f"{'✓' if ok_o else '✗'} Options Discord dispatch ({len(selected_rows)}/{len(rows)} setups · {embed_note})")
                if not dry_run and not out_opt.get("discord_sent"):
                    raise SystemExit(1)
                if not morning and not check:
                    return

    provider = DeskDataProvider(
        ohlcv_db=(ctx.obj or {}).get("ohlcv_db", "data/equity_ohlcv.db"),
        cache_path=(ctx.obj or {}).get("cache_path", "data/radar_cache.json"),
        own_picks_db=(ctx.obj or {}).get("own_picks_db", "data/own_picks.db"),
    )
    snap = provider.get_radar(refresh=refresh)
    book = provider.get_book()
    health = provider.get_health()

    if pill or not (morning or check):
        line = format_status_pill(snap, book, health)
        if use_json:
            click.echo(json.dumps({"pill": line, "regime": snap.regime_posture, "exit_alerts": book.get("exit_alerts") or []}))
        else:
            click.echo(line)
        return

    today = dt.date.today().isoformat()
    state = load_notify_state(DEFAULT_STATE_PATH)
    ohlcv_db = (ctx.obj or {}).get("ohlcv_db", "data/equity_ohlcv.db")
    is_cloud = os.environ.get("OPTIONS_DESK_CLOUD_DISPATCH", "").strip().lower() in ("1", "true", "yes")

    # Gather local exit alerts (Decision Journal), Core Sleeve Guard state (state/sessions only!),
    # and dead-man's switch capture/cache checks cleanly without ever breaking the main dispatch.
    journal_alerts: list[dict[str, Any]] = []
    try:
        from src.decision_hub.engine import DecisionHub

        journal_alerts = list(DecisionHub(ohlcv_db=ohlcv_db).open_position_alerts() or [])
    except Exception:
        journal_alerts = []

    sleeve_guard_info: Dict[str, Any] = {}
    try:
        from src.outlook.sleeve_guard import evaluate_local

        sleeve_guard_info = evaluate_local(ohlcv_db=ohlcv_db)
    except Exception:
        sleeve_guard_info = {}

    deadman_events = (
        []
        if is_cloud
        else evaluate_deadman_switch(equity_db=ohlcv_db)
    )

    result: Dict[str, Any] = {
        "mode": "morning" if morning else "check",
        "dry_run": dry_run,
        "sleeve_guard": sleeve_guard_info,
        "deadman_count": len(deadman_events),
    }

    if morning:
        from src.topdown.best_action import build_best_action, format_morning_brief_lines
        from src.topdown.hub import build_hub

        ba_bundle = None
        brief_lines: list[str] = []
        try:
            hub = build_hub(
                ohlcv_db=ohlcv_db,
                cache_path=(ctx.obj or {}).get("cache_path", "data/radar_cache.json"),
                own_picks_db=(ctx.obj or {}).get("own_picks_db", "data/own_picks.db"),
                snapshot=snap,
            )
            ba_bundle = build_best_action(hub)
            brief_lines = format_morning_brief_lines(ba_bundle)
        except Exception:
            ba_bundle = None
        if brief:
            if use_json:
                click.echo(json.dumps({"brief_lines": brief_lines, "best_action": ba_bundle.to_dict() if ba_bundle else None}, indent=2, default=str))
            else:
                for ln in brief_lines:
                    click.echo(ln)
            return

        embed = build_morning_embed(snap, book, health, best_action=ba_bundle)
        events = detect_action_events(
            snap,
            book,
            health,
            journal_alerts=journal_alerts,
            sleeve_guard=sleeve_guard_info or None,
            prev_sleeve_guard_state=state.get("last_sleeve_guard_state"),
            deadman_events=deadman_events,
        )
        mac = summarize_for_macos(events)
        result["brief_lines"] = brief_lines
        result["discord_embed"] = embed
        result["macos_banner"] = mac
        if not dry_run:
            result["discord_sent"] = send_discord_embed(embed)
            if mac is not None:
                sub, body, snd = mac
                ok_m, bk = send_desktop_notification("Options Desk", body, subtitle=sub, sound=snd)
                result["macos_sent"] = ok_m
                result["macos_backend"] = bk
            else:
                result["macos_sent"] = False
                result["macos_note"] = "Suppressed (zero exits or pipe failures — keeping macOS quiet)"
            state["last_morning"] = today
            if sleeve_guard_info.get("state"):
                state["last_sleeve_guard_state"] = sleeve_guard_info["state"]
            save_notify_state(state, DEFAULT_STATE_PATH)
            result["alert_log"] = append_alert_log(
                events,
                mode="morning",
                discord_sent=bool(result.get("discord_sent")),
                desktop_sent=bool(result.get("macos_sent")),
            )
    else:
        all_events = detect_action_events(
            snap,
            book,
            health,
            journal_alerts=journal_alerts,
            sleeve_guard=sleeve_guard_info or None,
            prev_sleeve_guard_state=state.get("last_sleeve_guard_state"),
            deadman_events=deadman_events,
        )
        unsent = filter_unsent_events(all_events, state, today=today)
        result["events_total"] = len(all_events)
        result["events_new"] = [e.title for e in unsent]
        has_webhook = bool(os.environ.get("DISCORD_WEBHOOK_URL", "").strip())
        if unsent:
            embed = build_events_embed(unsent)
            mac = summarize_for_macos(unsent)
            result["discord_embed"] = embed
            result["macos_banner"] = mac
            if not dry_run:
                result["discord_sent"] = send_discord_embed(embed) if has_webhook else False
                if mac is not None:
                    sub, body, snd = mac
                    ok_m, bk = send_desktop_notification("Options Desk", body, subtitle=sub, sound=snd)
                    result["macos_sent"] = ok_m
                    result["macos_backend"] = bk
                for e in unsent:
                    state["sent"][e.key] = today
                if sleeve_guard_info.get("state"):
                    state["last_sleeve_guard_state"] = sleeve_guard_info["state"]
                save_notify_state(state, DEFAULT_STATE_PATH)
        elif not dry_run and sleeve_guard_info.get("state") and sleeve_guard_info.get("state") != state.get("last_sleeve_guard_state"):
            state["last_sleeve_guard_state"] = sleeve_guard_info["state"]
            save_notify_state(state, DEFAULT_STATE_PATH)
        if not dry_run:
            result["alert_log"] = append_alert_log(
                unsent,
                mode="check",
                discord_sent=result.get("discord_sent"),
                desktop_sent=result.get("macos_sent"),
                note="" if has_webhook else "local_only_no_discord_webhook",
            )

    if use_json or dry_run:
        click.echo(json.dumps(result, indent=2, default=str))
    else:
        d_ok = result.get("discord_sent")
        m_ok = result.get("macos_sent")
        click.echo(f"Notify ({result['mode']}): discord={'sent' if d_ok else 'skipped'} · macos={'sent' if m_ok else 'quiet'}")

    if not dry_run and "discord_sent" in result and not result.get("discord_sent"):
        if morning or bool(os.environ.get("DISCORD_WEBHOOK_URL", "").strip()):
            raise SystemExit(1)


def _notify_crypto(*, dry_run: bool, use_json: bool) -> None:
    """Scan once, then send only new action-required crypto alerts (Discord embed plus one toast)."""
    import time

    from src.crypto_desk import alerts
    from src.crypto_desk.live import CryptoDesk, DeskError

    try:
        snap = CryptoDesk().refresh()
    except DeskError as exc:
        click.echo(f"✗ {exc}", err=True)
        raise SystemExit(1)
    state = alerts.load_state()
    now = time.time()
    events = alerts.detect_crypto_events(snap)
    new = alerts.filter_new(events, state, now=now)
    out: Dict[str, Any] = {
        "mode": "crypto", "dry_run": dry_run, "events_total": len(events), "events_new": [e.title for e in new],
        "status": snap.status,
    }
    if new:
        embed = alerts.build_crypto_embed(new)
        toast = alerts.summarize_toast(new)
        out["discord_embed"], out["toast"] = embed, toast
        if not dry_run:
            out["discord_sent"] = send_discord_embed(embed)
            if toast is not None:
                sub, body, sound = toast
                ok, backend = send_desktop_notification("Crypto Desk", body, subtitle=sub, group="crypto-desk", sound=sound)
                out["toast_sent"], out["toast_backend"] = ok, backend
            # Nothing is marked sent unless somebody could actually have seen it
            if out.get("discord_sent") or out.get("toast_sent"):
                alerts.mark_sent(new, state, now=now)
                alerts.save_state(state)
    if use_json or dry_run:
        click.echo(json.dumps(out, indent=2, default=str))
    else:
        click.echo(f"Notify (crypto): {len(new)} new of {len(events)} alerts")
    if new and not dry_run and not (out.get("discord_sent") or out.get("toast_sent")):
        raise SystemExit(1)
