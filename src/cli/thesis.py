"""CLI command `opt thesis`: Cross-Asset Regime Router, Catalyst Thesis Planner, Ripples & Audit."""
from __future__ import annotations

import json

import click

from src.alpha.policy_feed import refresh_policy_feed
from src.decision_hub.thesis_engine import (
    build_catalyst_theses,
    grade_thesis_forward_log,
    plan_custom_thesis,
)


@click.command("thesis")
@click.argument("prompt", required=False, default="")
@click.option("--symbol", "-s", default="", help="Optional ticker or crypto coin override (e.g. SMH, SPY, BTC).")
@click.option("--dir", "direction", type=click.Choice(["", "bull", "bear", "neutral_vol"]), default="", help="Optional direction override.")
@click.option("--horizon", "horizon_days", type=int, default=0, help="Optional horizon in days.")
@click.option("--account", "account_type", type=click.Choice(["tfsa", "taxable"]), default="tfsa", show_default=True)
@click.option("--ai", "use_ai", is_flag=True, help="Opt-in OpenRouter AI narrative polish over verified numbers.")
@click.option("--playbooks", is_flag=True, help="Show 3-branch conditional If-Then playbooks for upcoming catalysts.")
@click.option("--audit", is_flag=True, help="Show matured Thesis Forward-Log Accountability scoreboard.")
@click.option("--refresh-policy", is_flag=True, help="Fetch latest US Federal Register policy/regulatory notices first.")
@click.option("--json", "as_json", is_flag=True, help="Emit raw JSON payload.")
@click.pass_context
def thesis_cmd(
    ctx: click.Context,
    prompt: str,
    symbol: str,
    direction: str,
    horizon_days: int,
    account_type: str,
    use_ai: bool,
    playbooks: bool,
    audit: bool,
    refresh_policy: bool,
    as_json: bool,
) -> None:
    """Show the Cross-Asset Regime Router + Catalyst Thesis Radar, or plan a custom news/political thesis."""
    emit_json = as_json or bool((ctx.obj or {}).get("json"))
    if refresh_policy:
        snap = refresh_policy_feed()
        if not emit_json:
            click.echo(f"Federal Register feed refreshed: {len(snap.documents)} policy notice(s) cached.")

    if audit and not prompt.strip() and not symbol.strip():
        res_aud = grade_thesis_forward_log()
        if emit_json:
            click.echo(json.dumps(res_aud, indent=2, default=str))
            return
        click.echo(f"THESIS FORWARD-LOG ACCOUNTABILITY (as of {res_aud['as_of']})")
        click.echo(f"  {res_aud['diagnostic']}")
        for b in res_aud.get("by_trigger") or []:
            click.echo(f"  - {b['key']}: {b['hit_rate']*100:.0f}% hit, {b['avg_ret_pct']:+.2f}% avg (n={b['n']}) -> {b['verdict']}")
        return

    if prompt.strip() or symbol.strip():
        res = plan_custom_thesis(
            prompt=prompt.strip() or f"{symbol.upper()} thesis plan",
            symbol=symbol.strip() or None,
            direction=direction or None,
            horizon_days=horizon_days if horizon_days > 0 else None,
            account_type=account_type,
            use_ai=use_ai,
        )
        if emit_json:
            click.echo(json.dumps(res, indent=2, default=str))
            return
        _print_card(res["card"], show_if_then=True)
        return

    bundle = build_catalyst_theses(account_type=account_type, use_ai=use_ai)
    if emit_json:
        click.echo(json.dumps(bundle, indent=2, default=str))
        return

    reg = bundle["regime"]
    click.echo(f"REGIME POSTURE: {reg['posture']}  [{reg['label']}]")
    click.echo(f"  {reg['headline']}")
    opt_pb = reg.get("options_playbook") or {}
    cr_pb = reg.get("crypto_playbook") or {}
    click.echo(f"  Options ({opt_pb.get('bias', '')}, {opt_pb.get('size_multiplier', '')}x): {(opt_pb.get('do') or [''])[0]}")
    click.echo(f"  Crypto  ({cr_pb.get('bias', '')}, {cr_pb.get('size_multiplier', '')}x): {(cr_pb.get('do') or [''])[0]}")
    click.echo("")

    if playbooks:
        trees = bundle.get("upcoming_event_playbooks") or []
        click.echo(f"UPCOMING BINARY CATALYST IF-THEN PLAYBOOKS ({len(trees)})")
        for t in trees:
            _print_tree(t)
        click.echo("")

    theses = bundle.get("theses") or []
    if not theses:
        click.echo("No active catalyst triggers on local caches. Pass a prompt, e.g.:")
        click.echo('  opt thesis "US raises tariffs on China semiconductors"')
    else:
        for card in theses:
            _print_card(card, show_if_then=playbooks)
            click.echo("")

    unlocks = bundle.get("crypto_unlocks") or []
    if unlocks:
        click.echo(f"CRYPTO CLIFF UNLOCKS ({len(unlocks)}):")
        for ul in unlocks[:4]:
            click.echo(f"  - {ul['coin']} [{ul['phase']}] {ul['unlock_date']} ({ul['days_away']:+d}d): {ul['summary']}")
        click.echo("")

    aud = bundle.get("forward_audit") or {}
    if aud.get("diagnostic"):
        click.echo(f"FORWARD LOG: {aud['diagnostic']}")


def _print_tree(tree: dict) -> None:
    click.echo(f"  * {tree.get('event_name')} ({tree.get('event_date') or 'TBD'})")
    for br in tree.get("branches") or []:
        click.echo(f"      {br['label']}: TFSA={br['tfsa_action']} | Options={br['taxable_options_action']}")


def _print_card(c: dict, *, show_if_then: bool = False) -> None:
    pi = c.get("priced_in_check") or {}
    coa = c.get("course_of_action") or {}
    px_s = f"${c['ref_px']:,.2f}" if c.get("ref_px") is not None else "n/a"
    click.echo(f"[{c.get('evidence_badge', 'PAPER ONLY')}] {c.get('primary_symbol')} {str(c.get('direction','')).upper()} ({px_s}, {c.get('horizon_days')}d) — {c.get('title')}")
    click.echo(f"  Trigger:   {c.get('trigger_type')} · {c.get('what_changed')}")
    click.echo(f"  Priced-in: {pi.get('vol_stance')} — {pi.get('note')}")
    rips = c.get("ripple_opportunities") or []
    if rips:
        r_str = " | ".join(
            f"{r['symbol']} {r['direction'].upper()} ({r['unpriced_label']}"
            + (f", IV/RV {r['iv_vs_rv']:.2f}x" if r.get("iv_vs_rv") is not None else "")
            + ")"
            for r in rips[:3]
        )
        click.echo(f"  Ripples:   {r_str}")
    click.echo(f"  TFSA:      {coa.get('tfsa_action')}")
    click.echo(f"  Taxable:   {coa.get('taxable_options_action')}")
    click.echo(f"  Crypto:    {coa.get('crypto_action')}")
    click.echo(f"  Kill:      {c.get('kill_criteria')}")
    if show_if_then and c.get("if_then_playbook"):
        _print_tree(c["if_then_playbook"])
