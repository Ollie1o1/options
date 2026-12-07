"""`opt today` — 10-second Morning Action Brief."""
from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Dict, List

import click
from rich.panel import Panel

from src.own_picks import list_equity_picks
from src.paths import repo_path
from src.radar import load_cached_radar, run_radar
from .render import accent_color, make_console, render_core_allocation, render_radar_table, render_ribbon


def _open_paper_count(db_path: str = "paper_trades.db") -> int:
    full = repo_path(db_path)
    if not os.path.exists(full):
        return 0
    try:
        con = sqlite3.connect(f"file:{full}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT COUNT(*) FROM trades WHERE status = 'OPEN'").fetchone()
            return int(row[0]) if row else 0
        finally:
            con.close()
    except Exception:
        return 0


def _ops_health_summary() -> str:
    try:
        from src.tui.state import DeskDataProvider

        h = DeskDataProvider().get_health()
        free_gb = float(h.get("disk_free_gb") or 0.0)
        worst = str(h.get("worst") or "OK")
        pipes = h.get("pipes") or {}
        bad = [
            f"{k}:{v.get('status')}"
            for k, v in pipes.items()
            if k != "disk" and v.get("status") in ("WARN", "STALE")
        ]
        bad_s = f" · Pipes: {', '.join(bad)}" if bad else " · Pipes: ALL OK"
        return f"Disk {free_gb:.1f} GB free [{worst}]{bad_s} · Live execution: OFF"
    except Exception:
        return "Health check unavailable"


@click.command("today")
@click.option("--refresh", is_flag=True, help="Re-run local scanners instead of reading cache.")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
@click.pass_context
def today_cmd(ctx: click.Context, refresh: bool, as_json: bool) -> None:
    """10-second Morning Action Brief: regime, core TFSA weights, open book & top 5 setups."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    cache_path = (ctx.obj or {}).get("cache_path", "data/radar_cache.json")
    ohlcv_db = (ctx.obj or {}).get("ohlcv_db", "data/equity_ohlcv.db")
    own_picks_db = (ctx.obj or {}).get("own_picks_db", "data/own_picks.db")

    snap = None if refresh else load_cached_radar(cache_path, ohlcv_db=ohlcv_db)
    if snap is None:
        snap = run_radar(ohlcv_db=ohlcv_db, cache_path=cache_path)

    top5 = snap.opportunities[:5]
    open_eq = list_equity_picks(status="OPEN", db_path=own_picks_db)
    open_opt_n = _open_paper_count()
    health_line = _ops_health_summary()
    sleeve_guard: Dict[str, Any] = {"state": "UNAVAILABLE", "as_of": None, "sessions": 0, "rules": "docs/CORE_SLEEVE_STOP_RULES.md"}
    try:
        from src.outlook.sleeve_guard import evaluate_local

        sleeve_guard = evaluate_local(ohlcv_db=ohlcv_db)
    except Exception:
        pass

    if use_json:
        payload: Dict[str, Any] = {
            "snapshot": snap.to_dict(),
            "top5": [o.to_dict() for o in top5],
            "open_equity_picks": len(open_eq),
            "open_paper_options": open_opt_n,
            "sleeve_guard": sleeve_guard,
            "health": health_line,
        }
        click.echo(json.dumps(payload, indent=2))
        return

    console = make_console(no_color=no_color)
    from .guide import plain_english_action_plan

    console.print(Panel(render_ribbon(snap), title="TODAY · DAILY TRADING DESK", border_style=accent_color()))
    sg_st = str(sleeve_guard.get("state") or "UNAVAILABLE").upper()
    sg_col = "#5ec98d" if sg_st == "OK" else ("#e06c75" if sg_st == "PAUSE" else ("#d6a452" if sg_st == "REVIEW" else "#82aad2"))
    sg_meta = (
        f"{sleeve_guard.get('sessions', 0)} sessions as of {sleeve_guard['as_of']}"
        if sleeve_guard.get("as_of")
        else "awaiting first session after rule start"
    )
    console.print(
        Panel(
            "\n".join(plain_english_action_plan(snap))
            + f"\n\n[bold]Core Sleeve Guard (VM_OUTLOOK_TOP3):[/bold] [bold {sg_col}]{sg_st}[/bold {sg_col}] [dim]({sg_meta} · {sleeve_guard.get('rules', '')})[/dim]"
            + "\n[dim]Need step-by-step guidance? Run `opt guide` (interactive menu) or `opt` (full dashboard).[/dim]",
            title="WHAT TO DO TODAY (Plain English)",
            border_style="#e06c75" if sg_st == "PAUSE" else ("#d6a452" if sg_st == "REVIEW" else "#5ec98d"),
        )
    )
    if snap.core_allocation:
        console.print(render_core_allocation(snap))
        console.print()
    if top5:
        console.print(render_radar_table(top5, title="Top 5 Radar Setups (Tier -> Confluence -> Lowest Friction)"))
    else:
        console.print("[dim]No active setups on Radar right now — stay in Core TFSA allocation.[/dim]")
    console.print()
    console.print(
        f"[bold]Book:[/bold] {len(open_eq)} open stock/ETF picks · {open_opt_n} open paper options  |  "
        f"[dim]{health_line}[/dim]"
    )
    if snap.degraded_scanners:
        console.print(f"[#d6a452]Degraded scanners:[/#d6a452] {', '.join(snap.degraded_scanners)}")
