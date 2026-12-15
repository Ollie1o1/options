"""Root Click entrypoint for the `opt` Daily Trading Desk CLI."""
from __future__ import annotations

import sys

import click

from src.paths import load_project_env, utf8_output
from .alpha import alpha_group
from .book import book_cmd, close_cmd, log_cmd
from .check import check_cmd
from .crypto import crypto_group
from .desk_fill import log_fill_cmd
from .discover import card_cmd, discover_cmd
from .express import express_cmd
from .guide import guide_cmd, refresh_cmd
from .lab import lab_group
from .odds import odds_group
from .morning_ritual import morning_ritual_cmd
from .notify import notify_cmd
from .profile import profile_cmd
from .radar import radar_cmd
from .rebalance import rebalance_cmd
from .review import review_cmd
from .thesis import thesis_cmd
from .today import today_cmd


utf8_output()


@click.group(invoke_without_command=True)
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON where supported.")
@click.option("--no-color", is_flag=True, help="Disable ANSI color output.")
@click.pass_context
def cli(ctx: click.Context, as_json: bool, no_color: bool) -> None:
    """opt — Daily Stock + Option Trading Desk (`opt` launches the TUI; `opt today` prints the brief)."""
    load_project_env()
    ctx.ensure_object(dict)
    ctx.obj["json"] = as_json
    ctx.obj["no_color"] = no_color
    if ctx.invoked_subcommand is None:
        if not as_json and sys.stdin.isatty() and sys.stdout.isatty():
            try:
                from src.tui.app import run_desk

                run_desk()
                return
            except ImportError:
                pass
        ctx.invoke(today_cmd, refresh=False, as_json=as_json)


@cli.group("desk", invoke_without_command=True)
@click.option("--tab", type=click.Choice(["today", "radar", "workbench", "book", "lab", "discover", "options"]), default="today")
@click.option("--offline", is_flag=True, help="Start in cache-only offline mode.")
@click.option("--crypto", is_flag=True, help="Open the separate Option B crypto terminal instead.")
@click.pass_context
def desk_cmd(ctx: click.Context, tab: str, offline: bool, crypto: bool) -> None:
    """Launch the interactive 7-tab Textual Daily Trading Cockpit (`opt desk log-fill` logs a real fill)."""
    if ctx.invoked_subcommand is not None:
        return
    if crypto:
        try:
            from src.crypto_desk.tui import run_crypto_tui
        except ImportError as exc:
            click.echo(f"Textual TUI unavailable ({exc}). Use `opt crypto scan` or `opt web`.", err=True)
            raise SystemExit(1)
        run_crypto_tui()
        return
    try:
        from src.tui.app import run_desk

        run_desk(initial_tab=tab, offline=offline)
    except ImportError as exc:
        click.echo(f"Textual TUI unavailable ({exc}). Run `opt today` or install textual.", err=True)
        raise SystemExit(1)


def _resolve_web_port(host: str, port: int) -> tuple[int, bool]:
    """Return `(port, already_running)` — reuses running Options Desk or picks a free port."""
    import json
    import socket
    import urllib.request

    # 1. If our own Options Desk server is already serving /health on host:port, reuse it cleanly
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=0.6) as resp:
            if int(resp.status) == 200:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
                if isinstance(body, dict) and body.get("status") == "ok":
                    return int(port), True
    except Exception:
        pass

    # 2. Otherwise pick the first bindable port in [port..port+20] so another app never causes a crash
    for cand in range(int(port), int(port) + 21):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, cand))
                return cand, False
            except OSError:
                continue
    return int(port), False


def _wait_for_health(host: str, port: int, *, timeout_sec: float = 30.0, poll_sec: float = 0.1) -> bool:
    """Poll `/health` until the local web server answers HTTP 200 ok (or timeout expires)."""
    import json
    import time
    import urllib.request

    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    health_url = f"http://{probe_host}:{int(port)}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=0.5) as resp:
                if int(resp.status) == 200:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(body, dict) and body.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(max(0.02, float(poll_sec)))
    return False


@cli.command("web")
@click.option("--host", default="127.0.0.1", show_default=True, help="Bind host for the local web cockpit.")
@click.option("--port", type=int, default=8000, show_default=True, help="Bind port for the local web cockpit.")
@click.option("--no-open", is_flag=True, help="Start server without opening a browser tab.")
@click.option("--crypto", "open_crypto", is_flag=True, help="Open the Crypto Desk (`/crypto`) instead of `/desk`.")
@click.option("--decide", "open_decide", is_flag=True, help="Open the Decision Hub (`/decide`) instead of `/desk`.")
def web_cmd(host: str, port: int, no_open: bool, open_crypto: bool, open_decide: bool) -> None:
    """Launch the zero-reload Bloomberg × Amber CRT local Web Cockpit (`/desk`, `/crypto`, `/decide`)."""
    import threading

    chosen_port, already_running = _resolve_web_port(host, port)
    open_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    route = "/crypto" if open_crypto else ("/decide" if open_decide else "/desk")
    url = f"http://{open_host}:{chosen_port}{route}"
    if already_running:
        click.echo(f"Options Desk is already running at {url} — opening browser.")
        if not no_open:
            import webbrowser

            try:
                webbrowser.open(url)
            except Exception:
                pass
        return

    if chosen_port != port:
        click.echo(f"Port {port} is busy — automatically bound to free port {chosen_port}.")
    click.echo(f"Launching Bloomberg CRT Web Cockpit at {url}  (Ctrl+C to stop)")
    if not no_open:
        import webbrowser

        def _open() -> None:
            if not _wait_for_health(open_host, chosen_port):
                return
            try:
                webbrowser.open(url)
            except Exception:
                pass

        threading.Thread(target=_open, daemon=True, name="web-browser-open").start()

    def _warm_crypto() -> None:
        # Importing crypto_desk pulls numpy/pandas (~2-3s); run off the main thread so the HTTP port binds immediately.
        try:
            from src.crypto_desk.web import warm_levels_map

            warm_levels_map()
        except Exception:
            pass

    threading.Thread(target=_warm_crypto, daemon=True, name="crypto-warm-import").start()

    try:  # nights recorded on GitHub while this PC was off
        from src.cloud_records import sync_in_background

        sync_in_background()
    except Exception:
        pass

    try:  # build the desk overview and Options intel now (a few seconds) so the first page load reuses them
        from src.web_terminal import warm_desk_caches

        warm_desk_caches()
    except Exception:
        pass

    try:
        import fastapi  # noqa: F401
        import uvicorn

        uvicorn.run("src.api:app", host=host, port=chosen_port, log_level="warning")
    except ImportError:
        from src.web_terminal import serve_web_terminal

        serve_web_terminal(host=host, port=chosen_port)


@cli.command("commands")
@click.pass_context
def commands_cmd(ctx: click.Context) -> None:
    """Print the complete categorized cheatsheet of `opt` commands, TUI keys & `:` mnemonics."""
    from rich.panel import Panel
    from rich.table import Table

    from .render import accent_color, make_console

    no_color = bool((ctx.obj or {}).get("no_color"))
    console = make_console(no_color=no_color)
    acc = accent_color()

    sections = [
        (
            "Daily Cockpits & Guides",
            [
                (
                "opt",
                "Launch 7-tab Bloomberg × Amber CRT Textual TUI (incl. [7] OPTIONS Hub)",
            ),
            (
                "opt desk --tab options",
                "Jump straight into [7] OPTIONS (Scanner · Chain Matrix · Flow/Vol Intel)",
            ),
                ("opt web", "Launch zero-reload Live Web Cockpit at http://127.0.0.1:8000/desk"),
                ("opt morning-ritual", "60-second linear 5-step Morning Checklist (or press `m` in TUI)"),
                ("opt refresh", "Update local prices + FRED credit/rates + Radar cache"),
                ("opt today", "10-second Morning Action Brief (regime, TFSA Core, top setups)"),
                ("opt guide", "Zero-memorization step-by-step plain-English coach"),
            ],
        ),
        (
            "Wealthsimple TFSA Core Loop (PROVEN: VM_OUTLOOK_TOP3 + SGOV)",
            [
                ("opt profile --tfsa 10000 --cash-etf SGOV --room-cad 7000", "Save TFSA balance, cash ETF, risk & CRA contribution room"),
                ("opt profile --watch-downloads / --import-ws <csv>", "Auto-find & idempotently import Wealthsimple Activity CSV"),
                ("opt rebalance [--apply]", "Compute exact fractional BUY/SELL orders (--apply saves shares)"),
            ],
        ),
        (
            "Discovery, Research & Trade Planning",
            [
                ("opt discover [--sector XLE | --lens opt_skew | --diversify | --dte]", "Historical studies, market snapshots, and research lenses"),
                ("opt discover --ledger", "Inspect NULL_LEDGER of ideas tested here that failed"),
                ("opt card NVDA", "④ Evidence Card: verdict, peers, options odds & provenance"),
                ("opt radar [--clean | --live-options]", "Unified Stock + Option Opportunity Radar"),
                ("opt check AAPL", "1-screen Ticker Dossier with Braille 60d tape & levels"),
                ("opt express AAPL --dir bull --target +8%", "Shares vs Options Workbench + Walk-Away Limit Ladders"),
            ],
        ),
        (
            "Book & Position Lifecycle",
            [
                ("opt book", "Open/closed stock picks, live P&L, exit alerts & scorecard"),
                ("opt log AAPL --price 210 --shares 5", "Log a manual stock/ETF pick into data/own_picks.db"),
                ("opt close <ID|TICKER> --price 224.50 --tag PLAN_WORKED", "Close an open pick with 10s Post-Mortem tag & realized P&L"),
            ],
        ),
        (
            "Phase 3 Alpha & Alt-Data Labs (`opt alpha` — WATCHLIST / CONTEXT)",
            [
                ("opt alpha skew", "Option-Implied CW IV Spread & Put Smirk -> trade in TFSA shares"),
                ("opt alpha gex SPY", "Dealer Net GEX, Gamma Flip strike & Call/Put OI Walls"),
                ("opt alpha edgar [--refresh]", "SEC EDGAR Form 10, 13D, 8-K Guidance, 10-K Supply Chain & Buybacks"),
                ("opt alpha fundamentals [--refresh]", "SEC XBRL Net Buyback Yield (net of SBC), Novy-Marx GP/A & FCF/Assets"),
                ("opt alpha finra-flow [--refresh]", "FINRA Daily Reg SHO Short-Sale Ratio & Weekly ATS Dark-Pool Blocks"),
                ("opt alpha opra-cost --symbols SPY,QQQ", "Dry-run ($0) Databento OPRA historical NBBO snapshot cost estimator"),
                ("opt alpha surface SPY --side bull_put", "Live (expiry x delta x width) surface search with depth, skew, ex-div & H4 clock"),
                ("opt alpha archive-occ / occ-uoa", "OCC daily whole-market Volume/OI archiver & UOA surge scanner"),
                ("opt alpha macro [--refresh]", "4-pt VIX curve, FRED Fed Net Liquidity, CFTC COT & Polymarket"),
                ("opt alpha premortem NVDA [--ai]", "Pre-Mortem Devil's Advocate bear case & kill-switches"),
                ("opt alpha archive-chains --limit 60", "Snapshot 60 liquid tickers from free CBOE chains"),
            ],
        ),
        (
            "Alerts & Mission Lab",
            [
                ("opt notify --morning [--brief | --dry-run]", "Five-line market and studies brief / Discord Morning Dispatch embed"),
                ("opt notify --check / --pill", "Signal-only Discord + single-slot macOS alert / menu-bar pill"),
                ("opt notify --test-macos / --test-discord", "Send a quick test alert to verify setup"),
                ("opt lab health | playbooks | fills", "Per-pipe freshness LEDs, strategy registry & Test O1 fill k"),
                ("opt lab cleanup [--confirm]", "Preview (or reclaim) disk space from CLOSED studies"),
            ],
        ),
        (
            "Option B Crypto Desk (separate account, paper + read-only wallet)",
            [
                ("opt crypto  /  opt crypto scan", "Signals with liquidation rails, carry, alerts & paper book"),
                ("opt crypto tui  /  opt desk --crypto", "Dedicated 5-tab crypto terminal (web: http://127.0.0.1:8000/crypto)"),
                ("opt crypto stage SOL --playbook squeeze", "Post-only ladder ticket with every gate (--open logs it on paper)"),
                ("opt crypto plan BTC long --stop 58000", "Size and gate your own idea against the 3x liquidation buffer"),
                ("opt crypto carry | book | wallet | board", "Carry & perp-vs-option, paper results, live account, walk-forward"),
                ("opt crypto close 3 --tag good_process", "Close at the live book, with a post-mortem tag"),
                ("opt crypto profile --bankroll 10000", "Bankroll, risk, heat, leverage cap & public wallet address"),
                ("opt crypto high-risk [COIN --side long --open]", "Fixed $100 paper bets on volatile longs and shorts, with liquidation odds"),
                ("opt notify --crypto [--dry-run]", "Liquidation, stop, exit and LEAD-signal alerts"),
            ],
        ),
    ]

    for title, rows in sections:
        tbl = Table(title=title, show_header=False, box=None, pad_edge=False)
        tbl.add_column("Command", style=f"bold {acc}", width=44)
        tbl.add_column("Description")
        for cmd, desc in rows:
            tbl.add_row(cmd, desc)
        console.print(tbl)
        console.print()

    console.print(
        Panel(
            "[bold]TUI Tabs:[/] [1] Today  [2] Radar  [3] Workbench  [4] Book  [5] Lab  [6] Discover  [7] Options\n"
            "[bold]TUI Keys:[/] [:] Cmd Bar · [c] Chain Matrix · [p] Paper Opt · [h] 2D Heatmap · [,/.] Time ±5d · "
            "[{/}] IV ±5% · [b] Rebalance · [l] Log Pick · [x] Close · [f] Fill · [o] Live Opts · [t] Theme · [?] Help\n"
            "[bold]: Mnemonics:[/] NVDA · CHAIN SPY · SCAN [bull_put] · FLOW · VOL · SURF NVDA · NVDA WB · "
            "REB · SKEW · GEX SPY · MACRO · PM NVDA\n"
            "[dim]Full reference: docs/COMMANDS.md  ·  Global flags: opt --json / opt --no-color <cmd>[/dim]",
            title="INTERACTIVE TUI & BLOOMBERG COMMAND BAR",
            border_style=acc,
        )
    )


cli.add_command(guide_cmd)
cli.add_command(morning_ritual_cmd)
cli.add_command(refresh_cmd)
cli.add_command(today_cmd)
cli.add_command(radar_cmd)
cli.add_command(discover_cmd)
cli.add_command(card_cmd)
cli.add_command(check_cmd)
cli.add_command(express_cmd)
cli.add_command(book_cmd)
cli.add_command(log_cmd)
cli.add_command(close_cmd)
cli.add_command(rebalance_cmd)
cli.add_command(profile_cmd)
cli.add_command(alpha_group)
cli.add_command(lab_group)
cli.add_command(notify_cmd)
cli.add_command(crypto_group)
cli.add_command(odds_group)
cli.add_command(thesis_cmd)
cli.add_command(review_cmd)
desk_cmd.add_command(log_fill_cmd)


if __name__ == "__main__":
    cli()
