"""`opt alpha` — Phase 3 Unexhausted TFSA-Legal Alpha & External Alt-Data CLI."""
from __future__ import annotations

import json
from typing import Optional

import click
from rich.panel import Panel
from rich.table import Table

from src.alpha.edgar_events import load_cached_edgar_events, refresh_edgar_events
from src.alpha.formatters import format_macro_text
from src.alpha.macro_plumbing import load_macro_plumbing, refresh_macro_plumbing
from src.alpha.options_for_shares import EXPANDED_CHAIN_UNIVERSE, scan_option_signals_for_shares
from src.alpha.premortem import build_premortem, run_llm_premortem_audit
from src.cli.render import accent_color, make_console
from src.radar.dossier import build_dossier


@click.group("alpha")
def alpha_group() -> None:
    """Phase 3 TFSA-Legal Alpha & Alt-Data Labs (Option-Skew->Shares, GEX, SEC EDGAR, Macro, Pre-Mortem)."""


@alpha_group.command("skew")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_skew(ctx: click.Context, as_json: bool) -> None:
    """Option-Implied Signals (Cremers-Weinbaum IV Spread + Xing-Zhang-Zhao Put Smirk) -> Execute in SHARES."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    rows = scan_option_signals_for_shares()
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="Option-Implied Signals -> Trade in Shares [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Snap")
    tbl.add_column("Spot", justify="right")
    tbl.add_column("CW IV Spread", justify="right")
    tbl.add_column("Put Smirk", justify="right")
    tbl.add_column("Implied Borrow", justify="right")
    tbl.add_column("Net GEX ($M)", justify="right")
    tbl.add_column("Skew Δ / Read")
    for r in rows[:25]:
        cw = f"{r.cw_iv_spread_vp:+.2f}vp" if r.cw_iv_spread_vp is not None else "—"
        sm = f"{r.put_smirk_vp:+.2f}vp" if r.put_smirk_vp is not None else "—"
        br = f"{r.implied_borrow_pct:+.1f}%" + (" HTB" if r.htb_flag else "") if r.implied_borrow_pct is not None else "—"
        gx = f"{r.net_gex_m:+.1f}" if r.net_gex_m is not None else "—"
        col = "#5ec98d" if r.signal_label == "BULL_FLOW_SHARES" else ("#e06c75" if r.signal_label == "CRASH_SMIRK_AVOID" else "dim")
        vel = f" · {r.skew_velocity_label}" if r.skew_velocity_label != "NONE" else ""
        tbl.add_row(r.ticker, r.snap_date, f"${r.spot:.2f}", cw, sm, br, gx, f"[{col}]{r.signal_label}{vel}[/{col}]")
    console.print(tbl)
    console.print("[dim]Source: data/chain_archive.db · Label: WATCHLIST (borrow adjusted for trailing dividends; velocity excludes earnings windows).[/dim]")


@alpha_group.command("gex")
@click.argument("ticker", default="SPY")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_gex(ctx: click.Context, ticker: str, as_json: bool) -> None:
    """Dealer Gamma Exposure (GEX), Gamma Flip strike, and Call/Put OI Walls from archived chains."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    rows = scan_option_signals_for_shares(symbols=(ticker.upper(),))
    if not rows:
        click.echo(f"No recent chain snapshot for {ticker.upper()} in data/chain_archive.db.")
        return
    r = rows[0]
    if use_json:
        click.echo(json.dumps(r.to_dict(), indent=2))
        return
    console = make_console(no_color=no_color)
    col = "#5ec98d" if r.gex_regime == "POSITIVE_GEX" else "#e06c75"
    console.print(
        Panel(
            f"[bold]Spot:[/bold] ${r.spot:.2f} (snap {r.snap_date})\n"
            f"[bold]Dealer Net GEX:[/bold] [{col}]{r.net_gex_m:+.2f} $M / 1% move ({r.gex_regime})[/{col}]\n"
            f"[bold]Gamma Flip:[/bold]     {f'${r.gamma_flip:.2f}' if r.gamma_flip else '—'}\n"
            f"[bold]Call OI Wall:[/bold]   {f'${r.call_wall:g}' if r.call_wall else '—'}  ·  "
            f"[bold]Put OI Wall:[/bold] {f'${r.put_wall:g}' if r.put_wall else '—'}\n"
            f"[bold]CW IV Spread:[/bold]   {f'{r.cw_iv_spread_vp:+.2f}vp' if r.cw_iv_spread_vp is not None else '—'}  ·  "
            f"[bold]Put Smirk:[/bold] {f'{r.put_smirk_vp:+.2f}vp' if r.put_smirk_vp is not None else '—'}",
            title=f"DEALER GEX & VOL STRUCTURE // {r.ticker}",
            border_style=accent_color(),
        )
    )


@alpha_group.command("edgar")
@click.option("--refresh", is_flag=True, help="Fetch live SEC EDGAR Form 10 spinoffs, 13D activists, 8-K guidance, landmines, 10-K supply chain & XBRL buybacks.")
@click.option(
    "--type",
    "ev_type",
    type=click.Choice([
        "all", "SPINOFF_FORM10", "ACTIVIST_13D", "GUIDANCE_RAISE_8K", "GUIDANCE_CUT_8K",
        "SUPPLY_CHAIN_10K", "NET_BUYBACK_QUALITY", "RESTATEMENT_8K_402", "AUDITOR_CHANGE_8K_401",
        "EXEC_DEPARTURE_8K_502", "DILUTION_424B5", "SHELF_S3", "FORM_144_SALE", "MERGER_ARB_DEAL",
    ]),
    default="all",
)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_edgar(ctx: click.Context, refresh: bool, ev_type: str, as_json: bool) -> None:
    """SEC EDGAR Forced-Flow Events & Landmines: Spinoffs, 13D Activists, Dilution, 8-K Red Flags."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    if refresh:
        res = refresh_edgar_events()
        if not use_json:
            click.echo(f"SEC EDGAR refresh: saved {res['saved']} event(s)" + (f" · errors: {res['errors']}" if res["errors"] else ""))
    rows = load_cached_edgar_events(event_type=None if ev_type == "all" else ev_type, limit=40)
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="SEC EDGAR Forced-Flow & Landmine Filings [WATCHLIST / FACT]", pad_edge=False)
    tbl.add_column("Type", style="#d6a452")
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Filed")
    tbl.add_column("Summary")
    tbl.add_column("Source", style="dim")
    for r in rows:
        tbl.add_row(r.event_type, r.ticker, r.filed_date, r.summary, r.source)
    console.print(tbl)
    if not rows:
        console.print("[dim]Empty cache — run `opt alpha edgar --refresh` (set SEC_EDGAR_CONTACT in .env for best rate limits).[/dim]")


@alpha_group.command("landmines")
@click.option("--days", default=45, show_default=True, help="Lookback window in days.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_landmines(ctx: click.Context, days: int, as_json: bool) -> None:
    """SEC EDGAR Structural Landmines: 8-K 4.02/4.01/5.02, 424B5 Dilution, Form 144, S-3 & Merger Caps."""
    from src.alpha.edgar_events import LANDMINE_DESC, load_edgar_landmines

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    rows = load_edgar_landmines(max_age_days=days, limit=40)
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title=f"SEC EDGAR Structural Landmines (last {days}d) [AVOID / FACT]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Type", style="#e06c75")
    tbl.add_column("Filed")
    tbl.add_column("Risk Note")
    for r in rows:
        tbl.add_row(r.ticker, r.event_type, r.filed_date, LANDMINE_DESC.get(r.event_type, r.summary))
    console.print(tbl)
    if not rows:
        console.print("[dim]No cached landmines — run `opt alpha edgar --refresh`.[/dim]")


@alpha_group.command("insiders")
@click.option("--refresh", is_flag=True, help="Fetch live SEC Form 4 filings into data/insider_store.db.")
@click.option("--symbols", default=None, help="Comma-separated tickers (defaults to core single-name universe).")
@click.option("--limit", default=40, show_default=True, help="Max symbols to refresh when --symbols is omitted.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_insiders(ctx: click.Context, refresh: bool, symbols: Optional[str], limit: int, as_json: bool) -> None:
    """Opportunistic SEC Form 4 Insider Buys (10b5-1 excluded, CEO/CFO & % stake weighted)."""
    from src.insider.store import load_insider_rollups, refresh_insider_store

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    if refresh:
        if symbols:
            syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
        else:
            # Single-name stocks start at index 24 of EXPANDED_CHAIN_UNIVERSE (0..23 are ETFs)
            syms = list(EXPANDED_CHAIN_UNIVERSE[24 : 24 + max(1, int(limit))])
        res = refresh_insider_store(syms)
        if not use_json:
            click.echo(
                f"Insider refresh: checked {res['checked']} · clusters {res['clusters']} · notable {res['notable']}"
                + (f" · errors: {len(res['errors'])}" if res["errors"] else "")
            )
    rows = load_insider_rollups(min_score=0.3, limit=30)
    if use_json:
        click.echo(json.dumps(rows, indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="Opportunistic SEC Form 4 Insider Buys (90d, 10b5-1 Excluded) [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Label")
    tbl.add_column("Buyers", justify="right")
    tbl.add_column("Bought $", justify="right")
    tbl.add_column("C-Suite")
    tbl.add_column("Stake Δ", justify="right")
    tbl.add_column("vs 52w Hi", justify="right")
    tbl.add_column("Filed")
    for r in rows:
        st_d = f"+{float(r['median_stake_increase_pct']):.0f}%" if r.get("median_stake_increase_pct") is not None else "—"
        dd = f"{float(r['dist_52w_high_pct']):.0f}%" if r.get("dist_52w_high_pct") is not None else "—"
        col = "#5ec98d" if r.get("label") == "CLUSTER BUY" else "#d6a452"
        tbl.add_row(
            str(r.get("ticker", "")),
            f"[{col}]{r.get('label', '')}[/{col}]",
            str(r.get("n_opportunistic_buyers", 0)),
            f"${float(r.get('buy_value') or 0):,.0f}",
            "CEO/CFO" if r.get("has_c_suite") else "—",
            st_d,
            dd,
            str(r.get("latest_filed_date") or r.get("as_of") or ""),
        )
    console.print(tbl)
    console.print("[dim]Source: data/insider_store.db · Multi-month equity context (shares/LEAPS/bear-veto), not short-DTE call timing.[/dim]")


@alpha_group.command("macro")
@click.option("--refresh", is_flag=True, help="Fetch live CBOE 4-pt VIX curve, FRED Net Liquidity, CFTC COT & Polymarket.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_macro(ctx: click.Context, refresh: bool, as_json: bool) -> None:
    """Macro Plumbing: 4-Point VIX Curve, FRED Fed Net Liquidity, CFTC COT & Polymarket Odds."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    snap = refresh_macro_plumbing() if refresh else load_macro_plumbing()
    if use_json:
        click.echo(json.dumps(snap.to_dict(), indent=2))
        return
    console = make_console(no_color=no_color)
    console.print(
        Panel(
            format_macro_text(snap, rich=True),
            title="MACRO PLUMBING & ALT-DATA [CONTEXT]",
            border_style=accent_color(),
        )
    )


@alpha_group.command("premortem")
@click.argument("ticker")
@click.option("--account", type=click.Choice(["tfsa", "taxable"], case_sensitive=False), default="tfsa")
@click.option("--ai", is_flag=True, help="Also run opt-in OpenRouter Devil's Advocate risk audit.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_premortem(ctx: click.Context, ticker: str, account: str, ai: bool, as_json: bool) -> None:
    """Pre-Mortem Devil's Advocate: list exact failure modes & kill-switches BEFORE buying."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    tk = ticker.upper().strip()
    dos = build_dossier(tk, fetch_chain=False)
    sk_rows = scan_option_signals_for_shares(symbols=(tk,))
    mac = load_macro_plumbing()
    rep = build_premortem(tk, dos, skew_signal=sk_rows[0] if sk_rows else None, macro=mac, account_type=account)
    if ai:
        rep.ai_audit = run_llm_premortem_audit(rep)
    if use_json:
        click.echo(json.dumps(rep.to_dict(), indent=2))
        return
    console = make_console(no_color=no_color)
    col = "#5ec98d" if rep.risk_grade == "CLEAN" else ("#e06c75" if rep.risk_grade == "HIGH_RISK" else "#d6a452")
    body = [
        f"[bold {col}][{rep.risk_grade}][/bold {col}] {rep.summary}",
        "",
        "[bold]Bear Case & Local Landmines:[/bold]",
        *[f"  • {b}" for b in rep.bear_thesis_points],
        "",
        "[bold]Objective Kill-Switches:[/bold]",
        *[f"  ▸ {k}" for k in rep.kill_switches],
        "",
        "[bold]Account Notes:[/bold]",
        *[f"  · {n}" for n in rep.tfsa_notes],
    ]
    if rep.ai_audit:
        body += ["", "[bold]OpenRouter Devil's Advocate Audit:[/bold]", rep.ai_audit]
    console.print(Panel("\n".join(body), title=f"PRE-MORTEM DEVIL'S ADVOCATE // {tk}", border_style=col))


@alpha_group.command("archive-chains")
@click.option("--limit", type=int, default=60, help="Number of core liquid tickers to snapshot into data/chain_archive.db (up to 190+).")
@click.option("--hotlist/--no-hotlist", default=True, help="Also append top dynamic OCC/FINRA/EDGAR/Radar movers.")
def alpha_archive_chains(limit: int, hotlist: bool) -> None:
    """Snapshot expanded liquid ETF + large/mid-cap chains (+ dynamic flow hotlist) into data/chain_archive.db."""
    from src.chain_archive import archive_symbols
    from src.data_status import option_quotes_recordable
    from src.equity_playbooks.universe import build_dynamic_hotlist

    if not option_quotes_recordable():
        click.echo("Nothing recorded: the market is closed, so the quotes on offer belong to an earlier session. "
                   "Run this on a trading day after 09:45 New York time.")
        return
    syms = list(EXPANDED_CHAIN_UNIVERSE[: max(1, int(limit))])
    if hotlist:
        for hk in build_dynamic_hotlist(limit=25):
            if hk not in syms:
                syms.append(hk)
    stats: dict = {}
    written = archive_symbols(syms, stats=stats)
    click.echo(
        f"Chain archive ({len(syms)} tickers): {written:,} rows written · archived {stats.get('archived', 0)} · "
        f"already {stats.get('already', 0)} · failed {len(stats.get('failed') or [])}"
    )


@alpha_group.command("refresh-earnings")
@click.option("--limit", type=int, default=120, help="Number of liquid single-stock tickers to refresh upcoming earnings for.")
def alpha_refresh_earnings(limit: int) -> None:
    """Refresh upcoming earnings dates into data/dolt_options.db (turns Mission Lab EARNINGS LED green)."""
    from src.dolt_earnings import refresh_upcoming_earnings_yf

    syms = list(EXPANDED_CHAIN_UNIVERSE[: max(1, int(limit))])
    res = refresh_upcoming_earnings_yf(syms)
    click.echo(
        f"Earnings calendar refreshed: {res['saved']} upcoming dates saved across {res['checked']} stocks "
        f"({res['failed']} failed)."
    )


@alpha_group.command("archive-occ")
@click.option("--date", "trade_date", default=None, help="Trade date YYYY-MM-DD (default: latest trading day).")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_archive_occ(ctx: click.Context, trade_date: Optional[str], as_json: bool) -> None:
    """Archive free whole-market OCC daily option volume & open interest into data/occ_oi.db."""
    from src.occ_archive import archive_occ_daily

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    res = archive_occ_daily(trade_date=trade_date)
    if use_json:
        click.echo(json.dumps(res, indent=2))
        return
    click.echo(
        f"OCC daily OI ({res['trade_date']}): {res['saved']:,} symbol(s) saved via {res['source']}"
        + (f" · notes: {', '.join(res['errors'])}" if res["errors"] else "")
    )


@alpha_group.command("occ-uoa")
@click.option("--limit", type=int, default=20)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_occ_uoa(ctx: click.Context, limit: int, as_json: bool) -> None:
    """Rank unusual option volume/OI and 1-day OI surges from data/occ_oi.db [WATCHLIST]."""
    from src.occ_archive import scan_occ_uoa

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    rows = scan_occ_uoa(limit=limit)
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="OCC Market-Wide Option Volume & OI Surges [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Date")
    tbl.add_column("Vol", justify="right")
    tbl.add_column("OI", justify="right")
    tbl.add_column("Vol/OI", justify="right")
    tbl.add_column("1d OI Δ%", justify="right")
    tbl.add_column("Call%", justify="right")
    tbl.add_column("Read")
    for r in rows:
        vo = f"{r.vol_to_oi:.2f}x" if r.vol_to_oi is not None else "—"
        od = f"{r.oi_delta_pct:+.1f}%" if r.oi_delta_pct is not None else "—"
        cs = f"{r.call_share_pct:.0f}%" if r.call_share_pct is not None else "—"
        tbl.add_row(r.symbol, r.trade_date, f"{r.total_vol:,.0f}", f"{r.total_oi:,.0f}", vo, od, cs, r.signal_label)
    console.print(tbl)
    if not rows:
        console.print("[dim]No rows yet — run `opt alpha archive-occ` to populate data/occ_oi.db.[/dim]")


@alpha_group.command("fundamentals")
@click.option("--refresh", is_flag=True, help="Refresh SEC EDGAR XBRL Net Buyback Yield, GP/A & FCF/A.")
@click.option("--zip-path", default=None, help="Optional path to local SEC bulk companyfacts.zip.")
@click.option("--limit", type=int, default=40, help="Max tickers to refresh or display.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_fundamentals(ctx: click.Context, refresh: bool, zip_path: Optional[str], limit: int, as_json: bool) -> None:
    """SEC EDGAR Point-in-Time Net Share Buybacks (net of SBC), Novy-Marx GP/A & FCF/Assets [WATCHLIST]."""
    from src.alpha.edgar_events import load_quality_buyback_leaders, refresh_edgar_fundamentals

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    if refresh or zip_path:
        res = refresh_edgar_fundamentals(zip_path=zip_path, limit=limit)
        if not use_json:
            click.echo(f"SEC fundamentals: saved {res['saved']} issuer(s)" + (f" · errors: {len(res['errors'])}" if res["errors"] else ""))
    rows = load_quality_buyback_leaders(limit=limit)
    if use_json:
        click.echo(json.dumps(rows, indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="SEC XBRL Net Buybacks + Profitability (GP/A) [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Filed")
    tbl.add_column("Net Buyback%", justify="right")
    tbl.add_column("GP/Assets%", justify="right")
    tbl.add_column("FCF/Assets%", justify="right")
    tbl.add_column("Company", style="dim")
    for r in rows:
        bb = f"{float(r['net_buyback_pct']):+.1f}%" if r.get("net_buyback_pct") is not None else "—"
        gp = f"{float(r['gross_profit_assets_pct']):.1f}%" if r.get("gross_profit_assets_pct") is not None else "—"
        fc = f"{float(r['fcf_assets_pct']):.1f}%" if r.get("fcf_assets_pct") is not None else "—"
        tbl.add_row(str(r["ticker"]), str(r["filed_date"]), bb, gp, fc, str(r.get("entity_name") or "")[:36])
    console.print(tbl)
    if not rows:
        console.print("[dim]Empty cache — run `opt alpha fundamentals --refresh` (uses SEC_EDGAR_CONTACT).[/dim]")


@alpha_group.command("finra-flow")
@click.option("--refresh", is_flag=True, help="Fetch latest FINRA daily Reg SHO short volume & weekly ATS dark pools.")
@click.option("--days", type=int, default=30, help="Lookback calendar days when refreshing.")
@click.option("--symbols", default=None, help="Comma-separated tickers (defaults to expanded liquid universe).")
@click.option("--limit", type=int, default=25)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_finra_flow(ctx: click.Context, refresh: bool, days: int, symbols: Optional[str], limit: int, as_json: bool) -> None:
    """FINRA Daily Reg SHO Short-Sale Volume Ratio & Weekly ATS Dark-Pool Blocks [WATCHLIST]."""
    import datetime as _dt
    from src.finra_flow import fetch_ats_for_symbols, fetch_regsho_for_symbols, scan_finra_flow_signals

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else list(EXPANDED_CHAIN_UNIVERSE)
    if refresh:
        start_d = (_dt.date.today() - _dt.timedelta(days=max(7, int(days)))).isoformat()
        r1 = fetch_regsho_for_symbols(sym_list, start_date=start_d)
        r2 = fetch_ats_for_symbols(sym_list, start_date=(_dt.date.today() - _dt.timedelta(days=max(45, int(days)))).isoformat())
        if not use_json:
            click.echo(f"FINRA flow refresh: RegSHO {r1['saved']} rows · ATS {r2['saved']} rows")
    rows = scan_finra_flow_signals(symbols=sym_list if symbols else None, limit=limit)
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="FINRA Daily Short-Sale Ratio & ATS Dark-Pool Blocks [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Date")
    tbl.add_column("Short%", justify="right")
    tbl.add_column("20d Avg", justify="right")
    tbl.add_column("Z-Score", justify="right")
    tbl.add_column("ATS Block", justify="right")
    tbl.add_column("Read")
    for r in rows:
        a20 = f"{r.avg_20d_ratio*100:.1f}%" if r.avg_20d_ratio is not None else "—"
        zs = f"{r.ratio_z:+.2f}" if r.ratio_z is not None else "—"
        ab = f"{r.ats_avg_block:,.0f} sh" if r.ats_avg_block is not None else "—"
        tbl.add_row(r.symbol, r.trade_date, f"{r.short_ratio*100:.1f}%", a20, zs, ab, r.signal_label)
    console.print(tbl)
    if not rows:
        console.print("[dim]No rows yet — run `opt alpha finra-flow --refresh` (free, keyless FINRA API).[/dim]")


@alpha_group.command("opra-cost")
@click.option("--symbols", default="SPY,QQQ,IWM", help="Comma-separated underlying tickers.")
@click.option("--dates", default="2025-11-03", help="Comma-separated trade dates YYYY-MM-DD.")
@click.option("--time", "hhmm", default="15:45", help="ET snapshot HH:MM (default 15:45).")
@click.option("--schema", default="cbbo-1m")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_opra_cost(ctx: click.Context, symbols: str, dates: str, hhmm: str, schema: str, as_json: bool) -> None:
    """Dry-run ($0) Databento OPRA historical snapshot cost estimator."""
    from src.databento_opra import fetch_opra_snapshots

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    syms = [s.strip().upper() for s in symbols.split(",") if s.strip()]
    dts = [d.strip() for d in dates.split(",") if d.strip()]
    res = fetch_opra_snapshots(syms, dts, hhmm_et=hhmm, schema=schema, dry_run=True)
    if use_json:
        click.echo(json.dumps(res, indent=2))
        return
    click.echo(
        f"Databento OPRA estimate ({res['dataset']} {res['schema']} @ {hhmm} ET): "
        f"${res['total_est_usd']:.4f} across {len(syms)} symbol(s) x {len(dts)} date(s) "
        f"(prior spend: ${res['prior_spend_usd']:.4f} / $125 credit)"
    )


@alpha_group.command("surface")
@click.argument("ticker")
@click.option("--side", type=click.Choice(["bull_put", "bear_call"], case_sensitive=False), default="bull_put")
@click.option("--min-dte", type=int, default=21, show_default=True)
@click.option("--max-dte", type=int, default=125, show_default=True)
@click.option("--max-expirations", type=int, default=4, show_default=True)
@click.option("--max-friction", type=float, default=0.25, show_default=True)
@click.option("--limit", type=int, default=12, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_surface(
    ctx: click.Context,
    ticker: str,
    side: str,
    min_dte: int,
    max_dte: int,
    max_expirations: int,
    max_friction: float,
    limit: int,
    as_json: bool,
) -> None:
    """Search the live (expiry x delta x width) credit-spread surface via CBOE/Alpaca/Yahoo [TAXABLE_ONLY]."""
    from src.radar.live_options import options_execution_window_guidance
    from src.structure.chain_data import load_live_chain_slices
    from src.tui.options_engine import scan_surface_verticals

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    sym = ticker.upper().strip()
    diag: dict = {}
    slices = load_live_chain_slices(
        sym,
        min_dte=min_dte,
        max_dte=max_dte,
        max_expirations=max_expirations,
        diagnostics=diag,
    )
    spot = float(slices[0].spot) if slices and slices[0].spot else 0.0
    ex_div: Optional[str] = None
    try:
        from src.alpaca_data import has_credentials, upcoming_ex_dividend_dates

        if has_credentials():
            ex_map = upcoming_ex_dividend_dates([sym])
            if sym in ex_map:
                ex_div = ex_map[sym][0]
    except Exception:
        pass

    cands = scan_surface_verticals(
        slices,
        spot=spot,
        side=side.lower(),
        max_friction_pct=max_friction,
        ex_div_date=ex_div,
    )[: max(1, int(limit))]
    exec_win = options_execution_window_guidance()

    if use_json:
        click.echo(
            json.dumps(
                {
                    "ticker": sym,
                    "spot": spot,
                    "side": side.lower(),
                    "provider": diag.get("provider"),
                    "expirations": [s.expiration for s in slices],
                    "ex_div_date": ex_div,
                    "execution_window": exec_win,
                    "candidates": cands,
                },
                indent=2,
            )
        )
        return

    console = make_console(no_color=no_color)
    tbl = Table(
        title=(
            f"{sym} {side.upper()} Surface Search · Spot ${spot:.2f} · "
            f"Feed {diag.get('provider') or '?'} · {exec_win['window']} [TAXABLE_ONLY]"
        ),
        pad_edge=False,
    )
    tbl.add_column("Exp (DTE)", style=f"bold {accent_color()}", no_wrap=True)
    tbl.add_column("Strikes (W%)", no_wrap=True)
    tbl.add_column("Δ", justify="right", no_wrap=True)
    tbl.add_column("Mid/Cross", justify="right", no_wrap=True)
    tbl.add_column("Fric", justify="right", no_wrap=True)
    tbl.add_column("Dep", justify="right", no_wrap=True)
    tbl.add_column("Skew", justify="right", no_wrap=True)
    tbl.add_column("Cr/Δ", justify="right", no_wrap=True)
    tbl.add_column("RoR", justify="right", no_wrap=True)
    tbl.add_column("Flags", style="dim")
    for c in cands:
        dp = f"{c['min_depth']:.0f}" if c.get("min_depth") is not None else "—"
        sk = f"{c['skew_capture_vp']:+.1f}" if c.get("skew_capture_vp") is not None else "—"
        cd = f"{c['credit_per_delta']:.1f}" if c.get("credit_per_delta") is not None else "—"
        exp_short = str(c["expiration"])[2:]
        tbl.add_row(
            f"{exp_short} ({c['dte']}d)",
            f"{c['short_strike']:g}/{c['long_strike']:g} ({c['width_pct']*100:.0f}%)",
            f"{c['short_delta']:.2f}",
            f"{c['credit_mid']:.2f}/{c['credit_cross']:.2f}",
            f"{c['friction_pct']*100:.1f}%",
            dp,
            sk,
            cd,
            f"{c['ror_pct']:.1f}%",
            ",".join(f for f in c["flags"] if f != "TAXABLE_ONLY") or "CLEAN",
        )
    console.print(tbl)
    console.print(f"[dim]{exec_win['note']}[/dim]")
    if not cands:
        console.print(f"[dim]No two-sided spreads <= {max_friction*100:.0f}% friction across {len(slices)} expiration(s).[/dim]")


@alpha_group.command("contracts")
@click.option("--refresh", is_flag=True, help="Fetch recent >= $25M US federal contract awards from USAspending.gov.")
@click.option("--days", default=45, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_contracts(ctx: click.Context, refresh: bool, days: int, as_json: bool) -> None:
    """US Federal Contract Awards mapped strictly via configs/gov_contractor_map.json."""
    from src.alpha.gov_contracts import load_gov_contracts, refresh_gov_contracts

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    if refresh:
        res = refresh_gov_contracts(lookback_days=days)
        if not use_json:
            click.echo(
                f"USAspending refresh: saved {res['saved']} · unresolved dropped {res['unresolved_count']}"
                + (f" · errors: {res['errors']}" if res["errors"] else "")
            )
    rows = load_gov_contracts(max_age_days=days, limit=30)
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title=f"US Federal Contract Awards (last {days}d) [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Amount", justify="right")
    tbl.add_column("Date")
    tbl.add_column("Agency")
    tbl.add_column("Recipient", style="dim")
    for r in rows:
        tbl.add_row(r.ticker, f"${r.award_amount_usd / 1e6:,.1f}M", r.action_date, r.agency, r.recipient_name[:38])
    console.print(tbl)
    if not rows:
        console.print("[dim]No cached awards — run `opt alpha contracts --refresh`.[/dim]")


@alpha_group.command("inst13f")
@click.option("--refresh", is_flag=True, help="Fetch latest SEC 13F-HR XML for curated funds in configs/inst_13f_funds.json.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_inst13f(ctx: click.Context, refresh: bool, as_json: bool) -> None:
    """Institutional 13F HF Crowding Risk & Low-Turnover Superinvestor Discounts."""
    from src.alpha.inst_13f import refresh_13f_store, scan_13f_signals

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    if refresh:
        res = refresh_13f_store()
        if not use_json:
            click.echo(
                f"SEC 13F refresh: funds {res['funds_checked']} · saved {res['saved']} · unresolved {res['unresolved_count']}"
                + (f" · errors: {len(res['errors'])}" if res["errors"] else "")
            )
    rows = scan_13f_signals(limit=30)
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="SEC 13F Crowding & Superinvestor Positioning [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Signal")
    tbl.add_column("HF Crowd", justify="right")
    tbl.add_column("Superinv", justify="right")
    tbl.add_column("vs Q-Avg", justify="right")
    tbl.add_column("Period")
    for r in rows:
        disc = f"{r.discount_pct:+.1f}%" if r.discount_pct is not None else "—"
        col = "#e06c75" if r.signal_label == "CROWDED_HF_RISK" else ("#5ec98d" if r.signal_label == "SUPERINVESTOR_DISCOUNT" else "dim")
        tbl.add_row(r.ticker, f"[{col}]{r.signal_label}[/{col}]", str(r.crowding_count), str(r.superinvestor_count), disc, r.latest_period_end)
    console.print(tbl)
    if not rows:
        console.print("[dim]No cached 13F holdings — run `opt alpha inst13f --refresh`.[/dim]")


@alpha_group.command("supply-chain")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_supply_chain(ctx: click.Context, as_json: bool) -> None:
    """Zero-network Customer -> Supplier Lead-Lag Scanner (Cohen-Frazzini economic links)."""
    from src.alpha.supply_chain import scan_supply_chain_lead_lag

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    rows = scan_supply_chain_lead_lag()
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="Customer -> Supplier 5d Lead-Lag [WATCHLIST]", pad_edge=False)
    tbl.add_column("Supplier", style=f"bold {accent_color()}")
    tbl.add_column("Customer")
    tbl.add_column("Cust 5d (σ)", justify="right")
    tbl.add_column("Supp 5d", justify="right")
    tbl.add_column("Lag Gap", justify="right")
    tbl.add_column("Read")
    for r in rows[:25]:
        col = "#5ec98d" if r.signal_label == "SUPPLY_CHAIN_LEAD_BULL" else "#e06c75"
        tbl.add_row(
            r.supplier, r.customer,
            f"{r.customer_5d_pct:+.1f}% ({r.customer_sigma:+.1f}σ)",
            f"{r.supplier_5d_pct:+.1f}%",
            f"{r.lag_gap_pct:.1f}pp",
            f"[{col}]{r.signal_label}[/{col}]",
        )
    console.print(tbl)
    if not rows:
        console.print("[dim]No >= 2.0σ customer moves with >= 3.0pp supplier lag on the latest session.[/dim]")


@alpha_group.command("congress")
@click.option("--days", default=45, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def alpha_congress(ctx: click.Context, days: int, as_json: bool) -> None:
    """Congressional STOCK Act Purchase Clusters (>= 2 distinct members in 45d)."""
    from src.alpha.congress import scan_congress_clusters

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    rows = scan_congress_clusters(window_days=days)
    if use_json:
        click.echo(json.dumps([r.to_dict() for r in rows], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title=f"Congressional Purchase Clusters (last {days}d) [WATCHLIST]", pad_edge=False)
    tbl.add_column("Ticker", style=f"bold {accent_color()}")
    tbl.add_column("Members", justify="right")
    tbl.add_column("Min Est $", justify="right")
    tbl.add_column("Disclosed")
    tbl.add_column("Committees", style="dim")
    for r in rows[:25]:
        tbl.add_row(r.ticker, str(r.member_count), f"${r.est_min_usd:,.0f}", r.latest_disclosure_date, ", ".join(r.committees) or "—")
    console.print(tbl)
    if not rows:
        console.print("[dim]No >= 2-member clusters in data/congress.db.[/dim]")
