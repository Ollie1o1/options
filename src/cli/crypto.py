"""`opt crypto` — ring-fenced Option B crypto and leverage desk commands."""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Dict, Optional

import click

from src.cli.render import make_console


_PLAYBOOKS: Dict[str, str] = {
    "momentum": "xsect_momentum", "washout": "oi_washout_reversal", "squeeze": "neg_funding_squeeze", "carry": "funding_carry",
    "compression": "oi_compression_squeeze", "persistent-carry": "persistent_carry",
}


def _desk() -> Any:
    from src.crypto_desk.live import CryptoDesk

    return CryptoDesk()


def _use_json(ctx: click.Context) -> bool:
    return bool((ctx.obj or {}).get("json"))


def _console(ctx: click.Context) -> Any:
    return make_console(no_color=bool((ctx.obj or {}).get("no_color")))


def _fail(message: str) -> None:
    click.echo(f"✗ {message}", err=True)
    raise SystemExit(1)


def _scan(desk: Any) -> Dict[str, Any]:
    from src.crypto_desk import paper_book as pb
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.payload import snapshot_payload

    try:
        snap = desk.refresh()
    except DeskError as exc:
        _fail(str(exc))
    return snapshot_payload(snap, pb.list_positions(status=("closed",), db_path=desk.paper_db)[:50])


def _show(ctx: click.Context, data: Any, *views: Any) -> None:
    if _use_json(ctx):
        click.echo(json.dumps(data, indent=2))
        return
    # A redirected Windows stdout is cp1252 and cannot encode the rail; switch it rather than crash
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure) and "utf" not in str(getattr(sys.stdout, "encoding", None) or "utf-8").lower():
        reconfigure(encoding="utf-8")
    console = _console(ctx)
    for view in views:
        console.print(view)
        console.print()


@click.group("crypto", invoke_without_command=True)
@click.pass_context
def crypto_group(ctx: click.Context) -> None:
    """Option B: crypto perps, funding carry and leverage (paper, read-only wallet, separate from the TFSA desk)."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(scan_cmd)


@crypto_group.command("scan")
@click.option("--playbook", type=click.Choice(["compression", "momentum", "squeeze", "washout"]), default=None, help="Show one playbook.")
@click.option("--all", "show_all", is_flag=True, help="Also show what was passed on, and every detailed table.")
@click.pass_context
def scan_cmd(ctx: click.Context, playbook: Optional[str] = None, show_all: bool = False) -> None:
    """Scan the market: a ranked decision board, ACTIONABLE first, then WATCH. --all adds PASS and the full tables."""
    from src.crypto_desk import render as r

    pid = _PLAYBOOKS.get(playbook or "")
    d = _scan(_desk())
    views = [r.header_text(d), r.alerts_text(d), r.decision_board(d, show_all=show_all)]
    if show_all or pid:
        views.append(r.signals_table(d, pid))
    if show_all:
        views += [r.high_risk_table(d), r.carry_table(d), r.book_table(d)]
    elif d["paper"]["open"]:
        views.append(r.book_table(d))
    _show(ctx, d, *views, r.pipes_text(d))


@crypto_group.command("record")
@click.pass_context
def record_cmd(ctx: click.Context) -> None:
    """One quiet scan for the scheduler: log signals in the forward sample and advance paper positions."""
    from src.crypto_desk.live import DeskError

    try:
        snap = _desk().refresh()
    except DeskError as exc:
        _fail(str(exc))
    out = {"status": snap.status, "signals": len(snap.bundle.directional), "carry": len(snap.bundle.carry),
           "logged": snap.shadow["total"]}
    if _use_json(ctx):
        click.echo(json.dumps(out))
    else:
        click.echo(f"Recorded: {out['signals']} signals, {out['carry']} carry, {out['logged']} logged in total ({out['status']}).")


@crypto_group.command("carry")
@click.pass_context
def carry_cmd(ctx: click.Context) -> None:
    """Funding carry, perp versus Deribit option, and prediction-market gaps."""
    from src.crypto_desk import render as r

    d = _scan(_desk())
    view = {k: d[k] for k in ("carry", "vehicles", "divergence")}
    _show(ctx, view, r.header_text(d), r.carry_table(d), r.vehicles_table(d), r.odds_table(d))


@crypto_group.command("book")
@click.pass_context
def book_cmd(ctx: click.Context) -> None:
    """Paper positions, results and closed trades."""
    from src.crypto_desk import render as r

    d = _scan(_desk())
    _show(ctx, {"book": d["book"], "paper": d["paper"]}, r.header_text(d), r.book_table(d))


@crypto_group.command("call")
@click.argument("coin", required=False)
@click.option("--open", "do_open", is_flag=True, help="Open the call on paper.")
@click.option("--reason", default=None, help="Required with --open: calls have no proven edge. Stored with the trade.")
@click.option("--taker", is_flag=True, help="Cross the spread instead of resting.")
@click.pass_context
def call_cmd(ctx: click.Context, coin: Optional[str], do_open: bool, reason: Optional[str], taker: bool) -> None:
    """Lean, size and exit for BTC, ETH or SOL, e.g. `opt crypto call BTC`."""
    from src.crypto_desk import paper_book as pb
    from src.crypto_desk import render as r
    from src.crypto_desk.coin_call import COINS
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.payload import call_payload

    desk = _desk()
    name = coin.upper() if coin else None
    if do_open:
        if name is None:
            _fail("Name a coin to open its call.")
        _scan(desk)        # the portfolio, heat and loss limits need current marks
        try:
            ticket = desk.stage_call(str(name), order_mode="taker" if taker else None)
        except DeskError as exc:
            _fail(str(exc))
        _finish_ticket(ctx, desk, ticket, True, reason)
        return
    calls = []
    for c in (name,) if name else COINS:
        try:
            calls.append(call_payload(desk.coin_call(c), logged=pb.call_log_count(db_path=desk.paper_db)))
        except DeskError as exc:
            if name:
                _fail(str(exc))
            click.echo(f"✗ {c}: {exc}", err=True)
    _show(ctx, calls if name is None else calls[0], *[r.call_panel(c) for c in calls])


@crypto_group.command("odds")
@click.argument("coin")
@click.option("--days", type=click.IntRange(1, 30), default=7, show_default=True, help="Horizon. Only 7 days was checked.")
@click.option("--side", type=click.Choice(["long", "short"]), default=None, help="Your trade's side.")
@click.option("--leverage", type=float, default=None, help="Your leverage (1x if not given).")
@click.option("--stop", "stop_px", type=float, default=None, help="Your stop price (needs --side).")
@click.option("--target", "target_px", type=float, default=None, help="Your target price.")
@click.pass_context
def odds_cmd(ctx: click.Context, coin: str, days: int, side: Optional[str], leverage: Optional[float],
             stop_px: Optional[float], target_px: Optional[float]) -> None:
    """How far and how fast BTC, ETH or SOL may move, and what it means for a trade.

    e.g. `opt crypto odds BTC --side long --leverage 5 --stop 42000 --target 50000`. No direction is forecast.
    """
    from src.crypto_desk import render as r
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.payload import clean

    if stop_px is not None and side is None:
        _fail("Give --side with --stop.")
    try:
        o = _desk().coin_odds(coin.upper(), horizon_days=days, side=side, leverage=leverage, stop_px=stop_px,
                              target_px=target_px)
    except DeskError as exc:
        _fail(str(exc))
    o = clean(o)
    _show(ctx, o, r.odds_panel(o))


@crypto_group.command("levels")
@click.argument("coin")
@click.option("--no-map", "no_map", is_flag=True, help="Skip the Hyperliquid liquidation map (it takes about four minutes).")
@click.pass_context
def levels_cmd(ctx: click.Context, coin: str, no_map: bool) -> None:
    """Key highs and lows, Hyperliquid liquidation clusters, book walls and the pullback plan for one coin.

    e.g. `opt crypto levels BTC`. Touch chances are volatility only (BTC, ETH, SOL); no direction is forecast.
    """
    from src.crypto_desk import render as r
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.payload import clean

    desk = _desk()
    if not no_map:
        desk.start_liq_sweep()
        while desk.liq_status()["status"] == "reading":
            done, total = desk.liq_status()["progress"]
            click.echo(f"\rReading Hyperliquid accounts: {done} of {total or '...'}   ", nl=False, err=True)
            time.sleep(2.0)
        click.echo("", err=True)
    try:
        o = desk.coin_levels(coin, with_map=not no_map)
    except DeskError as exc:
        _fail(str(exc))
    o = clean(o)
    views = [r.levels_panel(o)]
    if o.get("both_sides"):
        from src.both_sides import terminal_panel

        views.append(terminal_panel(o["both_sides"], up=r.GOOD, down=r.CRIMSON, warn=r.WARN))
    _show(ctx, o, *views)


@crypto_group.command("sweeps")
@click.option("--coins", default="", help="Comma-separated Hyperliquid coins (default: BTC,ETH,SOL,HYPE).")
@click.pass_context
def sweeps_cmd(ctx: click.Context, coins: str) -> None:
    """Scan for fresh 15m/1h Sweep & Reclaim tight-stop setups (UNTESTED, paper only).

    e.g. `opt crypto sweeps` or `opt crypto sweeps --coins BTC,ETH,SOL,HYPE,kPEPE`.
    """
    from src.crypto_desk import render as r
    from src.crypto_desk.payload import clean

    picked = [c.strip() for c in coins.split(",") if c.strip()] or None
    o = clean(_desk().scan_sweeps(picked))
    _show(ctx, o, r.sweeps_panel(o))


@crypto_group.command("intraday-odds")
@click.argument("coin")
@click.option("--side", type=click.Choice(["long", "short"]), default=None, help="Optional side to evaluate a stop/target.")
@click.option("--stop", "stop_px", type=float, default=None, help="Optional stop price.")
@click.option("--target", "target_px", type=float, default=None, help="Optional target price.")
@click.pass_context
def intraday_odds_cmd(ctx: click.Context, coin: str, side: Optional[str], stop_px: Optional[float],
                      target_px: Optional[float]) -> None:
    """Short-horizon (4h/12h/24h/48h) UTC session-volatility Odds and liquidation risk (unchecked).

    e.g. `opt crypto intraday-odds BTC --side long --stop 46000 --target 50000`.
    """
    from src.crypto_desk import render as r
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.payload import clean

    try:
        o = _desk().coin_intraday_odds(coin, side=side, stop_px=stop_px, target_px=target_px)
    except DeskError as exc:
        _fail(str(exc))
    o = clean(o)
    _show(ctx, o, r.intraday_odds_panel(o))


@crypto_group.command("card")
@click.argument("coin")
@click.option("--side", type=click.Choice(["long", "short"]), required=True)
@click.option("--stop", "stop_px", type=float, required=True, help="Stop price.")
@click.option("--target", "target_px", type=float, required=True, help="Target price.")
@click.option("--entry", "entry_px", type=float, default=None, help="Entry price (default: live mark).")
@click.option("--hold", "hold_hours", type=float, default=72.0, show_default=True, help="Hours, at most 168.")
@click.option("--risk", "risk_pct", type=float, default=None, help="Risk %% of bankroll (default: profile).")
@click.option("--context", "context_key", default=None, help="Report card of the stop's line, e.g. line:day_hl.")
@click.option("--target-context", "target_context_key", default=None,
              help="Report card of the target's line, e.g. line:equal_1h.")
@click.pass_context
def card_cmd(ctx: click.Context, coin: str, side: str, stop_px: float, target_px: float, entry_px: Optional[float],
             hold_hours: float, risk_pct: Optional[float], context_key: Optional[str],
             target_context_key: Optional[str]) -> None:
    """Target-before-stop odds vs geometry and break-even after fees, with size and leverage (paper only).

    e.g. `opt crypto card BTC --side long --stop 96700 --target 98700 --hold 24`.
    """
    from src.crypto_desk import render as r
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.payload import clean

    try:
        o = _desk().plan_card(coin, side=side, stop_px=stop_px, target_px=target_px, entry_px=entry_px,
                              hold_hours=hold_hours, risk_pct=risk_pct, context_key=context_key,
                              target_context_key=target_context_key)
    except (DeskError, ValueError) as exc:
        _fail(str(exc))
    o = clean(o)
    _show(ctx, o, r.plan_card_panel(o))


@crypto_group.command("suggest")
@click.argument("coin")
@click.option("--hold", "hold_hours", type=float, default=72.0, show_default=True, help="Hours, at most 168.")
@click.pass_context
def suggest_cmd(ctx: click.Context, coin: str, hold_hours: float) -> None:
    """Long and short plans placed by what history measured about lines (both sides; never a forecast).

    e.g. `opt crypto suggest BTC --hold 48`.
    """
    from src.crypto_desk import render as r
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.payload import clean

    try:
        o = _desk().suggest_plans(coin, hold_hours=hold_hours)
    except (DeskError, ValueError) as exc:
        _fail(str(exc))
    o = clean(o)
    _show(ctx, o, r.suggest_panel(o))


@crypto_group.command("plans")
@click.pass_context
def plans_cmd(ctx: click.Context) -> None:
    """Your logged paper plans (resolved from later candles) and, after 20, predicted vs actual target-first rates."""
    from src.crypto_desk import render as r
    from src.crypto_desk.payload import clean

    o = clean(_desk().plans())
    _show(ctx, o, r.plans_panel(o))


@crypto_group.group("intraday-history")
def intraday_history_group() -> None:
    """Binance USDT-perp 15m candles and 5m positioning metrics (free public archive) for the intraday studies."""


@intraday_history_group.command("download")
@click.option("--coins", default="", help="Comma-separated coins (default: the 10 study coins).")
@click.option("--start", default="2020-09-01", show_default=True, help="First day (UTC).")
@click.option("--end", default="2026-11-30", show_default=True, help="Last day (UTC).")
@click.option("--data-dir", default=None, help="Folder (default $CRYPTO_INTRADAY_DIR or data/crypto_intraday).")
@click.option("--workers", default=8, show_default=True, type=int)
def intraday_history_download(coins: str, start: str, end: str, data_dir: Optional[str], workers: int) -> None:
    """Download what is not stored yet; prints counts, gaps and errors (never prices)."""
    from pathlib import Path

    from src.crypto_desk import binance_intraday as bi

    picked = [c.strip().upper() for c in coins.split(",") if c.strip()] or list(bi.COINS)
    folder = Path(data_dir) if data_dir else bi.default_data_dir()
    out = bi.download(picked, start, end, folder, workers=workers, progress=lambda m: click.echo(m, err=True))
    click.echo(json.dumps({"stored": out["stored"], "skipped": out["skipped"], "gaps": len(out["gaps"]),
                           "errors": out["errors"][:20], "n_errors": len(out["errors"])}, indent=2))
    click.echo(json.dumps(bi.coverage(folder), indent=2))


@intraday_history_group.command("coverage")
@click.option("--data-dir", default=None, help="Folder (default $CRYPTO_INTRADAY_DIR or data/crypto_intraday).")
def intraday_history_coverage(data_dir: Optional[str]) -> None:
    """Stored months, bar counts, missing bars and gaps per coin (no prices)."""
    from pathlib import Path

    from src.crypto_desk import binance_intraday as bi

    click.echo(json.dumps(bi.coverage(Path(data_dir) if data_dir else None), indent=2))


@crypto_group.command("high-risk")
@click.argument("coin", required=False)
@click.option("--side", type=click.Choice(["long", "short"]), default=None, help="Needed with --open.")
@click.option("--open", "do_open", is_flag=True, help="Open the listed bet on paper.")
@click.pass_context
def high_risk_cmd(ctx: click.Context, coin: Optional[str], side: Optional[str], do_open: bool) -> None:
    """Volatile longs and shorts as fixed $100 paper bets: win, loss and liquidation chance."""
    from src.crypto_desk import render as r
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.paper_book import PaperBookError

    desk = _desk()
    d = _scan(desk)
    if do_open:
        if not coin or not side:
            _fail("Name a coin and --side to open a bet.")
        try:
            pid = desk.open_high_risk(str(coin), str(side))
        except (DeskError, PaperBookError) as exc:
            _fail(str(exc))
        click.echo(f"✓ Opened {coin} {side} on paper as #{pid}. It closes itself after 72 hours.")
        return
    _show(ctx, d["high_risk"], r.high_risk_table(d))


@crypto_group.command("wallet")
@click.pass_context
def wallet_cmd(ctx: click.Context) -> None:
    """Live Hyperliquid account, read only: liquidation distance, stop coverage, funding."""
    from src.crypto_desk import render as r

    d = _scan(_desk())
    _show(ctx, d["wallet"], r.wallet_table(d))


@crypto_group.command("board")
@click.pass_context
def board_cmd(ctx: click.Context) -> None:
    """Walk-forward results for each playbook and the forward-sample counts."""
    from src.crypto_desk import render as r

    d = _scan(_desk())
    _show(ctx, {"scoreboard": d["scoreboard"], "shadow": d["shadow"]}, r.board_table(d))


def _finish_ticket(ctx: click.Context, desk: Any, ticket: Any, do_open: bool, reason: Optional[str]) -> None:
    from src.crypto_desk import render as r
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.paper_book import PaperBookError
    from src.crypto_desk.payload import ticket_payload

    payload = ticket_payload(ticket)
    if do_open:
        try:
            payload["position_id"] = desk.open_paper(ticket.ticket_id, override_reason=reason)
        except (DeskError, PaperBookError) as exc:
            if not _use_json(ctx):
                _console(ctx).print(r.ticket_panel(payload))
            _fail(str(exc))
    _show(ctx, payload, r.ticket_panel(payload))
    if do_open and not _use_json(ctx):
        click.echo(f"✓ Opened on paper as #{payload['position_id']}.")


@crypto_group.command("stage")
@click.argument("coin")
@click.option("--playbook", type=click.Choice(sorted(_PLAYBOOKS)), default="momentum", show_default=True)
@click.option("--side", type=click.Choice(["long", "short"]), default=None)
@click.option("--risk", type=float, default=None, help="Risk per trade in percent of equity.")
@click.option("--leverage", type=float, default=None)
@click.option("--taker", is_flag=True, help="Cross the spread instead of resting.")
@click.option("--open", "do_open", is_flag=True, help="Open the ticket in the paper book.")
@click.option("--reason", default=None, help="Required with --open when a gate is tripped; stored with the trade.")
@click.pass_context
def stage_cmd(
    ctx: click.Context, coin: str, playbook: str, side: Optional[str], risk: Optional[float], leverage: Optional[float],
    taker: bool, do_open: bool, reason: Optional[str],
) -> None:
    """Build an order ticket for a current signal, e.g. `opt crypto stage SOL --playbook squeeze`."""
    from src.crypto_desk.live import DeskError

    desk = _desk()
    _scan(desk)
    pid = _PLAYBOOKS[playbook]
    try:
        ticket = desk.stage(pid, coin, side=side, risk_pct=risk, leverage=leverage, order_mode="taker" if taker else None)
    except DeskError as exc:
        _fail(str(exc))
    _finish_ticket(ctx, desk, ticket, do_open, reason)


@crypto_group.command("plan")
@click.argument("coin")
@click.argument("side", type=click.Choice(["long", "short"]))
@click.option("--stop", "stop_px", type=float, required=True, help="Stop price.")
@click.option("--target", "target_px", type=float, default=None)
@click.option("--hold", "hold_hours", type=float, default=72.0, show_default=True, help="Clock exit in hours.")
@click.option("--risk", type=float, default=None)
@click.option("--leverage", type=float, default=None)
@click.option("--taker", is_flag=True)
@click.option("--open", "do_open", is_flag=True)
@click.option("--reason", default=None)
@click.pass_context
def plan_cmd(
    ctx: click.Context, coin: str, side: str, stop_px: float, target_px: Optional[float], hold_hours: float,
    risk: Optional[float], leverage: Optional[float], taker: bool, do_open: bool, reason: Optional[str],
) -> None:
    """Size and gate your own idea, e.g. `opt crypto plan BTC long --stop 58000`."""
    from src.crypto_desk.live import DeskError

    desk = _desk()
    _scan(desk)
    try:
        ticket = desk.stage_manual(
            coin, side, stop_px=stop_px, target_px=target_px, hold_hours=hold_hours, risk_pct=risk, leverage=leverage,
            order_mode="taker" if taker else None,
        )
    except DeskError as exc:
        _fail(str(exc))
    _finish_ticket(ctx, desk, ticket, do_open, reason)


@crypto_group.command("close")
@click.argument("position_id", type=int)
@click.option("--tag", default=None, help="Why it ended.")
@click.option("--note", default="")
@click.pass_context
def close_cmd(ctx: click.Context, position_id: int, tag: Optional[str], note: str) -> None:
    """Close a paper position at the live book, or cancel it if it has not filled."""
    from src.crypto_desk.live import DeskError
    from src.crypto_desk.paper_book import PaperBookError
    from src.crypto_desk.payload import clean
    from src.crypto_desk.render import susd

    desk = _desk()
    _scan(desk)
    try:
        out = desk.close_paper(position_id, tag=tag, note=note)
    except (DeskError, PaperBookError) as exc:
        _fail(str(exc))
    if _use_json(ctx):
        click.echo(json.dumps(clean(out), indent=2))
    else:
        click.echo(f"✓ #{position_id} {out['status']}. Result {susd(out['realized_pnl_usd'])}.")


@crypto_group.command("tag")
@click.argument("position_id", type=int)
@click.argument("tag")
@click.option("--note", default="")
def tag_cmd(position_id: int, tag: str, note: str) -> None:
    """Record why a closed paper trade ended."""
    from src.crypto_desk import paper_book as pb

    try:
        pb.tag_position(position_id, tag, note)
    except pb.PaperBookError as exc:
        _fail(str(exc))
    click.echo(f"✓ Tagged #{position_id} {tag}.")


@crypto_group.command("export")
@click.argument("path", type=click.Path(dir_okay=False))
def export_cmd(path: str) -> None:
    """Write closed paper trades to a tax-style CSV."""
    from src.crypto_desk import paper_book as pb

    click.echo(f"✓ Wrote {pb.export_tax_csv(path)} closed trades to {path}.")


@crypto_group.command("profile")
@click.option("--bankroll", "bankroll_usd", type=float, default=None)
@click.option("--risk", "risk_per_trade_pct", type=float, default=None, help="Risk per trade, percent.")
@click.option("--heat", "max_portfolio_heat_pct", type=float, default=None, help="Heat budget, percent.")
@click.option("--daily-loss", "daily_loss_limit_pct", type=float, default=None)
@click.option("--max-leverage", "max_leverage_cap", type=float, default=None)
@click.option("--fee-tier", "hl_fee_tier", type=int, default=None)
@click.option("--min-volume", "min_24h_volume_usd", type=float, default=None)
@click.option("--min-oi", "min_oi_usd", type=float, default=None)
@click.option("--wallet", "hl_wallet_address", default=None, help="Public Hyperliquid 0x address ('' clears it).")
@click.option("--solana", "solana_wallet_address", default=None, help="Public Solana address ('' clears it).")
@click.pass_context
def profile_cmd(ctx: click.Context, **changes: Any) -> None:
    """Show or change crypto risk settings. Public addresses only; private keys are refused."""
    from src.crypto_desk.profile import load_crypto_profile, save_crypto_profile

    prof = load_crypto_profile()
    given = {k: v for k, v in changes.items() if v is not None}
    for k, v in given.items():
        setattr(prof, k, (v or None) if k.endswith("_address") else v)
    if given:
        try:
            save_crypto_profile(prof)
        except ValueError as exc:
            _fail(str(exc))
    click.echo(json.dumps(prof.to_dict(), indent=2))


@crypto_group.command("validate")
@click.option("--backfill/--no-backfill", default=True, show_default=True, help="Download missing history first (resumable).")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator and store the scoreboard.")
@click.pass_context
def validate_cmd(ctx: click.Context, backfill: bool, do_run: bool) -> None:
    """Download study inputs and, with --run, compute the registered walk-forward results."""
    from src.crypto_desk import study
    from src.crypto_desk.hyperliquid import HyperliquidClient

    client = HyperliquidClient(max_retries=4)
    assets, _ = client.get_meta_and_asset_ctxs(include_delisted=True)
    if backfill:
        study.backfill(client, list(assets), now_ms=int(time.time() * 1000), progress=lambda m: click.echo(f"· {m}", err=True))
    if not do_run:
        click.echo("History is ready. Add --run to compute the registered results.")
        return
    reports = study.run_study(
        list(assets),
        hl_spot_coins=study.price_matched_spot_coins(assets, client.get_spot_meta_and_asset_ctxs()),
        delisted={c for c, a in assets.items() if a.is_delisted},
    )
    rows = [
        {"playbook": pid, "status": rep.status, "blocks": f"{rep.oos_passing_maker}/{rep.oos_windows}",
         "sharpe": rep.net_sharpe_maker, "t": rep.net_tstat_maker, "maker_bps": rep.avg_net_bps_maker,
         "taker_bps": rep.avg_net_bps_taker, "trades": rep.total_trades, "notes": rep.notes}
        for pid, rep in reports.items()
    ]
    if _use_json(ctx):
        click.echo(json.dumps(rows, indent=2))
        return
    for row in rows:
        click.echo(f"{row['playbook']:22} {row['status']:12} {row['blocks']:>6} blocks  Sharpe {row['sharpe']:+.2f}  "
                   f"t {row['t']:+.2f}  {row['maker_bps']:+.0f}/{row['taker_bps']:+.0f} bps  {row['trades']} trades")


@crypto_group.command("validate-ideas")
@click.option("--download/--no-download", default=True, show_default=True, help="Fetch missing archive files first (resumable).")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator once and write its report.")
def validate_ideas_cmd(download: bool, do_run: bool) -> None:
    """Download the 2020 to 2024-05 archive and, with --run, read the four registered long/short rules."""
    from pathlib import Path

    from src.crypto_desk import archive, idea_study
    from src.paths import repo_path

    if download:
        say = lambda m: click.echo(f"· {m}", err=True)  # noqa: E731
        stored, failed = archive.download(archive.build_jobs(progress=say), progress=say)
        if not failed:
            stored, failed = archive.download(archive.gap_jobs(), progress=say)
        click.echo(f"{stored} files stored, {failed} failed.")
        if failed:
            _fail("Some files failed; run the same command again.")
    if not do_run:
        click.echo("Add --run to compute the registered results.")
        return
    results = idea_study.run_all(idea_study.load_coins())
    out = Path(repo_path(f"reports/crypto_ideas_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for rule, v in results.items():
        d = v["discovery"]
        click.echo(f"{rule:18} {v['verdict']:12} t {d['t']:+.2f}  Sharpe {d['sharpe']:+.2f}  "
                   f"{d['avg_net_bps'] or 0:+.0f} bps  {d['trades']} trades  drawdown {d['drawdown'] * 100:.0f}%")
    click.echo(f"Report: {out}")


@crypto_group.command("validate-call")
@click.option("--coin", type=click.Choice(["BTC", "ETH"]), default="BTC")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
def validate_call_cmd(coin: str, do_run: bool) -> None:
    """Coin-call timing test on Bitcoin 2014 to 2019 or ETH 2016 to 2019: audit the dates, or with --run read it once."""
    from pathlib import Path

    from src.crypto_desk import btc_trend_study as study
    from src.paths import repo_path

    stem = f"crypto_{coin.lower()}_trend"
    if do_run and list(Path(repo_path("reports")).glob(f"{stem}_*.json")):
        _fail(f"The registered run has already been made. Its result is in docs/RESULT_CRYPTO_{coin}_TREND_20261130.md.")
    df = study.download() if coin == "BTC" else study.download_eth()
    days = (study.END - (study.WARM_UP if coin == "BTC" else study.ETH_START)) // study.DAY_MS + 1
    click.echo(f"{len(df)} of {days} registered days have trading.")
    if not do_run:
        return
    out = study.evaluate(df, study.FIRST if coin == "BTC" else study.ETH_FIRST)
    path = Path(repo_path(f"reports/{stem}_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    click.echo(json.dumps(out, indent=2))
    click.echo(f"Report: {path}")


@crypto_group.command("validate-levels")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
@click.option("--db", "db_path", default=None, help="Binance archive (default data/crypto_archive.db).")
def validate_levels_cmd(do_run: bool, db_path: Optional[str]) -> None:
    """Key highs and lows, draws and pullbacks on unread 2023-06..2024-04 Binance perps: count, or with --run read once."""
    from pathlib import Path

    from src.crypto_desk import idea_study
    from src.crypto_desk import levels_study as study
    from src.crypto_desk.archive import DB_PATH, _EXCLUDED
    from src.paths import repo_path

    if do_run and list(Path(repo_path("reports")).glob("crypto_levels_*.json")):
        _fail("The registered run has already been made. Its result is in docs/RESULT_CRYPTO_LEVELS_20261208.md.")
    db = db_path or str(repo_path(DB_PATH))
    if not Path(db).exists():
        _fail(f"No Binance archive at {db}.")
    panels = study.panels_from(idea_study.load_coins(db_path=db), excluded=_EXCLUDED)
    click.echo(json.dumps(study.coverage(panels), indent=2))
    if not do_run:
        return
    out = study.evaluate(panels, progress=lambda m: click.echo(m, err=True))
    path = Path(repo_path(f"reports/crypto_levels_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    shown = {k: v for k, v in out.items() if k != "h2"} | {"h2": {k: v for k, v in out["h2"].items() if k != "trades"}}
    click.echo(json.dumps(shown, indent=2, default=float))
    click.echo(f"Report: {path}")


@crypto_group.command("validate-session-odds")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
@click.option("--data-dir", default=None, help="Intraday history (default $CRYPTO_INTRADAY_DIR or data/crypto_intraday).")
def validate_session_odds_cmd(do_run: bool, data_dir: Optional[str]) -> None:
    """Session odds (4h to 7 days) calibration on Binance hourly history: count, or with --run read once."""
    from pathlib import Path

    from src.crypto_desk import binance_intraday as bi
    from src.crypto_desk import session_odds_study as study
    from src.paths import repo_path

    if do_run and list(Path(repo_path("reports")).glob("crypto_session_odds_*.json")):
        _fail("The registered run has already been made. Its result is in docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md.")
    folder = Path(data_dir) if data_dir else bi.default_data_dir()
    olist = study.origins()
    lo, hi = min(olist) - study.FIT_DAYS * study.DAY - study.HOUR, max(olist) + 169 * study.HOUR
    hourly: Dict[str, Any] = {}
    counts: Dict[str, Any] = {}
    for coin in bi.COINS:
        h = bi.to_hourly(bi.load_klines(coin, lo, hi, folder))
        sealed = (h["open_time_ms"] >= study.SEALED[0]) & (h["open_time_ms"] < study.SEALED[1])
        h = h[~sealed].reset_index(drop=True)                 # the sealed window is never even loaded
        hourly[coin] = h
        counts[coin] = {"hourly_bars": int(len(h))}
    click.echo(json.dumps({"registered_origins": len(olist), "coins": counts}, indent=2))
    if not do_run:
        return
    out = study.evaluate(hourly, progress=lambda m: click.echo(m, err=True))
    path = Path(repo_path(f"reports/crypto_session_odds_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    click.echo(json.dumps({"reading": out["reading"], "primary": out["primary"]}, indent=2))
    click.echo(f"Report: {path}")


@crypto_group.command("validate-intraday-levels")
@click.option("--phase", type=click.Choice(["discovery", "holdout"]), required=True)
@click.option("--run", "do_run", is_flag=True, help="Run the phase once; a second run is refused.")
@click.option("--data-dir", default=None, help="Intraday history (default $CRYPTO_INTRADAY_DIR or data/crypto_intraday).")
def validate_intraday_levels_cmd(phase: str, do_run: bool, data_dir: Optional[str]) -> None:
    """Intraday lines, sweeps and cascades on Binance 15m history: count, or with --run read one phase once."""
    from pathlib import Path

    from src.crypto_desk import binance_intraday as bi
    from src.crypto_desk import intraday_levels_study as study
    from src.paths import repo_path

    reports = Path(repo_path("reports"))
    stem = f"crypto_intraday_levels_{phase}_"
    if do_run and list(reports.glob(f"{stem}*.json")):
        _fail(f"The registered {phase} run has already been made. Its result is in "
              "docs/RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md.")
    carried: Optional[Dict[str, int]] = None
    if phase == "holdout" and do_run:
        disc = sorted(reports.glob("crypto_intraday_levels_discovery_*.json"))
        if not disc:
            _fail("Run the discovery phase first; the holdout reads only what discovery carried.")
        carried = {str(k): int(v) for k, v in json.loads(disc[-1].read_text(encoding="utf-8"))["carried"].items()}
        prereg = Path(repo_path("docs/PREREG_CRYPTO_INTRADAY_LEVELS_20261210.md"))
        text = prereg.read_text(encoding="utf-8") if prereg.exists() else ""
        note = text.split("## Pre-holdout note", 1)[1] if "## Pre-holdout note" in text else ""
        if not note or any(f"`{name}`" not in note for name in carried):
            _fail("Commit the pre-holdout note (listing every carried candidate in backticks) in the prereg first.")
    ph = study.PHASES[phase]
    folder = Path(data_dir) if data_dir else bi.default_data_dir()
    counts: Dict[str, Any] = {}
    frames: Dict[str, Any] = {}
    for coin in bi.COINS:
        k = bi.load_klines(coin, ph.load_from, ph.end, folder)
        m = bi.load_metrics(coin, ph.load_from, ph.end, folder)
        counts[coin] = {"bars": int(len(k)), "metrics_rows": int(len(m))}
        frames[coin] = (k, m)
    click.echo(json.dumps({"phase": phase, "coins": counts}, indent=2))
    if not do_run:
        return
    results = {}
    for coin, (k, m) in frames.items():
        click.echo(f"{coin}: running", err=True)
        results[coin] = study.run_coin(coin, k, m, ph, progress=lambda msg: click.echo(msg, err=True))
    out = study.evaluate(results, phase=ph, carried=carried)
    path = reports / f"{stem}{time.strftime('%Y%m%dT%H%M%S')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    shown = {k: v for k, v in out.items() if k not in ("trades",)}
    click.echo(json.dumps(shown, indent=2, default=float))
    click.echo(f"Report: {path}")


@crypto_group.command("validate-odds")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
def validate_odds_cmd(do_run: bool) -> None:
    """Odds calibration check on 2020 to 2026 weeks: download and audit the dates, or with --run read it once."""
    from pathlib import Path

    import pandas as pd

    from src.crypto_desk import odds_study as study
    from src.paths import repo_path

    if do_run and list(Path(repo_path("reports")).glob("crypto_odds_calibration_*.json")):
        _fail("The registered run has already been made. Its result is in docs/RESULT_CRYPTO_ODDS_CALIBRATION_20261204.md.")
    folder = Path(repo_path("data/odds_study"))
    folder.mkdir(parents=True, exist_ok=True)
    saved = sorted(folder.glob("cutoff_*.txt"))
    if saved:
        cutoff = int(saved[-1].read_text(encoding="utf-8").strip())
    else:
        cutoff = int(time.time() * 1000) // study.DAY_MS * study.DAY_MS     # today's UTC bar is unfinished
    data: Dict[str, Any] = {}
    dvol: Dict[str, Any] = {}
    for coin, pair in study.PAIRS.items():
        path = folder / f"{pair}_daily.csv"
        if path.exists():
            data[coin] = pd.read_csv(path)
        else:
            data[coin] = study.download_daily(pair, study.DATA_START[coin], cutoff)
            data[coin].to_csv(path, index=False)
    for coin in study.PRIMARY:
        path = folder / f"dvol_{coin.lower()}.csv"
        if path.exists():
            dvol[coin] = pd.read_csv(path)
        else:
            dvol[coin] = study.download_dvol(coin, study.DVOL_START, cutoff)
            dvol[coin].to_csv(path, index=False)
    if not saved:
        (folder / f"cutoff_{study._date(cutoff)}.txt").write_text(str(cutoff), encoding="utf-8")
    click.echo(f"Data through {study._date(cutoff - study.DAY_MS)} (cutoff {study._date(cutoff)}), saved in {folder}.")
    for coin, df in data.items():
        days = (pd.to_numeric(df["open_time_ms"]) // study.DAY_MS).astype(int)
        span = int(days.max() - days.min() + 1) if len(days) else 0
        o = study.origins(df, cutoff_ms=cutoff)
        click.echo(f"{coin}: {len(df)} of {span} days have trading from {study._date(int(days.min()) * study.DAY_MS)}; "
                   f"origins {len(o['evaluated'])} evaluable, {len(o['holdout'])} held out, {len(o['missing_bar'])} with a missing bar.")
    for coin, df in dvol.items():
        click.echo(f"DVOL {coin}: {len(df)} days from {study._date(int(df['open_time_ms'].min())) if len(df) else '-'}.")
    if not do_run:
        return
    out = study.evaluate(data, cutoff_ms=cutoff, dvol=dvol)
    path = Path(repo_path(f"reports/crypto_odds_calibration_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    click.echo(json.dumps(out, indent=2))
    click.echo(f"Report: {path}")


@crypto_group.command("validate-stock-carry")
@click.option("--download", is_flag=True, help="Fetch the registered data first. Finished files are kept, so it can resume.")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
def validate_stock_carry_cmd(download: bool, do_run: bool) -> None:
    """Stock-perp carry test on 2026: audit coverage, or with --run read it once."""
    from pathlib import Path

    from src.crypto_desk import stock_carry_data as data
    from src.crypto_desk import stock_carry_study as study
    from src.paths import repo_path

    if do_run and list(Path(repo_path("reports")).glob("stock_perp_carry_*.json")):
        _fail("The registered run has already been made. Its result is in docs/RESULT_STOCK_PERP_CARRY_20261130.md.")
    if download:
        data.download(lambda m: click.echo(f"· {m}", err=True))
    for line in data.audit():
        click.echo(line)
    if not do_run:
        return
    out = study.evaluate(*data.load())
    path = Path(repo_path(f"reports/stock_perp_carry_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    click.echo(json.dumps(out, indent=2))
    click.echo(f"Report: {path}")


@crypto_group.command("validate-micro")
@click.option("--download", is_flag=True, help="Fetch the registered data first. Finished files are kept, so it can resume.")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
def validate_micro_cmd(download: bool, do_run: bool) -> None:
    """OI-compression squeeze and persistent carry on Hyperliquid 2023-08 to 2024-06: audit coverage, or --run to read it once."""
    from pathlib import Path

    from src.crypto_desk import micro_study as study
    from src.paths import repo_path

    result = "docs/RESULT_CRYPTO_MICROSTRUCTURE_SCANNER.md"
    if do_run and (Path(repo_path(result)).exists() or list(Path(repo_path("reports")).glob("crypto_micro_*.json"))):
        _fail(f"The registered run has already been made. Its result is in {result}.")
    if download:
        study.download(lambda m: click.echo(f"· {m}", err=True))
    coins, btc = study.load()
    for line in study.audit(coins, btc):
        click.echo(line)
    if not do_run:
        return
    out = study.evaluate(coins, btc)
    path = Path(repo_path(f"reports/crypto_micro_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    click.echo(json.dumps(out, indent=2))
    click.echo(f"Report: {path}")


@crypto_group.command("tui")
@click.option("--tab", type=click.Choice(["desk", "signals", "carry", "book", "lab"]), default="desk")
def tui_cmd(tab: str) -> None:
    """Open the dedicated crypto terminal app."""
    try:
        from src.crypto_desk.tui import run_crypto_tui
    except ImportError as exc:
        _fail(f"Textual is not installed ({exc}). Use `opt crypto scan` or `opt web`.")
    run_crypto_tui(tab)


__all__ = ["crypto_group"]
