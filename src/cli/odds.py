"""`opt odds` — how far and how fast a stock or ETF may move, never which way."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import click


def _fail(message: str) -> None:
    click.echo(f"✗ {message}", err=True)
    raise SystemExit(1)


@click.group("odds")
def odds_group() -> None:
    """Odds of how far and how fast stocks and ETFs move: ranges, stops, spreads, bad weeks. Never direction."""


def _vix_download() -> Dict[str, float]:
    import requests

    resp = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": "VIXCLS"}, timeout=60)
    resp.raise_for_status()
    out: Dict[str, float] = {}
    for line in resp.text.splitlines()[1:]:
        d, _, v = line.partition(",")
        try:
            out[d.strip()] = float(v)
        except ValueError:
            continue
    return out


@odds_group.command("validate")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
@click.option("--ohlcv-db", default=None, help="Path to equity_ohlcv.db (default: the repo's data folder).")
@click.option("--workers", type=int, default=4, show_default=True)
def validate_cmd(do_run: bool, ohlcv_db: Optional[str], workers: int) -> None:
    """Stock and ETF odds check: fetch SEC earnings dates and VIX, audit the dates, or with --run read it once."""
    from src.insider.edgar import cik_for
    from src.odds import earnings as er
    from src.odds import equity_model as em
    from src.odds import equity_study as study
    from src.paths import repo_path

    if do_run and list(Path(repo_path("reports")).glob("equity_odds_calibration_*.json")):
        _fail("The registered run has already been made. Its result is in docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md.")
    db = ohlcv_db or repo_path(em.DEFAULT_DB)
    folder = Path(repo_path("data/odds_study"))
    folder.mkdir(parents=True, exist_ok=True)
    uni_path = folder / "equity_universe_b.json"
    if uni_path.exists():
        uni_b = json.loads(uni_path.read_text(encoding="utf-8"))
    else:
        uni_b = study.select_universe_b(db, cik_for)
        uni_path.write_text(json.dumps(uni_b), encoding="utf-8")
    accepted = er.load_or_fetch(uni_b, str(folder / "edgar_202.json"))
    vix_path = folder / "vixcls.json"
    if vix_path.exists():
        vix = json.loads(vix_path.read_text(encoding="utf-8"))
    else:
        vix = _vix_download()
        vix_path.write_text(json.dumps(vix), encoding="utf-8")
    frames = {t: em.load_history(t, db) for t in (*study.ETFS, *uni_b)}
    click.echo(f"Universe B ({len(uni_b)}): {', '.join(uni_b)}")
    last = max(f["date"].iloc[-1] for f in frames.values() if len(f))
    click.echo(f"Stored sessions through {last}. VIX days: {len(vix)}.")
    for u, names in (("A", study.ETFS), ("B", uni_b)):
        n5 = sum(len(study.origins(frames[t]["date"].tolist(), study.STARTS[u], 5)) for t in names if t in frames)
        n21 = sum(len(study.origins(frames[t]["date"].tolist(), study.STARTS[u], 21)) for t in names if t in frames)
        click.echo(f"{u}: {len(names)} symbols, {n5} weekly and {n21} monthly origins before skips.")
    few = [t for t in uni_b if len(accepted.get(t, [])) < 8]
    click.echo(f"Earnings filings 2013+: median {sorted(len(accepted.get(t, [])) for t in uni_b)[len(uni_b) // 2]} "
               f"per stock; under 8 for: {', '.join(few) or 'none'}.")
    if not do_run:
        return
    t0 = time.time()
    out = study.evaluate(frames, uni_b, accepted, vix=vix, workers=workers)
    out["seconds"] = round(time.time() - t0)
    path = Path(repo_path(f"reports/equity_odds_calibration_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    click.echo(json.dumps(out["verdict"]))
    click.echo(f"Report: {path}")


def _echo_lines(title: str, lines: Any, tables: Any = ()) -> None:
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if callable(reconfigure) and "utf" not in str(getattr(sys.stdout, "encoding", None) or "utf-8").lower():
        reconfigure(encoding="utf-8")
    click.echo(click.style(title, bold=True))
    for ln in lines:
        click.echo(click.style(f"• {ln}", fg="red") if str(ln).startswith("Warning") else f"• {ln}")
    for head, rows in tables:
        click.echo("")
        click.echo(click.style(head, bold=True))
        for a, b in rows:
            click.echo(f"  {a:<28} {b}")


def _parse_strikes(raw: Optional[str]) -> Optional[tuple]:
    if not raw:
        return None
    try:
        a, b = (float(x) for x in raw.replace(",", "/").split("/"))
    except ValueError:
        _fail("Give strikes as SHORT/LONG, e.g. 650/630.")
    return a, b


@odds_group.command("stock")
@click.argument("ticker")
@click.option("--days", type=click.IntRange(1, 365), default=7, show_default=True, help="Calendar days ahead.")
@click.option("--expiry", default=None, help="An option expiry (YYYY-MM-DD) instead of --days.")
@click.option("--side", type=click.Choice(["long", "short"]), default=None, help="Your share trade's side.")
@click.option("--stop", "stop_px", type=float, default=None, help="Your stop price (needs --side).")
@click.option("--target", "target_px", type=float, default=None, help="Your target price.")
@click.option("--bull-put", default=None, help="Bull put spread strikes SHORT/LONG, e.g. 650/630.")
@click.option("--bear-call", default=None, help="Bear call spread strikes SHORT/LONG, e.g. 720/740.")
@click.option("--credit", type=float, default=None, help="Credit received per share for the spread.")
@click.option("--contracts", type=int, default=1, show_default=True)
@click.option("--budget", type=float, default=None, help="Risk budget in USD (default: your profile's).")
@click.option("--json", "as_json", is_flag=True, help="Print the full result as JSON.")
def stock_cmd(ticker: str, days: int, expiry: Optional[str], side: Optional[str], stop_px: Optional[float],
              target_px: Optional[float], bull_put: Optional[str], bear_call: Optional[str], credit: Optional[float],
              contracts: int, budget: Optional[float], as_json: bool) -> None:
    """How far and how fast a stock or ETF may move, and what it means for shares, a credit spread or a size.

    e.g. `opt odds stock SPY --expiry 2027-01-15 --bull-put 650/630 --credit 2.10`. Never forecasts direction.
    """
    import datetime as dt

    from src.odds.equity_odds import EquityOddsError
    from src.odds.service import stock_odds

    if stop_px is not None and side is None:
        _fail("Give --side with --stop.")
    spread = None
    if bull_put or bear_call:
        k = _parse_strikes(bull_put or bear_call)
        assert k is not None
        spread = {"kind": "bull_put" if bull_put else "bear_call", "short": k[0], "long": k[1], "credit": credit,
                  "contracts": contracts}
    try:
        exp = dt.date.fromisoformat(expiry) if expiry else None
    except ValueError:
        _fail("Give --expiry as YYYY-MM-DD.")
    try:
        o = stock_odds(ticker, horizon_days=days, expiry=exp, direction=side, stop_px=stop_px, target_px=target_px,
                       spread=spread, risk_budget_usd=budget)
    except EquityOddsError as exc:
        _fail(str(exc))
    if as_json:
        click.echo(json.dumps(o, indent=2, default=str))
        return
    ev = o["evidence"]
    tables = [("Where the price ends", [(lbl, f"${o['range'][k][0]:,.2f} to ${o['range'][k][1]:,.2f}")
                                       for k, lbl in (("50", "1 in 2"), ("80", "4 in 5"), ("95", "19 in 20"))])]
    if o.get("spread"):
        sp = o["spread"]
        tables.append(("Spread", [("Short strike touched", f"{sp['p_touch_short'] * 100:.0f}%"),
                                  ("Finishes past short strike", f"{sp['p_finish_past_short'] * 100:.0f}%"),
                                  ("Loses money (past breakeven)", "-" if sp["p_loss"] is None else f"{sp['p_loss'] * 100:.0f}%"),
                                  ("Maximum loss", f"{sp['p_max_loss'] * 100:.1f}%")]))
    _echo_lines(f"{o['ticker']} odds to {o['end_date']} ({o['sessions']} sessions) · ${o['price']:,.2f} · {ev['label']}",
                o["lines"], tables)
    click.echo("")
    click.echo(f"{o['price_note']} Paper only. Model and check: {ev['result_doc']}"
               + (f" · {o['earnings_problem']}" if o.get("earnings_problem") else ""))


@odds_group.command("weather")
def weather_cmd() -> None:
    """How wild the stock market and Bitcoin are right now, against four years, in a sentence each."""
    from src.odds.service import stock_weather

    try:
        w = stock_weather()
        click.echo(w["text"] + f" ({w['evidence']} odds; prices as of {w['asof']})")
    except Exception as exc:          # noqa: BLE001
        click.echo(f"Stock weather unavailable: {exc}", err=True)
    try:
        from src.crypto_desk.live import CryptoDesk
        from src.crypto_desk.odds import mood as _mood

        o = CryptoDesk().coin_odds("BTC")
        r = o["regime"]
        calm = r["calmer_than"]
        click.echo(f"BTC: a typical day moves about {r['vol_daily'] * 100:.1f}% (long-run average {r['vol_daily_usual'] * 100:.1f}%); "
                   f"{_mood(calm)}. ({o['evidence']['label']} odds)")
    except Exception as exc:          # noqa: BLE001
        click.echo(f"Bitcoin weather unavailable: {exc}", err=True)


@odds_group.command("book")
@click.option("--holding", "holdings", multiple=True, help="TICKER=USD, repeatable. Default: the holdings the desk knows.")
def book_cmd(holdings: Any) -> None:
    """The whole book's 1-in-20 bad week, with holdings moving together as they have. Descriptive."""
    from src.odds.equity_odds import EquityOddsError
    from src.odds.service import book_bad_week, default_holdings

    got: Dict[str, float] = {}
    for h in holdings:
        t, _, v = str(h).partition("=")
        try:
            got[t.strip().upper()] = float(v)
        except ValueError:
            _fail(f"Give holdings as TICKER=USD, not {h!r}.")
    if not got:
        got = default_holdings()
    if not got:
        _fail("No holdings found. Pass them with --holding SPY=5000 --holding QQQ=3000.")
    try:
        b = book_bad_week(got)
    except EquityOddsError as exc:
        _fail(str(exc))
    rows = [(t, f"${v:,.0f} held, own bad week ${b['own_bad_week_usd'][t]:,.0f}") for t, v in b["holdings"].items()]
    lines = [b["text"]]
    if b.get("stress_text"):
        lines.append(b["stress_text"])
    lines.append(b["check_note"])
    _echo_lines(f"Book bad week, ${b['total_usd']:,.0f} as of {b['asof']} · descriptive", lines, [("Holdings", rows)])


@odds_group.command("labels")
def labels_cmd() -> None:
    """Every probability the system shows, and whether it was checked against what happened."""
    from src.odds.labels import all_labels

    rows = all_labels()
    order = {"checked": 0, "descriptive": 1, "failed": 2, "unchecked": 3}
    for lab in sorted(rows, key=lambda r: (order.get(r["status"], 9), str(r["name"]))):
        colour = {"checked": "green", "failed": "red", "descriptive": "yellow"}.get(lab["status"])
        click.echo(click.style(f"[{lab['badge']}]", fg=colour, bold=True) + f" {lab['name']}  ({lab['where']})")
        click.echo(f"    {lab['text']}" + (f"  [{lab['doc']}]" if lab.get("doc") else ""))


__all__ = ["odds_group"]
