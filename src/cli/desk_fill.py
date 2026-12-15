"""`opt desk log-fill` — log one real brokerage limit-order attempt into `data/fills.db` from the terminal.

The H4 ET timing bucket of the fill time and the ticker's 3M Chart Read stance are attached automatically, so a fill
logged in ten seconds still feeds the timing and adherence audits. Prints the O1 sprint counts, never a k value: the
O1 study (docs/PREREG_O1_FILL_K_20261125.md) is read only once 20 filled O1 orders exist.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import click

_OCC = re.compile(r"^[A-Z]{1,6}\d{6}[CP]\d{8}$")


def parse_legs(raw: str) -> List[Dict[str, Any]]:
    """`CONTRACT:RATIO,CONTRACT:RATIO` into legs; ratio +n for legs traded in the order's direction, -n otherwise."""
    legs: List[Dict[str, Any]] = []
    for part in [p.strip() for p in raw.split(",") if p.strip()]:
        contract, sep, ratio = part.partition(":")
        contract = contract.strip().upper()
        if not sep or not _OCC.match(contract):
            raise click.BadParameter(f"{part!r}: expected OCC_SYMBOL:RATIO, e.g. SPY261218P00550000:1")
        try:
            qty = int(ratio)
        except ValueError:
            raise click.BadParameter(f"{part!r}: the ratio must be a whole number such as 1 or -1") from None
        if qty == 0:
            raise click.BadParameter(f"{part!r}: a leg needs a non-zero ratio")
        legs.append({"contract": contract, "ratio": qty})
    return legs


@click.command("log-fill")
@click.option("--ticker", required=True, help="Underlying, e.g. SPY.")
@click.option("--structure", required=True, help="Structure label; start it with O1 for the O1 sample (e.g. 'O1 Bull Put 550/520').")
@click.option("--side", type=click.Choice(["BUY", "SELL"], case_sensitive=False), required=True)
@click.option("--bid", type=float, required=True, help="Combo bid when the order was posted.")
@click.option("--ask", type=float, required=True, help="Combo ask when the order was posted.")
@click.option("--limit", "limit_posted", type=float, required=True, help="Limit price posted.")
@click.option("--fill", "fill_price", type=float, default=None, help="Fill price (defaults to the limit when filled).")
@click.option("--filled/--aborted", default=True, help="Whether the order filled.")
@click.option("--wait", "wait_seconds", type=int, default=None, help="Seconds the order rested.")
@click.option("--broker", type=click.Choice(["ibkr", "wealthsimple"], case_sensitive=False), default="ibkr", show_default=True)
@click.option("--legs", default="", help="CONTRACT:RATIO,... so a live markout mid can be looked up later.")
@click.option("--thesis", default="", help="One-line pre-trade thesis.")
@click.option("--setup", default="", help="Setup tag, e.g. O1_BULL_PUT.")
@click.option("--stance", default="", help="Chart Read stance (looked up from local bars when left out).")
@click.option("--notes", default="")
@click.option("--ts", "ts_utc", default=None, help="Fill time in UTC ISO form (default: now).")
@click.option("--db", "db_path", default=None, help="Fills database (default data/fills.db).")
def log_fill_cmd(ticker: str, structure: str, side: str, bid: float, ask: float, limit_posted: float,
                 fill_price: Optional[float], filled: bool, wait_seconds: Optional[int], broker: str, legs: str,
                 thesis: str, setup: str, stance: str, notes: str, ts_utc: Optional[str], db_path: Optional[str]) -> None:
    """Log a real limit-order attempt with its timing bucket and Chart Read stance attached."""
    from src import execution_coach
    from src.fill_experiment import DEFAULT_FILLS_DB, log_real_fill
    from src.paths import repo_path

    parsed_legs = parse_legs(legs) if legs.strip() else []
    if ask < bid:
        raise click.BadParameter(f"ask ({ask}) is below bid ({bid})")
    interval = ""
    if stance.strip():
        stance = stance.strip()
    else:
        stance, interval = execution_coach.auto_chart_read_stance(ticker)
    path = db_path or repo_path(DEFAULT_FILLS_DB)
    fid = log_real_fill(
        broker=broker.lower(), ticker=ticker, structure=structure, side=side.upper(), bid=bid, ask=ask,
        limit_posted=limit_posted, filled=filled,
        fill_price=(fill_price if fill_price is not None else limit_posted) if filled else None,
        wait_seconds=wait_seconds, notes=notes, thesis_note=thesis, setup_tag=setup, legs=parsed_legs,
        chart_read_stance=stance, chart_read_interval=interval,
        timing_bucket=execution_coach.timing_bucket_for(ts_utc), ts_utc=ts_utc, db_path=path,
    )
    sprint = execution_coach.build_o1_sprint(fills_db=path)
    click.echo(f"Logged fill attempt #{fid} ({'FILLED' if filled else 'ABORTED'}) · "
               f"{execution_coach.timing_bucket_for(ts_utc)}" + (f" · Chart Read {stance}" if stance else ""))
    click.echo(f"O1 sprint {sprint['filled']}/{sprint['target']} filled · {sprint['pending_markouts']} pending markout(s)"
               + (" · add the mid 15+ minutes after the fill on /desk Tab 4" if filled else ""))
