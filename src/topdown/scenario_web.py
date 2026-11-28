"""The guided paper comparison and its Book view."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

from src.breakout.refresh import completed_session
from src.data_quality import is_trading_day
from src.paths import repo_path

from .expiry_replay import ARCHIVE_DB, EQUITY_DB, ReplayMark, ReplayQuote, expiry_outcome, load_replay_quotes, replay_sessions
from .replay_examples import worked_example
from .scenario_review import (
    BOOK_DB, PaperOutcome, PaperScenario, load_paper_outcome, mark_reviewed, save_scenario, saved_scenarios, shared_stock,
)

DRAFT_KEY = "paper_scenario_draft"


def _money(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "Unavailable"
    sign = "−" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}${abs(value):,.2f}"


def _quote_context(
    source: str | None, quote_at: str | None, snapshot_at: str | None, day: str, *, fetched_at: str | None = None,
) -> str:
    if quote_at:
        stamp = f"quote {quote_at}"
    elif fetched_at:
        stamp = f"fetched {fetched_at} · quote time unavailable"
    elif snapshot_at:
        stamp = f"provider timestamp {snapshot_at} · quote time unavailable"
    else:
        stamp = f"{day} · quote time unavailable"
    return f"{source or 'Source unavailable'} · {stamp}"


def _share_context(scenario: PaperScenario, day: str) -> str:
    if scenario.example_marks:
        previous = dt.datetime.fromisoformat(f"{day}T20:45:00+00:00") - dt.timedelta(minutes=1)
        return f"Alpaca minute bar · {previous:%Y-%m-%d %H:%M} UTC bar start"
    return f"{scenario.first.source or 'Source unavailable'} option archive · {day} · share quote time unavailable"


def _render_evidence(st: Any, *, worked: bool, sessions: int | None) -> None:
    if worked:
        try:
            report = json.loads(Path(repo_path("configs/scenario_replay_evaluation.json")).read_text(encoding="utf-8"))
            sample = report["matched"]["guided"]
            if sample["n"]:
                st.write("**Historical study · small sample**")
                st.write(f"Average **{sample['mean_pct']:+.2f}%** after modeled costs. "
                         f"{sample['losses_at_least_25_pct']} of {sample['n']} lost at least {report['large_loss_pct']:.0f}%.")
                st.caption(f"{sample['n']} matched results from {report['matched_cases']} SPY starting dates "
                           f"({report['first_quote_date']} to {report['last_quote_date']}). "
                           f"One-week exits, with {_money(report['option_fee_per_side'])} per side and the quoted gap.")
                missing = report["planned_contracts"] - sample["n"]
                st.caption(f"Worst result {sample['worst_pct']:+.2f}% · {missing} of {report['planned_contracts']} outcomes missing.")
                return
        except (OSError, ValueError, TypeError, KeyError):
            pass
    st.write("**No comparable study**")
    st.caption("This comparison replays one case. Average after-cost returns across comparable cases are unavailable.")
    if sessions is not None:
        st.caption(f"Quote dates in this archive for this ticker · {sessions}")


def _render_questions(st: Any, scenario: PaperScenario | None, *, sessions: int | None = None) -> None:
    loss, even, evidence = st.columns(3)
    loss.markdown("**How much could I lose?**")
    even.markdown("**What would have to happen to break even?**")
    evidence.markdown("**What did similar historical cases return after costs?**")
    _render_evidence(evidence, worked=bool(scenario and scenario.example_marks), sessions=sessions)
    if scenario is None:
        loss.caption("Choose two or three archived contracts to see the loss in dollars.")
        even.caption("Choose contracts to see the stock price needed at each expiration.")
        return
    entry = shared_stock([q.recorded_stock_price for q in scenario.quotes])
    for quote in scenario.quotes:
        risk = expiry_outcome(quote, quote.strike, scenario.option_fee)
        loss.write(f"{quote.expiration} · **{_money(risk.max_loss)}**")
        target = risk.break_even
        if target is None:
            label = "No attainable share price"
        else:
            label = f"{'At least' if quote.option_type == 'call' else 'At most'} ${target:,.4f}".rstrip("0").rstrip(".")
            if entry is not None:
                label += f" ({target / entry - 1:+.2%} from the quote date)"
        even.write(f"{quote.expiration} · **{label}**")
    loss.caption("One contract per row. If it expires worthless, you lose the full amount paid at the ask, including the entry fee.")
    loss.caption("The shares comparison puts the same starting dollars into the stock. Those dollars are also at risk.")
    even.caption("These prices apply at expiration. For an earlier sale, the option’s own selling price determines the result.")
    with st.expander("How to read the three answers"):
        st.write(
            "The dollar loss assumes one option covers 100 shares. A call benefits from a higher stock price at "
            "expiration. A put benefits from a lower one. The break-even price covers the option’s purchase "
            "price and entry fee. Paying to sell early adds a second fee. One worked example is a sample of one."
        )


def _archived_selection(
    st: Any, ticker: str, draft: dict[str, Any], *, chain_db: str,
) -> tuple[tuple[ReplayQuote, ...], str, int | None]:
    symbol = st.text_input("Stock or ETF ticker", value=ticker, key="scenario-symbol").strip().upper()
    if symbol != draft.get("ticker"):
        for field in ("comparison", "quote_day", "strike", "expirations"):
            draft.pop(field, None)
    draft["ticker"] = symbol
    if not symbol:
        return (), "", None
    try:
        sessions = replay_sessions(symbol, chain_db=chain_db)
    except sqlite3.Error:
        st.info("The option archive is unavailable. The worked example has its own saved quotes.")
        return (), "", None
    if not sessions:
        st.info(f"No archived option quotes for {symbol}.")
        return (), "", 0
    latest = dt.date.fromisoformat(sessions[0])
    completed = completed_session()
    st.caption(f"{symbol} · Latest archived quotes {latest} · Latest completed exchange session {completed or 'unavailable'}")
    default_day = latest if len(sessions) > 1 else latest + dt.timedelta(days=1)
    if len(sessions) == 1 and completed and completed > sessions[0]:
        default_day = dt.date.fromisoformat(completed)
    while not is_trading_day(default_day):
        default_day += dt.timedelta(days=1)
    day = st.date_input(
        "Date to compare results", value=draft.get("comparison") or default_day, key=f"scenario-comparison-{symbol}",
        help="Pick one date for every option and the shares comparison. A date with no capture will show a gap.",
    ).isoformat()
    draft["comparison"] = dt.date.fromisoformat(day)
    if not is_trading_day(day):
        st.caption("US markets are closed on this date. Pick an open session for a chance of finding matching quotes.")
    elif day not in sessions and completed and day <= completed:
        st.info(f"No {symbol} quote capture for {day}. The replay can show the starting cost and break-even. "
                "The option result on this date will be unavailable.")
    earlier = [date for date in sessions if date < day]
    if not earlier:
        st.info(f"No archived quote date for {symbol} before {day}. Try a later date or open the worked example.")
        return (), day, len(sessions)
    quote_index = earlier.index(draft["quote_day"]) if draft.get("quote_day") in earlier else 0
    quote_day = st.selectbox("Starting quote date", earlier, index=quote_index, key=f"scenario-quote-{symbol}")
    draft["quote_day"] = quote_day
    kinds = ("Call · price up", "Put · price down")
    kind = st.radio("Which move do you want to explore?", kinds, index=draft.get("kind", 0), horizontal=True)
    draft["kind"] = kinds.index(kind)
    try:
        quotes = load_replay_quotes(symbol, quote_day, "call" if kind == kinds[0] else "put", chain_db=chain_db)
    except sqlite3.Error:
        st.info("The starting quotes could not be read for this date.")
        return (), day, len(sessions)
    groups: dict[tuple[str | None, float], dict[str, ReplayQuote]] = {}
    for quote in quotes:
        if quote.expiration > day:
            groups.setdefault((quote.source, quote.strike), {}).setdefault(quote.expiration, quote)
    pairs = {key: group for key, group in groups.items() if len(group) >= 2}
    if not pairs:
        st.info("Fewer than two comparable expirations have usable quotes and are still open on this date. "
                "Try an earlier comparison date, a different starting date, or the worked example.")
        return (), day, len(sessions)
    current = shared_stock([quote.recorded_stock_price for quote in quotes])
    choices = sorted(pairs, key=lambda key: (abs(key[1] - current) if current is not None else key[1], key[0] or ""))
    default = choices.index(draft["strike"]) if draft.get("strike") in choices else 0
    selected = st.selectbox(
        "Contract price level (strike) and quote source", choices, index=default,
        format_func=lambda key: f"{_money(key[1])} · {key[0] or 'Source unavailable'}",
        help="The strike is the stock price written into the contract. Using the same strike keeps the expirations comparable.",
        key=f"scenario-strike-{symbol}-{quote_day}-{kind}",
    )
    draft["strike"] = selected
    matching = pairs[selected]
    expirations = sorted(matching)
    saved = [date for date in draft.get("expirations", []) if date in matching]
    selected_dates = st.multiselect(
        "Expiration dates", expirations, default=saved or expirations[:2], max_selections=3,
        help="Pick two or three contracts. Each one ends on its own expiration date.",
        key=f"scenario-expirations-{symbol}-{quote_day}-{kind}-{selected}",
    )
    draft["expirations"] = selected_dates
    if len(selected_dates) < 2:
        st.info("Choose two or three expiration dates to compare.")
        return (), day, len(sessions)
    return tuple(matching[date] for date in sorted(selected_dates)), day, len(sessions)


def render_scenario_review(st: Any, *, ticker: str, chain_db: str = ARCHIVE_DB, book_db: str = BOOK_DB,
                           on_saved: Callable[[], None] | None = None) -> None:
    st.header("Review a scenario")
    st.caption("Explore how two or three options and the same starting dollars in shares would behave in a paper replay.")
    draft = st.session_state.setdefault(DRAFT_KEY, {"ticker": ticker})
    questions = st.container()
    modes = ("Search the archive", "Worked example")
    mode = st.radio("Choose a case", modes, index=draft.get("mode", 0), horizontal=True, key="scenario-source")
    draft["mode"] = modes.index(mode)
    sessions = None
    marks: tuple[ReplayMark, ...] = ()
    if mode == modes[1]:
        quotes, marks, day = worked_example()
        st.write(f"**Date to compare results** · {day}")
        st.caption(f"SPY · Starting quote date {quotes[0].snapshot_date} · Two calls at the same $688 strike. "
                   "Historical example · 1 case selected for teaching.")
    else:
        quotes, day, sessions = _archived_selection(st, draft.get("ticker") or ticker, draft, chain_db=chain_db)
        if not quotes or sessions is None or sessions < 2:
            def open_example() -> None:
                st.session_state["scenario-source"] = modes[1]

            st.button("Open worked example", on_click=open_example)

    with st.expander("Set paper costs"):
        option_fee = st.number_input(
            "Option fee per contract each time you buy or sell (USD)", min_value=0.0, max_value=100_000.0,
            value=draft.get("option_fee", 0.0), step=0.25, key="scenario-option-fee",
        )
        shares_fee = st.number_input(
            "Share fee each time you buy or sell (USD)", min_value=0.0, max_value=100_000.0,
            value=draft.get("shares_fee", 0.0), step=0.25, key="scenario-shares-fee",
        )
        st.caption("The option model buys at the higher quoted price (ask) and sells at the lower quoted price (bid). "
                   "The shares model uses fractional shares and the recorded share prices.")
    draft.update(option_fee=option_fee, shares_fee=shares_fee)
    scenario = PaperScenario(quotes, day, option_fee, shares_fee, marks) if quotes else None
    with questions:
        _render_questions(st, scenario, sessions=sessions)
    if scenario is None:
        return
    _render_inputs(st, scenario)

    def save() -> None:
        try:
            save_scenario(scenario, db_path=book_db)
        except (OSError, sqlite3.Error, ValueError):
            st.session_state["scenario-save-error"] = True
        else:
            if on_saved:
                on_saved()
            else:
                st.session_state["scenario-saved"] = True

    if st.session_state.pop("scenario-save-error", False):
        st.error("Book could not save this replay. Your current inputs are still on this page.")
    if st.session_state.pop("scenario-saved", False):
        st.success("Paper replay saved to Book.")
    st.button("Save paper replay", type="primary", on_click=save)


def _render_inputs(st: Any, scenario: PaperScenario) -> None:
    first = scenario.first
    st.markdown(f"**{first.symbol} · Quote date {first.snapshot_date} · Compare on {scenario.comparison_day}**")
    entry = shared_stock([q.recorded_stock_price for q in scenario.quotes])
    st.write(f"Recorded share price **{_money(entry)}**" if entry is not None else "**Share price unavailable**")
    st.caption(_share_context(scenario, first.snapshot_date))
    st.caption(f"Modeled fees each way · {_money(scenario.option_fee)} per option contract · "
               f"{_money(scenario.shares_fee_per_side)} for the shares comparison.")
    with st.expander("Archived quotes and modeled starting costs"):
        st.dataframe([{
            "Expires": q.expiration, "Recorded bid (per share)": _money(q.bid), "Recorded ask (per share)": _money(q.ask),
            "Gap per contract": _money(expiry_outcome(q, q.strike, scenario.option_fee).bid_ask_gap),
            "Modeled starting dollars": _money(scenario.starting_dollars(q)),
            "Source and time": _quote_context(q.source, q.quote_at, q.stored_timestamp, q.snapshot_date, fetched_at=q.fetched_at),
        } for q in scenario.quotes], width="stretch", hide_index=True)


def _render_outcome(st: Any, scenario: PaperScenario, outcome: PaperOutcome) -> None:
    st.subheader(f"{scenario.first.symbol} · What happened on {scenario.comparison_day}?")
    _render_inputs(st, scenario)
    if outcome.comparison_stock is not None:
        st.write(f"Recorded share price on the comparison date **{_money(outcome.comparison_stock)}**")
        st.caption(_share_context(scenario, scenario.comparison_day))
    else:
        st.write("**Share price unavailable on the comparison date**")
    shares_up = (outcome.entry_stock is not None and outcome.comparison_stock is not None
                 and outcome.comparison_stock > outcome.entry_stock)
    if shares_up:
        st.write(f"Shares rose from {_money(outcome.entry_stock)} to {_money(outcome.comparison_stock)}.")
    for quote, result in zip(scenario.quotes, outcome.results):
        option = result.option
        with st.container(border=True):
            days_left = (dt.date.fromisoformat(quote.expiration) - dt.date.fromisoformat(scenario.comparison_day)).days
            st.markdown(f"**Option expires {quote.expiration}** · {days_left} days left at comparison · "
                        f"Starting dollars {_money(scenario.starting_dollars(quote))}")
            left, middle, right = st.columns(3)
            left.metric("Option after costs", _money(option.net, signed=True) if option else "Unavailable")
            middle.metric("Same dollars in shares", _money(result.shares_net, signed=True))
            right.metric("Cash P&L", "$0.00")
            if option is None:
                st.caption(f"Option outcome unavailable · {result.mark.status}.")
            else:
                mark = result.mark
                st.caption(f"Recorded exit bid {_money(mark.bid)} per share · "
                           + _quote_context(quote.source, mark.quote_at, mark.snapshot_at, mark.day))
                if shares_up and quote.option_type == "call" and option.net < 0:
                    st.write(f"**Shares rose and this call still lost {_money(abs(option.net))}.**")
                movement = "fell" if option.midpoint_change < 0 else "rose" if option.midpoint_change > 0 else "stayed flat"
                amount = f" by {_money(abs(option.midpoint_change))}" if option.midpoint_change else ""
                st.write(f"The option’s quoted midpoint {movement}{amount} per contract from the starting date "
                         f"to the comparison date. Buying at the ask and selling at the bid cost "
                         f"**{_money(option.spread_cost)}** relative to those midpoints. Fees added **{_money(option.fees)}**.")
            if result.shares_net is None:
                reason = ("a share price is missing or inconsistent across the quotes"
                          if outcome.entry_stock is None or outcome.comparison_stock is None
                          else "starting dollars cannot cover the share entry fee")
                st.caption(f"Shares outcome unavailable because {reason}.")
    with st.expander("Paper result assumptions"):
        st.write("All results are gains or losses in USD. The option midpoint is halfway between the two quoted prices. "
                 "The simulated prices use those quotes as inputs. Shares use fractional shares and the saved fees, "
                 "with no dividend or additional spread adjustment. Uninvested dollars earn zero in this example.")


def render_paper_book(
    st: Any, *, chain_db: str = ARCHIVE_DB, equity_db: str = EQUITY_DB, book_db: str = BOOK_DB,
    just_saved: bool = False,
) -> None:
    st.subheader("Paper replays")
    if just_saved:
        st.caption("Original inputs saved in Book. Open a replay to see the result and any missing data.")
    try:
        saved = saved_scenarios(db_path=book_db)
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        st.info("The local paper replay book could not be read.")
        return
    if not saved:
        st.caption("Saved scenarios will appear here once you save a paper replay.")
        return
    completed = completed_session() or dt.date.today().isoformat()
    groups: dict[str, list[tuple[str, str]]] = {
        "Ready to review": [], "Waiting for comparison date": [], "Coverage gaps": [], "Reviewed": [],
    }
    outcomes = {}
    by_id = {item.id: item for item in saved}
    for item in saved:
        scenario = item.scenario
        if scenario.comparison_day > completed:
            group = "Waiting for comparison date"
        else:
            result = load_paper_outcome(scenario, chain_db=chain_db, equity_db=equity_db)
            outcomes[item.id] = result
            group = ("Reviewed" if item.reviewed else "Ready to review") if result.complete else "Coverage gaps"
        expirations = ", ".join(q.expiration for q in scenario.quotes)
        label = (f"{scenario.first.symbol} · {scenario.first.snapshot_date} → {scenario.comparison_day} "
                 f"· {scenario.first.option_type.title()} {_money(scenario.first.strike)} · {expirations} "
                 f"· {_money(scenario.option_fee)} option fee / {_money(scenario.shares_fee_per_side)} share fee each way")
        groups[group].append((item.id, label))
    for group, replays in groups.items():
        if not replays:
            continue
        st.markdown(f"**{group}**")
        for key, label in replays:
            left, right = st.columns([5, 1])
            left.write(label)
            if right.button("Open replay", key=f"open-paper-{key}"):
                st.session_state["open_paper_replay"] = key
    opened = st.session_state.get("open_paper_replay")
    if opened not in by_id:
        return
    item = by_id[opened]
    outcome = outcomes.get(opened)
    if outcome is None:
        _render_inputs(st, item.scenario)
        st.caption("Results will be available once the comparison date has passed and quotes are archived.")
    else:
        _render_outcome(st, item.scenario, outcome)
        if outcome.complete and not item.reviewed and st.button("Mark reviewed"):
            try:
                mark_reviewed(opened, db_path=book_db)
            except sqlite3.Error:
                st.info("Book could not update the review status.")
            else:
                st.rerun()
