"""Ticker-first Today search, the guided paper comparison and its Book view."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any, Callable

from src.breakout.refresh import completed_session
from src.data_quality import is_trading_day
from src.paths import repo_path

from . import opra_replay
from .expiry_replay import ARCHIVE_DB, EQUITY_DB, ReplayMark, ReplayQuote, expiry_outcome, load_replay_quotes, replay_sessions
from .replay_examples import worked_example
from .scenario_review import (
    BOOK_DB, PaperOutcome, PaperScenario, audit_record, best_choice, choice_label, expectation_choices, headline,
    load_paper_outcome, mark_reviewed, option_labels, save_scenario, saved_scenarios, shared_stock,
    ticker_archive,
)

DRAFT_KEY = "paper_scenario_draft"
_KINDS = ("Call · price up", "Put · price down")
MODES = {"archive": "Daily archive", "opra": "Historical weekly quotes", "example": "Worked example"}
_STUDY_SYMBOLS = ("SPY", "QQQ", "IWM")


def _money(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "Unavailable"
    sign = "−" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}${abs(value):,.2f}"


def md_dollars(text: str) -> str:
    """Escape dollar signs so Streamlit markdown never reads two amounts as a LaTeX span."""
    return text.replace("$", "\\$")


def _price(value: float) -> str:
    """Dollars with two to four decimals: $510.20, $696.3725."""
    text = f"${value:,.4f}"
    return text[:-2] + text[-2:].rstrip("0")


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
    if scenario.example_marks or scenario.archive == "opra":
        previous = dt.datetime.fromisoformat(f"{day}T20:45:00+00:00") - dt.timedelta(minutes=1)
        return f"Alpaca minute bar · {previous:%Y-%m-%d %H:%M} UTC bar start"
    return f"{scenario.first.source or 'Source unavailable'} option archive · {day} · share quote time unavailable"


def draft_from_scenario(scenario: PaperScenario) -> dict[str, Any]:
    """Restore a saved replay's ticker, dates, contracts, costs and expectation into the Review form."""
    first = scenario.first
    return {
        "ticker": first.symbol,
        "mode": "example" if scenario.example_marks else "opra" if scenario.archive == "opra" else "archive",
        "comparison": dt.date.fromisoformat(scenario.comparison_day), "quote_day": first.snapshot_date,
        "kind": 0 if first.option_type == "call" else 1, "strike": (first.source, first.strike),
        "expirations": [q.expiration for q in scenario.quotes],
        "option_fee": scenario.option_fee, "shares_fee": scenario.shares_fee_per_side,
        "expectation": scenario.expectation,
    }


def best_mode(symbol: str, *, chain_db: str = ARCHIVE_DB, opra_db: str = opra_replay.REPLAY_DB) -> str:
    """Daily archive when it can compare dates; otherwise historical weekly quotes when they cover the ticker."""
    try:
        if not ticker_archive(symbol, chain_db=chain_db).thin:
            return "archive"
    except sqlite3.Error:
        pass
    return "opra" if opra_replay.summary(symbol, opra_db) is not None else "archive"


# ── Today ──────────────────────────────────────────────────────────────────────────────────────────


def render_today_search(
    st: Any, *, ticker: str, chain_db: str = ARCHIVE_DB, on_review: Callable[[str, str], None],
    on_example: Callable[[], None], now: dt.datetime | None = None, opra_db: str = opra_replay.REPLAY_DB,
) -> None:
    """Prominent ticker search that leads with what the archive can compare."""
    st.markdown("### Look up a stock or ETF")
    symbol = st.text_input(
        "Stock or ETF ticker", value=ticker, key="today-ticker", placeholder="e.g. SPY",
        help="Type a ticker to see which archived option quotes can be compared.",
    ).strip().upper()
    if not symbol:
        st.caption("Enter a ticker to see its archived quote dates.")
        return
    archive = None
    try:
        archive = ticker_archive(symbol, chain_db=chain_db, now=now)
    except sqlite3.Error:
        st.info("The option archive is unavailable on this computer. The worked example has its own saved quotes.")
    if archive is not None:
        latest, dates, gaps = st.columns(3)
        latest.metric("Latest archived quote date", archive.latest or "None")
        dates.metric("Comparison dates available", len(archive.comparison_dates))
        gaps.metric("Missing exchange sessions", len(archive.gaps))
        if archive.comparison_dates:
            st.caption("Comparison dates · " + ", ".join(archive.comparison_dates[-6:])
                       + (" and earlier" if len(archive.comparison_dates) > 6 else ""))
        if archive.gaps:
            shown = ", ".join(archive.gaps[-6:])
            st.caption(f"Gaps since {archive.sessions[0]} · no {symbol} capture on {shown}"
                       + (f" and {len(archive.gaps) - 6} earlier sessions" if len(archive.gaps) > 6 else ""))
        elif archive.sessions and archive.completed_session:
            st.caption(f"Every exchange session from {archive.sessions[0]} to {archive.completed_session} was captured.")
    history = opra_replay.summary(symbol, opra_db)
    if history is not None:
        st.caption(f"Historical weekly quotes · {history['dates']} dates from {history['first']} to {history['last']} "
                   f"at {opra_replay.CLOCK} ET, {history['with_stock_price']} with a matching stock price.")
    mode = "opra" if history is not None and (archive is None or archive.thin) else "archive"
    st.button(f"Review a scenario for {symbol}", type="primary", key="review-from-today",
              on_click=on_review, args=(symbol, mode),
              help="Opens the historical weekly quotes while the daily archive is thin." if mode == "opra" else None)
    if archive is None or archive.thin:
        count = len(archive.sessions) if archive is not None else 0
        if archive is not None:
            fallback = " Review opens the historical weekly quotes instead." if history is not None else ""
            st.info(f"{symbol} has {count} archived quote date{'s' if count != 1 else ''}. A comparison needs a "
                    f"starting date and a later date, so the daily archive is still thin for this ticker.{fallback}")
        st.button("Open the worked example", key="example-from-today", on_click=on_example,
                  help="A saved SPY case with quotes on both dates.")


# ── Review a scenario ──────────────────────────────────────────────────────────────────────────────


def _load_study(path: str) -> dict | None:
    try:
        return json.loads(Path(repo_path(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _render_evidence(st: Any, scenario: PaperScenario | None, *, sessions: int | None) -> None:
    st.markdown("**What did similar historical cases return after costs?**")
    shown = False
    if scenario is not None and scenario.example_marks:
        try:
            report = _load_study("configs/scenario_replay_evaluation.json") or {}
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
                shown = True
        except (TypeError, KeyError):
            pass
    if (scenario is not None and scenario.first.symbol in _STUDY_SYMBOLS and scenario.first.option_type == "call"
            and len(scenario.quotes) >= 2):
        study = _load_study("configs/later_expiry_study.json")
        try:
            summary = study["holds"]["primary_7d"]["summary"]  # type: ignore[index]
            diff, rets = summary["later_minus_earlier"], summary["returns"]
            low, high = diff["ci95"]
            st.write("**Earlier vs later expiration · preregistered study**")
            st.write(f"Over one-week holds, a ~90-day call minus a ~30-day call at similar delta returned "
                     f"**{diff['mean']:+.2%}** per dollar paid (95% interval {low:+.2%} to {high:+.2%}). "
                     f"In a typical bad week (10th percentile) the ~30-day call lost {abs(rets['earlier']['p10']):.0%} "
                     f"and the ~90-day call lost {abs(rets['later']['p10']):.0%}.")
            st.caption(f"{summary['matched_cases']} one-week cases in {', '.join(study['symbols'])} "  # type: ignore[index]
                       f"· ask-to-bid fills and $1 per side · {summary['planned'] - summary['matched_cases']} of "
                       f"{summary['planned']} outcomes missing · docs/RESULT_LATER_EXPIRY_20261128.md. "
                       "Your contracts may differ from the study's.")
            shown = True
        except (TypeError, KeyError, ValueError):
            pass
    if not shown:
        st.write("**No comparable study**")
        st.caption("This comparison replays one case. Average after-cost returns across comparable cases are unavailable.")
    if sessions is not None:
        st.caption(f"Quote dates in this archive for this ticker · {sessions}")


def _shares_break_even(scenario: PaperScenario, entry: float | None) -> float | None:
    start, fee = scenario.starting_dollars(scenario.first), scenario.shares_fee_per_side
    if entry is None or start <= fee:
        return None
    return entry * (start + fee) / (start - fee)


def _outcome_value(revealed: bool, net: float | None, start: float, hidden: str) -> str:
    if not revealed:
        return hidden
    if net is None:
        return "Unavailable"
    return f"{_money(net, signed=True)} ({net / start:+.1%})"


def render_cards(st: Any, scenario: PaperScenario, outcome: PaperOutcome | None, *, revealed: bool,
                 hidden: str = "Hidden until you save") -> None:
    """Shares, then each option in expiration order, one column each so narrow screens stack them in order."""
    entry = shared_stock([q.recorded_stock_price for q in scenario.quotes])
    labels = option_labels(scenario)
    day = scenario.comparison_day
    columns = st.columns(1 + len(scenario.quotes))
    start = scenario.starting_dollars(scenario.first)
    results = outcome.results if outcome is not None else ()
    with columns[0].container(border=True):
        st.markdown("**Shares**")
        st.caption(f"Same starting dollars as the {labels[f'option:{scenario.first.expiration}'].lower()}")
        st.metric("Starting dollars", _money(start))
        st.metric("Maximum loss", _money(start), help=f"Only if {scenario.first.symbol} falls to $0.")
        st.metric(f"After costs on {day}", _outcome_value(revealed, results[0].shares_net if results else None, start, hidden))
        st.metric("Break-even at expiry", "No expiry")
    ordered = sorted(zip(scenario.quotes, results or (None,) * len(scenario.quotes)), key=lambda pair: pair[0].expiration)
    for column, (quote, result) in zip(columns[1:], ordered):
        risk = expiry_outcome(quote, quote.strike, scenario.option_fee)
        cost = scenario.starting_dollars(quote)
        with column.container(border=True):
            st.markdown(f"**{labels[f'option:{quote.expiration}']}**")
            st.caption(f"{_money(quote.strike)} strike · expires {quote.expiration}")
            st.metric("Starting dollars", _money(cost))
            st.metric("Maximum loss", _money(risk.max_loss), help="If it expires worthless.")
            st.metric(f"After costs on {day}",
                      _outcome_value(revealed, result.option.net if result and result.option else None, cost, hidden))
            st.metric("Break-even at expiry", _price(risk.break_even) if risk.break_even is not None else "Not attainable")


def _render_break_even_text(st: Any, scenario: PaperScenario) -> None:
    entry = shared_stock([q.recorded_stock_price for q in scenario.quotes])
    symbol = scenario.first.symbol
    labels = option_labels(scenario)
    lines = []
    for quote in sorted(scenario.quotes, key=lambda q: q.expiration):
        risk = expiry_outcome(quote, quote.strike, scenario.option_fee)
        cost = _money(risk.max_loss)
        name = labels[f"option:{quote.expiration}"].lower()
        if risk.break_even is None:
            lines.append(f"- The {name} cannot recover its {cost} at expiry.")
            continue
        side, past = ("above", "at or below") if quote.option_type == "call" else ("below", "at or above")
        move = f", {risk.break_even / entry - 1:+.2%} from the quote-date price" if entry else ""
        lines.append(f"- The {name} makes money at expiry only if {symbol} closes {side} **{_price(risk.break_even)}** "
                     f"on {quote.expiration}{move}. Closing {past} {_money(quote.strike)} loses the whole {cost}.")
    shares_even = _shares_break_even(scenario, entry)
    if shares_even is not None:
        lines.append(f"- Shares have no expiry. Selling above {_money(shares_even)} covers the share fees.")
    st.markdown("**Break-even at expiry, in plain English**\n" + md_dollars("\n".join(lines)))
    st.caption("Before expiry, an option's own quoted price sets the result, so the comparison date can differ from these "
               "break-even prices. One option covers 100 shares.")


def _render_data_methods(st: Any, scenario: PaperScenario, outcome: PaperOutcome | None) -> None:
    first = scenario.first
    with st.expander("Data and methods"):
        st.markdown(f"**Starting quotes · {first.symbol} · {first.snapshot_date}**")
        st.dataframe([{
            "Contract ID": q.contract, "Expires": q.expiration, "Strike": _money(q.strike),
            "Bid (per share)": _money(q.bid), "Ask (per share)": _money(q.ask),
            "Recorded stock price": _money(q.recorded_stock_price),
            "Source and time": _quote_context(q.source, q.quote_at, q.stored_timestamp, q.snapshot_date, fetched_at=q.fetched_at),
        } for q in scenario.quotes], width="stretch", hide_index=True)
        st.caption("Share price source · " + _share_context(scenario, first.snapshot_date))
        if outcome is not None:
            st.markdown(f"**Comparison-date quotes · {scenario.comparison_day}**")
            st.dataframe([{
                "Contract ID": q.contract, "Status": r.mark.status, "Bid (per share)": _money(r.mark.bid),
                "Ask (per share)": _money(r.mark.ask), "Recorded stock price": _money(r.mark.stock_price),
                "Source and time": _quote_context(q.source, r.mark.quote_at, r.mark.snapshot_at, r.mark.day),
            } for q, r in zip(scenario.quotes, outcome.results)], width="stretch", hide_index=True)
            st.caption("Share price source · " + _share_context(scenario, scenario.comparison_day))
        st.markdown("**Benchmark assumptions**")
        st.markdown(md_dollars(
            f"- Options buy at the recorded ask and sell at the recorded bid, with {_money(scenario.option_fee)} per contract each way.\n"
            f"- Shares put the earliest option's starting dollars into fractional shares at the recorded share prices, "
            f"with {_money(scenario.shares_fee_per_side)} each way. No dividends; idle cash earns zero.\n"
            "- Break-even at expiry is the strike plus (for calls) or minus (for puts) the starting dollars per share.\n"
            "- A missing or one-sided quote on the comparison date leaves that result unavailable; nothing is filled in."
        ))
        payload = json.dumps(audit_record(scenario, outcome), indent=2, allow_nan=False)
        st.download_button("Download audit export (JSON)", payload, mime="application/json",
                           file_name=f"paper-{first.symbol}-{first.snapshot_date}-{scenario.comparison_day}.json",
                           key=f"audit-{first.symbol}-{first.snapshot_date}-{scenario.comparison_day}-{outcome is not None}")


def _archived_selection(
    st: Any, ticker: str, draft: dict[str, Any], *, chain_db: str, weekly: bool = False,
) -> tuple[tuple[ReplayQuote, ...], str, int | None]:
    prefix = "scenario-w" if weekly else "scenario"
    symbol = st.text_input("Stock or ETF ticker", value=ticker, key="scenario-symbol").strip().upper()
    if symbol != draft.get("ticker"):
        for field in ("comparison", "quote_day", "strike", "expirations", "expectation"):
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
        if weekly:
            st.info(f"Historical weekly quotes cover {', '.join(opra_replay.SYMBOLS)}. Choose one of those, "
                    "or use the daily archive for other tickers.")
        else:
            st.info(f"No archived option quotes for {symbol}.")
        return (), "", 0
    if weekly:
        comparisons = sessions[:-1]
        if not comparisons:
            st.info(f"Only one weekly snapshot is available for {symbol}.")
            return (), "", len(sessions)
        saved_day = draft["comparison"].isoformat() if isinstance(draft.get("comparison"), dt.date) else None
        day = st.selectbox(
            "Date to compare results", comparisons, index=comparisons.index(saved_day) if saved_day in comparisons else 0,
            key=f"{prefix}-comparison-{symbol}",
            help=f"Weekly OPRA snapshots at {opra_replay.CLOCK} ET. The stock price is the minute bar ending then.",
        )
        draft["comparison"] = dt.date.fromisoformat(day)
        st.caption(f"{symbol} · Historical weekly quotes · {len(sessions)} recent dates · {opra_replay.SOURCE}")
        return _contract_selection(st, symbol, day, sessions, draft, chain_db=chain_db, prefix=prefix)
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
    return _contract_selection(st, symbol, day, sessions, draft, chain_db=chain_db, prefix=prefix)


def _contract_selection(
    st: Any, symbol: str, day: str, sessions: list[str], draft: dict[str, Any], *, chain_db: str, prefix: str,
) -> tuple[tuple[ReplayQuote, ...], str, int | None]:
    earlier = [date for date in sessions if date < day]
    if not earlier:
        st.info(f"No archived quote date for {symbol} before {day}. Try a later date or open the worked example.")
        return (), day, len(sessions)
    quote_index = earlier.index(draft["quote_day"]) if draft.get("quote_day") in earlier else 0
    quote_day = st.selectbox("Starting quote date", earlier, index=quote_index, key=f"{prefix}-quote-{symbol}")
    draft["quote_day"] = quote_day
    kind = st.radio("Which move do you want to explore?", _KINDS, index=draft.get("kind", 0), horizontal=True)
    draft["kind"] = _KINDS.index(kind)
    try:
        quotes = load_replay_quotes(symbol, quote_day, "call" if kind == _KINDS[0] else "put", chain_db=chain_db)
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
    saved_strike = tuple(draft["strike"]) if draft.get("strike") else None
    default = choices.index(saved_strike) if saved_strike in choices else 0
    selected = st.selectbox(
        "Contract price level (strike) and quote source", choices, index=default,
        format_func=lambda key: f"{_money(key[1])} · {key[0] or 'Source unavailable'}",
        help="The strike is the stock price written into the contract. Using the same strike keeps the expirations comparable.",
        key=f"{prefix}-strike-{symbol}-{quote_day}-{kind}",
    )
    draft["strike"] = selected
    matching = pairs[selected]
    expirations = sorted(matching)
    saved = [date for date in draft.get("expirations", []) if date in matching]
    selected_dates = st.multiselect(
        "Expiration dates", expirations, default=saved or expirations[:2], max_selections=3,
        help="Pick two or three contracts. Each one ends on its own expiration date.",
        key=f"{prefix}-expirations-{symbol}-{quote_day}-{kind}-{selected}",
    )
    draft["expirations"] = selected_dates
    if len(selected_dates) < 2:
        st.info("Choose two or three expiration dates to compare.")
        return (), day, len(sessions)
    return tuple(matching[date] for date in sorted(selected_dates)), day, len(sessions)


def render_scenario_review(st: Any, *, ticker: str, chain_db: str = ARCHIVE_DB, book_db: str = BOOK_DB,
                           on_saved: Callable[[str], None] | None = None,
                           opra_db: str = opra_replay.REPLAY_DB) -> None:
    st.header("Review a scenario")
    st.caption("Compare two or three options with the same starting dollars in shares, then save what you expect "
               "before the historical result is revealed.")
    draft = st.session_state.setdefault(DRAFT_KEY, {"ticker": ticker})
    keys = list(MODES)
    saved_mode = draft.get("mode") if draft.get("mode") in MODES else "archive"
    mode = st.radio("Choose a case", keys, index=keys.index(saved_mode), format_func=MODES.__getitem__,
                    horizontal=True, key="scenario-source",
                    help="The daily archive grows each evening. Historical weekly quotes cover SPY, QQQ and IWM.")
    draft["mode"] = mode
    sessions = None
    marks: tuple[ReplayMark, ...] = ()
    if mode == "example":
        quotes, marks, day = worked_example()
        st.write(f"**Date to compare results** · {day}")
        st.caption(f"SPY · Starting quote date {quotes[0].snapshot_date} · Two calls at the same $688 strike. "
                   "Historical example · 1 case selected for teaching.")
    else:
        weekly = mode == "opra"
        quotes, day, sessions = _archived_selection(st, draft.get("ticker") or ticker, draft,
                                                    chain_db=opra_db if weekly else chain_db, weekly=weekly)
        if not quotes or sessions is None or sessions < 2:
            def open_example() -> None:
                st.session_state["scenario-source"] = "example"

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
    if not quotes:
        st.caption("Choose two or three archived contracts to see starting dollars, maximum loss and break-even.")
        _render_evidence(st, None, sessions=sessions)
        return

    choices = expectation_choices(quotes)
    archive = "opra" if mode == "opra" else "daily"
    probe = PaperScenario(quotes, day, option_fee, shares_fee, marks, archive=archive)
    first = probe.first
    st.markdown(f"**{first.symbol} · Quote date {first.snapshot_date} · Compare on {day}**")
    entry = shared_stock([q.recorded_stock_price for q in quotes])
    st.write(f"Recorded share price **{_money(entry)}**" if entry is not None else "**Share price unavailable**")
    render_cards(st, probe, None, revealed=False)
    _render_break_even_text(st, probe)
    _render_evidence(st, probe, sessions=sessions)

    saved_choice = draft.get("expectation")
    expectation = st.radio(
        f"Before you see what happened: which do you expect to finish best after costs on {day}?",
        choices, index=choices.index(saved_choice) if saved_choice in choices else None,
        format_func=lambda key: choice_label(probe, key), key=f"scenario-expectation-{'-'.join(choices)}",
    )
    draft["expectation"] = expectation
    scenario = PaperScenario(quotes, day, option_fee, shares_fee, marks, expectation, archive)
    _render_data_methods(st, scenario, None)

    def save() -> None:
        try:
            key = save_scenario(scenario, db_path=book_db)
        except (OSError, sqlite3.Error, ValueError):
            st.session_state["scenario-save-error"] = True
        else:
            if on_saved:
                on_saved(key)
            else:
                st.session_state["scenario-saved"] = True

    if st.session_state.pop("scenario-save-error", False):
        st.error("Book could not save this replay. Your current inputs are still on this page.")
    if st.session_state.pop("scenario-saved", False):
        st.success("Expectation saved to Book. Open it there to see what happened.")
    st.button("Save my expectation and reveal", type="primary", on_click=save, disabled=expectation is None,
              help="Saves the contracts, dates, costs and your expectation to Book, then shows the historical result.")
    if expectation is None:
        st.caption("Pick an expectation (or “Not sure”) to save and reveal the result.")


# ── Replay and Book ────────────────────────────────────────────────────────────────────────────────


def render_replay(st: Any, scenario: PaperScenario, outcome: PaperOutcome) -> None:
    """Lead with one sentence, then the cards, then each option's cost breakdown."""
    st.subheader(f"{scenario.first.symbol} · What happened on {scenario.comparison_day}?")
    st.markdown(f"**{md_dollars(headline(scenario, outcome))}**")
    best = best_choice(scenario, outcome)
    if scenario.expectation is not None:
        expected = choice_label(scenario, scenario.expectation)
        if best is None:
            st.info(f"You expected: **{expected}**. Some results are unavailable, so the best choice cannot be confirmed.")
        elif scenario.expectation == best:
            st.success(f"You expected: **{expected}**. That finished best after costs.")
        else:
            st.info(f"You expected: **{expected}**. Best after costs: **{choice_label(scenario, best)}**.")
    render_cards(st, scenario, outcome, revealed=True)
    move = None
    if outcome.entry_stock is not None and outcome.comparison_stock is not None:
        move = outcome.comparison_stock - outcome.entry_stock
    labels = option_labels(scenario)
    for quote, result in sorted(zip(scenario.quotes, outcome.results), key=lambda pair: pair[0].expiration):
        option = result.option
        st.markdown(f"**{labels[f'option:{quote.expiration}']} ({quote.expiration})**")
        if option is None:
            st.caption(f"Option outcome unavailable · {result.mark.status} on {scenario.comparison_day}.")
            continue
        stock = (f"{_money(move, signed=True)} per share ({move / outcome.entry_stock:+.2%})"  # type: ignore[operator]
                 if move is not None else "Unavailable")
        verb = "fell" if option.midpoint_change < 0 else "rose" if option.midpoint_change > 0 else "stayed flat"
        st.markdown(md_dollars(
            f"- Stock move · {stock}\n"
            f"- Option's quoted price · midpoint {verb} {_money(abs(option.midpoint_change))} per contract\n"
            f"- Spread cost · {_money(option.spread_cost)} (buying at the ask and selling at the bid)\n"
            f"- Fees · {_money(option.fees)}\n"
            f"- **After costs · {_money(option.net, signed=True)}**"
        ))
        if move is not None and move > 0 and quote.option_type == "call" and option.net < 0:
            st.markdown(md_dollars(f"**Shares rose and this call still lost {_money(abs(option.net))}.**"))
    first_shares = outcome.results[0].shares_net if outcome.results else None
    if first_shares is None:
        reason = ("a share price is missing or inconsistent across the quotes"
                  if outcome.entry_stock is None or outcome.comparison_stock is None
                  else "starting dollars cannot cover the share entry fee")
        st.caption(f"Shares outcome unavailable because {reason}.")
    _render_data_methods(st, scenario, outcome)


def _book_label(scenario: PaperScenario) -> str:
    expirations = ", ".join(q.expiration for q in scenario.quotes)
    label = (f"{scenario.first.symbol} · {scenario.first.snapshot_date} → {scenario.comparison_day} "
             f"· {scenario.first.option_type.title()} {_money(scenario.first.strike)} · {expirations} "
             f"· {_money(scenario.option_fee)} option fee / {_money(scenario.shares_fee_per_side)} share fee each way")
    if scenario.archive == "opra":
        label += " · Historical weekly quotes"
    if scenario.expectation:
        label += f" · Expected: {choice_label(scenario, scenario.expectation)}"
    return label


def render_paper_book(
    st: Any, *, chain_db: str = ARCHIVE_DB, equity_db: str = EQUITY_DB, book_db: str = BOOK_DB,
    just_saved: bool = False, on_edit: Callable[[PaperScenario], None] | None = None,
    opra_db: str = opra_replay.REPLAY_DB,
) -> None:
    st.subheader("Paper replays")
    if just_saved:
        st.caption("Your expectation and the original inputs are saved in Book.")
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
            result = load_paper_outcome(scenario, chain_db=chain_db, equity_db=equity_db, opra_db=opra_db)
            outcomes[item.id] = result
            group = ("Reviewed" if item.reviewed else "Ready to review") if result.complete else "Coverage gaps"
        groups[group].append((item.id, _book_label(scenario)))
    for group, replays in groups.items():
        if not replays:
            continue
        st.markdown(f"**{group}**")
        for key, label in replays:
            left, right = st.columns([5, 1])
            left.markdown(md_dollars(label))
            if right.button("Open replay", key=f"open-paper-{key}"):
                st.session_state["open_paper_replay"] = key
    opened = st.session_state.get("open_paper_replay")
    if opened not in by_id:
        return
    item = by_id[opened]
    outcome = outcomes.get(opened)
    if on_edit is not None:
        st.button("Edit these inputs in Review", key=f"edit-paper-{opened}", on_click=on_edit, args=(item.scenario,))
    if outcome is None:
        st.subheader(f"{item.scenario.first.symbol} · Waiting for {item.scenario.comparison_day}")
        render_cards(st, item.scenario, None, revealed=False, hidden="Waiting for this date")
        st.caption("Results will be available once the comparison date has passed and quotes are archived.")
        _render_data_methods(st, item.scenario, None)
        return
    render_replay(st, item.scenario, outcome)
    if outcome.complete and not item.reviewed and st.button("Mark reviewed"):
        try:
            mark_reviewed(opened, db_path=book_db)
        except sqlite3.Error:
            st.info("Book could not update the review status.")
        else:
            st.rerun()
