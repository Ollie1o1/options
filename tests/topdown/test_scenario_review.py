from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing
from dataclasses import replace

from streamlit.testing.v1 import AppTest

from src.radar.schema import RadarSnapshot, TickerDossier
from src.topdown.expiry_replay import load_replay_quotes
from src.topdown.replay_examples import worked_example
from src.topdown.scenario_review import (
    PaperScenario, audit_record, headline, load_paper_outcome, save_scenario, saved_scenarios, ticker_archive,
)

CARD_ROWS = ["Starting dollars", "Maximum loss", "After costs on {day}", "Break-even at expiry"]


def _desk(tmp_path):
    class Desk:
        chain_db = str(tmp_path / "unavailable.db")
        ohlcv_db = chain_db

        def get_dossier(self, ticker, *, fetch_chain=False):
            return TickerDossier(ticker, "", *(None,) * 12)

        def get_radar(self, *, refresh=False):
            return RadarSnapshot("", "NEUTRAL", None, None, "UNKNOWN", None, None, None, "none")

        def get_health(self):
            return {}

        def get_book(self):
            return {}

    return Desk


def _cards(app, day):
    """Card titles and their rows, in page order. One column per card, so narrow screens stack the same order."""
    rows = [row.format(day=day) for row in CARD_ROWS]
    cards = []
    for column in app.columns:
        labels = [metric.label for metric in column.metric]
        if labels == rows:
            title = next(item.value for item in column.markdown if item.value.startswith("**"))
            cards.append((title, [metric.value for metric in column.metric]))
    return cards


def _text(app):
    """Markdown as the reader sees it. Amounts are escaped so Streamlit never renders them as LaTeX."""
    values = [item.value for item in app.markdown]
    for value in values:
        # Two bare dollar signs in one block render as a LaTeX span.
        assert value.count("$") - value.count("\\$") < 2, f"unescaped dollar signs: {value!r}"
    return " ".join(values).replace("\\$", "$")


def _button(app, label):
    return next(button for button in app.button if button.label == label)


def test_today_to_book_and_reopen_as_a_first_time_user(monkeypatch, tmp_path):
    from src import dashboard

    monkeypatch.setattr(dashboard, "DeskDataProvider", _desk(tmp_path))
    db = str(tmp_path / "book.db")
    script = f"from src.dashboard import render_main\nrender_main(scenario_book_db={db!r})"
    app = AppTest.from_string(script, default_timeout=20).run()
    assert not app.exception
    assert any(item.value == "Share price unavailable" for item in app.info)
    assert app.number_input(key="lp_px").value is None
    # Today leads with the ticker search; the archive is unavailable, so the worked example is offered directly.
    assert app.text_input(key="today-ticker").value == "SPY"
    assert any("option archive is unavailable" in item.value for item in app.info)
    assert app.button(key="review-from-today").label == "Review a scenario for SPY"
    app.button(key="example-from-today").click().run()
    assert not app.exception and app.header[0].value == "Review a scenario"
    assert app.radio(key="scenario-source").value == "Worked example"
    app.number_input(key="scenario-option-fee").set_value(1.0).run()
    app.number_input(key="scenario-shares-fee").set_value(0.5).run()
    assert not app.exception

    # Side-by-side cards: shares, earlier and later option; outcomes stay hidden before the expectation is saved.
    hidden = "Hidden until you save"
    assert _cards(app, "2026-02-11") == [
        ("**Shares**", ["$837.00", "$837.00", hidden, "No expiry"]),
        ("**Earlier-expiring call**", ["$837.00", "$837.00", hidden, "$696.37"]),
        ("**Later-expiring call**", ["$1,362.00", "$1,362.00", hidden, "$701.62"]),
    ]
    text = _text(app)
    assert "closes above **$696.37** on 2026-02-17, +1.24% from the quote-date price" in text
    assert "Historical study · small sample" in text and "Earlier vs later expiration · preregistered study" in text
    assert "this call still lost" not in text
    save = _button(app, "Save my expectation and reveal")
    assert save.disabled
    expectation = next(radio for radio in app.radio if radio.key.startswith("scenario-expectation"))
    assert expectation.value is None
    expectation.set_value("option:2026-03-06").run()
    _button(app, "Save my expectation and reveal").click().run()

    # Book opens the saved replay and leads with one sentence.
    assert not app.exception and app.header[0].value == "Book"
    text = _text(app)
    assert ("**SPY rose 0.68% from $687.82 to $692.50 between 2026-02-04 and 2026-02-11, and later-expiring call "
            "(2026-03-06) finished best after costs (+$30.00, +2.2% of starting dollars).**") in text
    assert any("You expected: **Later-expiring call (2026-03-06)**. That finished best" in s.value for s in app.success)
    after = [values[2] for _, values in _cards(app, "2026-02-11")]
    assert after == ["+$4.69 (+0.6%)", "−$106.00 (-12.7%)", "+$30.00 (+2.2%)"]
    assert "Shares rose and this call still lost $106.00." in text
    assert "Spread cost · $5.50 (buying at the ask and selling at the bid)" in text
    contracts = {cid for frame in app.dataframe for cid in frame.value.get("Contract ID", [])}
    assert contracts == {"SPY260217C00688000", "SPY260306C00688000"}
    assert any(item.value == "**Ready to review**" for item in app.markdown)
    _button(app, "Mark reviewed").click().run()
    assert any(item.value == "**Reviewed**" for item in app.markdown)

    # Editing from Book restores ticker, dates, costs and the saved expectation.
    _button(app, "Edit these inputs in Review").click().run()
    assert not app.exception and app.header[0].value == "Review a scenario"
    assert app.radio(key="scenario-source").value == "Worked example"
    assert (app.number_input(key="scenario-option-fee").value, app.number_input(key="scenario-shares-fee").value) == (1.0, 0.5)
    assert next(r for r in app.radio if r.key.startswith("scenario-expectation")).value == "option:2026-03-06"

    item, = saved_scenarios(db_path=db)
    assert item.reviewed and item.scenario.option_fee == 1.0 and item.scenario.shares_fee_per_side == 0.5
    assert item.scenario.expectation == "option:2026-03-06"
    assert (item.scenario.first.symbol, item.scenario.first.snapshot_date, item.scenario.comparison_day) == (
        "SPY", "2026-02-04", "2026-02-11",
    )
    assert save_scenario(item.scenario, db_path=db) == item.id
    fresh = AppTest.from_string(script, default_timeout=20).run()
    _button(fresh, "Open replay").click().run()
    assert not fresh.exception
    assert "this call still lost $106.00" in _text(fresh)


def _partial_archive(tmp_path):
    archive = str(tmp_path / "partial.db")
    example, _, _ = worked_example()
    quotes = [replace(q, recorded_stock_price=None, source="Archive A") for q in example]
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("CREATE TABLE chain_snapshots (symbol,snap_date,contract,type,expiration,strike,bid,ask,source,spot)")
        conn.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (q.symbol, q.snapshot_date, q.contract, q.option_type, q.expiration, q.strike, q.bid, q.ask, q.source, None)
            for q in quotes
        ])
    return archive


def test_partial_archive_keeps_original_entry_and_exact_comparison_day(tmp_path):
    archive = _partial_archive(tmp_path)
    entries = tuple(load_replay_quotes("SPY", "2026-02-04", "call", chain_db=archive))
    scenario = PaperScenario(entries, "2026-02-10", 1.50, 2.25, expectation="shares")
    db = str(tmp_path / "book.db")
    save_scenario(scenario, db_path=db)
    with closing(sqlite3.connect(archive)) as conn, conn:
        first, second = entries
        conn.execute("UPDATE chain_snapshots SET ask=99, spot=688")
        conn.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (q.symbol, day, q.contract, q.option_type, q.expiration, q.strike, 9, 10, q.source, 691)
            for day, q in [("2026-02-10", first), ("2026-02-11", second)]
        ])
    item, = saved_scenarios(db_path=db)
    assert item.scenario == scenario
    outcome = load_paper_outcome(item.scenario, chain_db=archive, equity_db=archive)
    assert not outcome.complete and outcome.entry_stock is None and outcome.comparison_stock == 691
    first_result, second_result = outcome.results
    assert first_result.option is not None and first_result.option.net == 61
    assert second_result.mark.status == "No archived quote" and second_result.option is None
    assert all(result.shares_net is None for result in outcome.results)
    sentence = headline(item.scenario, outcome)
    assert sentence.startswith("SPY's recorded share price is unavailable for 2026-02-04 to 2026-02-10;")
    assert sentence.endswith("same dollars in shares, later-expiring call (2026-03-06) have no usable result on "
                             "2026-02-10, so the comparison is incomplete.")
    audit = audit_record(item.scenario, outcome)
    assert audit["outcome"]["returns_on_starting_dollars"]["option:2026-03-06"] is None
    json.dumps(audit, allow_nan=False)

    app = AppTest.from_string(
        "import streamlit as st\n"
        "from src.topdown.scenario_web import render_scenario_review\n"
        f"render_scenario_review(st, ticker='SPY', chain_db={archive!r}, book_db={db!r})",
        default_timeout=15,
    ).run()
    assert app.date_input[0].value == dt.date(2026, 2, 11)
    # A missing archive date: Monday 2026-02-09 has no capture.
    app.date_input[0].set_value(dt.date(2026, 2, 9)).run()
    assert any("No SPY quote capture for 2026-02-09" in item.value for item in app.info)
    app.date_input[0].set_value(dt.date(2026, 2, 10)).run()
    app.selectbox[0].set_value("2026-02-04").run()
    assert not app.exception
    assert app.date_input[0].value == dt.date(2026, 2, 10)
    assert app.selectbox[0].value == "2026-02-04"
    assert len(app.multiselect[0].value) == 2
    assert any("Quote date 2026-02-04 · Compare on 2026-02-10" in item.value for item in app.markdown)
    book = AppTest.from_string(
        "import streamlit as st\n"
        "from src.topdown.scenario_web import render_paper_book\n"
        f"render_paper_book(st, chain_db={archive!r}, equity_db={archive!r}, book_db={db!r})",
    ).run()
    assert any(item.value == "**Coverage gaps**" for item in book.markdown)
    assert "Expected: Same dollars in shares" in _text(book)
    _button(book, "Open replay").click().run()
    assert not book.exception
    # An unavailable exit quote stays unavailable; nothing is filled in.
    assert any("No archived quote on 2026-02-10" in item.value for item in book.caption)
    after = [values[2] for _, values in _cards(book, "2026-02-10")]
    assert after[0] == "Unavailable" and after[1].startswith("+$61.00") and after[2] == "Unavailable"
    assert any("best choice cannot be confirmed" in item.value for item in book.info)


def _today(archive, now):
    return AppTest.from_string(
        "import datetime as dt\nimport streamlit as st\n"
        "from src.topdown.scenario_web import render_today_search\n"
        f"render_today_search(st, ticker='SPY', chain_db={archive!r}, now=dt.datetime.fromisoformat({now!r}),\n"
        "    on_review=lambda t: st.session_state.update(reviewed=t), on_example=lambda: None)",
        default_timeout=15,
    ).run()


def test_today_ticker_search_leads_with_archive_dates_and_gaps(tmp_path):
    archive = str(tmp_path / "chain.db")
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("CREATE TABLE chain_snapshots (symbol,snap_date,contract,type,expiration,strike,bid,ask)")
        conn.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?)", [
            ("SPY", day, "SPY270115C00600000", "call", "2027-01-15", 600, 1, 2) for day in ("2026-11-23", "2026-11-25")
        ] + [("QQQ", "2026-11-25", "QQQ270115C00500000", "call", "2027-01-15", 500, 1, 2)])
    summary = ticker_archive("spy", chain_db=archive, now=dt.datetime(2026, 11, 28, 12))
    assert summary.sessions == ("2026-11-23", "2026-11-25") and summary.comparison_dates == ("2026-11-25",)
    assert summary.gaps == ("2026-11-24", "2026-11-27") and not summary.thin

    app = _today(archive, "2026-11-28T12:00:00")
    assert not app.exception
    assert {m.label: m.value for m in app.metric} == {
        "Latest archived quote date": "2026-11-25", "Comparison dates available": "1", "Missing exchange sessions": "2",
    }
    assert any("no SPY capture on 2026-11-24, 2026-11-27" in item.value for item in app.caption)
    review = app.button(key="review-from-today")
    assert review.label == "Review a scenario for SPY" and review.proto.type == "primary"
    assert not any(button.key == "example-from-today" for button in app.button)
    review.click().run()
    assert app.session_state["reviewed"] == "SPY"

    app.text_input(key="today-ticker").set_value("qqq").run()
    assert {m.label: m.value for m in app.metric}["Comparison dates available"] == "0"
    assert any("QQQ has 1 archived quote date." in item.value for item in app.info)
    assert app.button(key="example-from-today").label == "Open the worked example"
