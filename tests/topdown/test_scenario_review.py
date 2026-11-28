from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from dataclasses import replace

from streamlit.testing.v1 import AppTest

from src.radar.schema import RadarSnapshot, TickerDossier
from src.topdown.expiry_replay import load_replay_quotes
from src.topdown.replay_examples import worked_example
from src.topdown.scenario_review import PaperScenario, load_paper_outcome, save_scenario, saved_scenarios


def test_today_to_book_and_reopen_as_a_first_time_user(monkeypatch, tmp_path):
    from src import dashboard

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

    monkeypatch.setattr(dashboard, "DeskDataProvider", Desk)
    db = str(tmp_path / "book.db")
    script = f"from src.dashboard import render_main\nrender_main(scenario_book_db={db!r})"
    app = AppTest.from_string(script, default_timeout=15).run()
    assert not app.exception
    assert any(item.value == "Share price unavailable" for item in app.info)
    assert app.number_input(key="lp_px").value is None
    app.button(key="review-from-today").click().run()
    assert not app.exception and app.header[0].value == "Review a scenario"
    assert any("The option archive is unavailable" in item.value for item in app.info)
    assert any("No comparable study" in item.value for item in app.markdown)
    next(button for button in app.button if button.label == "Open worked example").click().run()
    app.number_input(key="scenario-option-fee").set_value(1.0).run()
    app.number_input(key="scenario-shares-fee").set_value(0.5).run()
    assert not app.exception
    before = " ".join(item.value for item in app.markdown)
    for answer in ("How much could I lose?", "$837.00", "$696.37", "Historical study · small sample"):
        assert answer in before
    assert not app.metric and "this call still lost" not in before
    next(button for button in app.button if button.label == "Save paper replay").click().run()
    assert not app.exception and app.header[0].value == "Book"
    assert any("Ready to review" in item.value for item in app.markdown)
    next(button for button in app.button if button.label == "Open replay").click().run()
    assert not app.exception
    assert any("this call still lost $106.00" in item.value for item in app.markdown)
    assert [metric.value for metric in app.metric if metric.label == "Option after costs"] == ["−$106.00", "+$30.00"]
    assert [metric.value for metric in app.metric if metric.label == "Same dollars in shares"] == ["+$4.69", "+$8.26"]
    next(button for button in app.button if button.label == "Mark reviewed").click().run()
    assert any(item.value == "**Reviewed**" for item in app.markdown)
    item, = saved_scenarios(db_path=db)
    assert item.reviewed and item.scenario.option_fee == 1.0 and item.scenario.shares_fee_per_side == 0.5
    assert (item.scenario.first.symbol, item.scenario.first.snapshot_date, item.scenario.comparison_day) == (
        "SPY", "2026-02-04", "2026-02-11",
    )
    assert save_scenario(item.scenario, db_path=db) == item.id
    fresh = AppTest.from_string(script, default_timeout=15).run()
    next(button for button in fresh.button if button.label == "Open replay").click().run()
    assert not fresh.exception
    assert any("this call still lost $106.00" in item.value for item in fresh.markdown)


def test_partial_archive_keeps_original_entry_and_exact_comparison_day(tmp_path):
    archive = str(tmp_path / "partial.db")
    example, _, _ = worked_example()
    quotes = [replace(q, recorded_stock_price=None, source="Archive A") for q in example]
    with closing(sqlite3.connect(archive)) as conn, conn:
        conn.execute("CREATE TABLE chain_snapshots (symbol,snap_date,contract,type,expiration,strike,bid,ask,source,spot)")
        conn.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)", [
            (q.symbol, q.snapshot_date, q.contract, q.option_type, q.expiration, q.strike, q.bid, q.ask, q.source, None)
            for q in quotes
        ])
    entries = tuple(load_replay_quotes("SPY", "2026-02-04", "call", chain_db=archive))
    scenario = PaperScenario(entries, "2026-02-10", 1.50, 2.25)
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

    app = AppTest.from_string(
        "import streamlit as st\n"
        "from src.topdown.scenario_web import render_scenario_review\n"
        f"render_scenario_review(st, ticker='SPY', chain_db={archive!r}, book_db={db!r})",
        default_timeout=15,
    ).run()
    assert app.date_input[0].value == dt.date(2026, 2, 11)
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
    next(button for button in book.button if button.label == "Open replay").click().run()
    assert not book.exception
    assert any("No archived quote" in item.value for item in book.caption)
    assert [metric.value for metric in book.metric if metric.label == "Option after costs"] == ["+$61.00", "Unavailable"]
