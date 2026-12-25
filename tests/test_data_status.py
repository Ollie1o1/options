"""The notice that says what needs a refresh before the screens are used (src/data_status.py)."""
from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src import data_status as ds

UTC = dt.timezone.utc


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ds, "_running", {})
    monkeypatch.setattr(ds, "_last_run", {})
    monkeypatch.setattr(ds, "_finished", [0])


def _banner(**kw: Any) -> Dict[str, Any]:
    base = {"expected_session": "2026-12-24", "prices_need_update": False, "alpha_need_update": False, "ohlcv_last": "2026-12-24",
            "ohlcv_sessions_behind": 0, "chain_last": "2026-12-24", "chain_sessions_behind": 0, "coverage": None}
    return {**base, **kw}


def _keys(items: List[Dict[str, Any]]) -> List[str]:
    return [i["key"] for i in items]


def test_nothing_is_shown_when_everything_is_current() -> None:
    assert ds.stock_items(_banner(), recordable=True, sides={"options volume": "2026-12-23"}, yields="2026-12-23") == []


def test_old_prices_say_how_old_and_offer_the_button() -> None:
    it = ds.stock_items(_banner(prices_need_update=True, ohlcv_last="2026-12-22", ohlcv_sessions_behind=2), recordable=True)[0]
    assert (it["level"], it["action"], it["button"]) == ("act", "prices", "Update prices")
    assert "2026-12-22" in it["text"] and "2 sessions behind" in it["text"]


def test_a_current_index_does_not_hide_old_prices_elsewhere() -> None:
    cov = {"available": True, "expected": "2026-12-24", "tickers": 800, "behind": 799, "behind_share": 0.99, "missing_sessions": [], "holes": {},
           "priority_behind": [{"ticker": "XLV", "last": "2026-12-18"}]}
    it = ds.stock_items(_banner(prices_need_update=True, coverage=cov), recordable=True)[0]
    assert "XLV" in it["text"] and "799 of 800" in it["text"]


def test_option_quotes_are_never_offered_on_a_closed_day() -> None:
    old = _banner(alpha_need_update=True, chain_last="2026-12-18", chain_sessions_behind=4)
    assert ds.stock_items(old, recordable=True)[0]["action"] == "options"
    closed = ds.stock_items(old, recordable=False)[0]
    assert closed["level"] == "act" and closed["action"] is None and "trading day" in closed["text"]


@pytest.mark.parametrize("when,ok", [
    (dt.datetime(2026, 12, 25, 16, 0, tzinfo=UTC), False),       # Christmas Day
    (dt.datetime(2026, 12, 27, 16, 0, tzinfo=UTC), False),       # Sunday
    (dt.datetime(2026, 12, 28, 14, 0, tzinfo=UTC), False),       # Monday 09:00 New York: still Thursday's quotes
    (dt.datetime(2026, 12, 28, 15, 0, tzinfo=UTC), True),
])
def test_quotes_can_only_be_recorded_on_a_session(when: dt.datetime, ok: bool) -> None:
    assert ds.option_quotes_recordable(when) is ok


def test_the_options_button_records_no_quotes_on_a_closed_day(monkeypatch: pytest.MonkeyPatch) -> None:
    """The feeds answer on a Sunday with Friday's quotes, which were saved as Sunday's in the table the studies read."""
    import inspect

    from src.web_desk import builders

    src = inspect.getsource(builders._refresh_alpha)
    assert src.index("option_quotes_recordable()") < src.index("archive_symbols(c_syms")


def test_old_side_panels_and_yields_are_named_with_their_dates() -> None:
    items = ds.stock_items(_banner(), recordable=True, sides={"options volume": "2026-12-16", "short volume": "2026-12-23", "filings": None},
                           yields="2026-11-24")
    text = {i["key"]: i for i in items}
    assert "options volume 2026-12-16" in text["sides"]["text"] and "filings never" in text["sides"]["text"]
    assert "short volume" not in text["sides"]["text"] and "2026-11-24" in text["yields"]["text"]
    assert all(i["level"] == "note" for i in items)


def test_holidays_and_weekends_do_not_count_as_missed_sessions() -> None:
    assert ds.sessions_behind("2026-12-24", "2026-12-28") == 1 and ds.sessions_behind("2026-12-24", "2026-12-24") == 0


def _app(age_s: float = 0.0, **kw: Any) -> Any:
    snap = kw.pop("snap", SimpleNamespace(asof_ms=(1_000_000 - age_s) * 1000, pipes=kw.pop("pipes", ())))
    return SimpleNamespace(desk=SimpleNamespace(last=snap, clock=lambda: 1_000_000.0), **kw)


def test_crypto_asks_for_a_scan_when_there_is_none_or_it_is_old() -> None:
    assert ds.crypto_items(_app(60)) == []
    never = ds.crypto_items(_app(snap=None))[0]
    old = ds.crypto_items(_app(40 * 60, _error="Hyperliquid did not answer"))[0]
    assert never["level"] == old["level"] == "act" and never["action"] == old["action"] == "scan"
    assert "40 minutes old" in old["text"] and "Hyperliquid did not answer" in old["text"]
    assert ds.crypto_items(_app(40 * 60, _refreshing=True))[0]["level"] == "note"


def test_a_feed_that_did_not_answer_is_named() -> None:
    pipes = (SimpleNamespace(name="Kalshi", status="error"), SimpleNamespace(name="Prices", status="ok"))
    it = ds.crypto_items(_app(60, pipes=pipes))[0]
    assert "Kalshi" in it["text"] and "Prices" not in it["text"].split(":")[1]


def test_a_second_refresh_is_refused_while_one_runs_and_the_end_is_remembered() -> None:
    with ds.refreshing("prices"):
        with pytest.raises(ds.RefreshBusy):
            with ds.refreshing("prices"):
                pass
    with pytest.raises(ValueError):
        with ds.refreshing("prices"):
            raise ValueError("no answer")
    assert ds._running == {} and ds._finished == [2]
    it = ds.stock_items(_banner(prices_need_update=True, ohlcv_last="2026-12-23", ohlcv_sessions_behind=1), recordable=True)[0]
    assert "failed" in it["text"] and "no answer" in it["text"]


def test_one_symbol_with_todays_quotes_does_not_make_the_archive_current(tmp_path: Any) -> None:
    db = str(tmp_path / "chains.db")
    with closing(sqlite3.connect(db)) as con:
        con.execute("CREATE TABLE chain_snapshots (symbol TEXT, snap_date TEXT)")
        con.executemany("INSERT INTO chain_snapshots VALUES (?,?)", [("AAA", "2026-12-24"), ("BBB", "2026-12-18"), ("CCC", "2026-12-18")])
        con.commit()
    assert ds.typical_chain_date(db, ["AAA", "BBB", "CCC"]) == "2026-12-18"


def test_a_program_updated_since_it_started_asks_for_a_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ds, "_started_head", "old")
    monkeypatch.setattr(ds, "_head", lambda: "new")
    item = ds._program_item()
    assert item is not None and item["level"] == "act" and "opt web" in item["text"]
    monkeypatch.setattr(ds, "_head", lambda: "old")
    assert ds._program_item() is None


def test_every_page_carries_the_notice() -> None:
    from src.crypto_desk.ui import CRYPTO_HTML
    from src.decision_hub.ui import DECIDE_HTML
    from src.now_desk.ui import NOW_HTML
    from src.web_desk import ui as desk_ui

    desk = next(v for k, v in vars(desk_ui).items() if k.endswith("_HTML") and isinstance(v, str))
    for page in (NOW_HTML, DECIDE_HTML, CRYPTO_HTML, desk):
        assert page.count('id="data-strip"') == 1 and "/now/api/data" in page


def test_the_yield_refresh_works_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second `import urllib` inside the keyed branch left the name unset, so every refresh without a key failed."""
    import io

    from src.topdown import macro

    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setattr(macro.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"observation_date,T10Y2Y\n2026-01-02,0.50\n"))
    assert macro.fetch_fred_series("T10Y2Y") == [("2026-01-02", 0.50)]
