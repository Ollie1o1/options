"""Tests for the 2026-12-27 interface batch: loading order, words on screen, market colours, and prices that fit the day."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import pytest

from src import web_pace as pace

# ── Loading: once, in order, and never holding a page up ─────────────────


@pytest.fixture()
def fresh_pace(monkeypatch):
    monkeypatch.setattr(pace, "_last_cost", {})
    monkeypatch.setattr(pace, "_queue", [])
    monkeypatch.setattr(pace, "_holder", None)
    monkeypatch.setattr(pace, "STORED", {"/small": 0.1, "/middle": 0.5, "/big": 2.0})
    return pace


def _wait_until(ok, seconds=5.0):
    end = time.monotonic() + seconds
    while not ok():
        assert time.monotonic() < end, "gave up waiting"
        time.sleep(0.005)


def test_the_code_behind_the_pages_is_loaded_once_and_everyone_waits_for_it(monkeypatch):
    loaded = []

    def load(name):
        time.sleep(0.02)
        if name == "broken":
            raise ImportError("no such engine")
        loaded.append(name)

    monkeypatch.setattr(pace, "_loaded", False)
    monkeypatch.setattr(pace.importlib, "import_module", load)
    seen = []

    def page():
        pace.ensure_loaded(("a", "broken", "b"))
        seen.append(list(loaded))

    threads = [threading.Thread(target=page) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert loaded == ["a", "b"]                       # once, in order, and one broken engine stops nothing
    assert seen == [["a", "b"]] * 6                   # nobody went ahead of the load


def test_every_module_loaded_ahead_exists():
    import importlib.util

    missing = [m for m in pace.ENGINES if importlib.util.find_spec(m) is None]
    assert not missing and len(set(pace.ENGINES)) == len(pace.ENGINES)


def test_builds_take_turns_with_the_smallest_first(fresh_pace):
    order, running, release = [], [], threading.Event()

    def ask(url, hold=False):
        with fresh_pace.turn(url, max_wait_s=5.0):
            running.append(url)
            assert len(running) == 1                  # one at a time
            order.append(url)
            if hold:
                release.wait(5.0)
            running.remove(url)

    first = threading.Thread(target=ask, args=("/middle?x=1", True))
    first.start()
    _wait_until(lambda: order == ["/middle?x=1"])
    rest = [threading.Thread(target=ask, args=(u,)) for u in ("/big", "/middle", "/small")]
    [t.start() for t in rest]
    _wait_until(lambda: len(fresh_pace._queue) == 3)
    release.set()
    [t.join(5.0) for t in [first, *rest]]
    assert order == ["/middle?x=1", "/small", "/middle", "/big"]


def test_quick_live_and_unknown_requests_do_not_queue(fresh_pace):
    assert fresh_pace._needs_turn("/big") == 2.0
    assert fresh_pace._needs_turn("/big?live=1") is None       # waits on the internet, not on the processor
    assert fresh_pace._needs_turn("/other") is None
    with fresh_pace.turn("/big"):
        pass
    assert fresh_pace._needs_turn("/big") is None              # already built a moment ago
    assert fresh_pace._needs_turn("/big?other=1") == 2.0


def test_nobody_queues_for_ever(fresh_pace):
    release = threading.Event()
    held = threading.Event()

    def stuck():
        with fresh_pace.turn("/big"):
            held.set()
            release.wait(10.0)

    t = threading.Thread(target=stuck)
    t.start()
    assert held.wait(5.0)
    began = time.monotonic()
    with fresh_pace.turn("/small", max_wait_s=0.1):
        waited = time.monotonic() - began
    release.set()
    t.join(5.0)
    assert 0.05 < waited < 3.0
    assert fresh_pace._holder is None and not fresh_pace._queue


def test_a_failed_step_never_stops_the_work_done_ahead():
    done = []

    def boom():
        raise RuntimeError("x")

    pace.run_quietly([("one", boom), ("two", lambda: done.append(2))], wait=lambda: None)
    assert done == [2]


def test_a_coin_screen_does_not_wait_for_a_market_scan():
    """A scan holds the desk's main lock for its whole 20 to 30 seconds. A coin screen used to wait for it to file a result."""
    from src.crypto_desk.live import CryptoDesk

    class Asset:
        coin = "BTC"

    desk = CryptoDesk.__new__(CryptoDesk)
    desk._lock, desk._screen_lock, desk.clock = threading.RLock(), threading.Lock(), lambda: 1_000_000.0
    desk._resolve_asset = lambda c: Asset()
    desk._last_levels_screen = {"BTC": {"asof_ms": 1_000_000_000, "both_sides": {"headline": "kept"}}}
    got = []
    with desk._lock:
        t = threading.Thread(target=lambda: got.append(desk.coin_sides("BTC")), daemon=True)
        t.start()
        t.join(5.0)
        assert got == [{"headline": "kept"}]


# ── Prices that belong to another day ────────────────────────────────────

def _price_db(path: Path, closes) -> str:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL, PRIMARY KEY (ticker, date))")
    day = dt.date.today() - dt.timedelta(days=len(closes))
    for i, c in enumerate(closes):
        d = (day + dt.timedelta(days=i)).isoformat()
        con.executemany("INSERT INTO ohlcv VALUES (?,?,?,?,?,1e6)", [(t, d, c, c, c) for t in ("SPY", "ABC")])
    con.commit()
    con.close()
    return str(path)


def _chain_db(path: Path, rows) -> str:
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE chain_snapshots (symbol TEXT, snap_date TEXT, contract TEXT, type TEXT, strike REAL, expiration TEXT, bid REAL, "
        "ask REAL, iv REAL, delta REAL, gamma REAL, theta REAL, vega REAL, spot REAL, PRIMARY KEY (contract, snap_date))")
    con.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return str(path)


def test_a_stored_option_price_is_refused_once_the_stock_has_moved(tmp_path):
    from src.structure.chain_data import old_quote_note

    px = _price_db(tmp_path / "px.db", [700.0] * 30 + [740.0])
    ch = _chain_db(tmp_path / "ch.db", [("ABC", "2026-12-16", "c1", "put", 650.0, "2027-03-19", 5.0, 5.2, 0.2, -0.2, 0.0, 0.0, 0.0, 696.15)])
    note = old_quote_note("abc", quoted_at=696.15, iv=0.15, ohlcv_db=px, chain_db=ch)
    assert note and "$696.15" in note and "$740.00" in note
    assert old_quote_note("ABC", quoted_at=739.0, iv=0.15, ohlcv_db=px, chain_db=ch) is None       # a usual half day
    by_day = old_quote_note("ABC", quote_day="2026-12-16", ohlcv_db=px, chain_db=ch)
    assert by_day and "$696.15" in by_day                                                           # the price stored that day
    assert old_quote_note("ABC", quote_day="2026-12-01", ohlcv_db=px, chain_db=ch) is None          # nothing to compare
    assert old_quote_note("NONE", quoted_at=1.0, ohlcv_db=px, chain_db=ch) is None


def test_the_desk_does_not_log_a_paper_trade_at_an_old_price(monkeypatch):
    from src.structure import chain_data
    from src.tui.state import DeskDataProvider
    from src.web_desk import builders

    logged = []
    monkeypatch.setattr(DeskDataProvider, "log_paper_option", lambda self, **k: logged.append(k) or True)
    monkeypatch.setattr(chain_data, "old_quote_note", lambda sym, **k: "too old" if k["quoted_at"] == 696.15 else None)
    trade = {"ticker": "SPY", "strategy_name": "Long Call", "expiration": "2027-01-15", "strike": 705, "opt_type": "call", "entry_price": 11.7}
    assert builders.run_desk_paper_log_option({**trade, "stored_quote": True, "quote_spot": 696.15}) == {"ok": False, "error": "too old"}
    assert not logged
    assert builders.run_desk_paper_log_option({**trade, "stored_quote": True, "quote_spot": 740})["ok"] is True
    assert builders.run_desk_paper_log_option({**trade, "stored_quote": False, "quote_spot": 696.15})["ok"] is True       # live
    assert len(logged) == 2


def test_the_book_reads_stored_option_quotes_from_the_day_the_trade_opened(tmp_path):
    """The lookup named a column the archive does not have, so every option was valued from its entry figures."""
    from src.portfolio_unified import _infer_option_legs_and_shares

    ch = _chain_db(tmp_path / "ch.db", [
        ("ABC", "2026-12-10", "p1", "put", 95.0, "2027-03-19", 2.0, 2.2, 0.31, -0.33, 0.02, -0.03, 0.2, 100.0),
        ("ABC", "2026-12-16", "p1", "put", 95.0, "2027-03-19", 1.0, 1.2, 0.27, -0.21, 0.02, -0.03, 0.2, 110.0)])
    con = sqlite3.connect(ch)
    con.row_factory = sqlite3.Row
    trade = {"ticker": "ABC", "strategy_name": "Long Put", "expiration": "2027-03-19", "strike": 95.0, "type": "put", "entry_iv": 0.5}
    today = dt.date(2026, 12, 17)
    try:
        spot, _, legs, _, src = _infer_option_legs_and_shares({**trade, "date": "2026-12-12"}, chain_con=con, asof_date=today)
        assert (spot, src) == (110.0, "chain_archive:2026-12-16") and legs[0].delta == -0.21 and legs[0].iv == 0.27
        spot, _, legs, _, src = _infer_option_legs_and_shares({**trade, "date": "2026-12-17 10:00"}, chain_con=con, asof_date=today)
        assert legs[0].iv == 0.5                       # quotes from before the trade say less than its own entry
        assert (spot, src) == (110.0, "chain_archive:2026-12-16")
        spot, _, _, _, src = _infer_option_legs_and_shares({**trade, "ticker": "ZZZ"}, chain_con=con, asof_date=today)
        assert (spot, src) == (95.0, "strike_fallback")
    finally:
        con.close()


@pytest.mark.parametrize("venue", [True, False])
def test_candles_are_found_through_the_index_in_both_table_shapes(venue):
    from src.crypto_desk.db import candles_of

    con = sqlite3.connect(":memory:")
    v = "venue TEXT, " if venue else ""
    con.execute(f"CREATE TABLE perp_candles ({v}coin TEXT, interval TEXT, open_time_ms INTEGER, close REAL, "
                f"PRIMARY KEY ({'venue, ' if venue else ''}coin, interval, open_time_ms))")
    rows = [("BTC", "1d", 1, 10.0), ("kPEPE", "1d", 1, 20.0), ("ETH", "1d", 1, 30.0)]
    con.executemany(f"INSERT INTO perp_candles VALUES ({'?,' if venue else ''}?,?,?,?)", [(("hl",) if venue else ()) + r for r in rows])
    for asked, close in (("btc", 10.0), ("KPEPE", 20.0), ("eth", 30.0)):
        where, names = candles_of(con, asked)
        sql = f"SELECT close FROM perp_candles WHERE {where} AND interval = '1d'"
        assert con.execute(sql, names).fetchall() == [(close,)]
        plan = " ".join(str(r[-1]) for r in con.execute("EXPLAIN QUERY PLAN " + sql, names))
        assert "coin=?" in plan                        # searched, not read from end to end
    con.close()


# ── Words, buttons and market colours ────────────────────────────────────

def _node(tmp_path: Path, js: str) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    f = tmp_path / "t.js"
    f.write_text(js, encoding="utf-8")
    p = subprocess.run([node, str(f)], capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0, p.stderr[-1500:]
    return p.stdout


def test_engine_codes_read_as_words_and_names_stay_names(tmp_path):
    from src.web_words import WORDS_JS

    cases = [("NVDA", 1), ("BTC LONG", 1), ("GOOGL and NVDA above 200d", 0), ("RESULT_CRYPTO_LEVELS_20261208.md", 0), ("Flags: TAXABLE_ONLY", 0),
             ("PAPER ONLY", 1), ("ATM IV", 1)]
    out = json.loads(_node(tmp_path, "const vm=require('vm');const c={console,document:{},window:{}};vm.createContext(c);vm.runInContext("
                           + json.dumps(WORDS_JS + ";globalThis.w=wordsIn;") + ",c);console.log(JSON.stringify("
                           + json.dumps(cases) + ".map(([t,g])=>c.w(t,g))));"))
    assert out[0] == "NVDA" and out[1].startswith("BTC") and out[2] == cases[2][0] and out[3] == cases[3][0]
    assert "_" not in out[4] and "TAXABLE" not in out[4]
    assert out[5] != "PAPER ONLY" and out[5].lower() == "paper only"
    assert "IV" in out[6]


def test_each_page_says_which_market_it_is():
    from src.crypto_desk.web_page import CRYPTO_HTML
    from src.decision_hub.web_page import DECIDE_HTML
    from src.web_desk.ui import TERMINAL_HTML

    assert 'data-market="stocks"' in TERMINAL_HTML.split("<head", 1)[0]
    assert 'data-market="crypto"' in CRYPTO_HTML.split("<head", 1)[0]
    for html in (TERMINAL_HTML, CRYPTO_HTML, DECIDE_HTML):
        assert 'html[data-market="crypto"]' in html and "aria-busy" in html
        assert html.count("<script") == 1
