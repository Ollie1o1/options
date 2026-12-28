"""Tests for the 2026-12-24 interface batch: sections, the front page, one book, exits by rule, the cost board, Evaluate's answer."""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from src.decision_hub import journal as jmod
from src.decision_hub.paper_exits import close_due, find_exit
from src.now_desk import positions as pos
from src.now_desk import service

TODAY = dt.date(2026, 12, 24)
UTC = dt.timezone.utc


def _ohlcv(path: Path, bars: Dict[str, List[tuple]]) -> str:
    """The real table's columns: there is no opening price in it."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL, PRIMARY KEY (ticker, date))")
    for t, rows in bars.items():
        con.executemany("INSERT INTO ohlcv VALUES (?,?,?,?,?,1e6)", [(t, d, c, h, lo) for d, h, lo, c in rows])
    con.commit()
    con.close()
    return str(path)


def _log(db: str, **kw: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = dict(
        asset_class="equity", symbol="SPY", direction="bull", vehicle="shares", source="my_idea", thesis_tag="trend", conviction=2,
        thesis="It keeps rising for three days", entry_px=100.0, max_risk_usd=50.0, stop_px=95.0, exit_date="2026-12-17", mode="paper",
        now_ms=int(dt.datetime(2026, 12, 14, 16, 0, tzinfo=UTC).timestamp() * 1000), db_path=db)
    return jmod.log_decision(**{**base, **kw})


# ── Sections ──────────────────────────────────────────────────────────────

def _pages() -> Dict[str, str]:
    from src.crypto_desk.ui import CRYPTO_HTML
    from src.decision_hub.ui import DECIDE_HTML
    from src.now_desk.ui import NOW_HTML
    from src.web_desk.ui import TERMINAL_HTML

    return {"now": NOW_HTML, "decide": DECIDE_HTML, "desk": TERMINAL_HTML, "crypto": CRYPTO_HTML}


def test_every_screen_in_the_navigation_exists_on_its_page() -> None:
    from src.web_nav import SECTIONS, TABS, section_tabs

    pages = _pages()
    assert len({(t.page, t.tab) for t in TABS}) == len(TABS)
    for t in TABS:
        assert f'id="tab-{t.tab}"' in pages[t.page], f"{t.page} has no screen for {t.label}"
    for key, _label, _hint in SECTIONS:
        assert section_tabs(key), key


def test_no_screen_is_left_out_of_the_navigation() -> None:
    from src.web_nav import TABS

    for page, html in _pages().items():
        assert set(re.findall(r'id="tab-([a-z]+)"', html)) == {t.tab for t in TABS if t.page == page}, page


def test_every_page_carries_all_sections_and_links_to_the_other_pages_screens() -> None:
    from src.web_nav import TABS

    for page, html in _pages().items():
        for t in TABS:
            if t.page == page:
                assert f'data-tab="{t.tab}"' in html
            else:
                assert f'href="{t.href}"' in html, f"{page} does not link to {t.href}"
        assert "<!--NAV" not in html and "COSTS_PANE" not in html


# ── Exits by rule ─────────────────────────────────────────────────────────

def test_exit_rule_takes_the_gap_the_stop_and_the_clock() -> None:
    day = "2026-12-14"
    first = (day, 100.0, 101.0, 90.0, 99.0)            # the entry day's low may have come before the entry
    gap = find_exit(sign=1, stop=95, exit_date=None, entry_day=day, bars=[first, ("2026-12-15", 92.0, 93.0, 91.0, 92.5)])
    touch = find_exit(sign=1, stop=95, exit_date=None, entry_day=day, bars=[first, ("2026-12-15", 98.0, 99.0, 94.0, 97.0)])
    clock = find_exit(sign=1, stop=95, exit_date="2026-12-15", entry_day=day, bars=[first, ("2026-12-15", 98.0, 99.0, 96.0, 97.0)])
    short = find_exit(sign=-1, stop=105, exit_date=None, entry_day=day, bars=[first, ("2026-12-15", 101.0, 106.0, 100.0, 104.0)])
    no_open = find_exit(sign=1, stop=95, exit_date=None, entry_day=day, bars=[first, ("2026-12-15", None, 94.0, 90.0, 91.0)])
    assert gap and (gap.price, gap.reason) == (92.0, "stop")
    assert touch and (touch.price, touch.reason) == (95, "stop")
    assert clock and (clock.price, clock.reason) == (97.0, "time")
    assert short and short.price == 105
    assert no_open and no_open.price == 91.0
    assert find_exit(sign=1, stop=95, exit_date="2026-12-20", entry_day=day, bars=[first]) is None


def test_a_stock_paper_trade_closes_itself_and_everything_else_is_left_alone(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.db")
    prices = _ohlcv(tmp_path / "px.db", {"SPY": [("2026-12-14", 101, 99, 100), ("2026-12-15", 101, 98, 99), ("2026-12-16", 99, 94, 96), ("2026-12-17", 97, 95, 96)]})
    paper = _log(journal)
    live = _log(journal, mode="live")
    option = _log(journal, vehicle="rank_long_20270115_745c")
    no_stop = _log(journal, stop_px=None)
    old = _log(journal)
    con = sqlite3.connect(journal)
    con.execute("UPDATE decisions SET auto_exit=NULL WHERE id=?", (old["id"],))      # rows from before the rule existed
    con.commit()
    con.close()
    assert paper["auto_exit"] == 1 and not live["auto_exit"] and not option["auto_exit"] and not no_stop["auto_exit"]

    now = dt.datetime(2026, 12, 18, 23, 30, tzinfo=UTC)
    done = close_due(now=now, journal_db=journal, ohlcv_db=prices, market_db=str(tmp_path / "none.db"))
    assert [(d["id"], d["date"], d["price"], d["reason"]) for d in done] == [(paper["id"], "2026-12-16", 95.0, "stop")]
    assert done[0]["pnl_usd"] == pytest.approx(-50.0 - 10 * 100 * 6e-4)
    assert {r["id"] for r in jmod.list_decisions(status="open", db_path=journal)} == {live["id"], option["id"], no_stop["id"], old["id"]}
    assert close_due(now=now, journal_db=journal, ohlcv_db=prices, market_db=str(tmp_path / "none.db")) == []


def test_a_coin_paper_trade_closes_at_the_open_that_gapped_past_its_stop_and_only_on_finished_days(tmp_path: Path) -> None:
    from src.crypto_desk.db import init_db, upsert_perp_candles

    journal, market = str(tmp_path / "journal.db"), str(tmp_path / "market.db")
    init_db(market)

    def bar(day: int, o: float, h: float, lo: float, c: float) -> Dict[str, Any]:
        ms = int(dt.datetime(2026, 12, day, tzinfo=UTC).timestamp() * 1000)
        return {"coin": "BTC", "interval": "1d", "open_time_ms": ms, "close_time_ms": ms + 86_399_999, "open": o, "high": h, "low": lo, "close": c}

    upsert_perp_candles([bar(14, 100, 102, 98, 100), bar(15, 106, 108, 104, 107)], db_path=market)
    row = _log(journal, asset_class="crypto", symbol="BTC", vehicle="hl_perp", direction="bear", stop_px=105.0)
    during = dt.datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    after = dt.datetime(2026, 12, 16, 0, 30, tzinfo=UTC)
    assert close_due(now=during, journal_db=journal, ohlcv_db=str(tmp_path / "none.db"), market_db=market) == []
    done = close_due(now=after, journal_db=journal, ohlcv_db=str(tmp_path / "none.db"), market_db=market)
    assert [(d["id"], d["price"], d["reason"]) for d in done] == [(row["id"], 106.0, "stop")]
    assert done[0]["pnl_usd"] == pytest.approx(-60.0 - 10 * 100 * 11e-4)


def test_a_trade_stays_open_when_prices_are_missing_or_do_not_match(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.db")
    _log(journal)
    now = dt.datetime(2026, 12, 18, 23, 30, tzinfo=UTC)
    split = _ohlcv(tmp_path / "split.db", {"SPY": [("2026-12-14", 26, 24, 25), ("2026-12-15", 26, 24, 25)]})
    for db in (str(tmp_path / "missing.db"), split):
        assert close_due(now=now, journal_db=journal, ohlcv_db=db, market_db=str(tmp_path / "none.db")) == []


# ── One book ──────────────────────────────────────────────────────────────

def test_positions_say_what_they_need_and_never_guess_a_price(tmp_path: Path) -> None:
    journal = str(tmp_path / "journal.db")
    prices = _ohlcv(tmp_path / "px.db", {"SPY": [("2026-12-23", 95, 93, 94)], "XLE": [("2026-12-23", 61, 59, 60)]})
    old = _log(journal, exit_date="2026-12-23")
    con = sqlite3.connect(journal)
    con.execute("UPDATE decisions SET auto_exit=NULL WHERE id=?", (old["id"],))
    con.commit()
    con.close()
    _log(journal, symbol="NVDA", exit_date="2026-12-30")
    rows = pos.open_positions(profile=SimpleNamespace(core_holdings={"XLE": 10.0}), today=TODAY, ohlcv_db=prices, own_picks_db=str(tmp_path / "a.db"),
                              paper_trades_db=str(tmp_path / "b.db"), crypto_paper_db=str(tmp_path / "c.db"), journal_db=journal)
    by = {r["symbol"]: r for r in rows}
    assert rows[0]["symbol"] == "SPY" and [n["code"] for n in by["SPY"]["needs"]] == ["STOP", "TIME"]
    assert by["SPY"]["risk_usd"] == pytest.approx(60.0)            # past its stop it has already lost more than planned
    assert by["XLE"]["value_usd"] == 600.0 and by["XLE"]["needs"] == []
    assert by["NVDA"]["mark"] is None and by["NVDA"]["pnl_usd"] is None and by["NVDA"]["needs"] == []


def test_attention_list_puts_what_is_due_first_and_says_each_thing_once() -> None:
    row = {"symbol": "SPY", "side": "LONG", "book_label": "Journal", "mode": "paper", "href": "/x", "needs": [{"level": "act", "code": "STOP", "text": "Past its stop."}]}
    alert = {"symbol": "SPY", "code": "STOP_HIT", "severity": "CRITICAL", "title": "SPY stop"}
    stocks = {"state": "HOLD", "headline": "Hold.", "freshness": {"ok": False, "text": "Two closes missing."}}
    items = service.attention_items([row], stocks=stocks, journal_alerts=[alert], reads=[{"id": "revisions", "date": "2027-01-15", "days": 1}],
                                    closed=[{"symbol": "QQQ", "reason": "time", "date": "2026-12-23"}])
    assert [i["level"] for i in items] == ["act", "watch", "info", "info"]
    assert sum("SPY" in i["title"] for i in items) == 1
    assert items[1]["action"] == "update-prices"


# ── The front page's server ───────────────────────────────────────────────

class _Desk:
    last: Optional[Any] = None

    def __init__(self, folder: Path) -> None:      # reading a store that is not there makes the file, so never in the repo
        self.market_db, self.paper_db = str(folder / "missing-market.db"), str(folder / "missing-paper.db")


def _app(tmp_path: Path) -> Any:
    from src.now_desk.web import NowWebApp

    journal = str(tmp_path / "journal.db")
    prices = _ohlcv(tmp_path / "px.db", {"SPY": [("2026-12-23", 95, 93, 94)]})
    hub = SimpleNamespace(ohlcv_db=prices, journal_db=journal, open_position_alerts=lambda **_: [])
    started: List[int] = []
    crypto = SimpleNamespace(desk=_Desk(tmp_path), _refreshing=False, _error="", start_refresh=lambda **_: started.append(1))
    return NowWebApp(decide=SimpleNamespace(hub=hub), crypto=crypto), started


def test_front_page_answers_this_machine_only_and_only_reads(tmp_path: Path) -> None:
    app, started = _app(tmp_path)
    local = {"Host": "127.0.0.1:8000"}
    for path in ("/", "/now"):
        page = app.handle("GET", path, headers=local)
        assert page.status == 200 and b'id="tab-positions"' in page.body
    assert app.handle("GET", "/now", headers={"Host": "evil.example"}).status == 403
    assert app.handle("POST", "/now/api/positions", headers=local).status == 405
    assert app.handle("GET", "/now/api/nothing", headers=local).status == 404
    assert app.handle("GET", "/desk", headers=local) is None and app.handle("GET", "/nowhere", headers=local) is None
    crypto = json.loads(app.handle("GET", "/now/api/crypto", headers=local).body)
    assert [c["coin"] for c in crypto["calls"]] == ["BTC", "ETH"] and started      # no scan yet, so one is started


def test_front_page_names_the_checks_that_failed_instead_of_hiding_them(tmp_path: Path) -> None:
    app, _ = _app(tmp_path)

    def broken(**_: Any) -> Any:
        raise RuntimeError("boom")

    app.hub.open_position_alerts = broken
    assert "journal alerts" in app.attention()["failed"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_what_changed_compares_with_the_last_visit_not_the_last_refresh(tmp_path: Path) -> None:
    from src.now_desk.ui.js_now import JS_NOW

    code = JS_NOW.split("/* ── Panels ── */")[0]
    script = """
const store = {}; let NOW = 1e12; Date.now = () => NOW;
const localStorage = {getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = v; }};
const el = {innerHTML: ''}, $ = () => el, S = {facts: {}}, esc = s => String(s), head = (t, s) => t + '|' + (s || '');
""" + code + """
const fact = v => [{key: 'a', label: 'Bitcoin trend', value: v, href: '#'}], out = [];
startVisit(); noteFacts(fact('Cash')); out.push(el.innerHTML);
NOW += 60 * 60000; BASE = null; S.facts = {}; startVisit(); noteFacts(fact('Paper long')); out.push(el.innerHTML);
NOW += 5 * 60000; BASE = null; S.facts = {}; startVisit(); noteFacts(fact('Paper long')); out.push(el.innerHTML);
NOW += 90 * 60000; BASE = null; S.facts = {}; startVisit(); noteFacts(fact('Paper long')); out.push(el.innerHTML);
console.log(JSON.stringify(out));
"""
    f = tmp_path / "visit.js"
    f.write_text(script, encoding="utf-8")
    first, changed, reloaded, quiet = json.loads(subprocess.run(["node", str(f)], capture_output=True, text=True, check=True).stdout)
    assert "first look" in first
    assert "<s>Cash</s>" in changed and "Paper long" in changed
    assert "<s>Cash</s>" in reloaded            # a reload within half an hour still shows what changed
    assert "Nothing changed" in quiet


# ── Cheapest options ──────────────────────────────────────────────────────

def _chain(path: Path, rows: List[tuple]) -> str:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE chain_snapshots (symbol TEXT, snap_date TEXT, contract TEXT, type TEXT, strike REAL, expiration TEXT, bid REAL, ask REAL, "
                "iv REAL, delta REAL, theta REAL, open_interest INT, volume INT, spot REAL, snapshot_ts TEXT, source TEXT)")
    con.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,-0.05,?,10,?,'2026-12-23T21:50:00Z','cboe')", rows)
    con.commit()
    con.close()
    return str(path)


def _quote(sym: str, half: float, *, strike: float = 100.0, days: int = 30, iv: float = 0.25, delta: float = 0.52, oi: int = 500, bid: Optional[float] = None) -> tuple:
    from src.decision_hub.scenarios import RISK_FREE_RATE, bs_option_price

    mid = bs_option_price("call", 100.0, strike, days / 365.0, RISK_FREE_RATE, iv)
    exp = (dt.date(2026, 12, 23) + dt.timedelta(days=days)).isoformat()
    return (sym, "2026-12-23", f"{sym}{exp}{strike}", "call", strike, exp, mid - half if bid is None else bid, mid + half, iv, delta, oi, 100.0)


def test_cost_board_puts_the_tighter_market_first_and_leaves_bad_quotes_out(tmp_path: Path) -> None:
    from src.decision_hub.cost_board import build_cost_board

    chain = _chain(tmp_path / "chain.db", [
        _quote("WIDE", 0.40), _quote("TIGHT", 0.02), _quote("ONESIDED", 0.02, bid=0.0), _quote("THIN", 0.02, oi=3), _quote("FARAWAY", 0.02, delta=0.05)])
    days = [(dt.date(2026, 12, 23) - dt.timedelta(days=i)).isoformat() for i in range(90)]
    wave = [(d, 101.0, 99.0, 100.0 + (1.0 if i % 2 else -1.0)) for i, d in enumerate(days)]
    prices = _ohlcv(tmp_path / "px.db", {t: wave for t in ("WIDE", "TIGHT", "ONESIDED", "THIN", "FARAWAY")})
    d = build_cost_board(sessions=1, chain_db=chain, ohlcv_db=prices, today=TODAY)
    assert [r["ticker"] for r in d["rows"]] == ["TIGHT", "WIDE"]
    assert d["rows"][0]["ratio"] < d["rows"][1]["ratio"] and d["rows"][0]["spread_usd"] == pytest.approx(4.0)
    assert set(d["left_out"]["quotes"]) == {"ONESIDED", "THIN", "FARAWAY"}
    assert build_cost_board(sessions=1, budget_usd=100.0, chain_db=chain, ohlcv_db=prices, today=TODAY)["rows"] == []
    assert build_cost_board(chain_db=str(tmp_path / "none.db"), ohlcv_db=prices)["available"] is False
    with pytest.raises(ValueError):
        build_cost_board(sessions=9, chain_db=chain, ohlcv_db=prices)


def test_a_board_row_opens_that_exact_contract() -> None:
    from src.decision_hub.chain_ranker import find_long_contract, long_vehicle_id

    vid = long_vehicle_id("2027-01-08", 47.5, "put")
    assert vid == "rank_long_20270108_47p5p"
    book = {"2027-01-08": [{"strike": 47.0, "type": "put"}, {"strike": 47.5, "type": "put", "contract": "it"}]}
    hit = find_long_contract(vid, book)
    assert hit is not None and hit["contract"] == "it" and find_long_contract("rank_long_20270108_50p", book) is None


# ── Evaluate ──────────────────────────────────────────────────────────────

def test_one_trade_may_risk_the_profile_figure_up_to_the_checks_limit() -> None:
    from src.decision_hub.gate import _exit_day, trade_risk_limit

    assert trade_risk_limit(500.0, 5_000.0) == 200.0
    assert trade_risk_limit(150.0, 5_000.0) == 150.0
    assert trade_risk_limit(None, 5_000.0) == 100.0
    assert _exit_day(dt.date(2026, 12, 24), 3, "equity") == dt.date(2026, 12, 28)      # the 27th is a Sunday
    assert _exit_day(dt.date(2026, 12, 24), 3, "crypto") == dt.date(2026, 12, 27)


def test_evaluate_shows_the_answer_first_and_folds_the_working() -> None:
    from src.decision_hub.ui import DECIDE_HTML

    assert "horizon_days:3, risk_usd:''" in DECIDE_HTML
    body = DECIDE_HTML[DECIDE_HTML.index("${ctxBar}${evalAnswerHtml(d)}"):]
    assert body.count("${evalFold(") == 8
    assert 'id="b-quick-paper"' in DECIDE_HTML and "Nothing here says which way the price will go." in DECIDE_HTML
