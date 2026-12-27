"""The desks give one clear, consistent answer: Today, the crypto trend call, the cost check and the research gate.

Made-up prices and temporary files only. Nothing here reads or writes a real ledger.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import odds_model as core
from src.profile import UserProfile

ET = ZoneInfo("America/New_York")
REPO = Path(__file__).resolve().parents[1]


# ── O1's paper window and the yearly cost ─────────────────────────────────

@pytest.mark.parametrize("now, want", [
    (dt.datetime(2026, 12, 21, 12, 0, tzinfo=ET), "Thu 24 Dec, 12:40-13:00 ET"),    # early close before Christmas
    (dt.datetime(2026, 12, 24, 12, 50, tzinfo=ET), "Thu 24 Dec, 12:40-13:00 ET"),   # inside it
    (dt.datetime(2026, 12, 24, 13, 1, tzinfo=ET), "Thu 31 Dec, 15:40-16:00 ET"),    # missed: the next week's
])
def test_the_o1_window_is_the_weeks_last_session_not_monday(now: dt.datetime, want: str) -> None:
    from src.o1_paper import entry_window_text

    assert entry_window_text(now) == want


def test_the_currency_saving_uses_a_years_turnover_not_the_first_buy_times_twelve() -> None:
    from src.tfsa_tax import SLEEVE_ANNUAL_TURNOVER, estimate_wealthsimple_fx_economics

    year = 5_000.0 * SLEEVE_ANNUAL_TURNOVER
    fx = estimate_wealthsimple_fx_economics(account_usd=5_000.0, rebalance_turnover_usd=4_000.0, annual_turnover_usd=year)
    assert f"~${year * 0.015 - 120.0:,.0f}/yr" in json.dumps(fx)
    first_buy_times_12 = estimate_wealthsimple_fx_economics(account_usd=5_000.0, rebalance_turnover_usd=4_000.0)
    assert "~$600/yr" in json.dumps(first_buy_times_12) and "~$600/yr" not in json.dumps(fx)


# ── VIX ───────────────────────────────────────────────────────────────────

def test_the_newest_stored_vix_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.alpha import macro_plumbing as mp
    from src.data_quality import session_of

    today = dt.date.today()
    new = session_of((today - dt.timedelta(days=1)).isoformat())          # a holiday or weekend has no close of its own
    old = session_of((dt.date.fromisoformat(new) - dt.timedelta(days=1)).isoformat())
    (tmp_path / "data/odds_cache").mkdir(parents=True)
    (tmp_path / "data/macro_rates_cache.json").write_text(json.dumps({"as_of": {"VIXCLS": old}, "vixcls": 21.0}))
    (tmp_path / "data/odds_cache/vix_latest.json").write_text(json.dumps({"date": new, "vix": 17.0}))
    monkeypatch.setattr(mp, "repo_path", lambda p: str(tmp_path / p))
    assert mp._read_fresh_rates_vix() == (new, 17.0)


# ── The Today answer ──────────────────────────────────────────────────────

def _plan(**kw: Any) -> Dict[str, Any]:
    base = {"account_usd": 5_000.0, "cash_etf": "SGOV", "prices_as_of": "2026-12-18", "due": True, "due_message": "Drifted.",
            "orders": [{"action": "BUY", "ticker": "XLE", "delta_shares": 10.0, "delta_usd": 900.0, "spot": 90.0},
                       {"action": "RESERVE", "ticker": "SGOV", "target_usd": 742.0}],
            "fx_economics": {"active_annual_cost_usd": 120.0, "ws_usd_account": True}}
    return {**base, **kw}


@pytest.mark.parametrize("plan, guard, holds, state", [
    ({}, "OK", {}, "UNAVAILABLE"),
    (_plan(prices_stale=True), "OK", {"XLE": 1.0}, "STALE"),
    (_plan(), "REVIEW", {"XLE": 1.0}, "REVIEW"),
    (_plan(), "PAUSE", {}, "PAUSE"),
    (_plan(due=False), "OK", {"XLE": 1.0}, "HOLD"),
    (_plan(), "OK", {}, "START"),
    (_plan(), "OK", {"XLE": 1.0}, "REBALANCE"),
])
def test_today_gives_one_answer_for_each_state(plan: Dict[str, Any], guard: str, holds: Dict[str, float], state: str) -> None:
    from src.core_sleeve import build_today_answer

    got = build_today_answer(plan, {"state": guard}, UserProfile(core_holdings=holds))
    assert got["state"] == state and got["action"] and got["why"]
    assert "forward" not in json.dumps(got).lower()   # the sleeve's forward returns are a locked read


def test_the_yearly_cost_counts_the_fee_and_says_what_it_does_to_the_return() -> None:
    from src.core_sleeve import build_today_answer

    got = build_today_answer(_plan(), {"state": "OK"}, UserProfile(core_holdings={}))
    assert got["cost"]["pct_year"] == pytest.approx(2.83, abs=0.02)
    assert "Canadian dollars" in got["cost"]["text"] and "2.4 points" in got["history"]["text"]


def test_o1_is_paper_only_until_the_cap_and_the_account_allow_one_contract() -> None:
    from src.core_sleeve import o1_status

    small = o1_status(UserProfile(risk_budget_usd=500.0, taxable_usd=0.0), 3_072.0)
    assert small["paper_only"] and len(small["blocks"]) == 2
    assert not o1_status(UserProfile(risk_budget_usd=5_000.0, taxable_usd=50_000.0), 3_072.0)["paper_only"]
    assert o1_status(UserProfile(risk_budget_usd=5_000.0, taxable_usd=50_000.0), None)["paper_only"]


def test_decide_reads_the_same_state_as_the_desk_and_never_calls_an_unread_one_on_target(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.core_sleeve as cs
    from src.profit_loop import build_profit_loop

    monkeypatch.setattr(cs, "core_sleeve_state", lambda prof=None, **_k: {**_plan(), "sleeve_guard": {"state": "OK"}})
    assert "trades are due" in json.dumps(build_profit_loop())
    monkeypatch.setattr(cs, "core_sleeve_state", lambda prof=None, **_k: {})
    text = json.dumps(build_profit_loop())
    assert "on target" not in text and "NOT CHECKED" in text and "not checked" in text


# ── The Ghost Race stops before the sleeve's locked period ────────────────

def test_the_sleeves_line_ends_before_its_locked_period(tmp_path: Path) -> None:
    from src.equity_playbooks.ghost_race import compute_ghost_race
    from src.outlook.sleeve_guard import START
    from tests.test_phases_1_to_3 import _seed_vm_ohlcv_db

    def race(n_days: int) -> Any:
        db = tmp_path / f"eq{n_days}.db"
        _seed_vm_ohlcv_db(db, n_days=n_days)
        return compute_ghost_race(ohlcv_db=str(db), own_picks_db=str(tmp_path / "p.db"))

    across = race(430)                                # the window straddles the first locked session
    assert across.dates[-1] > START > across.vm_through and len(across.vm_outlook_sgov) < len(across.spy)
    inside = race(560)                                # every session is locked
    assert inside.dates[0] >= START and inside.vm_ret_pct is None and not inside.vm_outlook_sgov


# ── Crypto: the trend call and closed research ────────────────────────────

def _daily(drift: float, n: int = 160) -> tuple[pd.DataFrame, int, float]:
    day = 86_400_000
    end = int(dt.datetime(2026, 12, 20, tzinfo=dt.timezone.utc).timestamp() * 1000)
    px, rows = 100.0, []
    for i in range(n):
        o, px = px, px * (1 + drift)
        rows.append({"open_time_ms": end - (n - 1 - i) * day, "open": o, "high": max(o, px) * 1.01, "low": min(o, px) * 0.99,
                     "close": px, "volume": 1.0})
    return pd.DataFrame(rows), end + day + 3_600_000, px


def test_a_downtrend_says_stay_in_cash_and_names_the_price_that_changes_it() -> None:
    from src.crypto_desk.coin_call import trend_call

    df, now, px = _daily(-0.004)
    got = trend_call("BTC", df, now_ms=now, price=px)
    assert got["state"] == "CASH" and got["change_px"] > px and "Shorting is not the tested answer" in got["why"]
    up, now, px = _daily(0.004)
    assert trend_call("ETH", up, now_ms=now, price=px)["state"] == "LONG"
    assert trend_call("BTC", None, now_ms=now, price=px)["state"] == "UNAVAILABLE"


def test_the_ledger_decides_which_playbooks_are_closed(tmp_path: Path) -> None:
    from src.crypto_desk.research_gate import PLAYBOOK_STUDY, closed_playbooks

    led = tmp_path / "l.json"
    led.write_text(json.dumps({"studies": [{"id": "crypto-playbooks", "status": "CLOSED"},
                                           {"id": "crypto-microstructure", "status": "LEAD"}]}))
    got = closed_playbooks(str(led))
    assert set(got) == {k for k, v in PLAYBOOK_STUDY.items() if v == "crypto-playbooks"}
    assert closed_playbooks(str(tmp_path / "none.json")) == {}


def test_every_crypto_playbook_answers_to_a_registered_study() -> None:
    from src.crypto_desk.research_gate import PLAYBOOK_STUDY

    ids = {s["id"] for s in json.loads((REPO / "configs/research_ledger.json").read_text("utf-8"))["studies"]}
    assert set(PLAYBOOK_STUDY.values()) <= ids


def test_the_journal_refuses_a_signal_whose_test_is_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.decision_hub import engine as eng

    hub = eng.DecisionHub(journal_db=str(tmp_path / "j.db"))
    row = {"asset_class": "crypto", "symbol": "INIT", "direction": "bull", "vehicle": "hl_perp", "entry_px": 1.0,
           "max_risk_usd": 10.0, "stop_px": 0.9, "thesis": "test"}
    monkeypatch.setattr(eng, "signal_status", lambda s: {"status": "CLOSED", "title": "Funding carry", "finding": "Lost."})
    with pytest.raises(eng.DecisionHubError, match="cannot be logged"):
        hub.log_entry({**row, "signal_id": "carry"})
    monkeypatch.setattr(eng, "signal_status", lambda s: {"status": "UNTESTED", "title": "Your idea", "finding": ""})
    assert hub.log_entry(row)["id"]


class _Desk:
    def __init__(self, px: float, market_db: str) -> None:
        asset = type("A", (), {"mark_px": px})()
        self.market_db = market_db
        self.last = type("S", (), {"asof_ms": 1_766_000_000_000, "assets": {"INIT": asset}})()


def test_the_crypto_desk_sees_the_same_stop_alert_as_the_journal(tmp_path: Path) -> None:
    from src.decision_hub.journal import crypto_position_alerts, log_decision

    db = str(tmp_path / "j.db")
    assert crypto_position_alerts(_Desk(1.0, str(tmp_path / "m.db")), db_path=db) == []
    log_decision(asset_class="crypto", symbol="INIT", direction="bull", vehicle="hl_perp", source="my_idea", thesis_tag="other",
                 conviction=2, thesis="A short paper test idea.", entry_px=1.0, max_risk_usd=10.0, stop_px=0.95, db_path=db)
    assert "INIT" in json.dumps(crypto_position_alerts(_Desk(0.90, str(tmp_path / "m.db")), db_path=db))
    assert "STOP" not in json.dumps(crypto_position_alerts(_Desk(1.02, str(tmp_path / "m.db")), db_path=db)).upper()


def _walk(node: Any) -> List[Any]:
    """Every (symbol, ...) row anywhere inside the ripple graph."""
    if isinstance(node, (tuple, list)) and node and isinstance(node[0], str):
        return [node]
    kids = node.values() if isinstance(node, dict) else node if isinstance(node, (tuple, list)) else []
    return [r for k in kids for r in _walk(k)]


def test_spot_etf_advice_says_the_test_did_not_cover_it() -> None:
    from src.decision_hub.ripple_graph import RIPPLE_GRAPH

    for name in ("src/regime_router.py", "src/decision_hub/thesis_engine.py"):
        assert "ot covered by the test" in (REPO / name).read_text("utf-8"), name
    ibit = [str(row) for row in _walk(RIPPLE_GRAPH) if row[0] == "IBIT"]
    assert ibit and all("not covered by the trend test" in r for r in ibit)


# ── The cost check ────────────────────────────────────────────────────────

def _call(**kw: Any) -> Dict[str, Any]:
    from src.decision_hub.scenarios import RISK_FREE_RATE, bs_option_price

    mid = bs_option_price("call", 100.0, 100.0, 30 / 365, RISK_FREE_RATE, 0.25)
    return {"id": "c", "vehicle_kind": "long_option", "available": True, "name": "Long 100 call", "is_real_quote": True, "is_credit": False,
            "opt_type": "call", "strike": 100.0, "mid": mid, "half_spread": 0.05, "iv": 0.25, "dte": 30, "chain_spot": 100.0,
            "quote_as_of": "2026-12-21", "one_contract_cost_usd": mid * 100, **kw}


def _paths(n: int = 4_000) -> core.Paths:
    rng = np.random.default_rng(3)
    close = np.cumsum(rng.normal(0.0, 0.01, (n, 3)), axis=1)
    return core.Paths(close, np.maximum(close, 0.0) + 0.002, np.minimum(close, 0.0) - 0.002, np.full((n, 3), 1e-4))


def _check(vehicles: List[Dict[str, Any]], selected: str = "c", direction: str = "bull", **kw: Any) -> Dict[str, Any]:
    from src.decision_hub.cost_check import build_cost_check

    return build_cost_check("SPY", direction=direction, vehicles=vehicles, selected_id=selected, commission=0.75,
                            today=dt.date(2026, 12, 22), odds=lambda _t, _d: (_paths(), "2026-12-18", None), **kw)


def test_the_break_even_move_really_pays_for_the_round_trip() -> None:
    from src.decision_hub.cost_check import break_even_move
    from src.decision_hub.scenarios import RISK_FREE_RATE, bs_option_price

    v = _call()
    move, flat = break_even_move(v, sign=1.0, elapsed_days=1, commission=0.75)
    assert move is not None and move > 0 and flat < 0
    sold = bs_option_price("call", 100 * (1 + move), 100.0, 29 / 365, RISK_FREE_RATE, 0.25) - 0.05
    assert sold == pytest.approx(v["mid"] + 0.05 + 2 * 0.0075, abs=1e-4)


def test_a_wider_spread_or_a_longer_wait_needs_a_bigger_move() -> None:
    from src.decision_hub.cost_check import break_even_move

    base = break_even_move(_call(), sign=1.0, elapsed_days=1, commission=0.75)[0]
    assert base is not None
    assert (break_even_move(_call(half_spread=0.20), sign=1.0, elapsed_days=1, commission=0.75)[0] or 0) > base
    assert (break_even_move(_call(), sign=1.0, elapsed_days=3, commission=0.75)[0] or 0) > base


def test_a_put_needs_a_fall_and_a_spread_has_two_legs_of_fees() -> None:
    from src.decision_hub.scenarios import RISK_FREE_RATE, bs_option_price

    mid = bs_option_price("put", 100.0, 100.0, 30 / 365, RISK_FREE_RATE, 0.25)
    got = _check([_call(opt_type="put", mid=mid)], direction="bear")
    assert got["available"] and all(r["move_frac"] < 0 and r["price"] < 100 for r in got["rows"])
    one, two = _check([_call()]), _check([_call(strike=None, long_strike=100.0, short_strike=105.0, mid=2.0)])
    assert two["trade_cost_usd"] == pytest.approx(one["trade_cost_usd"] + 1.5)


def test_no_real_quote_means_no_answer() -> None:
    assert _check([_call(is_real_quote=False)])["available"] is False
    assert _check([_call(quote_as_of=None)])["available"] is False


def test_shares_are_compared_with_a_quoted_long_option() -> None:
    got = _check([{"id": "shares", "vehicle_kind": "shares", "available": True}, _call()], selected="shares")
    assert got["available"] and got["is_comparison"] and got["vehicle_id"] == "c"


def test_the_failed_odds_are_labelled_and_high_reach_chances_are_not_shown() -> None:
    from src.decision_hub.cost_check import REACH_SHOWN_BELOW

    got = _check([_call()])
    assert got["evidence"]["label"] == "failed" and "SHORT_HORIZON" in got["evidence"]["doc"]
    assert got["rows"][0]["reach_untrusted"] and got["rows"][0]["p_reach"] is None and got["rows"][0]["p_close"] is not None
    far = _check([_call(half_spread=1.2)])["rows"][0]
    assert far["p_reach"] is not None and far["p_close"] <= far["p_reach"] < REACH_SHOWN_BELOW


def test_an_option_that_expires_first_or_an_old_quote_is_called_out() -> None:
    got = _check([_call(dte=1)])
    assert got["rows"][-1]["move_frac"] is None and got["rows"][-1]["p_close"] is None
    assert _check([_call(quote_as_of="2026-12-10")])["quote_old"] and not got["quote_old"]


# ── The pages ─────────────────────────────────────────────────────────────

_RUN = r"""
const fs = require('fs'), vm = require('vm');
const [src, call] = [fs.readFileSync(process.argv[2], 'utf8'), JSON.parse(fs.readFileSync(process.argv[3], 'utf8'))];
const noop = () => {}, byId = {};
const el = () => ({innerHTML: '', textContent: '', value: '', style: {}, dataset: {}, classList: {toggle: noop, add: noop, remove: noop},
  setAttribute: noop, getAttribute: () => null, addEventListener: noop, querySelector: () => el(), querySelectorAll: () => [], focus: noop});
const ctx = {console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, Set, Map, Promise, isFinite, isNaN, parseFloat, parseInt,
  encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop, setInterval: () => 0, clearInterval: noop, requestAnimationFrame: noop,
  innerWidth: 1440, localStorage: {getItem: () => null, setItem: noop}, location: {hash: '', search: '', href: ''}, history: {replaceState: noop}, URLSearchParams,
  matchMedia: () => ({matches: false, addEventListener: noop}), addEventListener: noop, fetch: () => new Promise(noop),
  document: {documentElement: el(), body: el(), activeElement: el(), getElementById: i => (byId[i] || (byId[i] = el())), createElement: el,
    querySelector: () => el(), querySelectorAll: () => [], addEventListener: noop}};
ctx.window = ctx; vm.createContext(ctx);
try { vm.runInContext(src, ctx); } catch (e) { if (!ctx[call.fn]) throw e; }
const out = ctx[call.fn](...call.args);
process.stdout.write(call.el ? byId[call.el].innerHTML : out);
"""


def _render(tmp_path: Path, html: str, fn: str, args: List[Any], el: Optional[str] = None) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    (tmp_path / "p.js").write_text(html.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    (tmp_path / "c.json").write_text(json.dumps({"fn": fn, "args": args, "el": el}), encoding="utf-8")
    (tmp_path / "r.js").write_text(_RUN, encoding="utf-8")
    res = subprocess.run([node, str(tmp_path / "r.js"), str(tmp_path / "p.js"), str(tmp_path / "c.json")], capture_output=True, text=True,
                         encoding="utf-8")
    assert res.returncode == 0, res.stderr[-1500:]
    assert "NaN" not in res.stdout and "undefined" not in res.stdout, res.stdout
    return res.stdout


def test_evaluate_shows_the_cost_check(tmp_path: Path) -> None:
    from src.decision_hub.ui import DECIDE_HTML

    out = _render(tmp_path, DECIDE_HTML, "costCheckHtml", [_check([_call()])])
    assert "ODDS FAILED CHECK" in out and "Not reliable" in out and "must rise" in out
    assert "No real option quote" in _render(tmp_path, DECIDE_HTML, "costCheckHtml", [_check([])])


def test_the_today_card_shows_the_order_and_keeps_o1_on_paper(tmp_path: Path) -> None:
    from src.core_sleeve import build_today_answer, o1_status
    from src.web_terminal import TERMINAL_HTML

    prof = UserProfile(core_holdings={}, risk_budget_usd=500.0, taxable_usd=0.0)
    answer = {**build_today_answer(_plan(), {"state": "OK"}, prof), "o1": o1_status(prof, 3_072.0)}
    out = _render(tmp_path, TERMINAL_HTML, "renderTodayAnswer", [answer], el="t-answer")
    assert "Start the core sleeve" in out and "XLE" in out and "PAPER ONLY" in out


def test_the_crypto_page_leads_with_the_trend_call_and_folds_the_high_risk_bets(tmp_path: Path) -> None:
    from src.crypto_desk.coin_call import trend_call
    from src.crypto_desk.ui import CRYPTO_HTML

    df, now, px = _daily(-0.004)
    out = _render(tmp_path, CRYPTO_HTML, "trendCallHtml", [[trend_call("BTC", df, now_ms=now, price=px)]])
    assert "CASH" in out and "What would change it" in out
    assert '<details' in CRYPTO_HTML and 'id="hr-drawer"' in CRYPTO_HTML and "Test closed" in CRYPTO_HTML
