"""Both sides for one coin (`src/crypto_desk/coin_sides.py`). All figures are made up; nothing here uses the network."""
from __future__ import annotations

import pytest

from src.crypto_desk.coin_sides import coin_sides

LEDGER = {"studies": [{"id": i, "status": s} for i, s in (
    ("crypto-btc-trend", "LEAD"), ("crypto-eth-trend", "LEAD"), ("crypto-playbooks", "CLOSED"), ("crypto-ideas", "CLOSED"),
    ("crypto-crowding-odds-forward", "LOCKED"), ("crypto-liq-map-forward", "LOCKED"), ("crypto-intraday-levels", "LEAD"),
    ("crypto-trend-etf-paper-forward", "LOCKED"))]}


def _screen(coin="BTC", **kw):
    out = {"coin": coin, "price": 100.0, "atr_frac": 0.04, "lean": {"ret28": 0.12, "vs_sma100": 0.08, "side": "long"},
           "chart": {"daily": [{"c": 99.5}] * 10}, "micro_flow": {"funding_apr": 0.10, "flags": []}, "liq": {"status": "off"},
           "positioning": None, "levels": [], "intraday_levels": [], "gex": None, "intraday_odds": None}
    out.update(kw)
    return out


def _sides(screen=None, **kw):
    return coin_sides(screen or _screen(), ledger=LEDGER, **kw)


def _texts(rows):
    return [r["text"] for r in rows]


def test_the_trend_rule_counts_as_tested_only_when_both_halves_are_up():
    both = _sides()
    assert _texts(both["up"]) == ["Up 12% over 28 days", "8% above its 100-day average"]
    assert {x["test"]["label"] for x in both["up"]} == {"Passed part of its test"} and both["proof"].startswith("2 signs have passed")
    split = _sides(_screen(lean={"ret28": 0.12, "vs_sma100": -0.08}))
    assert split["up"][0]["test"]["label"] == "Needs both trend signs up" and split["down"][0]["test"]["label"] == "Only buying passed"
    assert split["proof"].startswith("None of them has passed")


def test_other_coins_get_no_borrowed_pass():
    s = _sides(_screen("SOL"))
    assert {x["test"]["label"] for x in s["up"]} == {"Not tested here"} and "rule" not in s["up"][0]["why"]


def test_a_coin_that_follows_bitcoin_says_which_way_bitcoin_goes():
    falling = _sides(_screen("SOL"), btc={"corr": 0.87, "ret28": -0.1, "vs_sma100": -0.2})
    assert "Bitcoin is falling, and SOL moves with it" in _texts(falling["down"]) and "0.87" in falling["down"][0]["why"]
    loose = _sides(_screen("SOL"), btc={"corr": 0.2, "ret28": -0.1, "vs_sma100": -0.2})
    assert not any("Bitcoin" in t for t in _texts(loose["down"]))
    unread = _sides(_screen("SOL"))
    assert "How closely it follows Bitcoin" in {g["what"] for g in unread["gaps"]}
    assert not any("Bitcoin" in g["what"] for g in _sides()["gaps"])


@pytest.mark.parametrize("apr,side", [(0.40, "down"), (-0.20, "up"), (0.10, "either")])
def test_funding_goes_against_the_crowded_side(apr, side):
    s = _sides(_screen(micro_flow={"funding_apr": apr, "flags": []}))
    want = {"down": "Buyers pay 40% a year to hold", "up": "Sellers pay 20% a year to hold", "either": "Holding with leverage costs buyers about 0.19% a week"}[side]
    assert want in _texts(s[side])


def test_a_short_move_against_the_trend_is_called_that():
    s = _sides(_screen(chart={"daily": [{"c": 110.0}] * 10}))
    row = next(x for x in s["down"] if "5 days" in x["text"])
    assert row["text"] == "Down 9% in the last 5 days, against the longer trend"
    assert not any("5 days" in t for t in _texts(_sides()["up"] + _sides()["down"]))          # inside a normal day


def test_large_accounts_need_a_clear_majority():
    pos = lambda share: {"cohorts": {"whale": {"long_share": share, "gross_usd": 1e7}}}  # noqa: E731
    assert "66% of the money in the largest accounts is betting on a fall" in _texts(_sides(_screen(positioning=pos(0.34)))["down"])
    split = _sides(_screen(positioning=pos(0.45)))
    assert not any("largest accounts" in t for t in _texts(split["up"] + split["down"]))


def test_level_lines_repeat_what_their_own_test_found():
    line = lambda px, finding: {"price": px, "label": "round number", "finding": finding}  # noqa: E731
    drawn = _sides(_screen(intraday_levels=[line(98.0, "DRAW"), line(103.0, "DRAW")]))
    row = next(x for x in drawn["either"] if x["text"].startswith("Between"))
    assert row["text"] == "Between $98.00 (round number) and $103.00 (round number)" and "2.0% down and 3.0% up" in row["why"]
    assert row["test"]["label"] == "Passed part of its test"
    plain = _sides(_screen(levels=[line(98.0, "NO DIFFERENCE"), line(103.0, "NO DIFFERENCE")]))
    row = next(x for x in plain["either"] if x["text"].startswith("Between"))
    assert row["test"]["label"] == "Tested, no effect" and "no more often" in row["why"]


def test_the_account_map_says_whether_it_is_still_being_read():
    assert "still being read" in next(g for g in _sides(_screen(liq={"status": "reading"}))["gaps"] if "force" in g["what"])["why"]
    ready = _sides(_screen(liq={"status": "ready", "map": {"within_usd": {"long": 3.0e8, "short": 2.5e9}}}))
    row = next(x for x in ready["either"] if "force" in x["text"])
    assert row["text"] == "$300M of buyers get closed by force below, $2.5B of sellers above" and row["test"]["label"] == "Test still running"


def test_choices_follow_the_rule_and_the_market():
    on, off, sol = _sides(), _sides(_screen(lean={"ret28": -0.1, "vs_sma100": -0.1})), _sides(_screen("SOL"))
    buy = lambda s: s["choices"][1]  # noqa: E731
    assert "The rule is on now." in buy(on)["plus"] and buy(on)["test"]["label"] == "Passed part of its test"
    assert "The rule is off now" in buy(off)["minus"] and buy(off)["test"]["label"] == "Rule is off now"
    assert "rule" not in (buy(off)["plus"] + buy(on)["minus"] + buy(sol)["plus"] + buy(sol)["minus"]).lower()
    assert any("IBIT" in c["title"] for c in on["choices"]) and not any("fund" in c["title"].lower() and "US" in c["title"] for c in sol["choices"])
    assert not any("Deribit" in c["title"] for c in sol["choices"])


def test_news_is_always_named_as_not_checked_and_an_empty_screen_still_works():
    s = _sides({"coin": "ABC", "price": None})
    assert not s["up"] and not s["down"] and "News, hacks, and new coins being released" in {g["what"] for g in s["gaps"]}


def test_the_desk_reuses_a_fresh_read_and_reports_a_failed_one():
    from src.crypto_desk.live import SIDES_FRESH_MS, CryptoDesk, DeskError

    class Asset:
        coin = "BTC"

    calls = []
    desk = CryptoDesk.__new__(CryptoDesk)
    import threading

    desk._screen_lock, desk.clock = threading.Lock(), lambda: 1_000_000.0
    now = 1_000_000_000
    desk._resolve_asset = lambda c: Asset()
    desk._last_levels_screen = {"BTC": {"asof_ms": now - 1000, "both_sides": {"headline": "kept"}}}
    desk.coin_levels = lambda c, with_map: calls.append((c, with_map)) or {"both_sides": {"headline": "new"}}
    assert desk.coin_sides("btc")["headline"] == "kept" and not calls
    desk._last_levels_screen["BTC"]["asof_ms"] = now - SIDES_FRESH_MS - 1
    assert desk.coin_sides("btc")["headline"] == "new" and calls == [("BTC", False)]
    desk.coin_levels = lambda c, with_map: {"both_sides": None}
    with pytest.raises(DeskError):
        desk.coin_sides("btc")
