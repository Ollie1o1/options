"""The Odds screen: plain answers from the registered model."""
import math

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import odds as od
from src.crypto_desk import odds_model as om

DAY = om.DAY_MS
LEDGER_OK = {"studies": [{"id": od.LEDGER_ID, "status": "VALIDATED"}]}


@pytest.fixture(scope="module")
def daily() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n, a, b, var = 1600, 0.1, 0.85, 0.0009
    s2, r = var, np.empty(n)
    for t in range(n):
        r[t] = math.sqrt(s2) * rng.standard_t(5) / math.sqrt(5 / 3)
        s2 = (1 - a - b) * var + a * r[t] ** 2 + b * s2
    closes = 40_000 * np.exp(np.cumsum(r))
    start = 1_600_000_000_000 // DAY * DAY
    return pd.DataFrame({"open_time_ms": [start + i * DAY for i in range(n)], "open": closes, "high": closes,
                         "low": closes, "close": closes, "volume": 1.0})


def _now(daily: pd.DataFrame) -> int:
    return int(daily["open_time_ms"].iloc[-1]) + DAY + 3_600_000


def test_screen_without_a_trade(daily):
    o = od.build_odds("btc", daily, price=50_000.0, now_ms=_now(daily), ledger=LEDGER_OK, n_paths=5000)
    lo, hi = o["range"]["bands"]["80"]
    assert lo < 50_000 < hi and o["range"]["bands"]["95"][0] < lo
    assert 0.4 < o["range"]["p_up"] < 0.6
    assert 0 <= o["regime"]["calmer_than"] <= 1
    assert {t["side"] for t in o["leverage"]} == {"long", "short"}
    for tbl in o["leverage"]:
        p = [r["p_liq"] for r in tbl["rows"]]
        assert p == sorted(p)                                    # more leverage, more liquidation
        assert tbl["max_safe_leverage"] is not None
    assert all(0 < d < 0.5 for d in o["noise_stop"].values())
    assert o["trade"] is None and o["evidence"]["label"] == "checked"
    text = " ".join(o["lines"])
    assert "Direction" in text and "1 in 20" in text and "1 time in 5" in text


def test_the_safe_leverage_is_under_the_limit(daily):
    o = od.build_odds("BTC", daily, price=50_000.0, now_ms=_now(daily), side="long", ledger=LEDGER_OK, n_paths=5000)
    tbl = o["leverage"][0]
    best = tbl["max_safe_leverage"]
    d = od._liq_frac(50_000.0, "long", best, 20)
    paths = om.simulate(om.fit_garch(om.history_returns(daily, _now(daily))), 7, n_paths=5000,
                        seed=om.seed_for("BTC", _now(daily) // DAY * DAY))
    assert d is None or od._touch_at(paths, 1, d) <= od.LIQ_LIMIT
    if best + 0.5 <= 20:
        assert od._touch_at(paths, 1, od._liq_frac(50_000.0, "long", best + 0.5, 20)) > od.LIQ_LIMIT


def test_a_trade_with_no_edge_loses_its_costs_on_average(daily):
    o = od.build_odds("BTC", daily, price=50_000.0, now_ms=_now(daily), side="long", leverage=2.0, stop_px=46_000.0,
                      target_px=56_000.0, funding_hourly=0.0000125, ledger=LEDGER_OK, n_paths=20_000)
    t = o["trade"]
    assert math.isclose(t["p_win_first"] + t["p_loss_first"] + t["p_neither"], 1.0)
    assert t["p_stop_touched"] >= t["p_loss_first"] - 1e-12
    assert t["ev_on_margin"] == -t["cost_on_margin"] < 0            # no edge: the average result is the costs
    assert t["cost_on_margin"] > 0 and not t["liq_before_stop"]
    assert t["fair_win_rate"] == pytest.approx(0.08 / (0.08 + 0.12))
    assert any("Your stop" in s for s in o["lines"]) and any("Costs" in s for s in o["lines"])


def test_liquidation_before_the_stop_is_flagged(daily):
    o = od.build_odds("BTC", daily, price=50_000.0, now_ms=_now(daily), side="long", leverage=20.0, stop_px=42_000.0,
                      ledger=LEDGER_OK, n_paths=5000)
    t = o["trade"]
    assert t["liq_before_stop"] and t["liq_px"] > 42_000
    assert any(s.startswith("Warning") for s in o["lines"])


def test_short_trades_mirror_long_ones(daily):
    o = od.build_odds("ETH", daily, price=50_000.0, now_ms=_now(daily), side="short", leverage=3.0, stop_px=54_000.0,
                      target_px=44_000.0, ledger=LEDGER_OK, n_paths=5000)
    t = o["trade"]
    assert t["liq_px"] > 50_000 and t["stop_dist"] == pytest.approx(0.08)
    assert 0 < t["p_win_first"] < 1 and 0 < t["p_loss_first"] < 1


def test_bad_inputs_are_refused(daily):
    now = _now(daily)
    with pytest.raises(od.OddsError):
        od.build_odds("BTC", daily, price=50_000.0, now_ms=now, side="long", stop_px=51_000.0)
    with pytest.raises(od.OddsError):
        od.build_odds("BTC", daily, price=50_000.0, now_ms=now, side="short", stop_px=54_000.0, target_px=55_000.0)
    with pytest.raises(od.OddsError):
        od.build_odds("BTC", daily.iloc[:500], price=50_000.0, now_ms=now)
    with pytest.raises(od.OddsError):
        od.build_odds("BTC", daily, price=50_000.0, now_ms=now, horizon_days=60)


def test_evidence_is_read_from_the_ledger():
    assert od.evidence("BTC", 7, LEDGER_OK)["label"] == "checked"
    assert od.evidence("BTC", 7, LEDGER_OK)["reliability"]
    sol = od.evidence("SOL", 7, LEDGER_OK)
    assert sol["label"] == "descriptive" and not sol["reliability"]
    assert od.evidence("BTC", 7, {})["label"] == "unchecked"
    assert od.evidence("BTC", 7, {"studies": [{"id": od.LEDGER_ID, "status": "CLOSED"}]})["label"] == "unchecked"
    assert "unchecked" in od.evidence("BTC", 14, LEDGER_OK)["text"]


def test_market_line_compares_option_odds(daily):
    o = od.build_odds("BTC", daily, price=50_000.0, now_ms=_now(daily), side="long", stop_px=46_000.0,
                      market={"p_below": 0.5, "sd_frac": 0.2, "p_touch_stop": 0.4}, ledger=LEDGER_OK, n_paths=5000)
    text = " ".join(o["lines"])
    assert "Options market: prices a bigger week" in text and "options market puts your stop" in text


# ── The live desk and the web route ──────────────────────────────────────

from tests.crypto_desk.test_live import env  # noqa: E402,F401  (pytest fixture)


def _history_until(end_ms: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 1500
    closes = 40_000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.03))
    first = (end_ms // DAY - n) * DAY
    return pd.DataFrame({"open_time_ms": [first + i * DAY for i in range(n)], "open": closes, "high": closes * 1.01,
                         "low": closes * 0.99, "close": closes, "volume": 1.0})


def test_desk_odds_use_the_cached_bitstamp_history(env):  # noqa: F811
    desk = env["desk"]
    calls = []

    def fetch(pair, start, end):
        calls.append(pair)
        return _history_until(end)

    desk.odds_history_fetch = fetch
    o = desk.coin_odds("btc", side="long", leverage=3, stop_px=None)
    assert o["coin"] == "BTC" and o["trade"] is None and calls == ["btcusd"]
    assert o["price"] == pytest.approx(float(env["client"].assets["BTC"].mark_px))
    desk.coin_odds("BTC")
    assert calls == ["btcusd"]                                       # an hour's cache


def test_desk_odds_fall_back_to_an_older_copy_when_offline(env):  # noqa: F811
    desk = env["desk"]
    desk.odds_history_fetch = lambda pair, s, e: _history_until(e)
    desk.coin_odds("ETH")
    env["clock"]["t"] += 2 * 3600

    def down(pair, s, e):
        raise RuntimeError("offline")

    desk.odds_history_fetch = down
    assert desk.coin_odds("ETH")["coin"] == "ETH"
    env["clock"]["t"] += 4 * 86_400
    with pytest.raises(Exception, match="No daily history"):
        desk.coin_odds("ETH")


def test_web_odds_route(env):  # noqa: F811
    import json as _json

    from src.crypto_desk.web import CryptoWebApp

    desk = env["desk"]
    desk.odds_history_fetch = lambda pair, s, e: _history_until(e)
    app = CryptoWebApp(desk, run_async=lambda fn: fn())
    price = float(env["client"].assets["BTC"].mark_px)
    body = {"coin": "BTC", "days": 7, "side": "long", "leverage": 2, "stop_px": price * 0.9, "target_px": price * 1.15}
    r = app.handle("POST", "/crypto/api/odds", headers={"Host": "127.0.0.1:8000", "X-Crypto-Desk": "1"},
                   body=_json.dumps(body).encode())
    d = _json.loads(r.body.decode())
    assert r.status == 200 and d["trade"]["leverage"] == 2 and d["lines"]
    bad = app.handle("POST", "/crypto/api/odds", headers={"Host": "127.0.0.1:8000", "X-Crypto-Desk": "1"},
                     body=_json.dumps({**body, "stop_px": price * 1.1}).encode())
    assert bad.status == 400 and "stop" in _json.loads(bad.body.decode())["error"]
    nope = app.handle("POST", "/crypto/api/odds", headers={"Host": "127.0.0.1:8000", "X-Crypto-Desk": "1"},
                      body=_json.dumps({"coin": "DOGE"}).encode())
    assert nope.status == 400


def test_the_page_has_the_odds_tab():
    from src.crypto_desk.web_page import CRYPTO_HTML

    assert 'id="tab-odds"' in CRYPTO_HTML and 'data-tab="odds"' in CRYPTO_HTML and "data-odds=" in CRYPTO_HTML


def test_weather_route_gives_one_line_per_major(env):  # noqa: F811
    import json as _json

    from src.crypto_desk import web as web_mod
    from src.crypto_desk.web import CryptoWebApp

    web_mod._weather_cache.clear()
    desk = env["desk"]
    desk.odds_history_fetch = lambda pair, s, e: _history_until(e)
    app = CryptoWebApp(desk, run_async=lambda fn: fn())
    r = app.handle("GET", "/crypto/api/weather", headers={"Host": "127.0.0.1:8000"})
    d = _json.loads(r.body.decode())
    assert r.status == 200 and [ln.split(":")[0] for ln in d["lines"]] == ["BTC", "ETH"]
    desk.odds_history_fetch = lambda pair, s, e: (_ for _ in ()).throw(RuntimeError("offline"))
    again = _json.loads(app.handle("GET", "/crypto/api/weather", headers={"Host": "127.0.0.1:8000"}).body.decode())
    assert again == d                                   # cached for an hour
