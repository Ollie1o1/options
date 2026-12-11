"""The Levels screen payload: levels with touch chances, the map, walls, the pullback plan and its sentences."""
from __future__ import annotations

import numpy as np
import pytest

from src.crypto_desk import levels as lv
from src.crypto_desk import levels_screen as ls
from src.crypto_desk import liq_map as lm
from src.crypto_desk import odds_model as om

DAY_MS = lv.DAY_MS
TODAY = 20_430  # 2025-12-08, a Monday


def trend_bars(n=260, drift=0.01, amp=0.12, period=16.0, start_px=50.0):
    i = np.arange(n)
    c = start_px * np.exp(drift * i) * (1.0 + amp * np.sin(i * 2 * np.pi / period))
    o = np.r_[c[0], c[:-1]]
    return lv.Bars(day=np.arange(TODAY - n, TODAY, dtype=np.int64), open=o, high=np.maximum(o, c) * 1.01,
                   low=np.minimum(o, c) * 0.99, close=c)


def paths():
    fit = om.GarchFit(0.1, 0.85, 0.0, 0.0009, 0.0009, np.array([-1.0, 1.0]), False, 1000)
    return om.simulate(fit, 7, n_paths=2000, seed=3)


def screen(**kw):
    b = trend_bars()
    price = float(b.close[-1])
    base = dict(price=price, now_ms=TODAY * DAY_MS + 3_600_000, paths=paths(), equity_usd=10_000.0, risk_pct=1.0,
                max_leverage=20, leverage_cap=10.0)
    base.update(kw)
    return ls.build_screen("SYN", b, **base)


def test_levels_have_labels_distances_and_touch_chances():
    s = screen()
    assert s["levels"], "a swinging trend leaves unswept highs and lows"
    for x in s["levels"]:
        assert x["dist_atr"] <= 6.0 + 1e-9
        assert 0.0 <= x["p_touch"] <= 1.0
        assert x["label"]
        assert (x["price"] > s["price"]) == x["above"]


def test_no_paths_means_no_touch_chances():
    s = screen(paths=None)
    assert all(x["p_touch"] is None for x in s["levels"])
    assert not any("model's paths" in line for line in s["lines"][1:3])


def test_lean_long_plan_uses_lead_risk_and_safe_leverage():
    s = screen()
    assert s["lean"]["side"] == "long"
    p = s["plan"]
    if p is None:
        pytest.skip("no fresh leg on this synthetic day")
    assert p["tier"] == "LEAD" and p["risk_pct"] == 1.0 and not p["risk_capped"]
    assert p["stop"] < p["limit"] < p["target"]
    assert p["max_safe_leverage"] is None or p["max_safe_leverage"] >= 1.0
    assert p["notional_usd"] == pytest.approx(10_000 * 0.01 / p["stop_frac"])


def test_short_plan_risk_is_capped(monkeypatch):
    leg = lv.Leg("short", 120.0, TODAY - 15, 100.0, TODAY - 3, 110.0, 122.0, 20.0, 4.0)
    p = ls.pullback_plan(leg, price=105.0, paths=paths(), seed=1, equity_usd=10_000.0, risk_pct=2.0, max_leverage=20,
                         leverage_cap=None)
    assert p["tier"] == "FAILED" and p["risk_pct"] == 0.5 and p["risk_capped"]
    assert p["state"] == "waiting"
    assert p["p_target_first"] is not None and p["p_stop_first"] is not None


def test_liquidation_clusters_get_touch_chances_and_a_sentence():
    b = trend_bars()
    price = float(b.close[-1])
    a = lv.atr(b.upto(TODAY)) or 1.0
    m = lm.build_map("SYN", [lm.Position("SYN", True, 5e6, price - a), lm.Position("SYN", False, 4e6, price + 2 * a)],
                     price=price, atr=a, oi_usd=1e8)
    s = screen(liq={"status": "ready", "map": m, "accounts": 1200, "accounts_read": 1190})
    cl = s["liq"]["map"]["clusters"]
    assert len(cl) == 2 and all(c["p_touch"] is not None for c in cl)
    assert any("Hyperliquid liquidations" in line and "of longs" in line and "of shorts" in line for line in s["lines"])
    snap = ls.snapshot_payload(s, paths())
    assert snap is not None and len(snap["clusters"]) == 2 and snap["controls"]
    assert all(set(c) == {"px", "p"} for c in snap["controls"])


def test_snapshot_needs_a_map_and_reading_status_is_said():
    s = screen(liq={"status": "reading", "progress": [300, 1200]})
    assert ls.snapshot_payload(s, paths()) is None
    assert any("300 of 1200" in line for line in s["lines"])


def test_walls_outside_reach_are_dropped():
    s = screen(walls=[{"px": 1e12, "side": "ask", "usd": 1e6, "classification": "structural_shelf"},
                      {"px": float(trend_bars().close[-1]) * 1.001, "side": "ask", "usd": 2e6,
                       "classification": "concentrated_spoofable"}])
    assert len(s["walls"]) == 1
    assert any("easy to pull" in line for line in s["lines"])


def test_evidence_sentences_follow_the_registered_readings():
    s = screen()
    assert "not touched more often than volatility alone says" in s["evidence"]["h1_text"]
    assert s["lines"][-1].startswith("Direction is never forecast")


def test_too_little_history_raises():
    b = trend_bars(n=20)
    with pytest.raises(ls.ScreenError):
        ls.build_screen("SYN", b, price=float(b.close[-1]), now_ms=TODAY * DAY_MS)


def test_k_prefixed_coin_preserves_canonical_case():
    for raw in ("kPEPE", "kpepe", "KPEPE"):
        s = ls.build_screen(raw, trend_bars(), price=float(trend_bars().close[-1]), now_ms=TODAY * DAY_MS + 3_600_000)
        assert s["coin"] == "kPEPE"


def test_pullback_plan_uses_tiered_margin_table_and_waiting_vol_wording():
    from src.crypto_desk.pricing import MarginTable, MarginTier

    leg = lv.Leg("long", 90.0, TODAY - 15, 110.0, TODAY - 3, 100.0, 95.0, 20.0, 4.0)
    strict = MarginTable(1, "strict", (MarginTier(0.0, 20), MarginTier(50_000.0, 3)))
    flat = MarginTable.from_max_leverage(20)
    p_flat = ls.pullback_plan(leg, price=105.0, paths=paths(), seed=1, equity_usd=500_000.0, risk_pct=1.0,
                              max_leverage=20, leverage_cap=None, margin_table=flat)
    p_strict = ls.pullback_plan(leg, price=105.0, paths=paths(), seed=1, equity_usd=500_000.0, risk_pct=1.0,
                                max_leverage=20, leverage_cap=None, margin_table=strict)
    assert p_flat["max_safe_leverage"] > p_strict["max_safe_leverage"]
    # Verify plain_lines notes today's volatility when still waiting for entry
    s = screen()
    if s["plan"] and s["plan"]["state"] == "waiting":
        assert any("today's volatility" in line for line in s["lines"])


def test_levels_carry_report_card_grades():
    s = screen()
    for x in s["levels"]:
        assert x["card_key"] in ("line:day_hl", "line:week_hl", "line:daily_key")
        assert x["grade"]
    assert ls.line_card_key(["swing_high"]) == "line:daily_key"
    # The intraday holdout measured previous-day highs/lows (LEAD: they break more), so that card now wins ...
    assert ls.line_card_key(["pdh"]) == "line:day_hl"
    # ... while last week's (NO DIFFERENCE) ties with the daily study and the specific card wins the tie.
    assert ls.line_card_key(["pwh"]) == "line:week_hl"


def test_specific_card_wins_when_measured(monkeypatch):
    from src.crypto_desk import report_cards as rc

    monkeypatch.setitem(rc.CARDS, "line:day_hl", dict(rc.CARDS["line:day_hl"], grade="LEAD"))
    monkeypatch.setitem(rc.CARDS, "line:week_hl", dict(rc.CARDS["line:week_hl"], grade="NO DIFFERENCE"))
    assert ls.line_card_key(["pdh"]) == "line:day_hl"
    assert ls.line_card_key(["pwl", "swing_low"]) == "line:week_hl"          # ties go to the specific card


def test_daily_key_card_reflects_the_daily_study():
    from src.crypto_desk import report_cards as rc

    card = rc.lookup("line:daily_key")
    assert card["grade"] == "NO DIFFERENCE" and card["study"] == "crypto-levels"


def test_grade_rank_puts_measured_edges_first():
    assert ls.grade_rank("LEAD") < ls.grade_rank("NO DIFFERENCE") < ls.grade_rank("UNTESTED")


def test_cli_levels_panel_shows_each_line_grade():
    import io as _io

    from rich.console import Console

    from src.crypto_desk import render as r
    from src.crypto_desk.payload import clean

    buf = _io.StringIO()
    Console(file=buf, width=160, color_system=None).print(r.levels_panel(clean(screen())))
    import re

    out = buf.getvalue()
    assert re.search(r"\[(DRAW|BREAKS|NO DIFFERENCE|UNTESTED|FAILED)\]", out)
    assert "[LEAD]" not in out                     # a bare LEAD hides whether the line draws or breaks


def test_screen_carries_the_setup_and_model_cards_for_the_page():
    s = screen()
    assert s["cards"]["sweep_reclaim"]["grade"] == "FAILED"
    assert s["cards"]["cascade"]["grade"] == "NO DIFFERENCE"
    assert s["cards"]["session_odds"]["grade"] == "FAILED"


def test_sweep_sentence_uses_the_measured_tier():
    from src.crypto_desk import report_cards as rc

    assert ls.sweep_tier() == rc.lookup("setup:sweep_reclaim")["grade"] == "FAILED"


def test_intraday_draw_levels_are_attached_when_15m_candles_are_provided():
    import pandas as pd

    b = trend_bars()
    price = float(b.close[-1])
    now_ms = TODAY * DAY_MS + 3_600_000
    n = 96 * 3
    t = now_ms - n * 900_000 + np.arange(n, dtype=np.int64) * 900_000
    c15 = pd.DataFrame({"open_time_ms": t, "open": price, "high": price * 1.002, "low": price * 0.998, "close": price})
    s = screen(candles_15m=c15)
    ilv = s["intraday_levels"]
    assert any(x["kind"] == "round" and x["finding"] == "DRAW" and x["card_key"] == "line:round" for x in ilv)
    assert all(x["kind"] in ("equal_1h", "round") for x in ilv)



def test_line_findings_say_draw_or_breaks():
    from src.crypto_desk import report_cards as rc

    assert rc.lookup("line:equal_1h")["finding"] == "DRAW"
    assert rc.lookup("line:day_hl")["finding"] == "BREAKS"
    assert rc.lookup("line:week_hl")["finding"] == "NO DIFFERENCE"
    s = screen()
    assert all(x["finding"] for x in s["levels"])
