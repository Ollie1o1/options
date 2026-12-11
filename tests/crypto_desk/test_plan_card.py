"""Plan card: target-before-stop odds against the no-lean and break-even numbers, plus sizing (pure, made-up data)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import plan_card as pc
from src.crypto_desk import report_cards as rc

HOUR_MS = 3_600_000
NOW_MS = 1_765_000_000_000 // HOUR_MS * HOUR_MS


def hourly(n: int = 720, sd: float = 0.008, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, sd, n)))
    t = NOW_MS - (n + 1) * HOUR_MS + np.arange(n) * HOUR_MS
    return pd.DataFrame({"open_time_ms": t, "open": closes, "high": closes, "low": closes, "close": closes})


def inp(**kw) -> pc.PlanInputs:
    base = dict(coin="BTC", side="long", entry=100.0, stop=99.5, target=101.5, hold_hours=24.0, risk_pct=0.5,
                equity_usd=10_000.0)
    base.update(kw)
    return pc.PlanInputs(**base)


def card(**kw) -> dict:
    h = kw.pop("hourly", hourly())
    return pc.build_plan_card(inp(**kw), hourly=h, now_ms=NOW_MS, n_paths=4000)


def test_geometry_baseline_3r_is_25pct():
    g = card()["geometry"]
    assert g["reward_r"] == pytest.approx(3.0)
    assert g["p_target_no_lean"] == pytest.approx(0.25)
    assert g["stop_dist"] == pytest.approx(0.005)


def test_break_even_with_fees_3r():
    be = card()["break_even"]                        # maker entry 1.5 + taker stop 4.5 + 2 x 2 bps slip = 10 bps
    assert be["cost_frac"] == pytest.approx(0.0010)
    assert be["cost_r"] == pytest.approx(0.2)
    assert be["win_share"] == pytest.approx(0.30)


def test_no_lean_close_to_geometry_on_driftless_paths():
    c = card(stop=99.0, target=103.0, hold_hours=168.0)
    nl = c["no_lean"]
    assert nl["available"] is True
    assert nl["p_target"] + nl["p_stop"] + nl["p_neither"] == pytest.approx(1.0)
    assert nl["win_share_decided"] == pytest.approx(0.25, abs=0.03)


def test_wrong_side_stop_raises():
    with pytest.raises(pc.PlanError):
        card(stop=100.5)
    with pytest.raises(pc.PlanError):
        card(target=99.0)


def test_short_mirrors_long():
    lg = card()
    sh = card(side="short", stop=100.5, target=98.5)
    assert sh["geometry"]["p_target_no_lean"] == pytest.approx(lg["geometry"]["p_target_no_lean"])
    assert sh["break_even"]["win_share"] == pytest.approx(lg["break_even"]["win_share"])
    assert sh["no_lean"]["win_share_decided"] == pytest.approx(lg["no_lean"]["win_share_decided"], abs=0.04)


def test_size_one_percent_half_percent_stop(monkeypatch):
    monkeypatch.setitem(rc.CARDS, "setup:test", dict(rc.CARDS["setup:sweep_reclaim"], grade="LEAD"))
    s = card(risk_pct=1.0, context_key="setup:test")["size"]
    assert s["risk_usd"] == pytest.approx(100.0)
    assert s["notional_usd"] == pytest.approx(100.0 / 0.006)        # risk covers the stop and the fees
    assert s["account_multiple"] == pytest.approx(1.6667, abs=1e-3)
    assert s["risk_capped"] is False


def test_untested_caps_risk_at_half_percent():
    c = card(risk_pct=2.0)
    assert c["measured"]["grade"] == "UNTESTED"
    assert c["size"]["risk_usd"] == pytest.approx(50.0)
    assert c["size"]["risk_capped"] is True


def test_short_history_marks_no_lean_unavailable_but_sizes():
    c = card(hourly=hourly(n=100))
    assert c["no_lean"]["available"] is False
    assert c["size"]["notional_usd"] > 0
    assert c["break_even"]["win_share"] == pytest.approx(0.30)


def test_hold_over_168_raises():
    with pytest.raises(pc.PlanError):
        card(hold_hours=169.0)


def test_liquidation_sits_beyond_three_stop_distances():
    s = card()["size"]
    assert s["safe_leverage"] >= 1.0
    assert s["liq_px_at_safe"] is not None
    assert (100.0 - s["liq_px_at_safe"]) >= 3 * 0.5 - 1e-9


def test_provenance_has_seed_asof_and_labels():
    p = card()["provenance"]
    assert p["as_of_ms"] == NOW_MS
    assert isinstance(p["seed"], int)
    assert p["model_grade"] == rc.CARDS["session_odds"]["grade"]
    assert "funding" in p["excluded"]


def test_verdict_untested_says_geometry():
    v = card()["verdict"]
    assert "geometry" in v.lower()


def test_lookup_unknown_key_is_untested():
    assert rc.lookup(None)["grade"] == "UNTESTED"
    assert rc.lookup("line:nope")["grade"] == "UNTESTED"


def test_verdict_says_the_model_is_rough_when_its_check_failed():
    c = card()
    assert c["no_lean"]["grade"] == "FAILED"
    assert "too narrow" in c["verdict"]


def test_session_odds_label_reads_failed_from_the_ledger():
    from src.odds import labels

    assert labels.label("crypto_intraday_odds")["status"] == "failed"


def test_a_measured_line_never_lifts_the_risk_cap(monkeypatch):
    monkeypatch.setitem(rc.CARDS, "line:day_hl", dict(rc.CARDS["line:day_hl"], grade="LEAD", finding="BREAKS",
                                                     sentence="Broke through more often than other prices."))
    c = card(risk_pct=1.0, context_key="line:day_hl")
    assert c["size"]["risk_usd"] == pytest.approx(50.0) and c["size"]["risk_capped"] is True
    assert "Broke through more often" in c["verdict"]


def test_report_cards_follow_the_intraday_levels_holdout():
    assert rc.lookup("line:equal_1h")["grade"] == "LEAD" and rc.lookup("line:equal_1h")["touch"]["finding"] == "DRAW"
    assert rc.lookup("line:round")["grade"] == "LEAD"
    assert rc.lookup("line:est_liq")["grade"] == "LEAD"
    assert rc.lookup("line:day_hl")["grade"] == "LEAD" and rc.lookup("line:day_hl")["hold"]["finding"] == "BREAKS"
    assert rc.lookup("line:week_hl")["grade"] == "NO DIFFERENCE"
    assert rc.lookup("line:swing_1h")["grade"] == "NO DIFFERENCE"
    assert rc.lookup("setup:sweep_reclaim")["grade"] == "FAILED"
    assert rc.lookup("setup:cascade")["grade"] == "NO DIFFERENCE"


def test_card_reports_the_target_lines_grade_without_changing_the_odds():
    a = card()
    b = card(target_key="line:equal_1h", risk_pct=1.0)
    assert b["measured_target"]["grade"] == "LEAD"
    assert b["no_lean"]["p_target"] == a["no_lean"]["p_target"]          # history informs, never edits the odds
    assert "Target line" in b["verdict"]
    assert b["size"]["risk_capped"] is True                              # a line never lifts the cap
