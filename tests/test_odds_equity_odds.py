"""The stock-side Odds screen on synthetic history."""
import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from src.odds import equity_odds as eo

LED = {"studies": [{"id": eo.LEDGER_ID, "status": "VALIDATED"}]}
PASS = {"A": "PASS", "B": "PASS"}


def _hist(n=1300, seed=1, vol=0.012, end=dt.date(2026, 12, 4)):
    dates, d = [], end
    while len(dates) < n:
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d -= dt.timedelta(days=1)
    dates.reverse()
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).standard_normal(n) * vol))
    return pd.DataFrame({"date": dates, "close": c, "high": c * 1.004, "low": c * 0.996, "volume": 1e6})


def test_basic_screen_and_sizing():
    h = _hist()
    p = float(h["close"].iloc[-1])
    o = eo.build_equity_odds("SPY", h, price=p, asof=dt.date(2026, 12, 4), horizon_days=7, risk_budget_usd=300,
                             ledger=LED, verdicts=PASS, n_paths=5000)
    assert o["sessions"] == 5 and o["range"]["80"][0] < p < o["range"]["80"][1]
    assert 0.4 < o["p_up"] < 0.6 and o["evidence"]["label"] == "checked" and o["evidence"]["universe"] == "A"
    sz = o["sizing"]
    assert sz["max_position_usd"] == pytest.approx(300 / o["bad_week"]["long"])
    assert any(l.startswith("Bad week") for l in o["lines"])


def test_bull_put_spread_odds_are_ordered():
    h = _hist()
    p = float(h["close"].iloc[-1])
    sp = {"kind": "bull_put", "short": round(p * 0.95, 2), "long": round(p * 0.90, 2), "credit": 1.0, "contracts": 1}
    o = eo.build_equity_odds("SPY", h, price=p, asof=dt.date(2026, 12, 4), expiry=dt.date(2027, 1, 15), spread=sp,
                             ledger=LED, verdicts=PASS, n_paths=5000)
    s = o["spread"]
    assert s["p_touch_short"] >= s["p_finish_past_short"] >= s["p_loss"] >= s["p_max_loss"] >= 0
    assert s["max_loss_usd"] == pytest.approx((sp["short"] - sp["long"] - 1.0) * 100)
    with pytest.raises(eo.EquityOddsError):
        eo.build_equity_odds("SPY", h, price=p, asof=dt.date(2026, 12, 4), spread={**sp, "long": p})


def test_share_trade_and_earnings():
    h = _hist()
    p = float(h["close"].iloc[-1])
    dates = h["date"].tolist()
    accepted = [f"{dates[i]}T12:00:00.000Z" for i in range(400, 1290, 63)]    # reacts the same session
    o = eo.build_equity_odds("AAPL", h, price=p, asof=dt.date(2026, 12, 4), horizon_days=14, direction="bull",
                             stop_px=p * 0.95, target_px=p * 1.08, earnings_accepted=accepted,
                             next_earnings=dt.date(2026, 12, 10), ledger=LED, verdicts={"A": "PASS", "B": "FAIL"},
                             n_paths=5000)
    tr = o["trade"]
    assert tr["p_stop_touched"] >= tr["p_stop_first"] and tr["p_finish_past_stop"] <= tr["p_stop_touched"]
    assert o["earnings"]["past_reactions"] == 12 and o["earnings"]["jump_used"]
    assert tr["gap_past_stop"] is not None
    assert o["evidence"]["label"] == "failed"
    assert any("Earnings on 2026-12-10" in l for l in o["lines"])


def test_evidence_follows_the_ledger():
    assert eo.evidence("SPY", 5, {}, PASS)["label"] == "unchecked"
    assert eo.evidence("SPY", 5, LED, {"A": None, "B": None})["label"] == "unchecked"
    assert "Only 5 and 21" in eo.evidence("SPY", 30, LED, PASS)["text"]


def test_bad_inputs():
    h = _hist()
    with pytest.raises(eo.EquityOddsError):
        eo.build_equity_odds("SPY", h, price=100.0, asof=dt.date(2026, 12, 4), direction="bull", stop_px=101.0)
    with pytest.raises(eo.EquityOddsError):
        eo.build_equity_odds("SPY", h.iloc[:300], price=100.0, asof=dt.date(2026, 12, 4))
