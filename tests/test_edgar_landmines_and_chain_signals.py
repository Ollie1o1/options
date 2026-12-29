"""Offline math & parser tests for EDGAR landmines, implied borrow rate, and skew velocity."""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, List

from src.alpha.edgar_events import (
    LANDMINE_EVENT_TYPES,
    load_edgar_landmines,
    load_ticker_edgar_landmines,
    refresh_edgar_events,
)
from src.alpha.options_for_shares import (
    HTB_BORROW_THRESHOLD_PCT,
    compute_skew_velocity,
    compute_term_slope_vp,
    estimate_implied_borrow_pct,
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_price(opt_type: str, s: float, k: float, t: float, r: float, q: float, sigma: float) -> float:
    d1 = (math.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    if opt_type == "call":
        return s * math.exp(-q * t) * _norm_cdf(d1) - k * math.exp(-r * t) * _norm_cdf(d2)
    return k * math.exp(-r * t) * _norm_cdf(-d2) - s * math.exp(-q * t) * _norm_cdf(-d1)


def _synthetic_chain(
    *,
    spot: float = 100.0,
    snap_date: str = "2026-12-20",
    r: float = 0.045,
    div_yield: float = 0.0,
    borrow: float = 0.0,
    sigma_front: float = 0.30,
    sigma_back: float = 0.30,
    half_spread: float = 0.02,
) -> List[Dict[str, Any]]:
    d0 = dt.date.fromisoformat(snap_date)
    q_total = div_yield + borrow
    rows: List[Dict[str, Any]] = []
    for dte, sig in ((30, sigma_front), (60, sigma_back)):
        exp = (d0 + dt.timedelta(days=dte)).isoformat()
        t = dte / 365.0
        for strike in (98.0, 100.0, 102.0):
            for ot in ("call", "put"):
                mid = _bs_price(ot, spot, strike, t, r, q_total, sig)
                rows.append({
                    "type": ot,
                    "strike": strike,
                    "expiration": exp,
                    "bid": max(0.01, mid - half_spread),
                    "ask": mid + half_spread,
                    "iv": sig,
                    "spot": spot,
                })
    return rows


def test_implied_borrow_recovers_zero_for_dividend_payer() -> None:
    rows = _synthetic_chain(div_yield=0.025, borrow=0.0)
    est = estimate_implied_borrow_pct(rows, 100.0, "2026-12-20", risk_free_rate=0.045, div_yield=0.025)
    assert est is not None
    assert abs(est - 0.0) < 0.15


def test_implied_borrow_recovers_htb_rate_accurately() -> None:
    rows = _synthetic_chain(div_yield=0.0, borrow=0.12)
    est = estimate_implied_borrow_pct(rows, 100.0, "2026-12-20", risk_free_rate=0.045, div_yield=0.0)
    assert est is not None
    assert abs(est - 12.0) < 0.15
    assert est >= HTB_BORROW_THRESHOLD_PCT


def test_implied_borrow_blocks_unmodeled_ex_div_and_wide_spreads() -> None:
    rows = _synthetic_chain(div_yield=0.0, borrow=0.12)
    assert estimate_implied_borrow_pct(rows, 100.0, "2026-12-20", has_ex_div_in_window=True) is None

    wide_rows = _synthetic_chain(div_yield=0.0, borrow=0.12, half_spread=1.00)
    assert estimate_implied_borrow_pct(wide_rows, 100.0, "2026-12-20") is None


def test_term_slope_and_skew_velocity_with_earnings_guard() -> None:
    rows_inv = _synthetic_chain(sigma_front=0.45, sigma_back=0.30)
    slope = compute_term_slope_vp(rows_inv, 100.0, "2026-12-20")
    assert slope is not None and abs(slope - 15.0) < 0.1

    # Too few points -> NONE
    short_hist = [("2026-12-10", 0.0, 2.0, -1.0), ("2026-12-11", 0.1, 2.1, -1.0)]
    assert compute_skew_velocity(short_hist)["skew_velocity_label"] == "NONE"

    # Term inversion outside earnings -> flagged
    hist = [
        ("2026-12-01", 0.0, 3.0, -1.0),
        ("2026-12-02", 0.1, 3.1, -0.8),
        ("2026-12-03", -0.1, 2.9, -1.1),
        ("2026-12-04", 0.0, 3.0, -0.9),
        ("2026-12-05", 0.1, 3.0, -1.0),
        ("2026-12-08", 0.0, 3.1, +5.5),
    ]
    v_non_earn = compute_skew_velocity(hist, days_to_earnings=60)
    assert v_non_earn["skew_velocity_label"] == "TERM_INVERT_NON_EARNINGS"
    assert v_non_earn["earnings_in_front_window"] is False

    # Same inversion inside 35d earnings window -> strictly suppressed
    v_earn = compute_skew_velocity(hist, days_to_earnings=10)
    assert v_earn["skew_velocity_label"] == "NONE"
    assert v_earn["earnings_in_front_window"] is True

    # Sudden bullish call skew surge outside earnings
    hist_call = [
        ("2026-12-01", 0.1, 3.0, -1.0),
        ("2026-12-02", 0.0, 3.0, -1.0),
        ("2026-12-03", -0.1, 3.1, -1.0),
        ("2026-12-04", 0.2, 2.9, -1.0),
        ("2026-12-05", 0.0, 3.0, -1.0),
        ("2026-12-08", 3.5, 2.8, -0.8),
    ]
    assert compute_skew_velocity(hist_call, days_to_earnings=None)["skew_velocity_label"] == "CALL_SKEW_SURGE"

    # Sudden put smirk surge outside earnings
    hist_put = [
        ("2026-12-01", 0.0, 3.0, -1.0),
        ("2026-12-02", 0.0, 3.1, -1.0),
        ("2026-12-03", 0.0, 2.9, -1.0),
        ("2026-12-04", 0.0, 3.0, -1.0),
        ("2026-12-05", 0.0, 3.0, -1.0),
        ("2026-12-08", -0.5, 8.2, -0.5),
    ]
    assert compute_skew_velocity(hist_put, days_to_earnings=50)["skew_velocity_label"] == "PUT_SMIRK_SURGE"


def test_edgar_landmines_refresh_and_severity_ordering(tmp_path) -> None:
    db = str(tmp_path / "edgar_events.db")

    def fake_get(url: str) -> Dict[str, Any]:
        today_s = dt.date.today().isoformat()
        if "4.02" in url:
            return {"hits": {"hits": [{"_source": {
                "adsh": "0001-26-0001", "file_date": today_s, "form": "8-K",
                "display_names": ["RISK CORP (RISK) (CIK 0000111111)"],
            }}]}}
        if "424B5" in url:
            return {"hits": {"hits": [{"_source": {
                "adsh": "0001-26-0002", "file_date": today_s, "form": "424B5",
                "display_names": ["DILUTE INC (DILU) (CIK 0000222222)"],
            }}, {"_source": {
                "adsh": "0001-26-0003", "file_date": today_s, "form": "424B5",
                "display_names": ["PRIVATE CO (CIK 0000999999)"],
            }}]}}
        if "5.02" in url:
            return {"hits": {"hits": [{"_source": {
                "adsh": "0001-26-0004", "file_date": today_s, "form": "8-K",
                "display_names": ["RISK CORP (RISK) (CIK 0000111111)"],
            }}]}}
        return {"hits": {"hits": []}}

    res = refresh_edgar_events(db_path=db, buyback_tickers=(), getter=fake_get)
    assert res["errors"] == []
    assert res["unresolved_count"] == 1
    assert res["saved"] == 4

    lms = load_edgar_landmines(db_path=db, max_age_days=30)
    # Unresolved PRIVATE CO is excluded; RESTATEMENT_8K_402 sorts before EXEC_DEPARTURE & DILUTION_424B5
    assert [e.event_type for e in lms] == ["RESTATEMENT_8K_402", "EXEC_DEPARTURE_8K_502", "DILUTION_424B5"]
    assert all(e.event_type in LANDMINE_EVENT_TYPES for e in lms)

    risk_lms = load_ticker_edgar_landmines("RISK", db_path=db, max_age_days=30)
    assert [e.event_type for e in risk_lms] == ["RESTATEMENT_8K_402", "EXEC_DEPARTURE_8K_502"]
