"""Exhaustive offline tests for Phase 2 `src.crypto_desk.pred_bridge` and Kalshi/RND extensions."""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.crypto_desk.pred_bridge import (
    BARRIER_DIVERGENCE_THRESHOLD_PTS,
    EXACT_EXPIRY_DIVERGENCE_THRESHOLD_PTS,
    KALSHI_CRYPTO_SERIES,
    PredMarketContract,
    assess_macro_catalyst_throttle,
    build_deribit_surface,
    classify_crypto_contract,
    extract_yes_clob_token_id,
    fetch_kalshi_markets,
    fetch_polymarket_markets,
    gbm_one_touch_lower,
    gbm_one_touch_upper,
    kalshi_quote_to_contract,
    parse_clob_book_quote,
    parse_iso_timestamp_ms,
    scan_pred_vs_deribit,
)
from src.iv_surface import _svi_iv
from src.predmarkets import kalshi
from src.probability_lab.rnd import rnd_from_smile
from src.utils import bs_call


# ── Helpers to Synthesize Clean Realistic Deribit Option Chains ───────────

def _make_deribit_chain_slice(
    *,
    now_ms: int,
    dte_days: float,
    forward_px: float,
    strikes: np.ndarray,
    iv_fn: Any,
    currency: str = "BTC",
    iv_as_percent: bool = False,
    corrupt_itm_iv: Optional[float] = None,
) -> pd.DataFrame:
    exp_ms = int(now_ms + round(dte_days * 86_400_000.0))
    exp_dt = dt.datetime.fromtimestamp(exp_ms / 1000.0, tz=dt.timezone.utc)
    t_years = dte_days / 365.0
    rows: List[Dict[str, Any]] = []
    for k in strikes:
        true_iv = float(iv_fn(math.log(float(k) / forward_px), t_years))
        scale = 100.0 if iv_as_percent else 1.0
        for opt_type in ("put", "call"):
            is_itm = (opt_type == "call" and k < forward_px * 0.999) or (
                opt_type == "put" and k > forward_px * 1.001
            )
            iv_val = (corrupt_itm_iv if (corrupt_itm_iv is not None and is_itm) else true_iv) * scale
            price_usd = float(bs_call(forward_px, k, t_years, 0.0, true_iv))
            if opt_type == "put":
                price_usd = max(0.0, price_usd - (forward_px - float(k)))
            rows.append(
                {
                    "instrument_name": f"{currency}-{exp_dt.strftime('%d%b%y').upper()}-{int(k)}-{'C' if opt_type == 'call' else 'P'}",
                    "underlying_price": forward_px,
                    "strike": float(k),
                    "type": opt_type,
                    "expiration": exp_dt.date(),
                    "dte": float(dte_days),
                    "mark_iv": iv_val,
                    "bid_price": price_usd * 0.98,
                    "ask_price": price_usd * 1.02,
                    "mark_price": price_usd,
                    "mid_price": price_usd,
                    "volume": 25.0,
                    "open_interest": 100.0,
                    "underlying_index": f"SYN.{currency}-{exp_dt.strftime('%d%b%y').upper()}",
                    "expiration_timestamp_ms": exp_ms,
                }
            )
    return pd.DataFrame(rows)


# ── 1. Backwards-Compatible Kalshi & RND Extension Tests ──────────────────

def test_kalshi_crypto_series_new_fields_and_strict_shift_24h() -> None:
    expected = ("KXBTC", "KXBTCD", "KXBTCMAXY", "KXBTCMINY", "KXETH", "KXETHD", "KXSOL", "KXSOLD")
    assert kalshi.CRYPTO_SERIES == expected
    assert KALSHI_CRYPTO_SERIES == expected

    # Verify parsing of real recorded fixture (`previous_yes_bid_dollars` / `floor_strike` / `strike_type`)
    fixture_path = Path(__file__).resolve().parents[1] / "fixtures" / "predmarkets" / "kalshi_markets.json"
    raw = json.loads(fixture_path.read_text(encoding="utf-8"))
    quotes = kalshi.parse_markets(raw, "KXFED")
    assert len(quotes) == 2
    q0 = quotes[0]
    assert q0.floor_strike == pytest.approx(4.25)
    assert q0.cap_strike is None
    assert q0.strike_type == "greater"
    assert q0.prev_yes_bid == pytest.approx(0.16)
    assert q0.prev_yes_ask == pytest.approx(0.35)
    assert q0.volume_24h == pytest.approx(0.0)
    assert q0.expected_expiration_time == "2027-04-28T18:05:00Z"
    assert q0.rules_primary is not None and "4.25%" in q0.rules_primary
    # Wide book (0.16 / 0.35 -> 0.19 spread) MUST refuse mid, prev_mid, and shift_24h
    assert q0.mid(0.05) is None
    assert q0.prev_mid(0.05) is None
    assert q0.shift_24h(0.05) is None

    # Tight current & tight prior -> exact shift_24h (also test exact 0.05 boundary 0.60/0.65!)
    tight_payload = {
        "markets": [
            {
                "ticker": "KXFEDDECISION-TEST",
                "title": "Fed cut 25bps?",
                "yes_bid_dollars": "0.60",
                "yes_ask_dollars": "0.65",           # 0.65 - 0.60 == 0.050000000000000044 in IEEE754
                "previous_yes_bid_dollars": "0.48",
                "previous_yes_ask_dollars": "0.52",  # spread 0.04
                "last_price_dollars": "0.62",
                "open_interest_fp": "1200.0",
                "volume_24h_fp": "500.0",
                "close_time": "2026-12-18T19:00:00Z",
            },
            {
                "ticker": "KXFED-WIDE-PREV",
                "title": "Tight now, wide yesterday",
                "yes_bid_dollars": "0.50",
                "yes_ask_dollars": "0.52",
                "prev_yes_bid_dollars": "0.30",
                "prev_yes_ask_dollars": "0.45",      # 0.15 wide prior -> MUST refuse shift_24h!
            },
            {
                "ticker": "KXFED-ZERO-PREV-BID",
                "title": "Zero previous bid",
                "yes_bid_dollars": "0.50",
                "yes_ask_dollars": "0.52",
                "previous_yes_bid_dollars": "0.00",  # Zero prior bid -> MUST refuse prev_mid!
                "previous_yes_ask_dollars": "0.04",
            },
        ]
    }
    parsed = kalshi.parse_markets(tight_payload, "KXFEDDECISION")
    assert parsed[0].mid(0.05) == pytest.approx(0.625)
    assert parsed[0].prev_mid(0.05) == pytest.approx(0.50)
    assert parsed[0].shift_24h(0.05) == pytest.approx(+0.125)

    assert parsed[1].mid(0.05) == pytest.approx(0.51)
    assert parsed[1].prev_mid(0.05) is None
    assert parsed[1].shift_24h(0.05) is None

    assert parsed[2].prev_yes_bid == pytest.approx(0.0)
    assert parsed[2].prev_mid(0.05) is None
    assert parsed[2].shift_24h(0.05) is None


def test_rnd_from_smile_optional_bounds_and_bit_identical_default() -> None:
    S, T, r, sig = 100.0, 0.25, 0.04, 0.30
    strikes = np.linspace(50.0, 180.0, 41)
    ivs = np.full_like(strikes, sig)
    d_default = rnd_from_smile(strikes, ivs, T, S, r)
    assert d_default.K[0] == pytest.approx(40.0)
    assert d_default.K[-1] == pytest.approx(250.0)
    assert len(d_default.K) == 500

    # Custom +-5 sigma wide bounds for high-vol crypto
    d_wide = rnd_from_smile(strikes, ivs, 0.5, 100.0, 0.0, lo=0.05, hi=6.0, grid_n=1200)
    assert d_wide.K[0] == pytest.approx(5.0)
    assert d_wide.K[-1] == pytest.approx(600.0)
    assert len(d_wide.K) == 1200
    assert np.trapezoid(d_wide.pdf, d_wide.K) == pytest.approx(1.0, abs=1e-3)

    with pytest.raises(ValueError):
        rnd_from_smile(strikes, ivs, T, S, r, lo=2.0, hi=1.0)
    with pytest.raises(ValueError):
        rnd_from_smile(strikes, ivs, T, S, r, lo=0.0, hi=2.0)


# ── 2. Deribit OTM Smile, Exact -dC/dK, Time Interpolation & Arb Checks ───

def test_deribit_otm_filtering_ignores_corrupted_itm_and_handles_iv_units() -> None:
    now_ms = 1_760_000_000_000
    F = 100_000.0
    strikes = np.linspace(60_000.0, 150_000.0, 19)
    # Deliberately corrupt all ITM options to 250% IV (2.50) — OTM-only filter must ignore them!
    df_dec = _make_deribit_chain_slice(
        now_ms=now_ms,
        dte_days=30.0,
        forward_px=F,
        strikes=strikes,
        iv_fn=lambda k, t: 0.60,
        corrupt_itm_iv=2.50,
        iv_as_percent=False,
    )
    df_pct = _make_deribit_chain_slice(
        now_ms=now_ms,
        dte_days=30.0,
        forward_px=F,
        strikes=strikes,
        iv_fn=lambda k, t: 0.60,
        corrupt_itm_iv=2.50,
        iv_as_percent=True,
    )

    surf_dec = build_deribit_surface(df_dec, currency="BTC", now_ms=now_ms)
    surf_pct = build_deribit_surface(df_pct, currency="BTC", now_ms=now_ms)

    assert len(surf_dec.slices) == 1
    assert len(surf_pct.slices) == 1
    assert surf_dec.slices[0].atm_iv == pytest.approx(0.60, abs=1e-3)
    assert surf_pct.slices[0].atm_iv == pytest.approx(0.60, abs=1e-3)
    # Every OTM IV extracted must be 0.60, NEVER 2.50!
    assert all(abs(iv - 0.60) < 1e-6 for iv in surf_dec.slices[0].ivs)


def test_exact_dC_dK_matches_finite_diff_on_skewed_svi_and_rnd_crosscheck() -> None:
    now_ms = 1_760_000_000_000
    F = 100_000.0
    t_days = 45.0
    T = t_days / 365.0
    strikes = np.linspace(55_000.0, 175_000.0, 31)

    # Genuine skewed SVI smile (negative rho put skew + smile curvature)
    a, b, rho, m, sig = 0.025, 0.14, -0.55, 0.02, 0.22
    df = _make_deribit_chain_slice(
        now_ms=now_ms,
        dte_days=t_days,
        forward_px=F,
        strikes=strikes,
        iv_fn=lambda k, t: float(_svi_iv(np.array([k]), t, a, b, rho, m, sig)[0]),
    )
    surf = build_deribit_surface(df, currency="BTC", now_ms=now_ms, spot_px=99_500.0)
    assert len(surf.slices) == 1
    sl = surf.slices[0]
    assert sl.source == "svi"
    assert sl.fit_quality > 0.99
    assert sl.butterfly_arb_detected is False
    assert sl.negative_mass_frac < 0.005

    xc = surf.build_rnd_crosscheck(T)
    density = xc["density"]

    # Check exact analytical -dC_fwd/dK against central finite difference AND rnd_from_smile
    h = 1.0  # $1 strike step on $100k BTC
    for K_test in (75_000.0, 90_000.0, 100_000.0, 115_000.0, 135_000.0):
        p_exact, _ = surf.prob_above_exact(T, K_test)
        # Central difference on Black-76 call curve using the fitted SVI smile
        _, _, _, _, iv_p, _ = surf.interpolated_variance(T, K_test + h)
        _, _, _, _, iv_m, _ = surf.interpolated_variance(T, K_test - h)
        c_p = float(bs_call(F, K_test + h, T, 0.0, iv_p))
        c_m = float(bs_call(F, K_test - h, T, 0.0, iv_m))
        p_fd = -(c_p - c_m) / (2.0 * h)
        assert p_exact == pytest.approx(p_fd, abs=1e-6)

        # Cross-check against Breeden-Litzenberger rnd_from_smile (+-5 sigma)
        p_rnd_xc = density.prob_above(K_test)
        assert p_exact == pytest.approx(p_rnd_xc, abs=0.01)


def test_total_variance_time_interpolation_extrapolation_and_calendar_arb_detection() -> None:
    now_ms = 1_760_000_000_000
    strikes = np.linspace(60_000.0, 160_000.0, 21)

    # Clean term structure: 30d at 50% IV (F=100k), 90d at 60% IV (F=102k)
    df1 = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=30.0, forward_px=100_000.0, strikes=strikes, iv_fn=lambda k, t: 0.50
    )
    df2 = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=90.0, forward_px=102_000.0, strikes=strikes, iv_fn=lambda k, t: 0.60
    )
    surf = build_deribit_surface(pd.concat([df1, df2], ignore_index=True), currency="BTC", now_ms=now_ms, spot_px=99_000.0)
    assert surf.calendar_arb_detected is False

    # Midpoint maturity T = 60d -> linear total variance interpolation!
    t1, t2, t_mid = 30.0 / 365.0, 90.0 / 365.0, 60.0 / 365.0
    w_expected = 0.5 * (0.50**2 * t1) + 0.5 * (0.60**2 * t2)
    f_expected = math.sqrt(100_000.0 * 102_000.0)
    fwd, w_got, _, _, iv_got, mode = surf.interpolated_variance(t_mid, f_expected)
    assert mode == "INTERPOLATED"
    assert fwd == pytest.approx(f_expected, rel=1e-6)
    assert w_got == pytest.approx(w_expected, rel=1e-3)
    assert iv_got == pytest.approx(math.sqrt(w_expected / t_mid), rel=1e-3)

    # Short & long extrapolation flagged honestly
    _, _, _, _, _, mode_short = surf.interpolated_variance(7.0 / 365.0, 100_000.0)
    _, _, _, _, _, mode_long = surf.interpolated_variance(180.0 / 365.0, 105_000.0)
    assert mode_short == "EXTRAPOLATED_SHORT"
    assert mode_long == "EXTRAPOLATED_LONG"

    # Deliberate calendar arbitrage: 30d IV=120% (w = 0.118) > 60d IV=30% (w = 0.0148)
    df_bad1 = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=30.0, forward_px=100_000.0, strikes=strikes, iv_fn=lambda k, t: 1.20
    )
    df_bad2 = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=60.0, forward_px=101_000.0, strikes=strikes, iv_fn=lambda k, t: 0.30
    )
    surf_arb = build_deribit_surface(pd.concat([df_bad1, df_bad2], ignore_index=True), currency="BTC", now_ms=now_ms)
    assert surf_arb.calendar_arb_detected is True
    assert surf_arb.calendar_arb_report["n_violations"] >= 1


# ── 3. Exact GBM One-Touch Upper & Lower Barrier Tests ────────────────────

def test_gbm_one_touch_upper_and_lower_exact_identities_and_limits() -> None:
    S = 100_000.0
    sig = 0.60
    T = 0.5

    # Upper barrier exact closed-form check: N(d2) + (S/H)*N(d1)
    H_up = 130_000.0
    vol_t = sig * math.sqrt(T)
    d1 = (math.log(S / H_up) + 0.5 * sig**2 * T) / vol_t
    d2 = d1 - vol_t
    expected_up = float(norm.cdf(d2)) + (S / H_up) * float(norm.cdf(d1))
    got_up = gbm_one_touch_upper(S, H_up, sig, T)
    assert got_up == pytest.approx(expected_up, rel=1e-12)
    # One-touch strictly dominates terminal expiry probability N(d2)
    assert got_up > float(norm.cdf(d2))

    # Lower barrier exact closed-form check: N(-d2) + (S/H)*N(-d1)
    H_lo = 75_000.0
    d1_l = (math.log(S / H_lo) + 0.5 * sig**2 * T) / vol_t
    d2_l = d1_l - vol_t
    expected_lo = float(norm.cdf(-d2_l)) + (S / H_lo) * float(norm.cdf(-d1_l))
    got_lo = gbm_one_touch_lower(S, H_lo, sig, T)
    assert got_lo == pytest.approx(expected_lo, rel=1e-12)
    assert got_lo > float(norm.cdf(-d2_l))

    # Boundary limits:
    # 1. Already hit barriers -> 1.0
    assert gbm_one_touch_upper(100_000.0, 95_000.0, sig, T) == 1.0
    assert gbm_one_touch_upper(100_000.0, 100_000.0, sig, T) == 1.0
    assert gbm_one_touch_lower(100_000.0, 105_000.0, sig, T) == 1.0
    assert gbm_one_touch_lower(100_000.0, 100_000.0, sig, T) == 1.0

    # 2. Perpetual limit (T -> inf): upper converges to S/H (martingale optional stopping), lower -> 1.0
    assert gbm_one_touch_upper(100_000.0, 150_000.0, sig, 5_000.0) == pytest.approx(100_000.0 / 150_000.0, abs=1e-6)
    assert gbm_one_touch_lower(100_000.0, 50_000.0, sig, 5_000.0) == pytest.approx(1.0, abs=1e-6)

    # 3. Near-zero T -> 0.0 for unhit barriers
    assert gbm_one_touch_upper(100_000.0, 110_000.0, sig, 1e-9) == pytest.approx(0.0, abs=1e-12)
    assert gbm_one_touch_lower(100_000.0, 90_000.0, sig, 1e-9) == pytest.approx(0.0, abs=1e-12)

    # 4. Extreme barrier ratio (S/H = 1000) -> no NaN/inf thanks to logcdf
    extreme_lo = gbm_one_touch_lower(100_000.0, 100.0, 0.50, 0.25)
    assert math.isfinite(extreme_lo) and 0.0 <= extreme_lo <= 1.0


# ── 4. Contract Rule Classification & Kalshi / Polymarket Fetchers ────────

def test_contract_rule_classifier_kalshi_and_polymarket() -> None:
    # Kalshi exact expiry (CF Benchmarks 60-second)
    assert classify_crypto_contract(
        series_or_tag="KXBTCD",
        title="Bitcoin price on Dec 26 at 5pm EDT?",
        rules_text="If the 60-second average of the CF Benchmarks Bitcoin Real-Time Index is above $105,000...",
        strike_type="greater",
        floor_strike=105_000.0,
    ) == ("BTC", "EXPIRY_ABOVE", 105_000.0, None)

    assert classify_crypto_contract(
        series_or_tag="KXBTC",
        title="Bitcoin price range",
        strike_type="between",
        floor_strike=95_000.0,
        cap_strike=100_000.0,
    ) == ("BTC", "EXPIRY_RANGE", 95_000.0, 100_000.0)

    # Kalshi one-touch annual max/min series
    assert classify_crypto_contract(
        series_or_tag="KXBTCMAXY",
        title="Will Bitcoin reach $150,000 before 2027?",
        rules_text="Starting Jan 1, 2026 before Jan 1, 2027...",
        strike_type="greater",
        floor_strike=150_000.0,
    ) == ("BTC", "ONE_TOUCH_UPPER", 150_000.0, None)

    assert classify_crypto_contract(
        series_or_tag="KXBTCMINY",
        title="Will Bitcoin fall below $60,000 before 2027?",
        strike_type="less",
        cap_strike=60_000.0,
    ) == ("BTC", "ONE_TOUCH_LOWER", None, 60_000.0)

    # Polymarket natural-language questions
    assert classify_crypto_contract(
        title="Will Ethereum be above $3,500 on December 31?",
    ) == ("ETH", "EXPIRY_ABOVE", 3_500.0, None)

    assert classify_crypto_contract(
        title="Will Bitcoin finish between $90k and $95k on Friday?",
    ) == ("BTC", "EXPIRY_RANGE", 90_000.0, 95_000.0)

    assert classify_crypto_contract(
        title="Will Bitcoin dip to $55,000 before June 2026?",
    ) == ("BTC", "ONE_TOUCH_LOWER", None, 55_000.0)

    # Ambiguous "hit $X" disambiguated via ref_px
    assert classify_crypto_contract(
        title="Will Bitcoin hit $70k before July 2026?", ref_px=100_000.0
    ) == ("BTC", "ONE_TOUCH_LOWER", None, 70_000.0)
    assert classify_crypto_contract(
        title="Will Bitcoin hit $140k before July 2026?", ref_px=100_000.0
    ) == ("BTC", "ONE_TOUCH_UPPER", 140_000.0, None)

    # Unclassifiable non-price market -> UNKNOWN
    assert classify_crypto_contract(
        title="Will Bitcoin ETF inflows set a record this quarter?",
    ) == ("BTC", "UNKNOWN", None, None)


def test_polymarket_targeted_discovery_clob_unsorted_books_and_strict_spread() -> None:
    # Unsorted CLOB book: bids ascending, asks descending — MUST pick max(bid)=0.62, min(ask)=0.65!
    unsorted_book = {
        "asset_id": "tok_yes_1",
        "bids": [{"price": "0.55", "size": "100"}, {"price": "0.62", "size": "500"}, {"price": "0.58", "size": "200"}],
        "asks": [{"price": "0.75", "size": "100"}, {"price": "0.65", "size": "400"}, {"price": "0.68", "size": "300"}],
    }
    bid, ask, sp, mid = parse_clob_book_quote(unsorted_book, max_spread=0.05)
    assert bid == pytest.approx(0.62)
    assert ask == pytest.approx(0.65)
    assert sp == pytest.approx(0.03)
    assert mid == pytest.approx(0.635)

    # Wide CLOB book (0.08 spread) -> mid MUST be None
    _, _, sp_w, mid_w = parse_clob_book_quote(
        {"bids": [{"price": "0.40", "size": "50"}], "asks": [{"price": "0.48", "size": "50"}]},
        max_spread=0.05,
    )
    assert sp_w == pytest.approx(0.08)
    assert mid_w is None

    # Zero bid CLOB book -> mid MUST be None
    _, _, _, mid_z = parse_clob_book_quote(
        {"bids": [{"price": "0.00", "size": "50"}], "asks": [{"price": "0.03", "size": "50"}]},
        max_spread=0.05,
    )
    assert mid_z is None

    # Inverted outcomes ["No", "Yes"] -> extracts index 1!
    assert extract_yes_clob_token_id(
        {"outcomes": '["No", "Yes"]', "clobTokenIds": '["tok_no", "tok_yes_inverted"]'}
    ) == "tok_yes_inverted"

    # Full offline fetch_polymarket_markets with targeted /events + /public-search + CLOB /books
    seen_urls: List[str] = []

    def fake_get(url: str, params: Any, headers: Any, timeout: float) -> Any:
        seen_urls.append(url)
        if url.endswith("/events") and params.get("tag_slug") == "crypto":
            return [
                {
                    "slug": "bitcoin-dec-2026",
                    "markets": [
                        {
                            "conditionId": "cond_btc_120k",
                            "question": "Will Bitcoin be above $120,000 on Dec 26, 2026?",
                            "outcomes": '["Yes", "No"]',
                            "clobTokenIds": '["tok_yes_1", "tok_no_1"]',
                            "endDate": "2026-12-26T08:00:00Z",
                            "active": True,
                            "closed": False,
                            "oneDayPriceChange": 0.04,
                            "volume24hr": 150000.0,
                        },
                        {
                            "conditionId": "cond_btc_wide",
                            "question": "Will Bitcoin reach $200,000 before Dec 26, 2026?",
                            "outcomes": '["No", "Yes"]',
                            "clobTokenIds": '["tok_no_2", "tok_yes_2"]',
                            "endDate": "2026-12-26T08:00:00Z",
                            "active": True,
                            "closed": False,
                            "oneDayPriceChange": 0.20,
                        },
                    ],
                }
            ]
        return []

    def fake_post(url: str, payload: Any, headers: Any, timeout: float) -> Any:
        assert url.endswith("/books")
        return [
            unsorted_book,
            {
                "asset_id": "tok_yes_2",
                "bids": [{"price": "0.10", "size": "100"}],
                "asks": [{"price": "0.22", "size": "100"}],  # 12c wide -> mid=None & shift suppressed!
            },
        ]

    contracts = fetch_polymarket_markets(
        category="crypto",
        tag_slugs=("crypto",),
        search_queries=(),
        get_transport=fake_get,
        post_transport=fake_post,
    )
    assert any("/events" in u for u in seen_urls)
    assert len(contracts) == 2
    by_id = {c.market_id: c for c in contracts}
    c1 = by_id["cond_btc_120k"]
    assert c1.underlying == "BTC"
    assert c1.rule_type == "EXPIRY_ABOVE"
    assert c1.strike_low == pytest.approx(120_000.0)
    assert c1.mid == pytest.approx(0.635)
    assert c1.shift_24h == pytest.approx(0.04)

    c2 = by_id["cond_btc_wide"]
    assert c2.rule_type == "ONE_TOUCH_UPPER"
    assert c2.mid is None           # Strict 0.05 spread guard refused wide CLOB book!
    assert c2.shift_24h is None     # Wide live book must not report Gamma 1d shift!


def test_fetch_kalshi_markets_offline_pagination() -> None:
    calls = 0

    def fake_get(url: str, params: Any, headers: Any, timeout: float) -> Any:
        nonlocal calls
        calls += 1
        if params.get("cursor") is None:
            return {
                "cursor": "page2",
                "markets": [
                    {
                        "ticker": "KXBTCD-26JUN-T100000",
                        "title": "Bitcoin above $100,000?",
                        "strike_type": "greater",
                        "floor_strike": 100_000,
                        "yes_bid_dollars": "0.54",
                        "yes_ask_dollars": "0.56",
                        "previous_yes_bid_dollars": "0.49",
                        "previous_yes_ask_dollars": "0.51",
                        "expected_expiration_time": "2026-06-26T08:00:00Z",
                    }
                ],
            }
        return {"cursor": "", "markets": []}

    got = fetch_kalshi_markets(("KXBTCD",), category="crypto", get_transport=fake_get)
    assert calls == 2
    assert len(got) == 1
    assert got[0].mid == pytest.approx(0.55)
    assert got[0].shift_24h == pytest.approx(0.05)
    assert got[0].rule_type == "EXPIRY_ABOVE"


# ── 5. Cross-Market Divergence Scanner Tests ──────────────────────────────

def test_divergence_scanner_thresholds_barrier_approx_and_skip_accounting() -> None:
    now_ms = 1_760_000_000_000
    dte_days = 30.0
    exp_ms = int(now_ms + round(dte_days * 86_400_000.0))
    exp_iso = dt.datetime.fromtimestamp(exp_ms / 1000.0, tz=dt.timezone.utc).isoformat()
    F = 100_000.0
    sig = 0.60
    T = dte_days / 365.0
    strikes = np.linspace(55_000.0, 165_000.0, 23)
    df_btc = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=dte_days, forward_px=F, strikes=strikes, iv_fn=lambda k, t: sig
    )
    surf_btc = build_deribit_surface(df_btc, currency="BTC", now_ms=now_ms, spot_px=F)

    # Exact flat-vol probability for BTC > $100,000 at T=30d, sig=0.60:
    p_atm_true, _ = surf_btc.prob_above_exact(T, 100_000.0)
    # Exact one-touch upper probability for BTC hitting $120,000 in 30d:
    p_touch_true = gbm_one_touch_upper(F, 120_000.0, sig, T)

    def _mk_contract(
        mid_id: str,
        und: str,
        rule: str,
        p_mid: float,
        *,
        spread: float = 0.02,
        s_lo: Optional[float] = None,
        s_hi: Optional[float] = None,
        e_ms: int = exp_ms,
    ) -> PredMarketContract:
        bid = max(0.0, p_mid - 0.5 * spread)
        ask = min(1.0, p_mid + 0.5 * spread)
        valid_mid = p_mid if (bid > 0.0 and spread <= 0.05) else None
        return PredMarketContract(
            venue="kalshi",
            market_id=mid_id,
            series_or_tag="KXBTCD" if und == "BTC" else "KXSOLD",
            category="crypto",
            title=mid_id,
            underlying=und,
            yes_bid=bid,
            yes_ask=ask,
            spread=spread,
            mid=valid_mid,
            prev_mid=None,
            shift_24h=None,
            shift_source="none",
            volume_24h=1000.0,
            open_interest=5000.0,
            expiration_iso=exp_iso,
            expiration_ms=e_ms,
            rule_type=rule,
            strike_low=s_lo,
            strike_high=s_hi,
        )

    contracts = [
        # 1. Exact expiry with +8 pt divergence (>= 6 pt threshold) -> ACTIONABLE!
        _mk_contract("BTC_EXP_ACTIONABLE", "BTC", "EXPIRY_ABOVE", p_atm_true + 0.08, s_lo=100_000.0),
        # 2. Exact expiry with +3 pt divergence (< 6 pt threshold) -> ALIGNED
        _mk_contract("BTC_EXP_ALIGNED", "BTC", "EXPIRY_ABOVE", p_atm_true + 0.03, s_lo=100_000.0),
        # 3. Barrier with +8 pt divergence (< 10 pt barrier threshold!) -> ALIGNED + BARRIER_APPROX
        _mk_contract("BTC_BARRIER_8PT", "BTC", "ONE_TOUCH_UPPER", p_touch_true + 0.08, s_lo=120_000.0),
        # 4. Barrier with -12 pt divergence (>= 10 pt barrier threshold!) -> ACTIONABLE + BARRIER_APPROX
        _mk_contract("BTC_BARRIER_12PT", "BTC", "ONE_TOUCH_UPPER", p_touch_true - 0.12, s_lo=120_000.0),
        # 5. Wide spread (12c) -> skipped_wide_or_onesided
        _mk_contract("BTC_WIDE", "BTC", "EXPIRY_ABOVE", 0.50, spread=0.12, s_lo=100_000.0),
        # 6. Unsupported underlying (SOL has no Deribit surface) -> skipped_unsupported_underlying
        _mk_contract("SOL_NO_SURFACE", "SOL", "EXPIRY_ABOVE", 0.50, s_lo=200.0),
        # 7. Already expired -> skipped_expired
        _mk_contract("BTC_EXPIRED", "BTC", "EXPIRY_ABOVE", 0.50, s_lo=100_000.0, e_ms=now_ms - 60_000),
    ]

    report = scan_pred_vs_deribit(contracts, {"BTC": surf_btc}, now_ms=now_ms)
    assert report.skipped_wide_or_onesided == 1
    assert report.skipped_unsupported_underlying == 1
    assert report.skipped_expired == 1
    assert len(report.signals) == 4
    assert report.actionable_count == 2

    by_id = {s.market_id: s for s in report.signals}
    s_exp = by_id["BTC_EXP_ACTIONABLE"]
    assert s_exp.actionable is True
    assert s_exp.threshold_pts == pytest.approx(EXACT_EXPIRY_DIVERGENCE_THRESHOLD_PTS)
    assert s_exp.direction_signal == "PRED_RICH_VS_DERIBIT"
    assert s_exp.divergence_pts == pytest.approx(8.0, abs=0.1)
    assert s_exp.rnd_crosscheck_prob is not None
    assert s_exp.rnd_crosscheck_diff_pts is not None and s_exp.rnd_crosscheck_diff_pts < 1.0
    assert "measure Q" in s_exp.risk_neutral_note

    s_b8 = by_id["BTC_BARRIER_8PT"]
    assert s_b8.is_barrier_approx is True
    assert "BARRIER_APPROX" in s_b8.tags
    assert s_b8.threshold_pts == pytest.approx(BARRIER_DIVERGENCE_THRESHOLD_PTS)
    assert s_b8.actionable is False  # 8 pts < 10 pt barrier threshold!

    s_b12 = by_id["BTC_BARRIER_12PT"]
    assert s_b12.is_barrier_approx is True
    assert "BARRIER_APPROX" in s_b12.tags
    assert s_b12.actionable is True
    assert s_b12.direction_signal == "PRED_CHEAP_VS_DERIBIT"
    assert "BARRIER_APPROX" in s_b12.risk_neutral_note


# ── 6. Macro Catalyst Throttle State Machine Tests ────────────────────────

def _macro_contract(
    mid_id: str,
    series: str,
    title: str,
    yes_bid: Optional[float],
    yes_ask: Optional[float],
    shift_24h: Optional[float],
    exp_ms: Optional[int],
) -> PredMarketContract:
    spread = (yes_ask - yes_bid) if (yes_bid is not None and yes_ask is not None) else None
    mid = (
        0.5 * (yes_bid + yes_ask)
        if (yes_bid is not None and yes_ask is not None and yes_bid > 0.0 and spread is not None and 0.0 <= spread <= 0.05 + 1e-12)
        else None
    )
    return PredMarketContract(
        venue="kalshi",
        market_id=mid_id,
        series_or_tag=series,
        category="macro",
        title=title,
        underlying=None,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        spread=spread,
        mid=mid,
        prev_mid=(mid - shift_24h) if (mid is not None and shift_24h is not None) else None,
        shift_24h=shift_24h if mid is not None else None,
        shift_source="kalshi_prev_book" if (mid is not None and shift_24h is not None) else "none",
        volume_24h=1000.0,
        open_interest=5000.0,
        expiration_iso=None,
        expiration_ms=exp_ms,
        rule_type="MACRO_BINARY",
        strike_low=None,
        strike_high=None,
    )


def test_macro_catalyst_throttle_postures_and_wide_quote_immunity() -> None:
    now_ms = 1_760_000_000_000
    hr = 3_600_000

    # 1. Calm macro + one-sided zero-bid KXCPI (must NOT false-alarm!) -> DEPLOY
    calm = assess_macro_catalyst_throttle(
        [
            _macro_contract("KXFED-CALM", "KXFEDDECISION", "Fed holds rates", 0.70, 0.72, 0.02, now_ms + 240 * hr),
            # Already decided 97% FOMC in 10h is NOT a contested binary
            _macro_contract("KXFED-DECIDED", "KXFEDDECISION", "Fed holds 97%", 0.96, 0.98, 0.01, now_ms + 10 * hr),
            # Zero-bid wide KXCPI with giant fake shift -> MUST be skipped!
            _macro_contract("KXCPI-WIDE", "KXCPI", "CPI > 0.5%", 0.0, 0.40, 0.25, now_ms + 6 * hr),
        ],
        now_ms=now_ms,
    )
    assert calm.posture == "DEPLOY"
    assert calm.binary_catalyst_risk is False
    assert calm.leverage_multiplier == pytest.approx(1.0)
    assert calm.valid_macro_contracts == 2
    assert calm.skipped_wide_or_onesided == 1
    assert calm.data_status == "LIVE"

    # 2. 10 pt 24h FOMC shift -> HALF_SIZE
    half = assess_macro_catalyst_throttle(
        [_macro_contract("KXFED-SHOCK", "KXFEDDECISION", "Fed 50bps cut", 0.44, 0.46, 0.10, now_ms + 200 * hr)],
        now_ms=now_ms,
    )
    assert half.posture == "HALF_SIZE"
    assert half.binary_catalyst_risk is True
    assert half.leverage_multiplier == pytest.approx(0.50)
    assert len(half.alerts) == 1
    assert half.alerts[0].macro_theme == "FOMC"

    # 3. Contested binary 36h away (between 24h and 48h) -> HALF_SIZE
    approaching = assess_macro_catalyst_throttle(
        [_macro_contract("KXCPI-36H", "KXCPI", "CPI above 0.3%", 0.52, 0.54, 0.02, now_ms + 36 * hr)],
        now_ms=now_ms,
    )
    assert approaching.posture == "HALF_SIZE"
    assert approaching.binary_catalyst_risk is True

    # 4. Contested binary 12h away (<= 24h) -> HEDGED_ONLY
    critical = assess_macro_catalyst_throttle(
        [_macro_contract("KXFED-12H", "KXFEDDECISION", "FOMC 25bps cut", 0.54, 0.56, 0.03, now_ms + 12 * hr)],
        now_ms=now_ms,
    )
    assert critical.posture == "HEDGED_ONLY"
    assert critical.binary_catalyst_risk is True
    assert critical.leverage_multiplier == pytest.approx(0.25)

    # 5. Severe 18 pt 24h shock -> HEDGED_ONLY
    severe = assess_macro_catalyst_throttle(
        [_macro_contract("POLY-SEC", "regulatory", "SEC approves spot ETF", 0.65, 0.67, 0.18, now_ms + 500 * hr)],
        now_ms=now_ms,
    )
    assert severe.posture == "HEDGED_ONLY"
    assert severe.binary_catalyst_risk is True
    assert severe.alerts[0].macro_theme == "REGULATORY"

    # 6. No tight quotes -> DEGRADED status, fails closed to HALF_SIZE
    degraded = assess_macro_catalyst_throttle([], now_ms=now_ms)
    assert degraded.posture == "HALF_SIZE"
    assert degraded.binary_catalyst_risk is False
    assert degraded.data_status == "DEGRADED"


# ── 7. Live-Audit Hardening Regressions (Phase 2 -> Phase 3) ──────────────

def test_exclude_ultra_short_deribit_slice_when_longer_slices_exist() -> None:
    now_ms = 1_760_000_000_000
    F = 100_000.0
    strikes = np.linspace(80_000.0, 120_000.0, 17)

    # Stale 0.2d expiring slice with collapsed 27.1% IV alongside healthy 1.2d (50%) & 7d (55%) slices
    df_stale = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=0.2, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.271
    )
    df_1d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=1.2, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.50
    )
    df_7d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=7.0, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.55
    )

    surf = build_deribit_surface(
        pd.concat([df_stale, df_1d, df_7d], ignore_index=True),
        currency="BTC",
        now_ms=now_ms,
        spot_px=F,
    )
    # 0.2d slice MUST be excluded because longer (>= 0.5d) slices exist!
    assert len(surf.slices) == 2
    assert surf.slices[0].T_years * 365.0 == pytest.approx(1.2, abs=0.05)
    assert surf.slices[0].atm_iv == pytest.approx(0.50, abs=0.01)

    # Fallback: if ONLY a 0.2d slice exists in the chain, keep it rather than returning empty
    surf_only_short = build_deribit_surface(df_stale, currency="BTC", now_ms=now_ms, spot_px=F)
    assert len(surf_only_short.slices) == 1
    assert surf_only_short.slices[0].T_years * 365.0 == pytest.approx(0.2, abs=0.02)


def test_actionable_suppressed_for_ultra_short_dte_deep_short_extrap_and_model_disagreement() -> None:
    now_ms = 1_760_000_000_000
    F = 100_000.0
    strikes = np.linspace(60_000.0, 150_000.0, 23)
    df_10d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=10.0, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.55
    )
    df_30d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=30.0, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.60
    )
    surf = build_deribit_surface(
        pd.concat([df_10d, df_30d], ignore_index=True),
        currency="BTC",
        now_ms=now_ms,
        spot_px=F,
    )

    def _mk(mid_id: str, dte_d: float, p_mid: float, strike: float = 100_000.0) -> PredMarketContract:
        e_ms = int(now_ms + round(dte_d * 86_400_000.0))
        return PredMarketContract(
            venue="kalshi",
            market_id=mid_id,
            series_or_tag="KXBTCD",
            category="crypto",
            title=f"BTC above ${strike:,.0f}",
            underlying="BTC",
            yes_bid=max(0.01, p_mid - 0.01),
            yes_ask=min(0.99, p_mid + 0.01),
            spread=0.02,
            mid=p_mid,
            prev_mid=None,
            shift_24h=None,
            shift_source="none",
            volume_24h=500.0,
            open_interest=1000.0,
            expiration_iso=dt.datetime.fromtimestamp(e_ms / 1000.0, tz=dt.timezone.utc).isoformat(),
            expiration_ms=e_ms,
            rule_type="EXPIRY_ABOVE",
            strike_low=strike,
            strike_high=None,
        )

    # 1. 15-minute hourly Kalshi contract (dte = 0.01d < 0.25d) with huge 25 pt gap -> MUST NOT be actionable
    c_15m = _mk("BTC_15M", 15.0 / 1440.0, 0.85, strike=100_000.0)
    # 2. 3-day contract on 10d shortest slice: dte >= 0.25d, BUT EXTRAPOLATED_SHORT with T = 0.3 * shortest_slice_T (< 0.5x) -> suppressed!
    p_3d, _ = surf.prob_above_exact(3.0 / 365.0, 100_000.0)
    c_deep_extrap = _mk("BTC_3D_DEEP_EXTRAP", 3.0, p_3d + 0.15, strike=100_000.0)
    # 3. 7-day contract on 10d shortest slice: EXTRAPOLATED_SHORT with T = 0.7 * shortest_slice_T (>= 0.5x) -> allowed to be actionable!
    p_7d, _ = surf.prob_above_exact(7.0 / 365.0, 100_000.0)
    c_mild_extrap = _mk("BTC_7D_MILD_EXTRAP", 7.0, p_7d + 0.12, strike=100_000.0)
    # 4. 20-day interpolated contract with +12 pt gap -> genuinely actionable
    p_20d, _ = surf.prob_above_exact(20.0 / 365.0, 100_000.0)
    c_clean = _mk("BTC_20D_CLEAN", 20.0, p_20d + 0.12, strike=100_000.0)

    rep = scan_pred_vs_deribit([c_15m, c_deep_extrap, c_mild_extrap, c_clean], {"BTC": surf}, now_ms=now_ms)
    by_id = {s.market_id: s for s in rep.signals}

    assert by_id["BTC_15M"].actionable is False
    assert "ULTRA_SHORT_DTE" in by_id["BTC_15M"].tags
    assert by_id["BTC_15M"].direction_signal == "SUPPRESSED"

    assert by_id["BTC_3D_DEEP_EXTRAP"].actionable is False
    assert "EXTRAPOLATED_SHORT" in by_id["BTC_3D_DEEP_EXTRAP"].tags
    assert "DEEP_SHORT_EXTRAP" in by_id["BTC_3D_DEEP_EXTRAP"].tags
    assert by_id["BTC_3D_DEEP_EXTRAP"].direction_signal == "SUPPRESSED"

    assert by_id["BTC_7D_MILD_EXTRAP"].actionable is True
    assert "EXTRAPOLATED_SHORT" in by_id["BTC_7D_MILD_EXTRAP"].tags
    assert "DEEP_SHORT_EXTRAP" not in by_id["BTC_7D_MILD_EXTRAP"].tags

    assert by_id["BTC_20D_CLEAN"].actionable is True

    # 5. Explicitly verify MODEL_DISAGREEMENT suppression when rnd_crosscheck_diff_pts > 3.0
    from unittest import mock

    fake_density = mock.MagicMock()
    fake_density.prob_above.return_value = max(0.0, p_20d - 0.08)  # 8 pt model disagreement > 3.0 pts
    orig_build = surf.build_rnd_crosscheck

    def _patched_xc(t_y: float, *, target_strikes: Any = ()) -> Dict[str, Any]:
        res = orig_build(t_y, target_strikes=target_strikes)
        res["density"] = fake_density
        return res

    with mock.patch.object(type(surf), "build_rnd_crosscheck", side_effect=_patched_xc):
        rep_disagree = scan_pred_vs_deribit([c_clean], {"BTC": surf}, now_ms=now_ms)
    sig_d = rep_disagree.signals[0]
    assert sig_d.rnd_crosscheck_diff_pts is not None and sig_d.rnd_crosscheck_diff_pts > 3.0
    assert "MODEL_DISAGREEMENT" in sig_d.tags
    assert sig_d.actionable is False
    assert sig_d.direction_signal == "SUPPRESSED"


def test_calendar_arb_realistic_moneyness_grid_and_contract_local_flagging() -> None:
    now_ms = 1_760_000_000_000
    F = 100_000.0

    # Part A: 2d vs 5d slices that are completely monotonic across realistic +-3 sigma (+-11%)
    # but cross only in absurd 25-sigma wings (k = +-1.0) where 2d has slightly steeper wing slope
    strikes_short = np.linspace(88_000.0, 112_000.0, 19)
    # 2d: w(0) = 0.00077 + 0.006*0.10 = 0.00137 (atm_iv=50%); at |k|=0.111 -> 0.00167; at |k|=1.0 -> 0.00680
    # 5d: w(0) = 0.00360 + 0.001*0.10 = 0.00370 (atm_iv=52%); at |k|=0.111 -> 0.00375; at |k|=1.0 -> 0.00460
    df_2d = _make_deribit_chain_slice(
        now_ms=now_ms,
        dte_days=2.0,
        forward_px=F,
        strikes=strikes_short,
        iv_fn=lambda k, t: float(_svi_iv(np.array([k]), t, 0.00077, 0.006, 0.0, 0.0, 0.10)[0]),
    )
    df_5d = _make_deribit_chain_slice(
        now_ms=now_ms,
        dte_days=5.0,
        forward_px=F,
        strikes=strikes_short,
        iv_fn=lambda k, t: float(_svi_iv(np.array([k]), t, 0.00360, 0.001, 0.0, 0.0, 0.10)[0]),
    )
    surf_wings = build_deribit_surface(
        pd.concat([df_2d, df_5d], ignore_index=True), currency="BTC", now_ms=now_ms, spot_px=F
    )
    # Confirm naive global [-1.0, +1.0] check WOULD falsely flag these slices, while our realistic grid does NOT
    from src.iv_surface import calendar_arbitrage as raw_cal_arb

    raw_rep = raw_cal_arb([s.svi_params for s in surf_wings.slices if s.svi_params is not None])
    assert raw_rep["arbitrage_free"] is False
    # Realistic +-3*sigma grid on 2d expiry (~+-0.11) MUST NOT fire false calendar arbitrage!
    assert surf_wings.calendar_arb_detected is False
    assert surf_wings.calendar_arb_report["n_violations"] == 0

    # Part B: Contract-local CALENDAR_ARB_WARN!
    # Clean (7d, 30d) slices + genuine calendar inversion ONLY on (60d, 90d) slices
    strikes_full = np.linspace(65_000.0, 145_000.0, 21)
    df_7d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=7.0, forward_px=F, strikes=strikes_full, iv_fn=lambda k, t: 0.45
    )
    df_30d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=30.0, forward_px=F, strikes=strikes_full, iv_fn=lambda k, t: 0.50
    )
    df_60d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=60.0, forward_px=F, strikes=strikes_full, iv_fn=lambda k, t: 1.15
    )
    df_90d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=90.0, forward_px=F, strikes=strikes_full, iv_fn=lambda k, t: 0.35
    )
    surf_mixed = build_deribit_surface(
        pd.concat([df_7d, df_30d, df_60d, df_90d], ignore_index=True),
        currency="BTC",
        now_ms=now_ms,
        spot_px=F,
    )
    assert surf_mixed.calendar_arb_detected is True  # Surface has a real (60d, 90d) violation

    def _mk_c(mid_id: str, dte_d: float) -> PredMarketContract:
        e_ms = int(now_ms + round(dte_d * 86_400_000.0))
        return PredMarketContract(
            venue="kalshi",
            market_id=mid_id,
            series_or_tag="KXBTCD",
            category="crypto",
            title="BTC above $100,000",
            underlying="BTC",
            yes_bid=0.49,
            yes_ask=0.51,
            spread=0.02,
            mid=0.50,
            prev_mid=None,
            shift_24h=None,
            shift_source="none",
            volume_24h=500.0,
            open_interest=1000.0,
            expiration_iso=dt.datetime.fromtimestamp(e_ms / 1000.0, tz=dt.timezone.utc).isoformat(),
            expiration_ms=e_ms,
            rule_type="EXPIRY_ABOVE",
            strike_low=100_000.0,
            strike_high=None,
        )

    rep_local = scan_pred_vs_deribit(
        [_mk_c("CLEAN_15D", 15.0), _mk_c("VIOLATED_75D", 75.0)],
        {"BTC": surf_mixed},
        now_ms=now_ms,
    )
    by_id = {s.market_id: s for s in rep_local.signals}
    # 15d contract brackets clean (7d, 30d) slices -> NO CALENDAR_ARB_WARN!
    assert by_id["CLEAN_15D"].calendar_arb_detected is False
    assert "CALENDAR_ARB_WARN" not in by_id["CLEAN_15D"].tags
    # 75d contract brackets inverted (60d, 90d) slices -> MUST carry CALENDAR_ARB_WARN!
    assert by_id["VIOLATED_75D"].calendar_arb_detected is True
    assert "CALENDAR_ARB_WARN" in by_id["VIOLATED_75D"].tags


def test_pred_bridge_minute_cache_prevents_expiry_collision_and_checks_fallback_cal_arb() -> None:
    hr_ms = 3_600_000
    now_ms = (1_760_000_000_000 // hr_ms) * hr_ms
    F = 100_000.0
    strikes = np.linspace(80_000.0, 120_000.0, 21)

    df_1d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=1.0, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.55
    )
    df_3d = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=3.0, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.55
    )
    surf = build_deribit_surface(
        pd.concat([df_1d, df_3d], ignore_index=True), currency="BTC", now_ms=now_ms, spot_px=F
    )

    def _mk_m(mid_id: str, offset_min: int, strike: float) -> PredMarketContract:
        ems = now_ms + offset_min * 60_000
        return PredMarketContract(
            venue="kalshi",
            market_id=mid_id,
            series_or_tag="KXBTCD",
            category="crypto",
            title=f"BTC above ${strike:,.0f}",
            underlying="BTC",
            yes_bid=0.49,
            yes_ask=0.51,
            spread=0.02,
            mid=0.50,
            prev_mid=None,
            shift_24h=None,
            shift_source="none",
            volume_24h=200.0,
            open_interest=500.0,
            expiration_iso=dt.datetime.fromtimestamp(ems / 1000.0, tz=dt.timezone.utc).isoformat(),
            expiration_ms=ems,
            rule_type="EXPIRY_ABOVE",
            strike_low=strike,
            strike_high=None,
        )

    # Contracts expiring 50 minutes apart (previously collided in the 1-hour cache bucket!),
    # plus a far-OTM strike sharing the exact same minute bucket as ATM contract A.
    rep = scan_pred_vs_deribit(
        [
            _mk_m("A_8h25m_ATM", 8 * 60 + 25, 100_000.0),
            _mk_m("B_7h35m_OTM", 7 * 60 + 35, 101_000.0),
            _mk_m("C_8h25m_FAR", 8 * 60 + 25, 320_000.0),
        ],
        {"BTC": surf},
        now_ms=now_ms,
    )
    by_id = {s.market_id: s for s in rep.signals}
    assert by_id["A_8h25m_ATM"].rnd_crosscheck_diff_pts is not None
    assert by_id["A_8h25m_ATM"].rnd_crosscheck_diff_pts < 0.5
    assert by_id["B_7h35m_OTM"].rnd_crosscheck_diff_pts is not None
    assert by_id["B_7h35m_OTM"].rnd_crosscheck_diff_pts < 0.5
    assert by_id["C_8h25m_FAR"].rnd_crosscheck_diff_pts is not None
    assert by_id["C_8h25m_FAR"].rnd_crosscheck_diff_pts < 0.5

    # Fallback slice (only 3 OTM strikes -> lognormal_fallback, svi_params=None) inverted against
    # longer SVI slice MUST still be flagged consistently in surface diagnostics AND local check!
    thin_strikes = np.array([95_000.0, 100_000.0, 105_000.0])
    df_fallback_hi = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=10.0, forward_px=F, strikes=thin_strikes, iv_fn=lambda k, t: 1.30
    )
    df_clean_lo = _make_deribit_chain_slice(
        now_ms=now_ms, dte_days=14.0, forward_px=F, strikes=strikes, iv_fn=lambda k, t: 0.40
    )
    surf_fb = build_deribit_surface(
        pd.concat([df_fallback_hi, df_clean_lo], ignore_index=True),
        currency="BTC",
        now_ms=now_ms,
        spot_px=F,
    )
    assert surf_fb.slices[0].source == "lognormal_fallback"
    assert surf_fb.calendar_arb_detected is True
    assert surf_fb.local_calendar_arb_at(10.0 / 365.0, [100_000.0]) is True


