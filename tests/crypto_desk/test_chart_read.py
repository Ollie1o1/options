"""Tests for the Crypto Desk personalized timeframe Chart Read engine, API wiring, and JS rendering."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import chart_read as cr
from src.crypto_desk import levels as lv
from src.crypto_desk import levels_screen as ls
from src.crypto_desk.payload import clean
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.staging import BookState, OpenExposure
from src.crypto_desk.web_page import CRYPTO_HTML

HOUR_MS = 3_600_000
MIN15_MS = 900_000
MIN5_MS = 300_000


def _make_bars_df(
    n: int,
    step_ms: int,
    *,
    start_px: float = 3000.0,
    drift: float = 0.0004,
    amp: float = 0.004,
    now_ms: int = 1_765_000_000_000,
    compress_tail: bool = False,
) -> pd.DataFrame:
    t = now_ms - (n - np.arange(n)) * step_ms
    rng = np.random.default_rng(17 + n)
    rets = rng.normal(drift, amp, size=n)
    if compress_tail and n >= 20:
        rets[-8:] *= 0.20
    close = start_px * np.exp(np.cumsum(rets))
    open_ = np.r_[start_px, close[:-1]]
    wick = amp * (0.25 if compress_tail else 0.9)
    high = np.maximum(open_, close) * (1.0 + np.where(np.arange(n) >= n - 8, wick, amp * 0.9))
    low = np.minimum(open_, close) * (1.0 - np.where(np.arange(n) >= n - 8, wick, amp * 0.9))
    return pd.DataFrame({"open_time_ms": t, "open": open_, "high": high, "low": low, "close": close})


def _rich_eth_screen(price: float) -> Dict[str, Any]:
    atr = price * 0.032
    return {
        "coin": "ETH",
        "price": price,
        "atr": atr,
        "atr_frac": 0.032,
        "levels": [
            {
                "price": price * 0.996,
                "above": False,
                "tags": ["pdl"],
                "label": "yesterday's low",
                "dist_atr": 0.12,
                "dist_frac": -0.004,
                "draw": True,
                "p_touch": 0.72,
                "card_key": "line:day_hl",
                "grade": "LEAD",
                "finding": "BREAKS",
            },
            {
                "price": price * 1.035,
                "above": True,
                "tags": ["pwh"],
                "label": "last week's high",
                "dist_atr": 1.1,
                "dist_frac": 0.035,
                "draw": True,
                "p_touch": 0.38,
                "card_key": "line:week_hl",
                "grade": "NO DIFFERENCE",
                "finding": "NO DIFFERENCE",
            },
        ],
        "intraday_levels": [
            {
                "price": price * 1.014,
                "above": True,
                "kind": "equal_1h",
                "label": "equal 1h highs (2)",
                "dist_atr": 0.44,
                "dist_frac": 0.014,
                "draw": True,
                "p_touch": 0.61,
                "card_key": "line:equal_1h",
                "grade": "LEAD",
                "finding": "DRAW",
            },
            {
                "price": price * 0.982,
                "above": False,
                "kind": "round",
                "label": "round number",
                "dist_atr": 0.56,
                "dist_frac": -0.018,
                "draw": True,
                "p_touch": 0.55,
                "card_key": "line:round",
                "grade": "LEAD",
                "finding": "DRAW",
            },
        ],
        "lean": {"side": "long", "ret28": 0.14, "vs_sma100": 0.09},
        "plan": None,
        "liq": {
            "status": "ready",
            "map": {
                "clusters": [
                    {"px": price * 1.016, "side": "short", "value_usd": 4_200_000.0, "dist_frac": 0.016, "p_touch": 0.52},
                    {"px": price * 0.985, "side": "long", "value_usd": 1_100_000.0, "dist_frac": -0.015, "p_touch": 0.49},
                ],
            },
        },
        "positioning": {
            "divergence": "whales_long_active_short",
            "pain_zones": [
                {"px": price * 1.012, "side": "long", "value_usd": 2_500_000.0, "dist_frac": 0.012},
            ],
        },
        "gex": {
            "regime": "pinning",
            "net_gex_1pct_usd": 18_000_000.0,
            "gamma_flip": price * 0.97,
            "call_wall": {"px": price * 1.04, "call_gex_1pct_usd": 12_000_000.0},
            "put_wall": {"px": price * 0.96, "put_gex_1pct_usd": 9_000_000.0},
            "next_expiry": {"top_pin_strike": round(price / 50) * 50, "hours_to_expiry": 16},
        },
        "intraday_odds": {
            "current_session": "US Open (13-17 UTC)",
            "next_4h_mult": 1.32,
            "horizons": [
                {"hours": 4, "stop_20pct_dn": 0.009, "stop_20pct_up": 0.009},
                {"hours": 24, "stop_20pct_dn": 0.021, "stop_20pct_up": 0.022},
            ],
        },
        "micro_flow": {
            "funding_apr": 0.12,
            "basis_bps": 4.2,
            "flags": [],
        },
        "sweeps": [
            {
                "coin": "ETH",
                "side": "long",
                "interval": "15m",
                "level_label": "yesterday's low",
                "level_px": price * 0.996,
                "entry": price,
                "stop": price * 0.992,
                "target": price * 1.014,
                "tier": "FAILED",
            }
        ],
        "walls": [],
    }


def test_eth_15m_read_synthesizes_lines_evidence_and_personalization() -> None:
    df15 = _make_bars_df(96, MIN15_MS, start_px=3100.0, drift=0.0002, amp=0.0032, compress_tail=True)
    price = float(df15["close"].iloc[-1])
    screen = _rich_eth_screen(price)
    profile = CryptoProfile(bankroll_usd=20_000.0, risk_per_trade_pct=2.0, max_leverage_cap=8.0, default_order_mode="taker")
    book = BookState(equity_usd=20_000.0, open_risk_usd=200.0, daily_pnl_usd=0.0, exposures=())

    read = cr.build_chart_read("ETH", "15m", df15, screen, profile=profile, book_state=book, max_leverage=25)

    assert read["coin"] == "ETH"
    assert read["interval"] == "15m"
    assert read["interval_label"] == "15M"
    assert "COIL" in read["stance"]
    assert "ETH" in read["headline"]
    assert len(read["what_you_see"]) >= 3
    # Stop hygiene must explicitly warn about PDL (BREAKS)
    assert "BREAKS" in read["course_of_action"]["stop_hygiene"] or "PDH/PDL" in read["course_of_action"]["stop_hygiene"]
    # Risk must be capped at 0.5% unproven cap -> $100 on $20k equity
    assert read["personal"]["risk_capped"] is True
    assert read["personal"]["eff_risk_pct"] == pytest.approx(0.5)
    assert read["personal"]["risk_usd"] == pytest.approx(100.0)
    assert read["personal"]["safe_leverage"] is not None
    assert read["personal"]["safe_leverage"] <= 8.0

    # Evidence tags must match report cards
    ev_tags = {f["name"]: f["evidence"] for f in read["factors"]}
    assert ev_tags["Measured DRAW Magnets"] == "LEAD · DRAW"
    assert ev_tags["PDH/PDL Stop-Trap Risk"] == "LEAD · BREAKS"
    assert ev_tags["HL Liquidation Map"] == "UNREAD '27"
    assert ev_tags["Deribit Dealer GEX"] == "UNCHECKED"
    assert ev_tags["Live 15m Sweep Flag"] == "FAILED"
    assert ev_tags["Session Volatility Clock"] == "FAILED"

    # Quick setups must step past the PDL BREAKS trap for long stop & anchor to DRAW magnet
    long_setup = next(s for s in read["quick_setups"] if s["side"] == "long")
    assert long_setup["stop"] < price * 0.996
    assert long_setup["target_key"] == "line:equal_1h"


def test_all_four_timeframes_produce_distinct_reads_and_mtf_strip() -> None:
    df1d = _make_bars_df(90, 24 * HOUR_MS, start_px=2500.0, drift=0.003, amp=0.025)
    price = float(df1d["close"].iloc[-1])
    df1h = _make_bars_df(96, HOUR_MS, start_px=price * 0.99, drift=-0.0005, amp=0.007)
    df15 = _make_bars_df(96, MIN15_MS, start_px=price, drift=0.0, amp=0.003, compress_tail=True)
    df5 = _make_bars_df(96, MIN5_MS, start_px=price, drift=0.0006, amp=0.0018)
    screen = _rich_eth_screen(price)

    reads, strip = cr.build_screen_chart_reads(
        screen, daily_bars=df1d, hourly_bars=df1h, m15_bars=df15, m5_bars=df5,
        profile=CryptoProfile(bankroll_usd=10_000.0),
    )

    assert set(reads.keys()) == {"1d", "1h", "15m", "5m"}
    assert [s["iv"] for s in strip] == ["5m", "15m", "1h", "1d"]
    # Each timeframe has its own distinct interval label, stop floor, and headline
    assert reads["5m"]["personal"]["stop_floor_frac"] < reads["1h"]["personal"]["stop_floor_frac"]
    assert reads["15m"]["headline"] != reads["1d"]["headline"]
    assert reads["5m"]["interval_label"] == "5M"
    assert reads["1d"]["interval_label"] == "1D"


def test_personalization_handles_open_exposure_heat_cap_and_daily_loss_limit() -> None:
    df15 = _make_bars_df(60, MIN15_MS, start_px=3000.0)
    price = float(df15["close"].iloc[-1])
    screen = _rich_eth_screen(price)
    prof = CryptoProfile(bankroll_usd=10_000.0, max_portfolio_heat_pct=10.0, daily_loss_limit_pct=6.0)

    # 1. Existing open exposure on ETH
    book_open = BookState(
        equity_usd=10_000.0,
        open_risk_usd=200.0,
        exposures=(OpenExposure(coin="ETH", side="long", notional_usd=3_000.0, risk_usd=200.0),),
    )
    r_open = cr.build_chart_read("ETH", "15m", df15, screen, profile=prof, book_state=book_open)
    assert any("open ETH LONG" in line for line in r_open["what_you_see"])
    assert "Manage your existing ETH long" in r_open["course_of_action"]["primary"]

    # 2. Portfolio heat full
    book_full = BookState(equity_usd=10_000.0, open_risk_usd=1_050.0)
    r_full = cr.build_chart_read("ETH", "15m", df15, screen, profile=prof, book_state=book_full)
    assert "BOOK FULL" in r_full["stance"]
    assert r_full["personal"]["risk_usd"] == 0.0

    # 3. Daily loss limit hit
    book_loss = BookState(equity_usd=10_000.0, open_risk_usd=0.0, daily_pnl_usd=-650.0)
    r_loss = cr.build_chart_read("ETH", "15m", df15, screen, profile=prof, book_state=book_loss)
    assert "DAILY LOSS LIMIT" in r_loss["stance"]


def test_coin_dialog_and_odds_cone_reads() -> None:
    df1d = _make_bars_df(60, 24 * HOUR_MS, start_px=3000.0)
    price = float(df1d["close"].iloc[-1])
    detail = {
        "coin": "ETH",
        "mark_px": price,
        "funding_apr": 0.48,
        "funding_7d_avg_apr": 0.30,
        "rv20": 0.72,
        "atr14": price * 0.035,
        "atr_pct": 0.035,
        "max_leverage": 25,
        "spread_bps": 3.5,
        "candles": [
            {"t": int(r.open_time_ms), "o": float(r.open), "h": float(r.high), "l": float(r.low), "c": float(r.close)}
            for r in df1d.itertuples()
        ],
        "slippage": [{"notional": 10_000, "entry_slippage_bps": 4.0, "exit_slippage_bps": 4.2, "fully_filled": True}],
    }
    d_read = cr.build_coin_dialog_read(detail, profile=CryptoProfile(bankroll_usd=10_000.0))
    assert "CROWDED FUNDING" in d_read["stance"]
    assert len(d_read["factors"]) >= 3

    odds_payload = {
        "coin": "ETH",
        "price": 3000.0,
        "horizon_days": 7,
        "range": {"bands": {"50": [2850.0, 3160.0], "80": [2690.0, 3340.0], "95": [2480.0, 3610.0]}},
        "regime": {"vol_daily": 0.045, "vol_daily_usual": 0.030},
        "evidence": {"label": "checked"},
        "trade": {"p_stop_touched": 0.58, "p_liq": 0.09, "liq_before_stop": False, "p_win_first": 0.34, "fair_win_rate": 0.33},
        "context_flags": [{"label": "Crowded longs", "severity": "warning", "text": "Funding high"}],
    }
    o_read = cr.build_odds_cone_read(odds_payload)
    assert "LEVERAGE TOO HIGH" in o_read["stance"]
    assert "$2,690" in o_read["headline"] and "$3,340" in o_read["headline"]
    assert any(f["evidence"] == "VALIDATED" for f in o_read["factors"])


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_crypto_chart_read_renders_and_audits_in_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None

    today = 20_430
    now_ms = today * lv.DAY_MS + 14 * HOUR_MS
    i = np.arange(160)
    close = 3000.0 * np.exp(0.001 * i)
    open_ = np.r_[close[0], close[:-1]]
    bars = lv.Bars(
        day=np.arange(today - 160, today, dtype=np.int64),
        open=open_,
        high=np.maximum(open_, close) * 1.015,
        low=np.minimum(open_, close) * 0.985,
        close=close,
    )
    price = float(close[-1])
    screen = clean(ls.build_screen("ETH", bars, price=price, now_ms=now_ms, liq={"status": "off"}))
    # Inject rich GEX + BREAKS + DRAW so hidden-layer alert & draft-plan audit both exercise
    screen.update({
        "gex": _rich_eth_screen(price)["gex"],
        "levels": _rich_eth_screen(price)["levels"],
        "intraday_levels": _rich_eth_screen(price)["intraday_levels"],
    })
    df15 = _make_bars_df(80, MIN15_MS, start_px=price, compress_tail=True)
    df1h = _make_bars_df(80, HOUR_MS, start_px=price)
    df1d = pd.DataFrame({
        "open_time_ms": bars.day * lv.DAY_MS,
        "open": bars.open, "high": bars.high, "low": bars.low, "close": bars.close,
    })
    reads, strip = cr.build_screen_chart_reads(
        screen, daily_bars=df1d, hourly_bars=df1h, m15_bars=df15,
        profile=CryptoProfile(bankroll_usd=15_000.0),
    )
    screen["chart_reads"] = clean(reads)
    screen["timeframe_strip"] = clean(strip)

    js_file = tmp_path / "crypto.js"
    js_file.write_text(CRYPTO_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    data_file = tmp_path / "screen.json"
    data_file.write_text(json.dumps(screen, allow_nan=False), encoding="utf-8")

    runner = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const screen = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '', className: '', style: {}, dataset: {},
  classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [], contains: () => false,
  closest: () => null, focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900, localStorage: { getItem: () => null, setItem: noop },
  location: { hash: '', href: '' }, URLSearchParams,
  document: { documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop }, hidden: false,
    getElementById: id => (byId[id] || (byId[id] = fakeEl())), createElement: () => fakeEl(),
    querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src + '\n;globalThis.__S = S;', ctx);
const S = ctx.__S;
S.tab = 'levels';
S.levels.coin = 'ETH';
S.levels.iv = '15m';
S.levels.result = screen;

// 1. 15M Chart Read renders with MTF strip, Hidden Layer Signal (GEX is off by default), and quick setup buttons
const html15 = ctx.lvChartReadHtml(S.levels);
for (const tok of ['Personalized Chart Read', '15M', 'What You\'re Seeing', 'Best Course of Action',
                   'Hidden Layer Signal', 'data-lvlayer="gex"', 'data-crsetup="long"', 'data-lviv="15m"', 'LEAD · DRAW']) {
  if (!html15.includes(tok)) throw new Error('15m chart read missing: ' + tok);
}
if (/NaN|undefined/.test(html15)) throw new Error('NaN/undefined in 15m chart read');

// 2. Placing a draft stop right on the PDL BREAKS level triggers the live Draft Plan Audit warning
const brk = screen.levels.find(x => x.finding === 'BREAKS');
S.levels.plan.coin = 'ETH';
S.levels.plan.stop = String(brk.price);
S.levels.plan.target = String(screen.price * 1.02);
const htmlAudit = ctx.lvChartReadHtml(S.levels);
if (!htmlAudit.includes('Draft Plan Audit') || !htmlAudit.includes('BREAKS')) {
  throw new Error('Draft Plan Audit failed to catch BREAKS stop trap');
}

// 3. Full levelsOut includes lv-chart-read container
const full = ctx.levelsOut(S.levels);
if (!full.includes('id="lv-chart-read"')) throw new Error('levelsOut missing #lv-chart-read');
console.log('ok');
"""
    run_file = tmp_path / "run.js"
    run_file.write_text(runner, encoding="utf-8")
    res = subprocess.run([node, str(run_file), str(js_file), str(data_file)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "ok" in res.stdout
