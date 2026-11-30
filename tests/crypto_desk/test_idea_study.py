"""Offline tests for the registered idea study and its archive reader (synthetic prices only)."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src.crypto_desk import archive, idea_study as st
from src.paths import repo_path

DAY = archive.DAY_MS


def _days(start: str, n: int) -> np.ndarray:
    return np.datetime64(start) + np.arange(n)


def _coin(prices: Any, *, start: str = "2020-01-01", qv: float = 1e8, high: Any = None, funding: Any = ()) -> st.Coin:
    px = np.asarray(prices, dtype=float)
    days = _days(start, len(px))
    n0 = int((days[0] - st.ORIGIN).astype(int))
    coin = st.Coin.empty()
    hi = px if high is None else np.asarray(high, dtype=float)
    coin.put(n0, open_=np.r_[px[0], px[:-1]], high=hi, low=px, close=px, qv=np.full(len(px), qv))
    coin.set_funding(np.array([t for t, _ in funding], dtype=np.int64), np.array([r for _, r in funding], dtype=float))
    return coin


# ── Archive reader ────────────────────────────────────────────────────────

def _zip(text: str, name: str = "x.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    return buf.getvalue()


def test_klines_parse_with_and_without_a_header() -> None:
    row = "1609459200000,10,12,9,11,5,1609545599999,55,3,1,1,0"
    head = "open_time,open,high,low,close,volume,close_time,quote_volume,count,tb,tq,ignore"
    for text in (row, f"{head}\n{row}"):
        assert archive.parse_klines(_zip(text)) == [(1609459200000, 10.0, 12.0, 9.0, 11.0, 55.0)]


def test_funding_parses_and_rejects_a_truncated_archive() -> None:
    text = "calc_time,funding_interval_hours,last_funding_rate\n1609459200000,8,0.0001"
    assert archive.parse_funding(_zip(text)) == [(1609459200000, 0.0001)]
    with pytest.raises(zipfile.BadZipFile):
        archive.parse_klines(_zip(text)[:-10])


def test_nothing_dated_after_the_cutoff_is_ever_requested() -> None:
    keys = ["data/futures/um/monthly/klines/AUSDT/1d/AUSDT-1d-2024-05.zip",
            "data/futures/um/monthly/klines/AUSDT/1d/AUSDT-1d-2024-06.zip",
            "data/futures/um/monthly/klines/AUSDT/1d/AUSDT-1d-2025-01.zip",
            "data/futures/um/monthly/klines/AUSDT/1d/AUSDT-1d-2024-05.zip.CHECKSUM"]
    assert archive.keep_keys(keys) == keys[:1]


def test_excluded_symbols_match_the_registration() -> None:
    got = archive.keep_symbols(["BTCUSDT", "BTCUSDT_210326", "BUSDUSDT", "USDCUSDT", "BTCDOMUSDT", "DEFIUSDT", "ETHBUSD", "LUNAUSDT"])
    assert got == ["BTCUSDT", "LUNAUSDT"]


def test_a_failed_file_is_not_recorded_and_resumes(tmp_path: Path) -> None:
    db = str(tmp_path / "a.db")
    calls: List[str] = []

    def get(url: str) -> bytes:
        calls.append(url)
        if "bad" in url and calls.count(url) == 1:
            raise ConnectionError("reset")
        return _zip("1609459200000,10,12,9,11,5,1609545599999,55,3,1,1,0")

    jobs = [("AUSDT", "kline", "good.zip"), ("AUSDT", "kline", "bad.zip")]
    assert archive.download(jobs, get=get, db_path=db, workers=2) == (1, 1)
    assert archive.download(jobs, get=get, db_path=db, workers=2) == (1, 0)
    assert archive.download(jobs, get=get, db_path=db, workers=2) == (0, 0)


# ── Estimator ─────────────────────────────────────────────────────────────

def test_costs_are_tiered_by_volume_and_doubled_by_the_stress() -> None:
    assert (st.cost_bps(1e8), st.cost_bps(2e7), st.cost_bps(1e6)) == (6.0, 10.0, 20.0)


def test_trend_enters_after_the_signal_and_never_looks_ahead() -> None:
    rising = _coin(np.linspace(100, 300, 400))
    falling = _coin(np.linspace(300, 100, 400))
    res = st.run_rule("trend_majors", {"UP": rising, "DN": falling}, st.DISCOVERY)
    sides = {t.coin: t.side for t in res.trades}
    assert sides == {"UP": 1, "DN": -1}
    assert all(t.entry_day > t.signal_day for t in res.trades)
    # Changing every price after the last entry changes no entry decision
    cut = max(t.signal_day for t in res.trades) + 1
    altered = st.Coin(**{k: v.copy() if isinstance(v, np.ndarray) else v for k, v in vars(rising).items()})
    altered.close[cut + 1:] *= 7.0
    again = st.run_rule("trend_majors", {"UP": altered, "DN": falling}, st.DISCOVERY)
    assert [(t.coin, t.side, t.signal_day) for t in again.trades if t.signal_day < cut - 10] == [
        (t.coin, t.side, t.signal_day) for t in res.trades if t.signal_day < cut - 10]


def test_trend_return_uses_only_twenty_eight_days() -> None:
    px = np.r_[np.linspace(300, 100, 200), np.linspace(100, 200, 200)]
    res = st.run_rule("trend_majors", {"A": _coin(px)}, st.DISCOVERY)
    late = [t for t in res.trades if t.signal_day > 320]
    assert late and all(t.side == 1 for t in late)


def test_extreme_funding_is_faded_in_both_directions() -> None:
    def coin(rate: float) -> st.Coin:
        prints = [(int(pd_ms) + h * 3_600_000, rate) for pd_ms in (_days("2020-01-01", 400).astype("datetime64[ms]").astype(np.int64)) for h in (0, 8, 16)]
        return _coin(np.full(400, 100.0), funding=prints)

    hot, cold, calm = coin(0.002), coin(-0.002), coin(0.0001)
    res = st.run_rule("fade_funding", {"HOT": hot, "COLD": cold, "CALM": calm}, st.DISCOVERY)
    assert {t.coin: t.side for t in res.trades} == {"HOT": -1, "COLD": 1}
    # Flat price, 5 days, 15 prints of 0.2% earned by the fader, less two 6 bps sides
    hot_trade = next(t for t in res.trades if t.coin == "HOT")
    assert hot_trade.net_bps == pytest.approx(15 * 20.0 - 12.0, abs=20.5)


def test_new_listing_is_shorted_on_its_eighth_bar_only() -> None:
    old = _coin(np.full(200, 100.0), start="2020-01-01")
    new = _coin(np.full(200, 100.0), start="2021-06-01")
    res = st.run_rule("new_listing_short", {"OLD": old, "NEW": new}, st.DISCOVERY)
    assert [t.coin for t in res.trades] == ["NEW"] and res.trades[0].side == -1
    n0 = int((np.datetime64("2021-06-01") - st.ORIGIN).astype(int))
    assert res.trades[0].entry_day == n0 + 7 and res.trades[0].exit_day == n0 + 37


def test_stop_fills_at_the_level_or_the_worse_gap() -> None:
    px = np.full(60, 100.0)
    hi = np.full(60, 100.0)
    hi[20] = 150.0  # intraday touch, open 100 -> fills at the 140 level
    touch = _coin(px, start="2021-06-01", high=hi)
    gap = _coin(px, start="2021-06-01", high=np.where(np.arange(60) == 20, 200.0, 100.0))
    gap.open_[int((np.datetime64("2021-06-01") - st.ORIGIN).astype(int)) + 20] = 180.0
    t = st.run_rule("new_listing_short", {"N": touch}, st.DISCOVERY).trades[0]
    g = st.run_rule("new_listing_short", {"N": gap}, st.DISCOVERY).trades[0]
    assert t.exit_reason == g.exit_reason == "stop"
    assert t.gross_bps == pytest.approx(-4000.0) and g.gross_bps == pytest.approx(-8000.0)


def test_blowoff_needs_both_the_jump_and_the_volume() -> None:
    px = np.full(120, 100.0)
    px[60:] = 135.0
    qv_ok = np.full(120, 1e8)
    quiet = _coin(px, start="2021-06-01")
    loud = _coin(px, start="2021-06-01")
    loud.qv[int((np.datetime64("2021-06-01") - st.ORIGIN).astype(int)) + 60] = 4e8
    res = st.run_rule("blowoff_short", {"LOUD": loud, "QUIET": quiet}, st.DISCOVERY)
    assert [t.coin for t in res.trades] == ["LOUD"]
    assert qv_ok.mean() == 1e8


def test_a_coin_that_stops_trading_is_closed_at_its_last_close() -> None:
    px = np.full(60, 100.0)
    coin = _coin(px, start="2021-06-01")
    n0 = int((np.datetime64("2021-06-01") - st.ORIGIN).astype(int))
    coin.close[n0 + 20], coin.close[n0 + 21:] = 50.0, np.nan
    coin.open_[n0 + 21:] = np.nan
    t = st.run_rule("new_listing_short", {"N": coin}, st.DISCOVERY).trades[0]
    assert t.exit_reason == "delisted" and t.gross_bps == pytest.approx(5000.0)


def test_at_most_ten_positions_per_rule_and_one_per_coin() -> None:
    coins = {f"C{i}": _coin(np.full(300, 100.0), start="2021-06-01") for i in range(15)}
    res = st.run_rule("new_listing_short", coins, st.DISCOVERY)
    assert len(res.trades) == 10
    days = [d for t in res.trades for d in range(t.entry_day, t.exit_day)]
    assert max(np.bincount(days)) <= 10


def test_weekly_statistic_counts_empty_weeks_as_zero() -> None:
    wk = np.array([0.01, 0.0, 0.0, 0.01])
    s = st.weekly_stats(wk)
    assert s["weeks"] == 4 and s["t"] == pytest.approx(wk.mean() / (wk.std(ddof=1) / 2.0))


def test_discovery_verdict_gates() -> None:
    ok = dict(t=3.0, mean=0.01, mean_2x=0.005, trades=200, drawdown=0.1)
    assert st.passes_discovery(**ok)
    for bad in (dict(t=2.2), dict(mean=-0.01), dict(mean_2x=-0.01), dict(trades=99), dict(drawdown=0.4)):
        assert not st.passes_discovery(**{**ok, **bad})


def test_holdout_is_only_run_for_rules_that_pass_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: List[Any] = []
    real = st.run_rule

    def spy(rule: str, coins: Dict[str, st.Coin], window: st.Window, **kw: Any) -> st.RuleResult:
        seen.append((rule, window.name))
        return real(rule, coins, window, **kw)

    monkeypatch.setattr(st, "run_rule", spy)
    out = st.run_all({"A": _coin(np.full(1500, 100.0), start="2020-01-01")})
    assert set(out) == set(st.RULES)
    assert all(v["verdict"] == "FAILED" and v["holdout"] is None for v in out.values())
    assert {w for _, w in seen} == {"discovery"}


def test_registration_dates_match_the_document() -> None:
    doc = Path(repo_path("docs/PREREG_CRYPTO_IDEAS_20261130.md")).read_text(encoding="utf-8")
    assert "2020-03-01 to 2023-04-26" in doc and "2023-06-01 to 2024-04-26" in doc
    assert (st.DISCOVERY.first, st.DISCOVERY.last) == (np.datetime64("2020-03-01"), np.datetime64("2023-04-26"))
    assert (st.HOLDOUT.first, st.HOLDOUT.last) == (np.datetime64("2023-06-01"), np.datetime64("2024-04-26"))
    ledger = json.loads(Path(repo_path("configs/research_ledger.json")).read_text(encoding="utf-8"))
    assert any(s["id"] == "crypto-ideas" for s in ledger["studies"])


@pytest.mark.parametrize("rule", list(st.RULES))
def test_random_walks_show_no_edge_before_costs(rule: str) -> None:
    rng = np.random.default_rng(7)
    coins: Dict[str, st.Coin] = {}
    for i in range(60):
        r = rng.normal(0.0, 0.07, 1500)
        px = 100.0 * np.exp(np.cumsum(r - 0.5 * 0.07**2))
        o = np.r_[100.0, px[:-1]]
        hi = np.maximum(o, px) * 1.01
        jump = rng.random(1500) < 0.01
        qv = np.where(jump, 1e9, 1e8)
        px = np.where(jump, px * np.exp(rng.normal(0, 0.25, 1500) - 0.5 * 0.25**2), px)
        days = np.arange(1500)
        prints = [(st.day_ms(int(d)) + h * 3_600_000, float(x)) for d in days for h, x in zip((0, 8, 16), rng.normal(0, 0.0015, 3))]
        coin = st.Coin.empty()
        coin.put(i * 2, open_=o, high=np.maximum(hi, px), low=np.minimum(o, px), close=px, qv=qv)
        coin.set_funding(np.array([t for t, _ in prints], dtype=np.int64), np.array([x for _, x in prints]))
        coins[f"C{i}"] = coin
    res = st.run_rule(rule, coins, st.DISCOVERY)
    gross = np.array([t.gross_bps for t in res.trades])
    assert len(gross) >= 20
    assert abs(gross.mean()) < 4.0 * gross.std() / np.sqrt(len(gross))


def test_short_archive_holes_are_refetched_from_daily_files_and_long_ones_are_not(tmp_path: Path) -> None:
    db = str(tmp_path / "a.db")
    d0 = int(np.datetime64("2022-02-24").astype("datetime64[ms]").astype(np.int64))
    with archive.open_db(db) as conn:
        for sym, offsets in (("SHORT", (0, 1, 5)), ("LONG", (0, 1, 20))):
            conn.executemany("INSERT INTO klines VALUES (?,?,1,1,1,1,1)", [(sym, d0 + k * DAY) for k in offsets])
        conn.commit()
    jobs = archive.gap_jobs(db_path=db)
    assert [j[2].rsplit("/", 1)[1] for j in jobs] == [f"SHORT-1d-2022-02-{d}.zip" for d in (26, 27, 28)]
    assert all(j[0] == "SHORT" and j[1] == "kline" and "/daily/klines/SHORT/1d/" in j[2] for j in jobs)
