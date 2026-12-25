"""Tests for the /desk Evidence Card price chart (desk_price_history, build_desk_card, openCard)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Optional, Tuple

import pytest

from src.web_terminal import TERMINAL_HTML, build_desk_card, desk_price_history


def _make_ohlcv_db(path: Path, rows: List[Tuple[str, str, Optional[float]]]) -> str:
    con = sqlite3.connect(str(path))
    try:
        con.execute(
            "CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL, "
            "PRIMARY KEY (ticker, date))"
        )
        con.executemany(
            "INSERT INTO ohlcv(ticker, date, close, high, low, volume) VALUES (?, ?, ?, ?, ?, ?)",
            [(tk, d, c, c, c, 1000.0) for tk, d, c in rows],
        )
        con.commit()
    finally:
        con.close()
    return str(path)


def _dates(n: int, start: dt.date = dt.date(2025, 1, 2)) -> List[str]:
    out: List[str] = []
    cur = start
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += dt.timedelta(days=1)
    return out


def test_sma50_and_sma200_use_full_history_and_exact_values(tmp_path: Path) -> None:
    ds = _dates(300)
    db = _make_ohlcv_db(tmp_path / "eq.db", [("SYN", d, float(100 + i)) for i, d in enumerate(ds)])

    full = desk_price_history("SYN", db, days=300)
    assert full is not None
    assert full["adjusted"] is True
    assert full["dates"] == ds
    assert len(full["close"]) == 300
    assert all(v is None for v in full["sma50"][:49])
    assert full["sma50"][49] == pytest.approx(124.5)
    assert full["sma50"][299] == pytest.approx(374.5)
    assert all(v is None for v in full["sma200"][:199])
    assert full["sma200"][199] == pytest.approx(199.5)
    assert full["sma200"][299] == pytest.approx(299.5)
    assert all(v is not None for v in full["sma200"][199:])

    # Default 252-day slice keeps averages computed over the full 300-row history (indices 48..299).
    sliced = desk_price_history("syn", db)
    assert sliced is not None
    assert sliced["adjusted"] is True
    assert len(sliced["dates"]) == 252
    assert sliced["dates"][0] == ds[48] and sliced["dates"][-1] == ds[-1]
    assert sliced["sma50"][0] is None and sliced["sma50"][1] == pytest.approx(124.5)
    assert sliced["sma50"][-1] == pytest.approx(374.5)
    assert all(v is None for v in sliced["sma200"][:151])
    assert sliced["sma200"][151] == pytest.approx(199.5)
    assert sliced["sma200"][-1] == pytest.approx(299.5)


def test_short_history_leaves_sma200_blank(tmp_path: Path) -> None:
    ds = _dates(80)
    db = _make_ohlcv_db(tmp_path / "eq.db", [("SHORT", d, 50.0 + i) for i, d in enumerate(ds)])

    got = desk_price_history("SHORT", db)
    assert got is not None
    assert len(got["dates"]) == 80
    assert all(v is None for v in got["sma50"][:49])
    assert got["sma50"][49] == pytest.approx(74.5)
    assert all(v is None for v in got["sma200"])


def test_missing_or_invalid_bar_stays_a_gap_and_is_never_filled(tmp_path: Path) -> None:
    ds = _dates(65)
    rows: List[Tuple[str, str, Optional[float]]] = [
        ("GAP", d, None if i == 20 else float(10 + i)) for i, d in enumerate(ds)
    ]
    db = _make_ohlcv_db(tmp_path / "eq.db", rows)

    got = desk_price_history("GAP", db)
    assert got is not None
    assert got["close"][20] is None
    # Windows including index 20 (indices 49..64) must stay None rather than filling the gap.
    assert all(v is None for v in got["sma50"][49:])

    all_bad = _make_ohlcv_db(tmp_path / "bad.db", [("BAD", d, None) for d in ds[:5]])
    assert desk_price_history("BAD", all_bad) is None


def test_highs_lows_and_volume_come_with_the_closes_and_bad_ones_stay_missing(tmp_path: Path) -> None:
    ds = _dates(260)
    db = _make_ohlcv_db(tmp_path / "eq.db", [("RNG", d, 100.0 + i) for i, d in enumerate(ds)])
    con = sqlite3.connect(db)
    con.execute("UPDATE ohlcv SET high = close + 2, low = close - 3")
    con.execute("UPDATE ohlcv SET high = 5, low = 9 WHERE date = ?", (ds[258],))
    con.execute("UPDATE ohlcv SET volume = 0 WHERE date = ?", (ds[257],))
    con.commit()
    con.close()

    got = desk_price_history("RNG", db, days=100)
    assert got is not None
    assert len(got["high"]) == len(got["low"]) == len(got["volume"]) == len(got["dates"]) == 100
    assert (got["high"][-1], got["low"][-1], got["volume"][-1]) == (361.0, 356.0, 1000.0)
    assert got["high"][-2] is None and got["low"][-2] is None, "a high under its low is not a range"
    assert got["volume"][-3] is None
    # the last 252 sessions, not just the 100 shown and not all 260
    assert got["high_52w"] == 361.0 and got["low_52w"] == 105.0

    young = _make_ohlcv_db(tmp_path / "young.db", [("NEW", d, 10.0) for d in ds[:90]])
    fresh = desk_price_history("NEW", young)
    assert fresh is not None and fresh["high_52w"] is None and fresh["low_52w"] is None


def test_missing_ticker_or_missing_database_returns_none(tmp_path: Path) -> None:
    missing_db = tmp_path / "does_not_exist.db"
    assert desk_price_history("SPY", str(missing_db)) is None
    assert not missing_db.exists(), "must not create a missing database file"

    db = _make_ohlcv_db(tmp_path / "eq.db", [("AAPL", "2026-01-02", 200.0)])
    assert desk_price_history("MSFT", db) is None
    assert desk_price_history("AAPL", db, days=0) is None

    empty_db = tmp_path / "no_table.db"
    sqlite3.connect(str(empty_db)).close()
    assert desk_price_history("AAPL", str(empty_db)) is None


def test_build_desk_card_includes_price_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.alpha.macro_plumbing as mp
    import src.alpha.options_for_shares as ofs
    import src.alpha.premortem as pm
    import src.profile as prof_mod

    ds = _dates(60)
    db = _make_ohlcv_db(tmp_path / "eq.db", [("NVDA", d, 100.0 + i) for i, d in enumerate(ds)])

    fake_dos = SimpleNamespace(spot=159.0, to_dict=lambda: {"spot": 159.0, "risk_flags": []})
    fake_card = SimpleNamespace(verdict="WATCH", verdict_style="amber", reasons=["ok"], warnings=[], dossier=fake_dos)
    fake_hub = SimpleNamespace(card=lambda tk, dossier=None, chain_db=None: fake_card)
    fake_prov = SimpleNamespace(
        ohlcv_db=db,
        chain_db=str(tmp_path / "chains.db"),
        get_dossier=lambda tk, **kw: fake_dos,
        get_hub=lambda: fake_hub,
    )
    monkeypatch.setattr(ofs, "scan_option_signals_for_shares", lambda **kw: [])
    monkeypatch.setattr(mp, "load_macro_plumbing", lambda: None)
    monkeypatch.setattr(prof_mod, "load_profile", lambda: SimpleNamespace(account_type="TFSA"))
    monkeypatch.setattr(
        pm,
        "build_premortem",
        lambda *a, **kw: SimpleNamespace(to_dict=lambda: {"summary": "ok", "kill_switches": []}),
    )

    out = build_desk_card("nvda", provider=fake_prov)
    assert out["ticker"] == "NVDA"
    ph = out["price_history"]
    assert ph is not None and ph["adjusted"] is True
    assert len(ph["dates"]) == 60 and ph["sma50"][49] == pytest.approx(124.5) and ph["sma200"][-1] is None


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_open_card_mounts_adjusted_line_chart_with_averages_and_no_strikes(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    script = TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
    js_path = tmp_path / "desk.js"
    js_path.write_text(script, encoding="utf-8")

    # Syntax check first.
    chk = subprocess.run([node, "--check", str(js_path)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    runner = tmp_path / "run_card.js"
    runner.write_text(
        r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const noop = () => {};
const mk = id => ({
  id, innerHTML: '', textContent: '', value: '', style: {}, className: '',
  classList: { toggle: noop, add: noop, remove: noop },
  setAttribute: noop, getAttribute: () => null, addEventListener: noop,
  querySelector: () => null, querySelectorAll: () => [],
});
const byId = {};
const calls = [];
const payloads = {
  '/desk/api/card/NVDA': {
    ticker: 'NVDA', verdict: 'WATCH', verdict_style: 'amber', reasons: ['Strong trend'], warnings: [],
    dossier: { spot: 150.0, risk_flags: [] },
    premortem: { summary: 'Clean', kill_switches: [] },
    price_history: {
      dates: ['2026-01-02', '2026-01-05', '2026-01-06'],
      close: [148.0, 149.5, 150.0],
      sma50: [null, 142.0, 142.5],
      sma200: [null, null, 130.0],
      adjusted: true,
    },
  },
  '/desk/api/card/NODATA': {
    ticker: 'NODATA', verdict: 'SKIP', verdict_style: 'red', reasons: [], warnings: [],
    dossier: { spot: 0, risk_flags: [] },
    premortem: { summary: 'No history', kill_switches: [] },
    price_history: null,
  },
};
const ctx = {
  console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, Promise,
  isFinite, isNaN, parseFloat, parseInt, encodeURIComponent, decodeURIComponent,
  setTimeout: () => 0, clearTimeout: noop, requestAnimationFrame: noop,
  innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop },
  location: { hash: '', href: '' }, URLSearchParams,
  document: {
    readyState: 'complete',
    documentElement: { setAttribute: noop, getAttribute: () => 'dark' },
    body: { appendChild: noop }, head: { appendChild: noop },
    getElementById: id => (byId[id] || (byId[id] = mk(id))),
    createElement: () => mk(''),
    querySelector: () => mk('q'),
    querySelectorAll: () => [],
    addEventListener: noop,
  },
  addEventListener: noop,
  fetch: url => Promise.resolve({ ok: true, json: () => Promise.resolve(payloads[url] || {}) }),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src, ctx);
ctx.pcMount = (hostId, key, spec) => calls.push({ hostId, key, spec });
(async () => {
  await ctx.openCard('NVDA');
  const html1 = byId['c-body'].innerHTML;
  await ctx.openCard('NODATA');
  const html2 = byId['c-body'].innerHTML;
  console.log(JSON.stringify({ calls, html1, html2 }));
})().catch(e => { console.error(e && e.stack || e); process.exit(1); });
""",
        encoding="utf-8",
    )
    res = subprocess.run([node, str(runner), str(js_path)], capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr or res.stdout
    out: Any = json.loads(res.stdout)
    assert len(out["calls"]) == 2

    c1 = out["calls"][0]
    assert c1["hostId"] == "c-px" and c1["key"] == "card:NVDA"
    assert c1["spec"]["kind"] == "line"
    assert "adjusted" in c1["spec"]["label"].lower()
    assert not c1["spec"].get("lines"), "no option strike lines on adjusted stock closes"
    assert len(c1["spec"]["data"]) == 3
    assert [ov["name"] for ov in c1["spec"]["overlays"]] == ["50-day average", "200-day average"]
    assert c1["spec"]["overlays"][0]["data"][0]["value"] is None
    assert "adjusted" in out["html1"].lower() and 'id="c-px"' in out["html1"]

    c2 = out["calls"][1]
    assert c2["hostId"] == "c-px" and c2["key"] == "card:NODATA"
    assert c2["spec"]["data"] == []
    assert c2["spec"]["overlays"] == []
