"""Offline unit & JS-syntax tests for UI Upgrade v1 (fan cones, book-risk/calendar APIs, pills, Ctrl+K)."""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.crypto_desk.odds import build_odds
from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.engine import DecisionHub
from src.decision_hub.web import DecisionWebApp
from src.decision_hub.web_page import DECIDE_HTML
from src.odds.equity_odds import build_equity_odds


def _make_equity_df(n: int = 700, end: dt.date = dt.date(2026, 12, 4)) -> pd.DataFrame:
    dates = []
    cur = end
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= dt.timedelta(days=1)
    dates.reverse()
    rng = np.random.default_rng(7)
    closes = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.012, n)))
    return pd.DataFrame({"date": dates, "close": closes, "high": closes * 1.01, "low": closes * 0.99, "volume": np.full(n, 1e6)})


def test_equity_and_crypto_odds_emit_valid_tape_and_fan_cones():
    df = _make_equity_df()
    eq = build_equity_odds("SPY", df, price=550.0, asof=dt.date(2026, 12, 4), horizon_days=14, n_paths=1000)
    assert len(eq["tape"]) == 45
    assert abs(eq["tape"][-1]["close"] - 550.0) < 0.01
    assert len(eq["fan"]) >= 5
    assert eq["fan"][0]["p50"] == 550.0
    for pt in eq["fan"]:
        assert pt["p025"] <= pt["p10"] <= pt["p25"] <= pt["p50"] <= pt["p75"] <= pt["p90"] <= pt["p975"]

    rng = np.random.default_rng(9)
    n = 850
    start_d = dt.date(2024, 8, 1)
    times = [
        int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
        for d in (start_d + dt.timedelta(days=i) for i in range(n))
    ]
    closes = 90_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.025, n)))
    c_df = pd.DataFrame({"open_time_ms": times, "close": closes, "high": closes * 1.02, "low": closes * 0.98, "volume": np.full(n, 500.0)})
    now_ms = int(dt.datetime(2026, 12, 4, 12, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    cr = build_odds("BTC", c_df, price=95_000.0, now_ms=now_ms, horizon_days=7, n_paths=1000)
    assert len(cr["tape"]) >= 45
    assert len(cr["fan"]) == 8
    assert cr["fan"][0]["p50"] == 95_000.0
    for pt in cr["fan"]:
        assert pt["p025"] <= pt["p10"] <= pt["p25"] <= pt["p50"] <= pt["p75"] <= pt["p90"] <= pt["p975"]


def test_decide_calendar_and_book_risk_endpoints(tmp_path: Path):
    odb = tmp_path / "ohlcv.db"
    df_spy = _make_equity_df(n=700)
    df_qqq = _make_equity_df(n=700)
    df_qqq["close"] = df_qqq["close"] * 1.2
    con = sqlite3.connect(str(odb))
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    for t, d in (("SPY", df_spy), ("QQQ", df_qqq)):
        con.executemany(
            "INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
            [(t, row.date, float(row.close), float(row.high), float(row.low), float(row.volume)) for row in d.itertuples()],
        )
    con.commit()
    con.close()

    hub = DecisionHub(ohlcv_db=str(odb), journal_db=str(tmp_path / "j.db"), pick_log_db=str(tmp_path / "p.db"))
    app = DecisionWebApp(hub=hub)
    hdrs = {"Host": "127.0.0.1:8000"}

    cal_reply = app.handle("GET", "/decide/api/calendar", headers=hdrs)
    assert cal_reply is not None and cal_reply.status == 200
    cal = json.loads(cal_reply.body.decode("utf-8"))
    assert "events" in cal and "asof" in cal

    # POST without write header is refused
    denied = app.handle("POST", "/decide/api/book-risk", headers=hdrs, body=b'{"holdings":{"SPY":5000}}')
    assert denied is not None and denied.status == 403

    ok_reply = app.handle(
        "POST",
        "/decide/api/book-risk",
        headers={**hdrs, "X-Decision-Hub": "1"},
        body=json.dumps({"holdings": {"SPY": 5000, "QQQ": 3000}}).encode("utf-8"),
    )
    assert ok_reply is not None and ok_reply.status == 200
    bk = json.loads(ok_reply.body.decode("utf-8"))
    assert bk["available"] is True and bk["total_usd"] == 8000.0
    assert bk["joint_bad_week_usd"] > 0 and bk["stress_bad_week_usd"] > 0


def test_decide_and_crypto_html_visual_components_and_js_syntax(tmp_path: Path):
    for name, html, tokens in (
        ("decide", DECIDE_HTML, ("renderFanChartSvg", "fanChart(", "renderIvTermSvg", "bookRiskCardHtml", "contextPillsHtml", "openCmdPalette", "cal-bar")),
        ("crypto", CRYPTO_HTML, ("cryptoFanSvg", "cryptoContextPills", "openCryptoCmd", "odds-lev-slider")),
    ):
        assert not re.findall(r"""(?:src|href)=["']https?://""", html), f"External URL found in {name}"
        for tok in tokens:
            assert tok in html, f"Missing {tok} in {name}"
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        node = shutil.which("node")
        if node is not None:
            js_file = tmp_path / f"{name}.js"
            js_file.write_text(script, encoding="utf-8")
            res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
            assert res.returncode == 0, f"{name} JS syntax error:\n{res.stderr}"
