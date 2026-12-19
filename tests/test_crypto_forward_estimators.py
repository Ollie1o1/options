"""The three forward estimators written before their reads (liquidation map, playbooks shadow book, coin calls).

Synthetic data only: no stored snapshot, shadow trade or call is read here.
"""
import datetime as dt
import json
import math
import sqlite3

import pandas as pd

from src import interim_reads as ir
from src.crypto_desk import btc_trend_study as bts
from src.crypto_desk import coin_call_forward as cf
from src.crypto_desk import liq_map_forward as lm
from src.crypto_desk import playbooks_forward as pf

DAY = 86_400_000
HOUR = 3_600_000
MONDAY = int(dt.datetime(2026, 12, 14, tzinfo=dt.timezone.utc).timestamp() * 1000)
AFTER = dt.datetime(2027, 6, 2, tzinfo=dt.timezone.utc)


def test_weeks_start_on_monday():
    assert lm.week_of(MONDAY) == MONDAY // DAY
    assert lm.week_of(MONDAY + 6 * DAY + 5) == MONDAY // DAY
    assert lm.week_of(MONDAY - 1) == MONDAY // DAY - 7
    assert pf.week_of(MONDAY + 3 * DAY) == MONDAY // DAY


# ---- liquidation map ----------------------------------------------------------------------------------------------

def _market_db(tmp_path, snaps):
    path = tmp_path / "market.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE liq_map_snapshots (coin TEXT, day INTEGER, ts_ms INTEGER, payload_json TEXT, "
                     "PRIMARY KEY (coin, day))")
        for s in snaps:
            conn.execute("INSERT INTO liq_map_snapshots VALUES (?,?,?,?)",
                         (s["coin"], s["ts_ms"] // DAY, s["ts_ms"], json.dumps(s)))
    return str(path)


def _snap(ts_ms, coin="BTC", clusters=5):
    return {"coin": coin, "ts_ms": ts_ms, "price": 100.0, "atr": 2.0,
            "clusters": [{"px": 101.0, "side": "short", "value_usd": 1e6, "p": 0.3} for _ in range(clusters)],
            "draws": [{"px": 98.5, "tags": ["pdl"], "p": 0.35}],
            "controls": [{"px": 101.5, "p": 0.3}, {"px": 98.0, "p": 0.35}],
            "walls": [{"px": 99.0, "side": "bid", "usd": 5e5, "classification": "structural_shelf", "p": 0.5},
                      {"px": 99.5, "side": "bid", "usd": 5e5, "classification": "concentrated_spoofable", "p": 0.6}]}


def _hourly(highs_by_week):
    """One frame of hourly bars per coin: each snapshot week's high decides what is touched; lows never reach 98."""
    rows = []
    for week_start, high in highs_by_week.items():
        for h in range(24 * 7 + 1):           # 169 bars: the hour after the last overlaps the next week
            t = week_start + h * HOUR
            rows.append({"open_time_ms": t, "open": 100.0, "high": high if h == 30 else 100.2, "low": 99.8,
                         "close": 100.0})
    return pd.DataFrame(rows)


def test_liq_counts_only_count_snapshots_whose_week_has_passed(tmp_path):
    db = _market_db(tmp_path, [_snap(MONDAY + 1800 * 1000), _snap(MONDAY + DAY, coin="ETH"),
                               _snap(MONDAY, coin="DOGE")])
    c = lm.counts(dt.datetime.fromtimestamp((MONDAY + 7 * DAY + 2 * HOUR) / 1000, dt.timezone.utc), db_path=db)
    assert (c["snapshots"], c["coins"], c["elapsed"], c["cluster_weeks"], c["clusters"]) == (2, 2, 1, 1, 5)


def test_liq_read_is_locked_and_computes_nothing_below_the_minimum(tmp_path):
    db = _market_db(tmp_path, [_snap(MONDAY + i * 7 * DAY) for i in range(5)])
    try:
        lm.read(dt.date(2027, 5, 31), db_path=db)
    except lm.ReadLocked:
        pass
    else:
        raise AssertionError("read before the date")

    def never(*_a):
        raise AssertionError("prices loaded before the minimum sample")

    out = lm.read(dt.date(2027, 6, 1), db_path=db, hourly=never, now=AFTER)
    assert out["verdict"] == "WAITING_SAMPLE"


def test_liq_read_finds_a_draw_and_skips_incomplete_windows(tmp_path):
    weeks = [MONDAY + i * 7 * DAY for i in range(14)]
    snaps = [_snap(w + 1800 * 1000) for w in weeks]          # 00:30: the 00:00 bar is before the snapshot
    db = _market_db(tmp_path, snaps)
    # Clusters at 101 are touched in 10 weeks while the 101.5 control is not; in 4 weeks both are touched.
    highs = {w: (101.2 if i % 7 not in (0, 3) else 102.0) for i, w in enumerate(weeks[:-1])}
    frame = _hourly(highs)
    frame = frame[frame["open_time_ms"] != weeks[5] + 40 * HOUR]  # one missing hour: that snapshot is left out
    out = lm.read(dt.date(2027, 6, 1), db_path=db, hourly=lambda coin, s, e: frame, now=AFTER)
    assert out["snapshots_left_out"] == 2                     # the gap, and the last week with no bars at all
    main = out["clusters"]
    assert main["weeks"] == 12 and main["mean"] > lm.MIN_EFFECT and main["t"] >= lm.T_BAR
    assert out["verdict"] == "DRAW"
    assert out["reported"]["clusters_below_long_liquidations"]["weeks"] == 0
    assert out["reported"]["shelves"]["levels"] == 12         # the spoofable wall is not a shelf


def test_liq_instances_leave_out_levels_without_odds():
    snap = _snap(MONDAY)
    snap["clusters"].append({"px": 103.0, "side": "short", "value_usd": 1e6, "p": None})
    got = lm.instances(snap, high=101.2, low=99.8)
    assert len(got["clusters"]) == 5 and all(x.touched == 1 for x in got["clusters"])
    assert [x.touched for x in got["controls"]] == [0, 0]


# ---- playbooks shadow book ----------------------------------------------------------------------------------------

def _paper_db(tmp_path, trades):
    path = tmp_path / "paper.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE positions (book TEXT, playbook_id TEXT, status TEXT, opened_ms INTEGER, qty REAL, "
                     "entry_px REAL, realized_pnl_usd REAL)")
        conn.executemany("INSERT INTO positions VALUES (?,?,?,?,?,?,?)", trades)
    return str(path)


def _trades(playbook, n, weeks, pnl=lambda i: 2.0 + (i % 5)):
    return [("shadow", playbook, "closed", MONDAY + (i % weeks) * 7 * DAY + HOUR, 1.0, 1000.0, pnl(i))
            for i in range(n)]


def test_playbook_counts_and_waiting(tmp_path):
    rows = _trades("xsect_momentum", 29, 12) + _trades("funding_carry", 40, 11)
    rows += [("shadow", "oi_compression_squeeze", "closed", MONDAY, 1.0, 1.0, 1.0),   # not a registered playbook
             ("desk", "xsect_momentum", "closed", MONDAY, 1.0, 1.0, 1.0),           # not the shadow book
             ("shadow", "xsect_momentum", "working", MONDAY, 0.0, 0.0, 0.0)]
    db = _paper_db(tmp_path, rows)
    c = pf.counts(db_path=db)["by_playbook"]
    assert c["xsect_momentum"] == {"closed": 29, "entry_weeks": 12, "open": 1}
    assert c["funding_carry"]["entry_weeks"] == 11
    assert pf.read_playbook("xsect_momentum", db_path=db)["verdict"] == "WAITING_SAMPLE"
    assert pf.read_playbook("funding_carry", db_path=db)["verdict"] == "WAITING_SAMPLE"


def test_playbook_clustered_statistic(tmp_path):
    db = _paper_db(tmp_path, _trades("neg_funding_squeeze", 36, 12))
    r = pf.read_playbook("neg_funding_squeeze", db_path=db)
    net = [(2.0 + (i % 5)) / 1000.0 for i in range(36)]
    weeks = [i % 12 for i in range(36)]
    mean = sum(net) / 36
    sums = {}
    for v, g in zip(net, weeks):
        sums[g] = sums.get(g, 0.0) + v - mean
    se = math.sqrt(12 / 11 * sum(x * x for x in sums.values())) / 36
    assert r["verdict"] == "READ" and math.isclose(r["mean"], mean) and math.isclose(r["se"], se)
    assert r["clusters"] == 12 and r["registered_reading"] == "CONFIRMED"
    try:
        pf.read(dt.date(2027, 5, 31), db_path=db)
    except pf.ReadLocked:
        pass
    else:
        raise AssertionError("read before the date")
    assert set(pf.read(dt.date(2027, 6, 1), db_path=db)["playbooks"]) == set(pf.PLAYBOOKS)


def test_each_playbook_has_its_own_two_week_read(monkeypatch):
    ids = {s.id for s in ir.STUDIES}
    assert {f"crypto-playbooks-forward:{pb}" for pb in pf.PLAYBOOKS} <= ids and "crypto-liq-map-forward" in ids
    assert ir.PLAYBOOKS == pf.PLAYBOOKS
    monkeypatch.setattr(pf, "read_playbook", lambda pb, db_path=None: {
        "verdict": "READ", "counts": {"closed": 31, "entry_weeks": 13}, "t": 2.5, "mean": 0.001})
    reading = ir._playbook("funding_carry")(dt.date(2027, 3, 1))
    assert reading.ready and reading.z == 2.5 and reading.conditions and reading.counts["closed"] == 31
    monkeypatch.setattr(pf, "read_playbook", lambda pb, db_path=None: {
        "verdict": "WAITING_SAMPLE", "counts": {"closed": 3, "entry_weeks": 2}})
    assert not ir._playbook("funding_carry")(dt.date(2027, 3, 1)).ready


# ---- coin calls ---------------------------------------------------------------------------------------------------

def _calls_db(tmp_path, rows):
    path = tmp_path / "calls.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE coin_calls (week_ms INTEGER, coin TEXT, logged_ms INTEGER, side TEXT, price REAL, "
                     "stop_px REAL, p_below REAL, call_json TEXT)")
        for week, coin, side, price, stop in rows:
            odds = {"odds": {"p_below": 0.45, "sd_frac": 0.05, "p_touch_stop": 0.2}}
            conn.execute("INSERT INTO coin_calls VALUES (?,?,?,?,?,?,?,?)",
                         (week, coin, week + HOUR, side, price, stop, 0.45, json.dumps(odds)))
    return str(path)


def _daily(start, n, step=1.0, base=100.0):
    return pd.DataFrame([{"open_time_ms": start + i * DAY, "open": base + i * step, "high": base + i * step + 1.5,
                          "low": base + i * step - 0.5, "close": base + (i + 1) * step} for i in range(n)])


def test_coin_call_follows_the_registered_trade(tmp_path):
    w1, w2, w3 = MONDAY, MONDAY + 7 * DAY, MONDAY + 14 * DAY
    db = _calls_db(tmp_path, [(w1, "BTC", "long", 100.2, 94.2), (w2, "BTC", None, 107.0, None),
                              (w3, "BTC", "short", 114.0, 120.0), (w1, "ETH", "long", 100.0, 95.0)])
    assert cf.counts(db_path=db)["by_coin"]["BTC"] == {"calls": 3, "long": 1, "short": 1, "no_lean": 1}
    bars = {"BTC": _daily(w1, 30), "ETH": _daily(w1, 3)}           # ETH's week is incomplete
    out = cf.read(dt.date(2027, 6, 1), db_path=db, bars_loader=lambda coin: bars[coin])
    assert out["verdict"] == "DESCRIPTIVE" and (out["calls"], out["resolved"], out["unresolved"]) == (4, 3, 1)
    week = [{k: float(v) for k, v in r.items() if k != "open_time_ms"} for r in _daily(w1, 7).to_dict("records")]
    expected = bts.trade(1, week, next_open=107.0, stop_dist=6.0)
    btc = out["by_coin"]["BTC"]
    assert math.isclose(btc["sides"]["long"]["mean_net_per_trade"], expected.net())
    assert btc["sides"]["long"]["right_way"] == 1.0 and btc["sides"]["short"]["right_way"] == 0.0
    assert btc["weekly_1x"]["weeks"] == 3 and btc["odds_below"] == 0.45
    try:
        cf.read(dt.date(2027, 5, 31), db_path=db, bars_loader=lambda coin: bars[coin])
    except cf.ReadLocked:
        pass
    else:
        raise AssertionError("read before the date")
