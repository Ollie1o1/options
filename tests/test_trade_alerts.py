"""Trade alerts: selection, de-duplication, cursor, and that nothing is sent
without a channel. Uses a temp candidates.db; never the real one."""
import datetime as dt
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src import trade_alerts as T

NOW = dt.datetime(2026, 11, 9, 20, 0, tzinfo=dt.timezone.utc)


def _db(path: Path, rows):
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE candidates (scan_id TEXT, ts TEXT, board TEXT,
        contract_key TEXT, symbol TEXT, strategy_name TEXT, expiration TEXT,
        premium REAL, ev_net REAL, round_trip_pct REAL, gate_passed INTEGER,
        features_json TEXT)""")
    for r in rows:
        con.execute("INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", (
            "s", r.get("ts", "2026-11-09T19:49:01+00:00"), "TOP PICK", r["key"], r["sym"],
            r.get("strat", "Bull Put"), r.get("exp", "2027-02-05"), 3.2, r.get("ev", 10.0),
            None, r.get("gp", 1), json.dumps({"short_strike": 500, "long_strike": 475,
                                               "short_bid": 4.2, "short_ask": 4.4,
                                               "long_bid": 1.6, "long_ask": 1.8,
                                               "spread_width": 25.0})))
    con.commit()
    con.close()


class TradeAlertsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.db, self.state = d / "c.db", d / "state.json"
        self.s = {**T.DEFAULTS, "enabled": True}
        self.sent = []

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, **kw):
        T.SENDERS["fake"] = lambda cfg, text: self.sent.append(text)
        try:
            return T.run(self.db, self.state, now=NOW, settings=self.s,
                         chans={"fake": {}}, **kw)
        finally:
            T.SENDERS.pop("fake")

    def test_defaults_align_with_research_ledger(self):
        self.assertFalse(T.DEFAULTS["enabled"])
        self.assertEqual(T.DEFAULTS["strategies"], ["Bull Put"])
        self.assertEqual(T.DEFAULTS["symbols"], ["SPY"])
        self.assertEqual(T.DEFAULTS["min_dte"], 60)
        self.assertEqual(T.DEFAULTS["max_dte"], 120)
        self.assertNotIn("Bear Call", T.DEFAULTS["strategies"])

    def test_filters_and_caps(self):
        _db(self.db, [
            {"key": "SPY|a", "sym": "SPY", "ev": 5},
            {"key": "SPY|b", "sym": "SPY", "ev": 9},           # same symbol: best EV wins
            {"key": "QQQ|a", "sym": "QQQ", "ev": 15},          # non-SPY O1 arm closed
            {"key": "AAPL|a", "sym": "AAPL", "ev": 99},        # not in symbols
            {"key": "SPY|bc", "sym": "SPY", "strat": "Bear Call"},  # closed strategy off
            {"key": "SPY|g0", "sym": "SPY", "gp": 0},          # refused by the gate
            {"key": "SPY|s1", "sym": "SPY", "exp": "2026-12-18"},  # 39 DTE < 60 min
            {"key": "SPY|st", "sym": "SPY", "ts": "2026-11-09T10:00:00+00:00"},  # stale
            {"key": "SPY|l1", "sym": "SPY", "exp": "2027-04-16"},  # 158 DTE > 120 max
        ])
        self.assertEqual(self._run(), 1)
        self.assertIn("SPY Bull Put 500/475P", self.sent[0])
        self.assertIn("max loss $", self.sent[0])
        self.assertIn("O1 lead only", self.sent[0])

    def test_dedupe_and_cursor(self):
        _db(self.db, [{"key": "SPY|a", "sym": "SPY"}])
        self.assertEqual(self._run(), 1)
        self.assertEqual(self._run(), 0)                      # cursor moved
        st = json.loads(self.state.read_text())
        st["cursor"] = None
        self.state.write_text(json.dumps(st))
        self.assertEqual(self._run(), 0)                      # still de-duplicated

    def test_no_channel_sends_nothing_and_keeps_cursor(self):
        _db(self.db, [{"key": "SPY|a", "sym": "SPY"}])
        n = T.run(self.db, self.state, now=NOW, settings=self.s, chans={})
        self.assertEqual(n, 0)
        self.assertFalse(self.state.exists())

    def test_failed_send_is_retried_next_run(self):
        _db(self.db, [{"key": "SPY|a", "sym": "SPY"}])

        def boom(cfg, text):
            raise RuntimeError("HTTP 500")
        T.SENDERS["fake"] = boom
        try:
            T.run(self.db, self.state, now=NOW, settings=self.s, chans={"fake": {}})
        finally:
            T.SENDERS.pop("fake")
        st = json.loads(self.state.read_text())
        self.assertNotIn("SPY|a", st["sent"])

    def test_dry_run_writes_no_state(self):
        _db(self.db, [{"key": "SPY|a", "sym": "SPY"}])
        T.run(self.db, self.state, now=NOW, settings=self.s, chans={}, dry_run=True)
        self.assertFalse(self.state.exists())


if __name__ == "__main__":
    unittest.main()
