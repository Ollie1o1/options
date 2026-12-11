"""Tests for the VRP layer — offline, using a synthetic equity_ohlcv DB."""
from __future__ import annotations
import os, tempfile, unittest
import numpy as np
from src.breakout.data import upsert_ohlcv
from src.vol_intel.vrp import classify, vrp_row, realized_vol_for, rv_percentile, RICH_VP, CHEAP_VP


class ClassifyTests(unittest.TestCase):
    def test_rich_fair_cheap(self):
        self.assertEqual(classify(0.05), "RICH")
        self.assertEqual(classify(0.0), "FAIR")
        self.assertEqual(classify(-0.05), "CHEAP")

    def test_boundaries(self):
        self.assertEqual(classify(RICH_VP), "RICH")
        self.assertEqual(classify(CHEAP_VP), "CHEAP")

    def test_vrp_row_sign(self):
        r = vrp_row("AAA", 0.30, 0.18)
        self.assertAlmostEqual(r["vrp"], 0.12, places=6)
        self.assertEqual(r["label"], "RICH")


class RealizedTests(unittest.TestCase):
    def setUp(self):
        self.db = os.path.join(tempfile.mkdtemp(), "ohlcv.db")
        rng = np.random.default_rng(0)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
        rows = [{"date": f"d{i:05d}", "close": float(c), "high": float(c) + 1,
                 "low": float(c) - 1, "volume": 1000.0} for i, c in enumerate(close)]
        upsert_ohlcv(self.db, "AAA", rows)

    def test_realized_vol_positive(self):
        rv = realized_vol_for("AAA", self.db, window=20)
        self.assertIsNotNone(rv)
        self.assertGreater(rv, 0.0)

    def test_realized_vol_missing_symbol_none(self):
        self.assertIsNone(realized_vol_for("NOPE", self.db))

    def test_rv_percentile_in_unit_interval(self):
        p = rv_percentile("AAA", self.db, window=20, lookback=200)
        self.assertIsNotNone(p)
        self.assertGreaterEqual(p, 0.0)
        self.assertLessEqual(p, 1.0)


def _reference_rv_percentile(closes, window, lookback):
    """The original per-step loop: rebuild returns for every prefix and take the trailing window's std."""
    import math
    import pandas as pd
    from src.vol_analytics import realized_vol

    closes = pd.Series(closes)
    if len(closes) < window + 5:
        return None
    hist = []
    for t in range(max(window, len(closes) - lookback), len(closes)):
        rv = realized_vol(closes.iloc[: t + 1], window=window)
        if rv is not None and not math.isnan(rv):
            hist.append(rv)
    if len(hist) < 5:
        return None
    return sum(1 for x in hist if x <= hist[-1]) / len(hist)


class RvPercentileMatchesPerStepLoopTests(unittest.TestCase):
    """rv_percentile slices one return series; it must equal the per-prefix loop exactly (==, not approx)."""

    def _check(self, closes, window, lookback):
        from types import SimpleNamespace
        from unittest.mock import patch

        with patch("src.vol_intel.vrp.load_series", return_value=SimpleNamespace(close=list(closes))):
            got = rv_percentile("AAA", "unused.db", window=window, lookback=lookback)
        self.assertEqual(got, _reference_rv_percentile(list(closes), window, lookback))

    def test_random_walk_several_windows(self):
        rng = np.random.default_rng(7)
        close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 700)))
        for window, lookback in ((20, 252), (5, 600), (63, 252), (20, 2000), (20, 30)):
            self._check(close, window, lookback)

    def test_gaps_and_bad_prints(self):
        rng = np.random.default_rng(11)
        close = list(100 * np.exp(np.cumsum(rng.normal(0, 0.015, 400))))
        for i in (30, 31, 32, 150, 299):
            close[i] = float("nan")
        close[200] = 0.0
        close[201] = -5.0
        self._check(close, 20, 252)
        self._check(close, 10, 1000)

    def test_short_history(self):
        self._check([100.0 + i for i in range(26)], 20, 252)
        self._check([100.0 + i for i in range(24)], 20, 252)


if __name__ == "__main__":
    unittest.main()
