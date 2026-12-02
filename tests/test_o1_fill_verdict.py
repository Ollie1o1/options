"""Preregistered O1 execution verdict (docs/PREREG_O1_FILL_K_20261125.md)."""
from __future__ import annotations

import os
import tempfile
import unittest

from src.fill_experiment import (
    compute_markout,
    is_o1_structure,
    log_fill_markout,
    log_real_fill,
    o1_fill_verdict,
    o1_progress_line,
)


class O1FillVerdictTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = os.path.join(self._tmp.name, "fills.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _log(self, k: float, *, filled: bool = True, structure: str = "O1 Bull Put SPY 645/610") -> None:
        # Spread quote 4.00 x 5.00 (mid 4.50, half 0.50); SELL at mid - k*half.
        px = 4.50 - k * 0.50
        log_real_fill(broker="ibkr", ticker="SPY", structure=structure, side="SELL", bid=4.00, ask=5.00,
                      limit_posted=px, filled=filled, fill_price=px if filled else None, db_path=self.db)

    def test_missing_db_is_collecting(self) -> None:
        v = o1_fill_verdict(os.path.join(self._tmp.name, "nope.db"))
        self.assertEqual((v["verdict"], v["filled"], v["attempts"]), ("COLLECTING", 0, 0))
        self.assertIn("0/20", o1_progress_line(v))

    def test_only_o1_tagged_rows_count(self) -> None:
        for _ in range(5):
            self._log(0.2)
        self._log(0.2, structure="Bull Put")
        self._log(0.2, structure="Long Call")
        v = o1_fill_verdict(self.db)
        self.assertEqual(v["filled"], 5)
        self.assertTrue(is_o1_structure(" o1 wide bull put"))
        self.assertFalse(is_o1_structure("Bull Put O1"))

    def test_no_verdict_before_twenty(self) -> None:
        for _ in range(19):
            self._log(0.0)
        v = o1_fill_verdict(self.db)
        self.assertEqual(v["verdict"], "COLLECTING")
        self.assertAlmostEqual(v["mean_k"], 0.0, places=9)

    def test_pass_when_upper_bound_below_target(self) -> None:
        for i in range(20):
            self._log(0.10 + 0.01 * (i % 5))
        v = o1_fill_verdict(self.db)
        self.assertEqual(v["verdict"], "PASS")
        self.assertLessEqual(v["k_hi"], 0.35)

    def test_fail_when_lower_bound_above_target(self) -> None:
        for i in range(20):
            self._log(0.70 + 0.02 * (i % 3))
        v = o1_fill_verdict(self.db)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertIn("re-run", v["reason"])

    def test_inconclusive_when_bounds_straddle(self) -> None:
        for i in range(20):
            self._log(0.35 + (0.5 if i % 2 else -0.5))
        v = o1_fill_verdict(self.db)
        self.assertEqual(v["verdict"], "INCONCLUSIVE")
        self.assertIn("keep collecting", v["reason"])

    def test_unfilled_attempts_lower_fill_rate_and_flag(self) -> None:
        for _ in range(3):
            self._log(0.2)
        for _ in range(4):
            self._log(0.0, filled=False)
        v = o1_fill_verdict(self.db)
        self.assertEqual((v["attempts"], v["filled"]), (7, 3))
        self.assertTrue(v["fill_rate_flag"])
        self.assertIn("under half", o1_progress_line(v))

    def test_k_is_measured_against_the_spread_quote(self) -> None:
        self._log(0.35)
        v = o1_fill_verdict(self.db)
        self.assertAlmostEqual(v["ks"][0], 0.35, places=4)

    def test_markout_tracks_adverse_selection_and_unfilled_missed_edge_without_changing_verdict(self) -> None:
        # Quote 4.00 x 5.00 (mid 4.50, half 0.50). Sell at 4.40 -> posting k = 0.20 (would PASS frozen k <= 0.35).
        # 5 min later spread mid jumps to 4.80 -> adverse move -0.40 -> effective_k = 0.80 (adverse_selection_k = +0.60).
        for _ in range(20):
            fid = log_real_fill(
                broker="ibkr", ticker="SPY", structure="O1 Bull Put SPY 645/610", side="SELL",
                bid=4.00, ask=5.00, limit_posted=4.40, filled=True, fill_price=4.40, db_path=self.db,
            )
            log_fill_markout(fid, mark_after_mid=4.80, mark_after_minutes=5.0, db_path=self.db)
        # Unfilled SELL at 4.40 (posting mid 4.50); 5 min later mid falls to 4.10 -> missed +0.40 (+0.80 half-spreads).
        ufid = log_real_fill(
            broker="ibkr", ticker="SPY", structure="O1 Bull Put SPY 645/610", side="SELL",
            bid=4.00, ask=5.00, limit_posted=4.40, filled=False, db_path=self.db,
        )
        log_fill_markout(ufid, mark_after_mid=4.10, mark_after_minutes=5.0, db_path=self.db)

        v = o1_fill_verdict(self.db)
        # Frozen k verdict is untouched:
        self.assertEqual(v["verdict"], "PASS")
        self.assertAlmostEqual(v["mean_k"], 0.20, places=4)
        # Diagnostic markout exposes adverse selection on filled orders and missed edge on unfilled ones:
        mo = v["markout"]
        self.assertEqual(mo["filled_n"], 20)
        self.assertAlmostEqual(mo["filled_mean_markout"], -0.40, places=4)
        self.assertAlmostEqual(mo["filled_mean_effective_k"], 0.80, places=4)
        self.assertAlmostEqual(mo["adverse_selection_k"], 0.60, places=4)
        self.assertTrue(mo["adverse_selection_flag"])
        self.assertEqual(mo["unfilled_n"], 1)
        self.assertAlmostEqual(mo["unfilled_mean_markout"], 0.40, places=4)
        self.assertAlmostEqual(mo["unfilled_mean_missed_k"], 0.80, places=4)

    def test_buy_and_sell_markout_signs_and_cli_roundtrip(self) -> None:
        from click.testing import CliRunner
        from src.cli.main import cli

        self.assertAlmostEqual(compute_markout("BUY", 2.12, 2.05), -0.07)
        self.assertAlmostEqual(compute_markout("SELL", 4.40, 4.80), -0.40)

        runner = CliRunner()
        r1 = runner.invoke(
            cli,
            ["--no-color", "lab", "log-fill", "--broker", "ibkr", "--ticker", "SPY", "--structure", "O1 Bull Put",
             "--side", "SELL", "--bid", "4.0", "--ask", "5.0", "--limit", "4.4", "--fill-price", "4.4"],
            obj={"fills_db": self.db},
        )
        self.assertEqual(r1.exit_code, 0, r1.output)
        r2 = runner.invoke(
            cli,
            ["--no-color", "lab", "log-markout", "1", "--mark", "4.75", "--mins", "5"],
            obj={"fills_db": self.db},
        )
        self.assertEqual(r2.exit_code, 0, r2.output)
        r3 = runner.invoke(cli, ["--no-color", "lab", "fills"], obj={"fills_db": self.db})
        self.assertEqual(r3.exit_code, 0, r3.output)
        self.assertIn("O1 markout (diagnostic)", r3.output)
        self.assertIn("eff_k=0.70", r3.output)


if __name__ == "__main__":
    unittest.main()
