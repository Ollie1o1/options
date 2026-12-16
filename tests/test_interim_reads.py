"""Sequential reads of the forward studies (docs/AMENDMENT_SEQUENTIAL_READS_20261216.md)."""
from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pytest
from scipy.stats import norm

from src import interim_reads as ir

D = dt.date


def study(reader, *, start=D(2026, 12, 1), read=D(2027, 6, 1), sid="demo"):
    return ir.Study(sid, start, read, "PREREG_DEMO.md", reader)


def fixed(z=None, *, ready=True, conditions=True, two_sided=False):
    reading = ir.Reading(ready=ready, z=z, conditions=conditions, counts={"n": 50}, two_sided=two_sided,
                         full={"estimate": 0.123})
    return lambda today: reading


# ---- the boundary ---------------------------------------------------------------------------------------------

def test_spending_reaches_the_registered_level_only_at_the_read_date():
    assert ir.spent(0.0) == 0.0
    assert ir.spent(1.0) == pytest.approx(ir.ALPHA)
    assert 0 < ir.spent(0.25) < ir.spent(0.5) < ir.spent(0.75) < ir.ALPHA


def test_a_single_read_at_the_date_keeps_the_registered_95_percent_bar():
    assert ir.boundaries([1.0])[0] == pytest.approx(norm.ppf(1 - ir.ALPHA), abs=0.02)


def test_the_first_look_bar_matches_its_exact_value():
    assert ir.boundaries([0.3])[0] == pytest.approx(norm.ppf(1 - ir.spent(0.3)), abs=0.03)


def test_looking_every_two_weeks_keeps_the_false_pass_rate_at_the_registered_level():
    ts = [k / 13 for k in range(1, 14)]
    bars = ir.boundaries(ts)
    assert all(b > norm.ppf(1 - ir.ALPHA) for b in bars)          # every bar is stricter than one read
    assert bars[-1] < 2.4                                         # and the last one only a little
    rng = np.random.default_rng(7)
    paths = np.cumsum(rng.standard_normal((200_000, len(ts))) * np.sqrt(np.diff([0.0, *ts])), axis=1)
    crossed = (paths / np.sqrt(ts) >= np.array(bars)).any(axis=1).mean()
    assert crossed == pytest.approx(ir.ALPHA, abs=0.002)


def test_bars_are_reproducible_so_a_later_look_sees_the_same_earlier_bars():
    assert ir.boundaries([0.2, 0.5])[0] == ir.boundaries([0.2, 0.5, 0.8])[0]


def test_conditional_power():
    assert ir.conditional_power(0.0, 0.5) < 0.01
    assert ir.conditional_power(3.0, 0.5) > 0.9
    assert ir.conditional_power(2.5, 1.0) == 1.0 and ir.conditional_power(1.0, 1.0) == 0.0


def test_z_from_a_95_percent_interval():
    assert ir.z_from_ci(0.1, 0.0, 0.2) == pytest.approx(1.959964, abs=1e-5)
    assert ir.z_from_ci(0.1, 0.1, 0.1) is None


# ---- decisions --------------------------------------------------------------------------------------------------

def test_too_little_data_spends_nothing_and_shows_counts_only():
    out = ir.decide(study(fixed(ready=False)), D(2026, 12, 16), [])
    assert out["decision"] == "WAITING_SAMPLE" and not out["tested"] and out["counts"] == {"n": 50}
    assert "z" not in out and "result" not in out


def test_a_continuing_study_never_shows_its_estimate():
    out = ir.decide(study(fixed(1.0)), D(2027, 1, 13), [])
    assert out["decision"] == "CONTINUE" and out["tested"]
    assert set(out) == {"study", "date", "slot", "t", "tested", "bar", "decision", "counts", "prereg"}
    assert "0.123" not in json.dumps(out)


def test_a_decisive_result_stops_the_study_early_and_shows_the_registered_read():
    out = ir.decide(study(fixed(4.0)), D(2027, 1, 13), [])
    assert out["decision"] == "STOP_PASS" and out["result"] == {"estimate": 0.123}


def test_other_registered_pass_conditions_still_apply():
    assert ir.decide(study(fixed(4.0, conditions=False)), D(2027, 1, 13), [])["decision"] == "CONTINUE"


def test_a_study_with_no_realistic_chance_of_passing_stops_early():
    out = ir.decide(study(fixed(-0.5)), D(2027, 3, 15), [])
    assert out["decision"] == "STOP_FUTILITY" and "result" in out


def test_no_futility_stop_in_the_first_third():
    assert ir.decide(study(fixed(-0.5)), D(2026, 12, 30), [])["decision"] == "CONTINUE"


def test_two_sided_studies_can_stop_either_way():
    assert ir.decide(study(fixed(-4.0, two_sided=True)), D(2027, 1, 13), [])["decision"] == "STOP_PASS"
    assert ir.decide(study(fixed(-1.5, two_sided=True)), D(2027, 3, 15), [])["decision"] == "CONTINUE"


def test_the_read_date_is_final():
    assert ir.decide(study(fixed(1.0)), D(2027, 6, 1), [])["decision"] == "FINAL_FAIL"
    assert ir.decide(study(fixed(2.5)), D(2027, 6, 1), [])["decision"] == "FINAL_PASS"


def test_a_study_still_short_of_data_is_closed_three_months_after_its_date():
    assert ir.decide(study(fixed(ready=False)), D(2027, 7, 1), [])["decision"] == "WAITING_SAMPLE"
    assert ir.decide(study(fixed(ready=False)), D(2027, 9, 1), [])["decision"] == "INCONCLUSIVE"


def test_earlier_tested_looks_raise_the_bar():
    history = [{"study": "demo", "tested": True, "t": 0.2, "decision": "CONTINUE"}]
    alone = ir.decide(study(fixed(1.0)), D(2027, 3, 1), [])["bar"]
    after = ir.decide(study(fixed(1.0)), D(2027, 3, 1), history)["bar"]
    assert after > alone


def test_a_failing_reader_is_reported_not_counted():
    def broken(today):
        raise RuntimeError("provider down")
    out = ir.decide(study(broken), D(2027, 1, 13), [])
    assert out["decision"] == "ERROR" and not out["tested"] and "provider down" in out["counts"]["error"]


# ---- the schedule -----------------------------------------------------------------------------------------------

def test_looks_run_once_per_two_week_slot(tmp_path):
    log = tmp_path / "looks.jsonl"
    calls = []

    def reader(today):
        calls.append(today)
        return ir.Reading(ready=False, counts={"n": 1})
    studies = [study(reader)]
    assert len(ir.look(D(2026, 12, 16), studies=studies, log_path=log)) == 1
    assert ir.look(D(2026, 12, 29), studies=studies, log_path=log) == []          # same slot
    assert len(ir.look(D(2027, 1, 2), studies=studies, log_path=log)) == 1        # next slot, run late
    assert calls == [D(2026, 12, 16), D(2027, 1, 2)]
    assert [json.loads(x)["slot"] for x in log.read_text().splitlines()] == [0, 1]


def test_nothing_runs_before_the_first_look(tmp_path):
    assert ir.look(D(2026, 12, 15), studies=[study(fixed(1.0))], log_path=tmp_path / "l.jsonl") == []


def test_a_stopped_study_is_not_looked_at_again(tmp_path):
    log = tmp_path / "looks.jsonl"
    studies = [study(fixed(4.0))]
    assert ir.look(D(2027, 1, 13), studies=studies, log_path=log)[0]["decision"] == "STOP_PASS"
    assert ir.look(D(2027, 1, 27), studies=studies, log_path=log) == []


def test_the_log_keeps_no_statistic_for_a_continuing_study(tmp_path):
    log = tmp_path / "looks.jsonl"
    ir.look(D(2027, 1, 13), studies=[study(fixed(1.0))], log_path=log)
    assert "0.123" not in log.read_text() and '"z"' not in log.read_text()


def test_every_registered_study_has_a_reader_and_an_end_no_later_than_the_cap():
    assert {s.id for s in ir.STUDIES} >= {"crypto-crowding-odds-forward", "earnings-implied-move-forward",
                                          "news-volume-odds-forward", "crypto-pullback-forward",
                                          "selector-liquidity-forward", "sector-relative-forward"}
    assert all(s.read_date <= ir.MAX_READ and s.start < s.read_date and callable(s.reader) for s in ir.STUDIES)


def test_info_fraction():
    s = study(fixed(1.0), start=D(2027, 1, 1), read=D(2027, 1, 11))
    assert ir.info_fraction(s, D(2027, 1, 6)) == pytest.approx(0.5)
    assert ir.info_fraction(s, D(2027, 2, 1)) == 1.0
    assert math.isclose(ir.info_fraction(s, D(2026, 12, 1)), 0.0)
