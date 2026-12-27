"""Pytest-side guards. CI runs pytest; `scripts/run_tests.py` is the local
runner and sets the same environment for itself.

Only one guard so far, and it is not optional: keep the candidate recorder off
the real database. The suite drives `gate_and_report`, which records every
board it gates, so without this the fixture tickers used throughout the tests
land in `data/candidates.db` — the dataset this project intends to draw
conclusions about its own ranker from. Contaminating it with TSTX and AAPL
fixtures would be a self-inflicted version of the measurement defects this
repo has spent months removing.

Set at import, before any test module runs.
"""
import os
import tempfile
import uuid

os.environ.setdefault(
    "OPTIONS_CANDIDATE_DB",
    os.path.join(tempfile.gettempdir(), "options_test_candidates.db"))
# Same for the Discover lens forward record (src/topdown/forward_log.py).
os.environ.setdefault(
    "OPTIONS_LENS_FORWARD_DB",
    os.path.join(tempfile.gettempdir(), "options_test_lens_forward.db"))
# Same for the paper selector study (src/selector_study/db.py), which maintenance records.
os.environ.setdefault(
    "OPTIONS_SELECTOR_STUDY_DB",
    os.path.join(tempfile.gettempdir(), "options_test_selector_study.db"))
# Same for the Decision Hub pick log (src/decision_hub/pick_log.py), which the finder records.
os.environ.setdefault(
    "OPTIONS_PICK_LOG_DB",
    os.path.join(tempfile.gettempdir(), "options_test_pick_log.db"))
# The private clone of nights recorded on GitHub (src/cloud_records.py): tests never pull or import it.
os.environ.setdefault(
    "OPTIONS_CLOUD_RECORDS",
    os.path.join(tempfile.gettempdir(), "options_test_no_cloud_records"))
# Counts-only capture heartbeats (src/capture_heartbeats.py) that recorders write when told nothing else.
os.environ.setdefault(
    "OPTIONS_CAPTURE_HEARTBEATS",
    os.path.join(tempfile.gettempdir(), "options_test_capture_heartbeats.json"))
# The stock-side Odds fetch SEC earnings dates and VIX; tests never call out (src/odds/service.py).
os.environ.setdefault("OPTIONS_ODDS_OFFLINE", "1")
# The sequential reads of the real forward studies (src/interim_reads.py): the nightly job's look stays off in tests.
os.environ.setdefault("OPTIONS_INTERIM_LOOKS", "off")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _own_settings_file(tmp_path_factory, monkeypatch):
    """A test that switches the theme must not save it as the owner's, or change what the next test starts with."""
    from src import settings

    monkeypatch.setattr(settings, "_SETTINGS_PATH", str(tmp_path_factory.getbasetemp() / f"settings-{uuid.uuid4().hex}.json"))


@pytest.fixture(autouse=True)
def _fresh_stamped_caches():
    """Values memoized from local files (src/stamped_cache.py) never carry from one test to the next."""
    from src.stamped_cache import clear_all_caches

    clear_all_caches()
    yield
    clear_all_caches()
