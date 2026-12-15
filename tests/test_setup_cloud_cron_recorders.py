"""Exact-time cron-job.org starts for the nightly recorders in options-data (docs/CLOUD_RECORDING.md)."""
from __future__ import annotations

import json
from typing import Any

from scripts.setup_cloud_cron import (
    build_cronjob_org_payload,
    build_dispatch_specs,
    build_recorder_specs,
    main,
)


def _times(spec: dict[str, Any]) -> list[tuple[int, int]]:
    job = build_cronjob_org_payload(spec, "pat")["job"]["schedule"]
    return [(h, m) for h in job["hours"] for m in job["minutes"]]


def test_stock_night_starts_inside_the_chain_window_on_weekdays() -> None:
    night = build_recorder_specs()[0]
    assert night["url"] == "https://api.github.com/repos/Ollie1o1/options-data/actions/workflows/record.yml/dispatches"
    assert night["timezone"] == "America/New_York"
    assert night["wdays"] == [1, 2, 3, 4, 5]
    # Chains are recorded from 18:00 to 20:00 ET: every start falls inside it.
    assert _times(night) == [(18, 10), (18, 40), (19, 10), (19, 40)]


def test_crypto_day_starts_are_pinned_to_utc_before_four() -> None:
    crypto = build_recorder_specs()[1]
    assert crypto["url"].endswith("/actions/workflows/record_crypto.yml/dispatches")
    # The crowding origin is 00:00 UTC and nothing is recorded from 04:00 UTC on, whatever New York's clock says.
    assert crypto["timezone"] == "UTC"
    assert crypto["wdays"] == [-1]
    assert all(h < 4 for h, _ in _times(crypto))


def test_recorder_payload_dispatches_main_without_inputs() -> None:
    for spec in build_recorder_specs():
        job = build_cronjob_org_payload(spec, "secret")["job"]
        assert json.loads(job["extendedData"]["body"]) == {"ref": "main"}
        assert job["requestMethod"] == 1
        assert job["notification"]["onFailure"] is True


def test_discord_specs_are_unchanged() -> None:
    specs = build_dispatch_specs()
    assert [_times(s) for s in specs] == [[(8, 30)], [(11, 0)], [(14, 30)]]


def test_recorders_print_only_names_the_data_repo_and_keeps_the_fallback(capsys: Any) -> None:
    assert main(["--recorders", "--print-only"]) == 0
    out = capsys.readouterr().out
    assert "Ollie1o1/options-data" in out
    assert "Mon-Fri at 18:10, 18:40, 19:10, 19:40 (America/New_York)" in out
    assert "Every day at 00:12, 00:42, 01:12, 01:42 (UTC)" in out
    assert "EXTERNAL_CRON_ACTIVE" not in out


def test_recorders_dry_run_never_prints_the_token(capsys: Any) -> None:
    assert main(["--recorders", "--dry-run", "--github-pat", "ghp_should_not_appear"]) == 0
    out = capsys.readouterr().out
    assert "ghp_should_not_appear" not in out
    assert "<REDACTED>" in out
