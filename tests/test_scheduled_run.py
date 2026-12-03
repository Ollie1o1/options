"""Scheduled jobs run without a console window and keep their output in a dated log."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src import scheduled_run


def _job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str) -> str:
    name = f"jobpkg_{tmp_path.name.replace('-', '_')}"        # one package per test: imports are cached
    pkg = tmp_path / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "job.py").write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(scheduled_run, "JOBS", frozenset({f"{name}.job"}))
    return f"{name}.job"


def test_output_and_exit_code_land_in_the_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _job(tmp_path, monkeypatch, (
        "import sys\n"
        "def main():\n"
        "    print('captured', sys.argv[1:])\n"
        "    return 3\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n"))
    logs = tmp_path / "logs"
    stdout = sys.stdout
    assert scheduled_run.main([job, "--flag"], log_dir=str(logs)) == 3
    assert sys.stdout is stdout                       # restored after the run
    text = next(logs.glob("job_*.log")).read_text(encoding="utf-8")
    assert "captured ['--flag']" in text and "exit 3" in text


def test_a_crash_is_logged_with_its_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    job = _job(tmp_path, monkeypatch, "raise RuntimeError('provider down')\n")
    logs = tmp_path / "logs"
    assert scheduled_run.main([job], log_dir=str(logs)) == 1
    text = next(logs.glob("job_*.log")).read_text(encoding="utf-8")
    assert "RuntimeError: provider down" in text and "Traceback" in text


def test_only_known_jobs_run(tmp_path: Path) -> None:
    assert scheduled_run.main(["os"], log_dir=str(tmp_path)) == 2
    assert "not a scheduled job" in next(tmp_path.glob("unknown_*.log")).read_text(encoding="utf-8")


def test_the_real_jobs_are_allowed() -> None:
    assert {"src.daily_archive", "src.research_capture", "src.cli.main"} <= scheduled_run.JOBS
