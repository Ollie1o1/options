"""Daily system check: server job logs against the crontab, and a message that holds counts only."""
import datetime as dt

from src import daily_digest as dd

CRON = """SHELL=/bin/bash
J=@REPO@/scripts/server/run_job.sh
# comment $J ignored 1
4,34 * * * *      $J crypto_record 25 -m src.cli.main crypto record
45 12,15 * * 1-5  $J o1_paper 15 -m src.o1_paper record
30 20 * * *       $J trend_paper 15 -m src.crypto_desk.trend_paper record
"""


def _logs(tmp_path, files):
    folder = tmp_path / "logs"
    folder.mkdir()
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    cron = tmp_path / "crontab.txt"
    cron.write_text(CRON, encoding="utf-8")
    return str(folder), str(cron)


def test_schedules_parse_the_crontab(tmp_path):
    cron = tmp_path / "c.txt"
    cron.write_text(CRON, encoding="utf-8")
    s = dd.schedules(str(cron))
    assert set(s) == {"crypto_record", "o1_paper", "trend_paper"}
    minutes, hours, days = s["o1_paper"][0]
    assert minutes == {45} and hours == {12, 15} and days == {0, 1, 2, 3, 4}
    assert s["crypto_record"][0][0] == {4, 34} and len(s["crypto_record"][0][1]) == 24


def test_last_due_skips_the_weekend():
    sched = [({45}, {12, 15}, {0, 1, 2, 3, 4})]
    monday_morning = dt.datetime(2026, 12, 21, 8, 40)
    assert dd.last_due(sched, monday_morning) == dt.datetime(2026, 12, 18, 15, 45)
    assert dd.last_due(sched, dt.datetime(2026, 12, 21, 13, 0)) is not None


def test_server_jobs_counts_failures_and_overdue(tmp_path):
    now = dt.datetime(2026, 12, 21, 8, 40)
    folder, cron = _logs(tmp_path, {
        "o1_paper_2026-12-18.log": "[2026-12-18 15:45:01 EST] start: -m src.o1_paper record\nok\n"
                                   "[2026-12-18 15:45:30 EST] exit=0\n",
        "trend_paper_2026-12-20.log": "[2026-12-20 20:30:00 EST] start: x\nTraceback\n[2026-12-20 20:30:09 EST] exit=1\n",
        "crypto_record_2026-12-21.log": "[2026-12-21 07:34:00 EST] start: x\n[2026-12-21 07:34:50 EST] exit=0\n"
                                        "[2026-12-21 08:04:00 EST] the previous run is still going; skipped\n",
        "update_2026-12-21.log": "anything\n",
    })
    out = dd.server_jobs(now, log_dir=folder, crontab=cron)
    assert out["present"] and out["runs"] == 2          # the O1 run is older than 24 hours
    assert out["failures"] == ["trend_paper exit 1 (started 12-20 20:30)"]
    assert out["skipped"] == {"crypto_record": 1}
    assert len(out["overdue"]) == 1 and out["overdue"][0].startswith("crypto_record (due 12-21 08:04")


def test_a_job_never_started_is_overdue(tmp_path):
    folder, cron = _logs(tmp_path, {})
    out = dd.server_jobs(dt.datetime(2026, 12, 21, 8, 40), log_dir=folder, crontab=cron)
    assert len(out["overdue"]) == 3 and all("no start logged" in o for o in out["overdue"])


def test_no_server_logs_is_reported_not_alarmed(tmp_path):
    assert dd.server_jobs(dt.datetime(2026, 12, 21), log_dir=str(tmp_path / "none")) == {"present": False}


def _digest(**over):
    d = {
        "asof": "2026-12-21 08:40 EST",
        "jobs": {"present": True, "runs": 40, "jobs": 12, "failures": [], "skipped": {}, "overdue": []},
        "pipeline": {"status": "OK", "detail": "5 of 5 sessions verified"},
        "studies": {"total": 16, "gaps": [], "cloud": {
            "stocks": {"label": "Stocks + estimates", "health": "OK", "night": "2026-12-18", "parts": {}},
            "crypto": {"label": "Crypto studies", "health": "OK", "night": "2026-12-20", "parts": {}}}},
        "interim": {"lines": ["x: waiting for its minimum sample (n 3; 2026-12-16)"], "next": "2026-12-30"},
        "paper": {"o1": {"entered": 0, "refused": 0, "missed": 0, "open": 0, "closed": 0, "closed_needed": 8},
                  "trend": {"completed_weeks": 0, "weeks_needed": 12, "long_weeks": 0, "long_weeks_needed": 8,
                            "open": 2}},
        "reads": {"upcoming": [], "missing": []},
        "backup": {"set_up": True, "age_hours": 7.5},
        "disk_free_gb": 40.0,
    }
    d.update(over)
    return d


def test_all_clear_message():
    embed = dd.to_embed(_digest())
    assert "all recording" in embed["title"] and dd.problems(_digest()) == []
    assert all(len(f["value"]) <= 1024 for f in embed["fields"]) and len(embed["fields"]) <= 25


def test_problems_lead_the_message():
    d = _digest(pipeline={"status": "STALE", "detail": "chains missing (12-17, 12-18)"},
                reads={"upcoming": [{"id": "r", "date": "2027-01-15", "days": -1, "estimator": True}], "missing": []},
                disk_free_gb=4.2)
    d["studies"]["cloud"]["stocks"].update(health="PARTIAL", parts={"chains": "window_closed", "estimates": "complete"})
    d["jobs"]["failures"] = ["trend_paper exit 1 (started 12-20 20:30)"]
    issues = dd.problems(d)
    assert any("capture pipeline STALE" in i for i in issues)
    assert any("chains window_closed" in i and "estimates complete" not in i for i in issues)
    assert any("read overdue: r" in i for i in issues)
    assert any("disk free 4.2" in i for i in issues)
    embed = dd.to_embed(d)
    assert "ATTENTION" in embed["title"] and embed["fields"][0]["name"].startswith("Needs attention")


def test_a_broken_section_does_not_cost_the_message():
    d = _digest(paper={"error": "OperationalError: no such table"})
    assert any("paper section failed" in i for i in dd.problems(d))
    assert dd.to_text(dd.to_embed(d))


def test_the_server_crontab_parses_and_names_real_modules():
    import importlib.util
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "server", "crontab.txt")
    sched = dd.schedules(path)
    assert {"research", "o1_paper", "trend_paper", "read_days", "daily_digest"} <= set(sched)
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) < 10 or line.lstrip().startswith("#") or parts[5] != "$J":
            continue
        assert parts[7].isdigit() and parts[8] == "-m", line
        modules = [parts[9]] + ([parts[10]] if parts[9] == "src.scheduled_run" else [])
        for module in modules:
            assert importlib.util.find_spec(module) is not None, line


def test_a_missing_or_stale_backup_is_flagged_on_the_server():
    assert any("not set up" in i for i in dd.problems(_digest(backup={"set_up": False, "age_hours": None})))
    assert any("72.0 hours" in i for i in dd.problems(_digest(backup={"set_up": True, "age_hours": 72.0})))
    off_server = _digest(backup={"set_up": False, "age_hours": None}, jobs={"present": False})
    assert not any("backup" in i for i in dd.problems(off_server))
