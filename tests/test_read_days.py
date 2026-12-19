"""Read-day runner: each registered final read runs once, on or after its date, never before."""
import datetime as dt
import importlib.util
import json
import os

from src import interim_reads as ir
from src import read_days as rd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env():
    posts, calls = [], []

    def runner(args, out_path):
        calls.append(list(args))
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("verdict line\n")
        return 0

    return posts, calls, runner, posts.append


def test_every_read_names_a_real_module_and_document():
    for read in rd.READS:
        assert os.path.isfile(os.path.join(ROOT, read.doc)), read.doc
        if read.args is not None:
            assert read.args[0] == "-m"
            assert importlib.util.find_spec(read.args[1]) is not None, read.args[1]


def test_every_dated_locked_study_has_a_final_read():
    with open(os.path.join(ROOT, "configs", "research_ledger.json"), encoding="utf-8") as fh:
        ledger = json.load(fh)
    covered = {r.id for r in rd.READS} | {s.id.split(":")[0] for s in ir.STUDIES}
    dated = {s["id"] for s in ledger["studies"] if s.get("status") == "LOCKED" and s.get("read_date")}
    assert dated - covered == set()


def test_nothing_runs_before_its_date(tmp_path):
    posts, calls, runner, poster = _env()
    out = rd.run(dt.date(2027, 1, 14), log_path=str(tmp_path / "log.jsonl"), out_dir=str(tmp_path / "out"),
                 runner=runner, poster=poster, interim_log=str(tmp_path / "interim.jsonl"))
    assert calls == [] and posts == [] and out["ran"] == []


def test_runs_once_on_its_date_with_a_new_cache(tmp_path):
    posts, calls, runner, poster = _env()
    kw = dict(log_path=str(tmp_path / "log.jsonl"), out_dir=str(tmp_path / "out"), runner=runner, poster=poster,
              interim_log=str(tmp_path / "interim.jsonl"))
    out = rd.run(dt.date(2027, 1, 15), **kw)
    assert sorted(out["ran"]) == ["bull-put-decision-rule", "pead-and-revisions"]
    bench = next(c for c in calls if "scripts.delta_matched_benchmark" in c)
    cache = bench[bench.index("--cache") + 1]
    assert os.path.isdir(cache) and os.listdir(cache) == []
    assert "{cache}" not in bench and bench[-2:] == ["--exit-through", "2027-01-15"]
    assert len(posts) == 2 and all("verdict line" in p["description"] for p in posts)
    assert (tmp_path / "out" / "pead-and-revisions_2027-01-15.txt").is_file()

    calls.clear()
    posts.clear()
    again = rd.run(dt.date(2027, 1, 16), **kw)
    assert again["ran"] == [] and calls == [] and posts == []


def test_a_failed_read_is_tried_again(tmp_path, monkeypatch):
    posts = []
    codes = iter([3, 0])

    def runner(_args, out_path):
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write("boom\n")
        return next(codes)

    monkeypatch.setattr(rd, "READS", (rd.READS[0],))
    kw = dict(log_path=str(tmp_path / "log.jsonl"), out_dir=str(tmp_path / "out"), poster=posts.append,
              interim_log=str(tmp_path / "interim.jsonl"), runner=runner)
    first = rd.run(dt.date(2027, 1, 15), **kw)
    second = rd.run(dt.date(2027, 1, 16), **kw)
    assert first["failed"] == ["pead-and-revisions"] and "FAILED" in posts[0]["title"]
    assert second["ran"] == ["pead-and-revisions"]


def test_a_read_that_keeps_failing_stops_after_three_tries(tmp_path, monkeypatch):
    posts = []

    def runner(_args, out_path):
        open(out_path, "w", encoding="utf-8").close()
        return 1

    monkeypatch.setattr(rd, "READS", (rd.READS[0],))
    kw = dict(log_path=str(tmp_path / "log.jsonl"), out_dir=str(tmp_path / "out"), poster=posts.append,
              interim_log=str(tmp_path / "interim.jsonl"), runner=runner)
    for day in range(15, 19):
        rd.run(dt.date(2027, 1, day), **kw)
    assert len(posts) == 3 and "run it by hand" in posts[-1]["title"]
    assert rd.due(dt.date(2027, 1, 20), log_path=kw["log_path"]) == []


def test_a_read_without_an_estimator_is_flagged_once(tmp_path, monkeypatch):
    posts, calls, runner, poster = _env()
    pending = rd.ReadDay("some-study", dt.date(2027, 6, 1), "docs/SERVER.md", None, "not written")
    monkeypatch.setattr(rd, "READS", (*rd.READS, pending))
    kw = dict(log_path=str(tmp_path / "log.jsonl"), out_dir=str(tmp_path / "out"), runner=runner, poster=poster,
              interim_log=str(tmp_path / "interim.jsonl"))
    assert rd.missing_estimators() == [{"id": "some-study", "date": "2027-06-01", "note": "not written"}]
    out = rd.run(dt.date(2027, 6, 1), **kw)
    assert out["no_estimator"] == ["some-study"] and any("no estimator" in p["title"] for p in posts)
    posts.clear()
    assert rd.run(dt.date(2027, 6, 2), **kw)["no_estimator"] == [] and posts == []


def test_every_registered_read_now_has_an_estimator():
    assert rd.missing_estimators() == []


def test_study_ending_interim_decisions_are_announced_once(tmp_path):
    interim = tmp_path / "interim.jsonl"
    rows = [
        {"study": "a", "date": "2027-01-13", "decision": "CONTINUE", "counts": {"n": 5}, "prereg": "X.md"},
        {"study": "b", "date": "2027-01-13", "decision": "STOP_FUTILITY", "counts": {"n": 9}, "prereg": "Y.md",
         "result": {"mean": -1}},
    ]
    interim.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    posts = []
    log = str(tmp_path / "log.jsonl")
    assert rd.announce_interim(log_path=log, interim_log=str(interim), poster=posts.append) == ["b"]
    assert len(posts) == 1 and "b" in posts[0]["title"]
    assert rd.announce_interim(log_path=log, interim_log=str(interim), poster=posts.append) == []


def test_upcoming_lists_dates_only(tmp_path):
    up = rd.upcoming(dt.date(2027, 1, 1), days=30, log_path=str(tmp_path / "log.jsonl"))
    assert [u["id"] for u in up] == ["bull-put-decision-rule", "pead-and-revisions", "b1f-bear-call-forward"]
    assert set(up[0]) == {"id", "date", "days", "estimator", "only_if_short"}


def _pead_runner(text, calls):
    def runner(args, out_path):
        calls.append(list(args))
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return 0
    return runner


def test_a_short_revisions_read_runs_again_on_its_registered_extension(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "READS", tuple(r for r in rd.READS if r.id == "pead-and-revisions"))
    calls, posts = [], []
    kw = dict(log_path=str(tmp_path / "log.jsonl"), out_dir=str(tmp_path / "out"), poster=posts.append,
              interim_log=str(tmp_path / "interim.jsonl"),
              runner=_pead_runner("INSUFFICIENT: only 3 snapshots met symbol floor (40).\n", calls))
    rd.run(dt.date(2027, 1, 15), **kw)
    rd.run(dt.date(2027, 2, 28), **kw)
    assert len(calls) == 1
    assert rd.run(dt.date(2027, 3, 1), **kw)["ran"] == ["pead-and-revisions"] and len(calls) == 2


def test_a_complete_revisions_read_is_not_run_again(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, "READS", tuple(r for r in rd.READS if r.id == "pead-and-revisions"))
    calls, posts = [], []
    kw = dict(log_path=str(tmp_path / "log.jsonl"), out_dir=str(tmp_path / "out"), poster=posts.append,
              interim_log=str(tmp_path / "interim.jsonl"),
              runner=_pead_runner("Mean cross-sectional rank IC across 4 non-overlapping snapshots: +0.0100\n", calls))
    rd.run(dt.date(2027, 1, 15), **kw)
    rd.run(dt.date(2027, 3, 1), **kw)
    assert len(calls) == 1 and len(posts) == 1
    assert rd.due(dt.date(2027, 12, 31), log_path=kw["log_path"]) == []
