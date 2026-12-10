"""`opt web` warms the desk's file-backed caches off the launching thread (src/web_terminal.warm_desk_caches)."""
from __future__ import annotations

import src.web_terminal as wt


def test_warm_builds_overview_then_intel_off_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(wt, "build_desk_overview", lambda: calls.append("overview"))
    monkeypatch.setattr(wt, "build_desk_options_intel", lambda: calls.append("intel"))
    queued = []
    wt.warm_desk_caches(run_async=queued.append)
    assert calls == []                      # nothing runs on the launching thread
    queued[0]()
    assert calls == ["overview", "intel"]


def test_warm_failure_is_ignored_and_does_not_stop_the_next_build(monkeypatch):
    calls = []

    def broken():
        raise RuntimeError("no archive")

    monkeypatch.setattr(wt, "build_desk_overview", broken)
    monkeypatch.setattr(wt, "build_desk_options_intel", lambda: calls.append("intel"))
    queued = []
    wt.warm_desk_caches(run_async=queued.append)
    queued[0]()
    assert calls == ["intel"]
