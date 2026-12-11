"""src/stamped_cache.py: reuse while input files are unchanged, rebuild when they change."""
from __future__ import annotations

import os
import threading
import time

import pytest

from src.stamped_cache import StampedCache, clear_all_caches, file_stamp


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def _bump(path: str, text: str) -> None:
    """Rewrite a file and move its mtime forward, so the change is visible however coarse the clock."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))


def test_reuses_value_while_inputs_unchanged(tmp_path):
    src = tmp_path / "a.db"
    src.write_text("one")
    cache = StampedCache(max_age_s=60)
    calls = []
    build = lambda: calls.append(1) or len(calls)  # noqa: E731
    assert cache.get("k", [str(src)], build) == 1
    assert cache.get("k", [str(src)], build) == 1
    assert len(calls) == 1


def test_rebuilds_when_an_input_changes_appears_or_disappears(tmp_path):
    src, other = tmp_path / "a.db", tmp_path / "b.db"
    src.write_text("one")
    cache = StampedCache(max_age_s=60)
    calls = []
    build = lambda: calls.append(1) or len(calls)  # noqa: E731
    inputs = [str(src), str(other)]
    assert cache.get("k", inputs, build) == 1
    _bump(str(src), "two")
    assert cache.get("k", inputs, build) == 2
    other.write_text("new")                       # a file that was absent appears
    assert cache.get("k", inputs, build) == 3
    os.remove(other)                              # and disappears again
    assert cache.get("k", inputs, build) == 4
    wal = tmp_path / "a.db-wal"                    # SQLite writes land in the -wal file first
    wal.write_text("page")
    assert cache.get("k", inputs, build) == 5


def test_expires_after_max_age_and_refresh_forces_a_build(tmp_path):
    clock = _Clock()
    cache = StampedCache(max_age_s=10, clock=clock)
    calls = []
    build = lambda: calls.append(1) or len(calls)  # noqa: E731
    assert cache.get("k", [], build) == 1
    clock.t = 9.0
    assert cache.get("k", [], build) == 1
    clock.t = 11.0
    assert cache.get("k", [], build) == 2
    assert cache.get("k", [], build, refresh=True) == 3


def test_keys_are_separate_and_failures_are_not_cached(tmp_path):
    cache = StampedCache(max_age_s=60)
    assert cache.get("a", [], lambda: "A") == "A"
    assert cache.get("b", [], lambda: "B") == "B"

    def boom():
        raise RuntimeError("feed down")

    with pytest.raises(RuntimeError):
        cache.get("c", [], boom)
    assert cache.get("c", [], lambda: "C") == "C"


def test_concurrent_requests_share_one_build():
    cache = StampedCache(max_age_s=60)
    calls = []
    started = threading.Event()

    def slow():
        calls.append(1)
        started.set()
        time.sleep(0.2)
        return "v"

    out = []
    threads = [threading.Thread(target=lambda: out.append(cache.get("k", [], slow))) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert out == ["v"] * 4
    assert len(calls) == 1


def test_clear_all_caches_empties_every_cache():
    first, second = StampedCache(), StampedCache()
    calls = []
    build = lambda: calls.append(1) or len(calls)  # noqa: E731
    first.get("k", [], build)
    second.get("k", [], build)
    clear_all_caches()
    first.get("k", [], build)
    second.get("k", [], build)
    assert len(calls) == 4


def test_file_stamp_covers_the_wal_side_file(tmp_path):
    db = tmp_path / "x.db"
    db.write_text("x")
    stamp = file_stamp([str(db)])
    assert [entry[0] for entry in stamp] == [str(db), str(db) + "-wal"]
    assert stamp[0][1] is not None and stamp[1][1] is None
