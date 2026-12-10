"""Process-wide memo for results built only from local files.

A cached value is reused while every input file (and its SQLite ``-wal`` side file) has the same
modification time and size as when the value was built, the local calendar date is unchanged, and the
value is younger than ``max_age_s``. A missing file is part of the stamp too, so a file appearing or
disappearing also rebuilds. Builds of one key run one at a time: a second request waits for the build
in progress and then reuses it rather than repeating the work. A build that raises is not cached.

Use it only for values derived from files on disk. Anything that reads the network or the clock beyond
the calendar date needs its own freshness rule.
"""
from __future__ import annotations

import datetime as dt
import os
import threading
import time
import weakref
from typing import Any, Callable, Dict, Hashable, Iterable, Optional, Tuple, TypeVar

from src.paths import repo_path

T = TypeVar("T")
_ALL: "weakref.WeakSet[StampedCache]" = weakref.WeakSet()
Stamp = Tuple[Tuple[str, Optional[int], Optional[int]], ...]


def file_stamp(paths: Iterable[str]) -> Stamp:
    """``(path, mtime_ns, size)`` for each path and its ``-wal`` file; ``None`` fields when absent."""
    out: list[Tuple[str, Optional[int], Optional[int]]] = []
    for raw in paths:
        full = repo_path(raw)
        for name in (full, full + "-wal"):
            try:
                st = os.stat(name)
                out.append((name, st.st_mtime_ns, st.st_size))
            except OSError:
                out.append((name, None, None))
    return tuple(out)


class StampedCache:
    """Memo keyed by caller key plus the input files' stamp (see the module docstring)."""

    def __init__(self, max_age_s: float = 600.0, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_age_s = float(max_age_s)
        self._clock = clock
        self._entries: Dict[Hashable, Tuple[Stamp, str, float, Any]] = {}
        self._locks: Dict[Hashable, threading.Lock] = {}
        self._guard = threading.Lock()
        _ALL.add(self)

    def _lock_for(self, key: Hashable) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = self._locks[key] = threading.Lock()
            return lock

    def _fresh(self, key: Hashable, stamp: Stamp, today: str) -> Tuple[bool, Any]:
        entry = self._entries.get(key)
        if entry is None:
            return False, None
        old_stamp, old_day, built, value = entry
        if old_stamp != stamp or old_day != today or self._clock() - built > self.max_age_s:
            return False, None
        return True, value

    def get(self, key: Hashable, inputs: Iterable[str], build: Callable[[], T], *, refresh: bool = False) -> T:
        """Return the cached value for ``key`` while ``inputs`` are unchanged, else build and store it."""
        paths = tuple(inputs)
        lock = self._lock_for(key)
        with lock:
            stamp = file_stamp(paths)
            today = dt.date.today().isoformat()
            if not refresh:
                hit, value = self._fresh(key, stamp, today)
                if hit:
                    return value  # type: ignore[no-any-return]
            value = build()
            # Stamp taken before the build: a file written during the build makes the next call rebuild.
            self._entries[key] = (stamp, today, self._clock(), value)
            return value

    def clear(self) -> None:
        with self._guard:
            self._entries.clear()


def clear_all_caches() -> None:
    """Empty every StampedCache in the process (tests call this so no cached value crosses tests)."""
    for cache in list(_ALL):
        cache.clear()


__all__ = ["StampedCache", "clear_all_caches", "file_stamp"]
