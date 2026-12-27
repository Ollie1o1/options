"""Work done ahead of need gives way to the person using the pages.

All pages share one Python process, so building one screen in the background slows the screen being looked at. The server
marks each request with `request()`; background work runs through `run_quietly`, one step at a time, and starts a step
only when no request is being answered. A step that has begun is not interrupted.
"""
from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Sequence, Tuple

logger = logging.getLogger("web_pace")
_cond = threading.Condition()
_active = 0
_last_end = 0.0
QUIET_S = 0.25          # pages ask for several things in a row; a gap this long means the page has what it asked for
MAX_WAIT_S = 20.0       # a long request (a live scan) must not hold the rest back for ever


@contextmanager
def request() -> Iterator[None]:
    """Mark one page request as being answered."""
    global _active, _last_end
    with _cond:
        _active += 1
        _cond.notify_all()
    try:
        yield
    finally:
        with _cond:
            _active -= 1
            _last_end = time.monotonic()
            _cond.notify_all()


def wait_quiet(max_wait_s: float = MAX_WAIT_S) -> None:
    """Return once no request has been running for a moment, or after `max_wait_s`."""
    deadline = time.monotonic() + max_wait_s
    with _cond:
        while True:
            now = time.monotonic()
            left = deadline - now
            if left <= 0:
                return
            if _active == 0:
                rest = QUIET_S - (now - _last_end)
                if rest <= 0:
                    return
                _cond.wait(min(rest, left))
            else:
                _cond.wait(left)


def wait_first_request(max_wait_s: float = 6.0) -> None:
    """Return once the first page has been asked for. The browser opens a moment after the server is up, and heavy work
    begun in that moment would still be running when the page arrives."""
    with _cond:
        _cond.wait_for(lambda: _active > 0 or _last_end > 0.0, timeout=max_wait_s)


def run_quietly(steps: Sequence[Tuple[str, Callable[[], Any]]], *, wait: Callable[[], None] = wait_quiet) -> None:
    """Run each step in turn, waiting for a quiet moment before each. A failed step never stops the next: every page
    builds what it needs anyway, so work done ahead is optional."""
    for name, step in steps:
        wait()
        try:
            step()
        except Exception:  # noqa: BLE001 - see above
            logger.info("work ahead of need failed: %s", name, exc_info=True)


__all__ = ["request", "run_quietly", "wait_first_request", "wait_quiet"]
