"""Work done ahead of need gives way to the person using the pages.

All pages share one Python process, so building one screen in the background slows the screen being looked at. The server
marks each request with `request()`; background work runs through `run_quietly`, one step at a time, and starts a step
only when no request is being answered. A step that has begun is not interrupted.

`ensure_loaded()` loads the code behind every page once, in one thread. Pages used to load it on first use, and a page that
asks for eight things at once then loaded the same packages from eight threads: in 3 of 14 fresh starts Python called that a
deadlock and one panel of the page failed.

`turn()` answers requests that work on stored data one after another, the smallest first. Eight of them at once took twice as
long as the same eight in a row, because SQLite gives the interpreter up at every row read and has to win it back from the
others. A request that was quick last time does not queue, and nobody queues for longer than `TURN_WAIT_S`.
"""
from __future__ import annotations

import importlib
import logging
import threading
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

logger = logging.getLogger("web_pace")
_cond = threading.Condition()
_active = 0
_last_end = 0.0
_load_lock = threading.Lock()
_loaded = False
# Entry points; each brings in what it is built on. A module a page first loads inside a function belongs here when others
# import it too (tests/test_ui_polish_20261227.py checks that every name here exists).
ENGINES: Tuple[str, ...] = (
    "src.alpha", "src.now_desk.web", "src.now_desk.ui", "src.decision_hub.web", "src.decision_hub.web_page",
    "src.decision_hub.guide_page", "src.crypto_desk.web", "src.crypto_desk.web_page", "src.web_terminal",
    "src.decision_hub.thesis_engine", "src.decision_hub.paper_exits", "src.decision_hub.cost_board", "src.portfolio_unified",
    "src.data_fetching", "src.data_status", "src.price_coverage", "src.cloud_records", "src.capture_health",
    "src.capture_heartbeats", "src.maintenance", "src.maintenance_health", "src.mission_control", "src.read_days",
    "src.phase1_checkpoint", "src.gate_extensions", "src.server_check", "src.core_sleeve", "src.profit_loop", "src.o1_paper",
    "src.trader_review", "src.execution_coach", "src.regime_router", "src.outlook.sleeve_guard", "src.odds.service",
    "src.odds.event_flags", "src.odds.predmarket_gap_forward", "src.odds.skew_velocity_forward", "src.crypto.data_fetching", "src.crypto_desk.odds_context",
    "src.crypto_desk.chart_read", "src.crypto_desk.coin_sides", "src.crypto_desk.levels_screen",
    "src.crypto_desk.intraday_levels", "src.crypto_desk.deribit_gex", "src.crypto_desk.intraday_odds",
    "src.crypto_desk.micro_flow", "src.crypto_desk.sweeps", "src.crypto_desk.trend_paper", "src.crypto_desk.trend_etf_paper",
    "src.crypto_desk.coin_call_forward", "src.crypto_desk.levels_study", "src.crypto_desk.liq_map_forward",
    "src.crypto_desk.playbooks_forward", "src.crypto_desk.pullback_forward", "src.breakout.sector_forward",
    "src.selector_study.outcomes", "src.both_sides", "src.options_chart_read", "src.finra_flow", "src.occ_archive",
    "src.insider.store", "src.insider.study_read", "src.alpha.gov_contracts", "src.alpha.inst_13f", "src.alpha.supply_chain", "src.alpha.congress",
    "src.radar.calendar_spreads", "src.topdown.broad_screener", "src.equity_playbooks.ghost_race", "src.pop_calibration",
    "src.tui.state", "src.tui.options_engine", "src.cli.morning_ritual", "src.uoa", "src.vol_intel.engine",
    "src.vol_intel.report", "src.vol_analytics", "src.longterm.detail",
)
QUIET_S = 0.25          # pages ask for several things in a row; a gap this long means the page has what it asked for
TURN_WAIT_S = 4.0       # then go ahead beside whatever is holding the turn
QUICK_S = 0.1           # an answer that took less than this was already built
QUICK_FOR_S = 240.0
# Requests that only read stored data and compute, with the seconds each needs the first time. Anything that may wait on the
# internet stays out: it would hold the others up without using the processor.
STORED: Dict[str, float] = {
    "/decide/api/weather": 0.1, "/decide/api/book-risk": 0.1, "/decide/api/unified-portfolio": 0.15, "/decide/api/journal": 0.2,
    "/decide/api/theses": 0.4, "/decide/api/finder": 1.0, "/desk/api/mission-control": 0.05, "/desk/api/execution-coach": 0.05,
    "/desk/api/unified-portfolio": 0.15, "/desk/api/options/costs": 0.4, "/desk/api/options/scan": 0.5, "/desk/api/discover": 0.6,
    "/desk/api/overview": 1.2, "/desk/api/options/intel": 3.0,
}
MAX_WAIT_S = 20.0       # a long request (a live scan) must not hold the rest back for ever


def ensure_loaded(modules: Sequence[str] = ENGINES) -> None:
    """Load the code behind the pages; the first caller does it (about three seconds) and the others wait for it."""
    global _loaded
    if _loaded:
        return
    with _load_lock:
        if _loaded:
            return
        for name in modules:
            try:
                importlib.import_module(name)
            except Exception:  # noqa: BLE001 - the page that needs it says what is wrong
                logger.warning("could not load %s ahead of need", name, exc_info=True)
        _loaded = True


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


_turn = threading.Condition()
_holder: Optional[object] = None
_queue: List[Tuple[float, int, object]] = []
_arrivals = 0
_last_cost: Dict[str, Tuple[float, float]] = {}      # request -> (when it ended, seconds of work)


def _needs_turn(url: str) -> Optional[float]:
    """Expected seconds of work for a request that should queue, or None for one that goes straight ahead."""
    path, _, query = url.partition("?")
    if any(f in query.split("&") for f in ("live=1", "refresh=1", "ai=1", "force=1")):
        return None
    cost = STORED.get(path.rstrip("/"))
    if cost is None:
        return None
    ended, took = _last_cost.get(url, (0.0, QUICK_S))
    return None if took < QUICK_S and time.monotonic() - ended < QUICK_FOR_S else cost


@contextmanager
def turn(url: str, max_wait_s: float = TURN_WAIT_S) -> Iterator[None]:
    """Hold the turn while answering `url`, if it is one that works on stored data and is not already built."""
    global _holder, _arrivals
    cost = _needs_turn(url)
    if cost is None:
        yield
        return
    me = object()
    with _turn:
        _arrivals += 1
        entry = (cost, _arrivals, me)
        _queue.append(entry)
        got = _turn.wait_for(lambda: _holder is None and min(_queue)[2] is me, timeout=max_wait_s)
        _queue.remove(entry)
        if got:
            _holder = me
        _turn.notify_all()
    start = time.monotonic()
    try:
        yield
    finally:
        with _turn:
            _last_cost[url] = (time.monotonic(), time.monotonic() - start)
            while len(_last_cost) > 200:
                _last_cost.pop(next(iter(_last_cost)))
            if _holder is me:
                _holder = None
            _turn.notify_all()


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


__all__ = ["ENGINES", "ensure_loaded", "request", "run_quietly", "turn", "wait_first_request", "wait_quiet"]
