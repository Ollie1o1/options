"""Startup maintenance: run the jobs the (now-retired) cron used to run —
auto-log, exit-enforcement, weekly checkpoint — idempotently, crash-isolated,
when the user opens the screener. Replaces cron, which kept silently dying.

Design:
- Pure throttle-decision helpers (``due_*``, ``due_autolog_windows``) decide *what*
  to run; they are trivially testable and never touch the filesystem.
- Side-effecting steps go through an injectable ``runner`` (subprocess by default)
  so tests never spawn processes.
- Every step is wrapped so a failure can never stop the screener from starting.
- Throttle state persists in ``logs/.maintenance_state.json``.
- The cohort-progress line reuses ``phase1_checkpoint.compute_checkpoint`` so the
  cohort filter lives in exactly one place.
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime
from typing import Callable, Iterable, Optional

try:
    import fcntl
except ImportError:
    fcntl = None
    import msvcrt

from src import phase1_checkpoint
from src.paths import repo_path

# The scheduled jobs' interpreter. ~/.venvs/options is this machine's
# convention (the LaunchAgents point at it); a fresh clone has only its own
# venv, so spawning that path would fail every catch-up with
# FileNotFoundError, swallowed. The interpreter running us already imports
# everything the children need.
_PREFERRED_VENV_PY = os.path.expanduser("~/.venvs/options/bin/python")
VENV_PY = (_PREFERRED_VENV_PY if os.path.isfile(_PREFERRED_VENV_PY)
           else sys.executable)
DEFAULT_STATE_PATH = os.path.join("logs", ".maintenance_state.json")
DEFAULT_LOCK_PATH = os.path.join("logs", ".catchup.lock")

# The auto-log job spawns `run.py <mode>` — which boots the screener, which
# calls run_startup_maintenance again. The parent records the window as done
# only AFTER the child exits, so without a marker the child sees the window
# still due and spawns another full scan: confirmed as a ~170-deep process
# bomb on 2026-06-10. Children are marked via this env var and skip all
# maintenance (the parent owns it).
CHILD_ENV_MARKER = "OPTIONS_MAINTENANCE_CHILD"


# Ceiling on one child (a full scan is 3-6 minutes awake). Measured on the
# monotonic clock, which on macOS (mach_absolute_time) stops while the Mac
# sleeps, so a scan that spans a lid-closed afternoon is not killed for it.
# Without a ceiling a hung child blocks every later window: on 2026-11-06 a
# `run.py -ss` hung after the disk filled and held its launchd job for 12 days.
CHILD_TIMEOUT_S = 45 * 60


# Ceiling on one whole maintenance run, in awake time like the one above. A run was seen still going after 8h44m on
# 2026-12-23 (mostly the Mac asleep), and launchd starts no new one while the old one lives.
RUN_TIMEOUT_S = 3 * 60 * 60


# The run in progress, so the watchdog can save what finished: {"path": ..., "state": ...}.
_RUNNING: dict = {}


def _save_running_state() -> None:
    if _RUNNING:
        save_state(_RUNNING["path"], dict(_RUNNING["state"]))


class RunWatchdog:
    """End this process once a maintenance run has been awake too long, saving which jobs already finished.

    Without the save, the next run would repeat them, auto-log scans included. Every job writes per symbol or per day
    and picks up where it left off, so stopping between two symbols loses nothing.
    """

    def __init__(self, on_expire: Callable[[], None], *, seconds: float = RUN_TIMEOUT_S, poll: float = 30.0,
                 clock: Callable[[], float] = time.monotonic, exit_fn: Callable[[int], None] = os._exit) -> None:
        self._on_expire, self._seconds, self._poll = on_expire, seconds, poll
        self._clock, self._exit, self._done = clock, exit_fn, threading.Event()
        self._thread = threading.Thread(target=self._watch, name="maintenance-watchdog", daemon=True)

    def _watch(self) -> None:
        started = self._clock()
        while not self._done.wait(self._poll):
            if self._clock() - started < self._seconds:
                continue
            print(f"maintenance: stopped after {self._seconds / 3600:g} awake hours; the next run continues", flush=True)
            try:
                self._on_expire()
            finally:
                self._exit(124)
            return

    def __enter__(self) -> "RunWatchdog":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._done.set()


def network_up(hosts=("cdn.cboe.com", "query2.finance.yahoo.com"),
               timeout: float = 3.0) -> bool:
    """True when any market-data host resolves and accepts a TCP connection.

    Scheduled runs often fire in a macOS dark wake with no network
    (`networkoversleep 0`). Every fetch then fails, and on 2026-11-18 the
    archive, estimates and marks runs all lost the day that way."""
    import socket
    for host in hosts:
        try:
            with socket.create_connection((host, 443), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _hold_awake() -> None:
    """Keep the Mac from idle-sleeping while this process runs (best effort).

    `caffeinate -w PID` holds the assertion until PID exits, so nothing has to
    clean it up. It cannot stop a lid-close sleep on battery."""
    if sys.platform != "darwin" or not os.path.exists("/usr/bin/caffeinate"):
        return
    try:
        subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    except OSError:
        pass


def _child_env() -> dict:
    env = dict(os.environ)
    env[CHILD_ENV_MARKER] = "1"
    return env


# ── Throttle decisions (pure) ───────────────────────────────────────────────

def _days_between(a: str, b: str) -> int:
    da = datetime.strptime(a, "%Y-%m-%d")
    db = datetime.strptime(b, "%Y-%m-%d")
    return (db - da).days


def due_checkpoint(state: dict, today: str, min_days: int = 7) -> bool:
    """Weekly checkpoint runs only if >= min_days since the last one."""
    last = (state or {}).get("last_checkpoint")
    if not last:
        return True
    try:
        return _days_between(last, today) >= min_days
    except ValueError:
        return True


def due_track_record(state: dict, today: str, min_days: int = 7) -> bool:
    """Public track-record refresh runs at most weekly (same pattern as checkpoint)."""
    last = (state or {}).get("last_track_record")
    if not last:
        return True
    try:
        return _days_between(last, today) >= min_days
    except ValueError:
        return True


def due_walk_forward(state: dict, today: str, min_days: int = 30) -> bool:
    """Walk-forward OOS re-validation runs at most monthly (same pattern as
    checkpoint/track-record). This is what keeps ``reports/walk_forward_*.json``
    — the artifact the evidence banner ages against — from going stale silently."""
    last = (state or {}).get("last_walk_forward")
    if not last:
        return True
    try:
        return _days_between(last, today) >= min_days
    except ValueError:
        return True


# The working strategies — the ones that have earned their place in the ledger —
# each logged once per day. (key, run.py-flag). Order is the run order.
#   ds  long calls (cohort feeder, carries the DTE floor)
#   sps credit spreads (Bull Put / Bear Call)
#   ics iron condors
#
# `ss` (short puts, `-ss`) was DROPPED 2026-10-15 by operator decision. It
# could log nothing — Short Put is not an allowed strategy — and the account
# cannot afford one: sizing allows 2% of ~$35k equity per trade, and a
# cash-secured put risks strike x 100, so only strikes under ~$7 size (18 of
# 36,466 candidates since 10-01). Its refusals were never measurable either:
# `candidate_marks` opens short premium UNSUPPORTED (no spot/delta to run its
# exits on). What it did do was run a full Yahoo-backed scan every day, and
# Yahoo rate limits are what broke the candidate-marks run on 10-14 and 10-15.
# Bull Put is the same bet with defined risk. Restore this line if the book
# can afford a cash-secured put again; `-ss` still works interactively.
WORKING_AUTOLOG_WINDOWS = [
    ("ds", "-ds"),
    ("sps", "-sps"),
    ("ics", "-ics"),
]
# Catch-up runs only inside regular trading hours: outside this band yfinance
# returns 0/0 bid-ask and every contract fails the liquidity filter.
AUTOLOG_RTH_BAND = (1015, 1600)
# Exit enforcement on the scheduled path: regular session only.
EXITS_RTH_BAND = (935, 1600)


def due_autolog_windows(state: dict, weekday: int, hhmm: int, today: str):
    """Every working auto-log window not yet logged today, when inside the
    weekday RTH band. Decoupled from per-clock slots (the retired cron's model)
    so a single market-hours launch logs ALL working strategies — long calls,
    spreads, short puts, iron condors — instead of just one per day."""
    if weekday > 5:
        return []
    if not (AUTOLOG_RTH_BAND[0] <= hhmm <= AUTOLOG_RTH_BAND[1]):
        return []
    return [w for w in WORKING_AUTOLOG_WINDOWS if due_autolog(state, w[0], today)]


def due_autolog(state: dict, window_key: str, today: str) -> bool:
    """Auto-log runs at most once per (window, calendar day)."""
    last = ((state or {}).get("last_autolog") or {}).get(window_key)
    return (not last) or last != today


def due_morning_briefing(state: dict, today: str, weekday: int) -> bool:
    """Once per business day: write the morning-briefing HTML/JSON pair."""
    if weekday > 5:
        return False
    return (state or {}).get("last_morning_briefing") != today


# ── State persistence (failure-safe) ────────────────────────────────────────

def load_state(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(state, f, indent=1)


# ── Cohort progress (reuses the checkpoint cohort filter) ───────────────────

def _open_cohort_count(db_path: str, phase1_start: str) -> int:
    sql = ("SELECT COUNT(*) FROM trades WHERE strategy_name='Long Call' "
           "AND status='OPEN' AND COALESCE(paper_only,0)=0 AND date >= ?")
    # Read-only, same reason as phase1_checkpoint: counting open positions must
    # not CREATE the ledger it is counting from. It did — a fresh clone's first
    # scan banner left behind an empty paper_trades.db, which then read as a
    # real book with zero trades rather than as an absent one.
    try:
        with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            return int(conn.execute(sql, (phase1_start,)).fetchone()[0])
    except sqlite3.Error:
        return 0


def cohort_progress_line(db_path: str, phase1_start: str, today: Optional[str] = None) -> str:
    r = phase1_checkpoint.compute_checkpoint(db_path, phase1_start, today=today)
    n_open = _open_cohort_count(db_path, phase1_start)
    return (f"Forward cohort: {r['n_trades']}/50 closed clean | open: {n_open} | "
            f"weeks: {r['weeks_elapsed']} | gate: {r['decision']}")


# ── Orchestrator ────────────────────────────────────────────────────────────

# Rotate the maintenance log past this size. Three fires per weekday append
# full scan output forever, which reached 11MB by 2026-08-03. Nothing reads the
# file — it is a human-facing record of what the unattended runs did — so the
# old bytes are compressed rather than dropped.
MAX_LOG_BYTES = 5 * 1024 * 1024


def _rotate_log_if_large(path: str, max_bytes: int = MAX_LOG_BYTES) -> None:
    """Compress and reset `path` once it exceeds `max_bytes`.

    Never raises: log hygiene must not be the reason an unattended maintenance
    run fails. A missing, unreadable or otherwise unrotatable path is skipped.
    """
    try:
        if not os.path.isfile(path) or os.path.getsize(path) <= max_bytes:
            return
        import gzip
        import shutil

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        with open(path, "rb") as src, gzip.open(f"{path}.{stamp}.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        open(path, "w").close()
    except Exception:
        return


def _default_runner(cmd) -> int:
    """Run a subprocess, capturing output to logs/maintenance.log.

    stdin is DEVNULL, never inherited: these children run unattended while the
    user may be typing into the same terminal, and an inherited tty makes them
    race the interactive screener for keystrokes (see the stdin-isolation test).
    """
    os.makedirs("logs", exist_ok=True)
    _rotate_log_if_large(os.path.join("logs", "maintenance.log"))
    with open(os.path.join("logs", "maintenance.log"), "a") as logf:
        logf.write(f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}] $ {' '.join(cmd)}\n")
        logf.flush()
        try:
            return subprocess.call(cmd, stdin=subprocess.DEVNULL,
                                   stdout=logf, stderr=logf, env=_child_env(),
                                   timeout=CHILD_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            # subprocess.call has already killed and reaped the child.
            logf.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] TIMEOUT after "
                       f"{CHILD_TIMEOUT_S // 60} awake minutes — killed: "
                       f"{' '.join(cmd)}\n")
            return 124


def _autolog_cmd(win) -> list:
    """run.py command for one working window. The ds (long-call) feeder carries
    the cohort DTE floor so its picks are gate-eligible, not paper_only data."""
    cmd = [VENV_PY, "run.py", win[1], "--5", "--no-ai"]
    if win[0] == "ds":
        cmd += ["--min-dte", str(_cohort_min_dte())]
    return cmd


def _spawn_catchup_detached() -> None:
    """Fire-and-forget the multi-window catch-up so an interactive launch never
    blocks on 1-4 full scans. The detached child marks state per window as each
    finishes; start_new_session keeps it alive after the screener exits."""
    subprocess.Popen(
        [VENV_PY, "-m", "src.maintenance", "--catchup"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        env=_child_env(), start_new_session=True,
    )


@contextlib.contextmanager
def _catchup_lock(lock_path: str):
    """Exclusive, non-blocking, whole-run lock. Yields True to the single
    holder and False to anyone who finds it taken.

    The marker env var cannot serve here: the legitimate detached catch-up is
    itself spawned with the marker set, so guarding on it would disable the
    normal path. The OS releases the lock when the owning handle closes."""
    os.makedirs(os.path.dirname(lock_path) or ".", exist_ok=True)
    with open(lock_path, "a+b") as fh:
        try:
            if fcntl is not None:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            yield False
            return
        yield True


def run_catchup(db_path: str = "paper_trades.db",
                state_path: str = DEFAULT_STATE_PATH,
                now: Optional[datetime] = None,
                runner: Optional[Callable] = None,
                lock_path: str = DEFAULT_LOCK_PATH,
                swing_fn: Optional[Callable] = None,
                watch_fn: Optional[Callable] = None) -> dict:
    """Run every due working auto-log window for today, blocking, marking state
    after each success so a crash mid-way keeps the windows already done.
    Invoked detached by interactive startup (``-m src.maintenance --catchup``)
    and inline by the headless path. Idempotent per window/day; safe to run
    twice (the auto-log itself dedups at the DB layer).

    Single-instance: a concurrent catch-up returns immediately having run
    nothing. Overlapping runs re-scan the same window and log the same contract
    at a slightly different price, which defeats the DB-layer dedup."""
    with _catchup_lock(lock_path) as acquired:
        if not acquired:
            return {"ran": [], "skipped": "already-running"}
        return _run_catchup_locked(db_path, state_path, now, runner, swing_fn,
                                   watch_fn)


def _run_catchup_locked(db_path, state_path, now, runner, swing_fn=None,
                        watch_fn=None) -> dict:
    _live_clock = now is None
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")
    runner = runner or _default_runner
    ran = []
    for win in due_autolog_windows(load_state(state_path), now.isoweekday(),
                                   now.hour * 100 + now.minute, today):
        # Same in-band recheck as run_startup_maintenance: never start a scan
        # after the close just because an earlier one ran long.
        if _live_clock:
            _c = datetime.now()
            if not (AUTOLOG_RTH_BAND[0] <= _c.hour * 100 + _c.minute
                    <= AUTOLOG_RTH_BAND[1]):
                break
        try:
            rc = runner(_autolog_cmd(win))
        except Exception:
            continue
        if rc == 0:
            # Re-read before write: the foreground run_startup_maintenance writes
            # this same file concurrently (checkpoint / track-record / chain-
            # archive marks). Merge our autolog mark into the latest on-disk
            # state so a stale in-memory copy can't clobber those marks.
            cur = load_state(state_path)
            cur.setdefault("last_autolog", {})[win[0]] = today
            save_state(state_path, cur)
            ran.append(win[0])
    # Crypto swing paper track rides the same heartbeat, but fully isolated:
    # it runs only AFTER the options windows are marked, and any failure (crypto
    # exchange down, import error) is swallowed so it can never touch the options
    # cohort. Crypto is a satellite — it must never jeopardise the options gate.
    # Injectable like every other side effect here: called directly, it put a
    # live Binance request inside any test of run_catchup — a flake source and
    # a multi-minute suite whenever the exchange was slow.
    try:
        if (swing_fn or _run_swing_paper)() is not None:
            ran.append("swing-paper")
    except Exception:
        pass
    # Bull Put cohort watch. Runs AFTER the auto-log windows are marked so the
    # day's own entries are included, and is isolated the same way the swing
    # track is: a report must never be able to break the job that produces the
    # data it reports on. Read-only on the ledger and no network, so the only
    # realistic failure is a missing file.
    #
    # Shares the `last_bull_put_watch` key with the copy in
    # `run_startup_maintenance`, so the report is written once a day whichever
    # path fires first. This copy is the better one when both are due — it runs
    # after the day's windows, so the snapshot includes the day's own entries —
    # which is why it stays here rather than being replaced by the scheduled
    # one.
    # State is re-read here rather than carried in a variable, for the same
    # reason the autolog mark above re-reads: `run_startup_maintenance` writes
    # this file concurrently, and a stale in-memory copy would clobber its
    # marks. There is no `state` local in this function — an earlier version of
    # this block referenced one, and the bare `except` below swallowed the
    # NameError so the watch silently never ran. That is the same failure that
    # cost this project four months of shadow-mark data.
    try:
        if due_bull_put_watch(load_state(state_path), today):
            if (watch_fn or _run_bull_put_watch)(db_path) is not None:
                cur = load_state(state_path)
                cur["last_bull_put_watch"] = today
                save_state(state_path, cur)
                ran.append("bull-put-watch")
    except Exception:
        pass
    return {"ran": ran}


def due_bull_put_watch(state: Optional[dict], today: str) -> bool:
    """Once per day, on whichever path reaches it first.

    Not time-of-day gated: the report is a snapshot of the ledger and is worth
    having whenever maintenance runs, and a day skipped is a day with no record
    of where the cohort stood.
    """
    return (state or {}).get("last_bull_put_watch") != today


def _run_bull_put_watch(db_path: str = "paper_trades.db",
                        log_path: str = "logs/bull_put_watch.log",
                        now: Optional[datetime] = None) -> Optional[dict]:
    """Append today's Bull Put cohort report. Returns the report's headline
    numbers, or None if it could not be produced.

    Bull Put was restored to the auto-log allowlist on 2026-08-18 after being
    switched off by accident for seventeen days. Its 66.4% over 131 closed
    trades was measured on the pre-repair EV layer, so the cohort entered from
    the restore date is the first evidence about the repaired stack — and it is
    the thing worth watching for the next few weeks.
    """
    from src import bull_put_watch as _bpw
    rep = _bpw.report(db_path)
    stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M")
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a") as fh:
        fh.write(f"\n=== {stamp} ===\n")
        for line in _bpw.render(rep):
            fh.write(line + "\n")
    return {"open": rep.n_open, "closed": rep.n_closed,
            "win_rate": rep.win_rate, "required": rep.required}


def _run_swing_paper() -> Optional[dict]:
    """Best-effort: log/resolve the daily swing-breakout paper track. Returns the
    summary dict, or None if nothing happened / it could not run. Never raises to
    the caller (the caller also guards) — crypto is isolated from options."""
    from src.leverage.paper import PaperLedger
    from src.leverage.swing_paper import run_swing_paper, _SYMBOLS
    from src.leverage import data as D
    summ = run_swing_paper(list(_SYMBOLS.keys()), 1500.0, PaperLedger(),
                           lambda k: D.load_daily(_SYMBOLS[k], days=1000))
    return summ if (summ["opened"] or summ["closed"]) else None


def _max_capital_at_risk(config_path: str = "config.json") -> Optional[float]:
    """The budget a single position may tie up (auto_log.max_capital_at_risk).

    None when unset or unreadable, which disables every capped read rather than
    silently substituting a number nobody chose.
    """
    try:
        with open(repo_path(config_path)) as f:
            cap = (json.load(f).get("auto_log") or {}).get("max_capital_at_risk")
        return float(cap) if cap else None
    except (OSError, ValueError, TypeError):
        return None


def _run_checkpoint(db_path: str, phase1_start: str,
                    config_path: str = "config.json") -> None:
    """The weekly gate refresh, with the same budget the CLI entry point uses.

    Without the cap the checkpoint's reporting sections describe positions the
    account could never have opened: the affordable subset vanishes entirely,
    and the short-premium block is dominated by a handful of five-figure
    positions that flip its headline return negative. The gate decision itself
    reads the nominal cohort either way — the cap changes what is reported
    beside it, never what is decided.
    """
    result = phase1_checkpoint.compute_checkpoint(
        db_path, phase1_start, max_capital_at_risk=_max_capital_at_risk(config_path))
    phase1_checkpoint.write_checkpoint(result, output_dir="reports")


def _run_track_record(db_path: str) -> None:
    from scripts.publish_track_record import publish
    publish(db_path=db_path, reports_dir="reports")


def _run_walk_forward(db_path: str) -> dict:
    """Regenerate the walk-forward OOS artifact the evidence banner reads its
    'as of' date from. Pure local computation over ``trades`` (fits/scores
    folds, bootstraps a CI) — no network — so it runs in-process like the
    checkpoint and track-record jobs rather than via the subprocess runner.

    Returns the run's summary dict, which may report ``refused: True`` when
    too few folds survived purging (src/walk_forward.py). A refusal is a
    completed run, not an exception — the caller logs it as such rather than
    treating it as a broken job."""
    from src import walk_forward
    return walk_forward.run_walk_forward(db_path=db_path, output_dir="reports")


def _default_enforce_exits(db_path: str, config_path: str = "config.json") -> None:
    """Mark-to-market open paper trades and close any that hit a take-profit,
    stop-loss, time-exit, or expiry threshold. Same path the interactive
    screener runs at startup — surfaced here so the headless scheduler closes
    trades on its own, independent of whether an auto-log window is open."""
    from src.paper_manager import PaperManager
    PaperManager(db_path=db_path, config_path=config_path).update_positions()


def _cohort_min_dte(config_path: str = "config.json", default: int = 30) -> int:
    """The gate cohort's DTE floor from config (auto_log.cohort_min_dte)."""
    try:
        with open(repo_path(config_path)) as f:
            return int((json.load(f).get("auto_log") or {}).get("cohort_min_dte")
                       or default)
    except (OSError, ValueError, TypeError):
        return default


_MORNING_CMD = [VENV_PY, "-m", "src.morning"]


def _chain_archive_settings() -> dict:
    import json as _json

    try:
        with open("config.json", encoding="utf-8") as f:
            return _json.load(f).get("data_archive") or {}
    except (OSError, ValueError):
        return {}


def chain_archive_symbols(*, ledger: Optional[str] = "paper_trades.db", extra: Iterable[str] = ()) -> list[str]:
    """Every symbol the nightly archive covers: configured, the selector study's, recently traded, then `extra`."""
    from src import chain_archive

    cfg = _chain_archive_settings()
    configured = list(cfg.get("symbols") or [])
    if _selector_study_enabled():
        # The paper selector study needs its agreed symbols archived every session
        # (docs/PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md).
        from src.selector_study.db import AGREED_SYMBOLS
        configured += [s for s in AGREED_SYMBOLS if s not in configured]
    symbols = chain_archive.archive_universe(
        configured, ledger, lookback_days=int(cfg.get("ledger_lookback_days", 30) or 0))
    return symbols + [s for s in extra if s not in symbols]


def _run_chain_archive(*, today=None, db_path=None, can_continue=None, symbols=None, **source):
    """Snapshot today's option chains (free CBOE) per config → data_archive.

    `symbols` and `source` (quote fetcher, earnings dates) let the cloud recorder run these same rules elsewhere.
    """
    from src import chain_archive

    cfg = _chain_archive_settings()
    if not cfg.get("enabled", False):
        return 0
    if symbols is None:
        symbols = chain_archive_symbols()
    if not symbols:
        return 0
    stats: dict = {}
    capture = dict(source)
    if today is not None:
        capture["today"] = today
    if db_path is not None:
        capture["db_path"] = db_path
    if can_continue is not None:
        capture["can_continue"] = can_continue
    rows = chain_archive.archive_symbols(
        symbols,
        max_dte=int(cfg.get("max_dte", 120)),
        moneyness_band=float(cfg.get("moneyness_band", 0.15)),
        min_open_interest=float(cfg.get("min_open_interest", 1)),
        stats=stats, **capture)
    stats["rows"] = rows
    stats["complete"] = chain_archive.archive_complete(stats)
    return stats


def _selector_study_enabled(config_path: str = "config.json") -> bool:
    import json as _json
    try:
        with open(config_path) as f:
            return bool((_json.load(f).get("selector_study") or {}).get("enabled", False))
    except (OSError, ValueError):
        return False


def run_startup_maintenance(db_path: str = "paper_trades.db",
                            phase1_start: Optional[str] = None,
                            state_path: str = DEFAULT_STATE_PATH,
                            now: Optional[datetime] = None,
                            runner: Optional[Callable] = None,
                            background: bool = False,
                            spawn_fn: Optional[Callable] = None,
                            checkpoint_fn: Optional[Callable] = None,
                            track_record_fn: Optional[Callable] = None,
                            chain_archive_fn: Optional[Callable] = None,
                            estimates_archive_fn: Optional[Callable] = None,
                            morning_fn: Optional[Callable] = None,
                            walk_forward_fn: Optional[Callable] = None,
                            watch_fn: Optional[Callable] = None,
                            now_fn: Optional[Callable[[], datetime]] = None,
                            online_fn: Optional[Callable[[], bool]] = None,
                            progress: Optional[Callable[[str], None]] = None,
                            discovery_prices_fn: Optional[Callable] = None,
                            lens_snapshot_fn: Optional[Callable] = None,
                            selector_study_fn: Optional[Callable] = None) -> dict:
    """Run due maintenance jobs, crash-isolated. Returns {'cohort': line, 'ran': [...]}.
    Never raises.

    `progress`, when given, is called with a short human label just before
    each job that actually runs. Interactive startup feeds it to a spinner:
    on a weekday afternoon the archive and marking jobs can hold the screen
    for minutes, and a silent wait there reads as a frozen program.

    `online_fn` (the scheduled entry passes `network_up`) is asked before each
    network job. When it says offline, that job is skipped UNSTAMPED, so a
    later invocation today retries it, instead of running, failing every
    fetch, and losing the day. Default: always online (tests, interactive).

    Note: exit-rule enforcement is NOT run here. The interactive screener startup
    already enforces exits synchronously via ``PaperManager.update_positions()``;
    duplicating it would mean a second ~60s market scan on every boot.
    """
    # Recursion guard: inside an auto-log child, do nothing — the parent owns
    # maintenance. Without this, in-window startups spawn scans forever.
    if os.environ.get(CHILD_ENV_MARKER):
        return {"cohort": "", "ran": []}

    # An explicit `now` means a caller (a test) pinned the clock for the whole
    # run and expects it to stay pinned; only a real (unset) invocation should
    # fall back to sampling the live clock again later. Otherwise every test
    # that fixes `now` without also thinking about `now_fn` would silently
    # pick up the real wall clock in step 4 below.
    _explicit_now = now is not None
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")
    if now_fn is None:
        now_fn = (lambda: now) if _explicit_now else datetime.now
    runner = runner or _default_runner
    online_fn = online_fn or (lambda: True)
    state = load_state(state_path)
    _RUNNING.update(path=state_path, state=state)
    ran = []
    _offline_noted = []

    def _step(label: str) -> None:
        if progress is None:
            return
        try:
            progress(label)
        except Exception:
            pass

    def _online() -> bool:
        try:
            up = bool(online_fn())
        except Exception:
            up = True
        if not up and not _offline_noted:
            _offline_noted.append(True)
            ran.append("offline:network-jobs-deferred")
        return up

    # 1. Auto-log every working strategy not yet logged today (weekdays, RTH).
    #    One launch logs long calls, spreads, short puts, and iron condors —
    #    the ds feeder carries the cohort DTE floor so its Long Calls are
    #    gate-eligible (without it, 7-29 DTE picks land paper_only=1 and the
    #    forward cohort never fills — observed 2026-06-11 at n=3 after 2 weeks).
    #    Interactive startup (background=True) spawns the catch-up detached so it
    #    never blocks on 1-4 full scans; headless/inline runs them via runner.
    try:
        windows = due_autolog_windows(state, now.isoweekday(),
                                      now.hour * 100 + now.minute, today)
        if windows and background:
            try:
                (spawn_fn or _spawn_catchup_detached)()
                ran.append(f"auto-log:queued({len(windows)})")
            except Exception:
                pass
        else:
            for win in windows:
                # Re-check before each window: one scan can take hours when
                # the Mac sleeps through it, and a scan begun after the close
                # (2026-11-18 -ics at 17:52) prices 0/0 after-hours quotes.
                if not _explicit_now:
                    _c = now_fn()
                    if not (AUTOLOG_RTH_BAND[0] <= _c.hour * 100 + _c.minute
                            <= AUTOLOG_RTH_BAND[1]):
                        break
                if not _online():
                    break
                try:
                    rc = runner(_autolog_cmd(win))
                except Exception:
                    continue
                if rc == 0:
                    state.setdefault("last_autolog", {})[win[0]] = today
                    ran.append(f"auto-log:{win[0]}")
    except Exception:
        pass

    # 2. Weekly checkpoint (>=7 days) — read-only gate refresh.
    try:
        if phase1_start and due_checkpoint(state, today):
            _step("Refreshing the weekly gate checkpoint…")
            fn = checkpoint_fn or _run_checkpoint
            fn(db_path=db_path, phase1_start=phase1_start)
            state["last_checkpoint"] = today
            ran.append("checkpoint")
    except Exception:
        pass

    # 3. Weekly public track-record refresh (>=7 days), read-only over the db.
    try:
        if due_track_record(state, today):
            _step("Refreshing the track record…")
            fn = track_record_fn or _run_track_record
            fn(db_path=db_path)
            state["last_track_record"] = today
            ran.append("track_record")
    except Exception:
        pass

    # 4. Daily chain archive (weekday afternoons, once/day) — free CBOE
    #    snapshots that compound into a real backtest dataset. Re-sample the
    #    clock here rather than reusing the entry-time `now`: step 1's autolog
    #    loop blocks for the full duration of 1-4 scans (hours, when slow),
    #    and launchd won't fire a fresh invocation while this one is still
    #    running — so an entry-time snapshot taken before 14:00 would keep
    #    this job "not yet due" even after real wall-clock time has passed
    #    14:00, silently skipping the whole day (observed 2026-09-11, 09-14).
    try:
        from src import chain_archive as _ca
        _cur = now_fn()
        # The dedup key must move with the same clock as the gate: entry-time
        # `today` paired with a re-sampled weekday/hhmm let a block crossing
        # midnight record the archive under the day it started rather than
        # the day it (and the gate) actually ran, re-firing every subsequent
        # afternoon check for a day already covered.
        _cur_today = _cur.strftime("%Y-%m-%d")
        if _ca.due_chain_archive(state, _cur_today, _cur.isoweekday(),
                                 _cur.hour * 100 + _cur.minute) and _online():
            _step("Archiving today's option chains (once a day, can take a few minutes)…")
            fn = chain_archive_fn or _run_chain_archive
            res = fn()
            # Stamp the day only when the run covered the universe. The
            # archiver isolates per-symbol failures; stamping on zero rows lost
            # 2026-10-09, and stamping on ANY rows lost 2026-11-18 (1 of 22
            # symbols archived offline, then marked done). Left unstamped, the
            # next invocation archives only the missing symbols (idempotent
            # per symbol/day). A bare int (rows) is still accepted from
            # injected test doubles and keeps the old any-rows rule.
            if isinstance(res, dict):
                n = int(res.get("rows") or 0)
                if res.get("complete"):
                    state["last_chain_archive"] = _cur_today
                    ran.append(f"chain-archive:{n}rows")
                elif n or res.get("failed"):
                    ran.append(f"chain-archive:partial({len(res.get('failed') or [])}"
                               f"/{res.get('symbols')} symbols failed, will retry)")
            elif res:
                state["last_chain_archive"] = _cur_today
                ran.append(f"chain-archive:{res}rows")
    except Exception:
        pass

    # 4a-i. Paper selector study (docs/PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md).
    #     Local files only, after today's archive is complete. Capture is idempotent
    #     and retries missing symbols, so an unstamped day is simply redone later.
    try:
        _cur_today = now_fn().strftime("%Y-%m-%d")
        if (_selector_study_enabled() and state.get("last_chain_archive") == _cur_today
                and state.get("last_selector_study") != _cur_today):
            _step("Recording the paper selector study…")
            if selector_study_fn is not None:
                res = selector_study_fn(session=_cur_today) or {}
            else:
                from src.selector_study import workflow as _sw
                from src.tui.options_engine import _load_earnings_map
                res = _sw.run(sessions=[_cur_today], today=_cur_today, earnings=_load_earnings_map())
            cap = (res.get("captures") or [{}])[0]
            if cap.get("run_status") == "complete":
                state["last_selector_study"] = _cur_today
                ran.append(f"selector-study:{cap.get('pairs_new', 0)}pairs")
            else:
                ran.append("selector-study:partial(will retry)")
    except Exception as exc:
        ran.append(f"selector-study:failed({type(exc).__name__}; will retry)")

    # 4a-ii. Daily analyst-estimate snapshot, after the close. No free source
    #     serves revision history, so a day skipped is a day lost. Stamped only
    #     when the run did not stop on a dead feed.
    try:
        from src import estimates_archive as _ea
        _cur = now_fn()
        _cur_today = _cur.strftime("%Y-%m-%d")
        if _ea.due_estimates_archive(state, _cur_today,
                                     _cur.hour * 100 + _cur.minute) and _online():
            _step("Snapshotting analyst estimates (once a day)…")
            fn = estimates_archive_fn or (
                lambda: _ea.archive_symbols(_ea.universe(), today=_cur_today))
            counts = fn() or {}
            if counts.get("complete", True):
                state["last_estimates_archive"] = _cur_today
            ran.append(f"estimates-archive:{counts.get('with_estimates', 0)}"
                       f"/{counts.get('symbols', 0)}"
                       + ("" if counts.get("complete", True) else "(aborted)"))
    except Exception:
        pass

    # After-close research prices share the existing equity archive. Incomplete
    # symbols remain retryable; collection never evaluates a predictive idea.
    try:
        from src.discovery_research import collection as _dc
        _cur = now_fn()
        if _dc.due(state, _cur) and _online():
            _step("Updating research price history and coverage…")
            counts = (discovery_prices_fn or _dc.collect)() or {}
            if counts.get("complete"):
                from zoneinfo import ZoneInfo
                et = ZoneInfo("America/New_York")
                local = _cur.replace(tzinfo=et) if _cur.tzinfo is None else _cur.astimezone(et)
                state["last_discovery_prices"] = local.date().isoformat()
            ran.append("discovery-prices:" + ("complete" if counts.get("complete") else "incomplete(will retry)"))
    except Exception as exc:
        ran.append(f"discovery-prices:failed({type(exc).__name__}; will retry)")

    # 4a-iv. Discover lens forward record (docs/PREREG_DISCOVER_LENS_FORWARD_20261125.md).
    #     Local archives only — no network. After the price refresh above, so
    #     the lists reflect today's bars; each row is keyed on its own data date.
    try:
        from src.topdown import forward_log as _lf
        _cur = now_fn()
        from zoneinfo import ZoneInfo

        et = ZoneInfo("America/New_York")
        local = _cur.replace(tzinfo=et) if _cur.tzinfo is None else _cur.astimezone(et)
        session = local.date().isoformat()
        if _lf.due(state, session, local.hour * 100 + local.minute):
            _step("Recording the Discover idea lists after equity data settles…")
            counts = (lens_snapshot_fn or _lf.run_snapshot)(
                record_date=session, expected_session=session,
            ) or {}
            if counts.get("complete", True):
                state["last_lens_snapshot"] = session
                ran.append(f"lens-snapshot:{counts.get('rows_new', 0)}new/{counts.get('rows_seen', 0)}")
            else:
                ran.append(f"lens-snapshot:incomplete({counts.get('reason', 'unknown')}; will retry)")
    except Exception as exc:
        ran.append(f"lens-snapshot:failed({type(exc).__name__}; will retry)")

    # 4b. Forward marks for recorded candidates — gives the REFUSED population
    #     outcomes, which is the only way the ranker can ever be validated: the
    #     ledger holds only what was taken. Research data, so it must never be
    #     able to disturb the live book.
    try:
        from src import candidate_marks as _cm
        if _cm.due_candidate_marks(state, today) and _online():
            _step("Marking recorded candidates to market (once a day, can take a few minutes)…")
            counts = _cm.mark_candidates()
            # Stamped only when the run priced (nearly) every pair. A rate-
            # limited run left unstamped is finished by the next invocation
            # today; stamping it lost ~3,700 marks on 2026-10-14 that a run an
            # hour later priced without a single failure.
            if counts.get("complete", True):
                state["last_candidate_marks"] = today
            if counts.get("marked"):
                ran.append(f"candidate-marks:{counts['marked']}")
            if counts.get("complete") is False:
                ran.append(f"candidate-marks:partial({counts.get('failed_pairs')}"
                           f"/{counts.get('pairs')} pairs failed, will retry)")
    except Exception:
        pass

    # 4b-ii. Quotes for the operator's own long-option picks, to the end of
    #     their three-session window. The candidate marker above stops quoting
    #     a contract once its simulated exit fires; the own-picks scorecard
    #     needs the quote on session k whether or not anything exited.
    try:
        from src import own_picks as _op
        if state.get("last_pick_marks") != today:
            _step("Quoting your own picks…")
            n = _op.record_pick_marks(ledger_path=db_path)
            state["last_pick_marks"] = today
            if n:
                ran.append(f"pick-marks:{n}")
    except Exception:
        pass

    # 4c. Bull Put cohort watch. This ALSO runs at the end of `run_catchup`,
    #     and both call sites share the `last_bull_put_watch` key so the report
    #     is written once a day whichever path fires first.
    #
    #     It lived ONLY in run_catchup until 2026-08-19, and run_catchup is
    #     reachable only via `--catchup` — "fired by an interactive launch".
    #     The LaunchAgent plist runs `python -m src.maintenance` with no
    #     arguments, which lands in run_headless and never touched it. So the
    #     watch produced one entry on 2026-08-18 from a manual launch and then
    #     went silent permanently, with a bare `except Exception: pass` making
    #     sure nothing ever said so.
    #
    #     Found by comparing log mtimes, not by an exit status: maintenance.log
    #     and launchagent.log were current while bull_put_watch.log was a day
    #     stale. The scheduler was alive throughout — this was never a dead
    #     LaunchAgent, it was a job that had not been connected to the timer.
    try:
        if due_bull_put_watch(state, today):
            _step("Updating the Bull Put cohort watch…")
            if (watch_fn or _run_bull_put_watch)(db_path) is not None:
                state["last_bull_put_watch"] = today
                ran.append("bull-put-watch")
    except Exception:
        pass

    # 5. Morning briefing (business days, once/day) — HTML/JSON pair under
    #    reports/briefings/ so a fresh page is waiting every morning. Headless
    #    heartbeat only: interactive startup (background=True) must never block
    #    on ~30s of fetches — the INTEL menu covers on-demand builds there.
    #    Goes through `runner` so stubbed-runner tests never spawn a real build.
    try:
        if (not background and due_morning_briefing(state, today, now.isoweekday())
                and _online()):
            rc = morning_fn() if morning_fn else runner(_MORNING_CMD)
            if rc == 0:
                state["last_morning_briefing"] = today
                ran.append("morning-briefing")
    except Exception:
        pass

    # 6. Monthly walk-forward OOS re-validation (>=30 days), read-only over the
    #    db. Refreshes reports/walk_forward_<strategy>_<date>.json, the artifact
    #    the evidence banner reads its 'as of' date and staleness flag from —
    #    without this it goes stale forever once nobody remembers to re-run it
    #    by hand.
    try:
        if due_walk_forward(state, today):
            _step("Re-running the monthly walk-forward check…")
            fn = walk_forward_fn or _run_walk_forward
            wf_summary = fn(db_path=db_path)
            state["last_walk_forward"] = today
            # A refusal (too few folds survived purging, src/walk_forward.py)
            # is a completed run that measured nothing — it must land in
            # `ran` like any other finished job, not be swallowed by the
            # `except Exception` below as if the job itself had broken.
            if isinstance(wf_summary, dict) and wf_summary.get("refused"):
                ran.append("walk-forward:refused")
            else:
                ran.append("walk-forward")
    except Exception:
        pass

    try:
        save_state(state_path, state)
    except Exception:
        pass
    _RUNNING.clear()

    # 4. Cohort progress (always; failure-safe).
    try:
        cohort = cohort_progress_line(db_path, phase1_start, today=today) if phase1_start else ""
    except Exception:
        cohort = ""
    return {"cohort": cohort, "ran": ran}


# ── Headless entry point (LaunchAgent / manual) ──────────────────────────────

def run_headless(db_path: str = "paper_trades.db",
                 config_path: str = "config.json",
                 state_path: str = DEFAULT_STATE_PATH,
                 now: Optional[datetime] = None,
                 runner: Optional[Callable] = None,
                 enforce_exits_fn: Optional[Callable] = None,
                 checkpoint_fn: Optional[Callable] = None,
                 track_record_fn: Optional[Callable] = None,
                 chain_archive_fn: Optional[Callable] = None,
                 morning_fn: Optional[Callable] = None,
                 walk_forward_fn: Optional[Callable] = None,
                 watch_fn: Optional[Callable] = None,
                 online_fn: Optional[Callable[[], bool]] = None,
                 exits_rth_only: bool = False) -> dict:
    """Run startup maintenance without the interactive screener.

    The LaunchAgent entry: reads phase1_start from config.json itself,
    enforces exit rules directly, then delegates to ``run_startup_maintenance``
    (which is already crash-isolated per job), and never raises — a scheduler
    must not crashloop on a bad day.

    Exit-enforcement runs HERE, directly, on every invocation. It used to be
    only transitive (the auto-log subprocess runs the screener, whose startup
    enforces exits), which meant trades hitting a stop/take-profit/time-exit on
    a day with no open auto-log window never closed until the user next opened
    the screener by hand. ``update_positions`` is idempotent, so the redundant
    pass on auto-log days is harmless.
    """
    try:
        with open(repo_path(config_path)) as f:
            phase1_start = (json.load(f).get("auto_log") or {}).get("phase1_start_date")
    except (OSError, ValueError):
        phase1_start = None

    # Enforce exits first so a later failure in auto-log/checkpoint can't keep
    # a stopped-out position open. Crash-isolated: a yfinance hiccup must not
    # abort the rest of maintenance.
    #
    # Scheduled runs only enforce inside market hours (`exits_rth_only`, set by
    # main): a run that fires after the close (the evening retry slots, or
    # launchd catching up on wake at night) would mark positions on after-hours
    # quotes, where yfinance serves 0/0 bid-ask. The next in-hours run, or the
    # 14:07 enforce-exits job, closes anything due.
    _skip_exits = False
    if exits_rth_only and now is None:
        _c = datetime.now()
        _skip_exits = (_c.isoweekday() > 5 or
                       not (EXITS_RTH_BAND[0] <= _c.hour * 100 + _c.minute
                            <= EXITS_RTH_BAND[1]))
    try:
        if not _skip_exits:
            (enforce_exits_fn or _default_enforce_exits)(db_path=db_path,
                                                         config_path=config_path)
    except Exception:
        pass

    # Paper decisions in the journal close themselves at their stop or time limit, from finished daily bars.
    try:
        if db_path == "paper_trades.db":
            from src.decision_hub.paper_exits import close_due
            for hit in close_due():
                print(f"paper exit: {hit['symbol']} closed on its {hit['reason']} rule ({hit['date']})")
    except Exception as exc:
        print(f"paper exits skipped: {exc}")

    try:
        return run_startup_maintenance(
            db_path=db_path, phase1_start=phase1_start, state_path=state_path,
            now=now, runner=runner, checkpoint_fn=checkpoint_fn,
            track_record_fn=track_record_fn, chain_archive_fn=chain_archive_fn,
            morning_fn=morning_fn, walk_forward_fn=walk_forward_fn,
            watch_fn=watch_fn, online_fn=online_fn)
    except Exception:
        return {"cohort": "", "ran": []}


def main() -> None:
    import sys
    if "--health" in sys.argv[1:]:
        # On-demand staleness report — no scan, no network.
        from src.maintenance_health import (compute_health, health_lines, health_banner,
                                            launchd_silence_days, overall_severity,
                                            read_launchd_status)
        rep = compute_health(load_state(DEFAULT_STATE_PATH), datetime.now())
        _lines = list(health_lines(rep))
        # The candidate recorder is failure-SAFE, so it cannot announce its own
        # silence by crashing. Zero rows here is the only way a scan path that
        # stopped recording becomes visible.
        from src.candidate_record import health_lines as _candidate_health
        _lines += _candidate_health()
        from src.candidate_marks import health_lines as _marks_health
        _lines += _marks_health()
        # The jobs line above only dates the newest snapshot; a day lost in
        # the middle shows here or nowhere.
        from src.chain_archive import health_lines as _archive_health
        _lines += _archive_health()
        # Has the entered mix actually tracked the allocation's target
        # weights? `admits` gates each candidate independently, so nothing
        # enforces the target over any stretch of real entries — a
        # downstream defect drifted the mix for two weeks before anyone
        # noticed. This is the automated version of that manual check.
        from src.strategy_allocation import drift_health_lines as _drift_health
        _lines += _drift_health()
        from src.maintenance_health import disk_health_lines, stuck_job_lines
        _lines += disk_health_lines(repo_path("."))
        _lines += stuck_job_lines(repo=repo_path("."))
        # The header's "worst" covers the scheduled jobs only; say so, and
        # close with the worst across every section printed above.
        _lines[0] = _lines[0].replace("(worst: ", "(jobs worst: ")
        print("\n".join(_lines))
        print(f"  OVERALL: {overall_severity(_lines)}")

        banner = health_banner(rep, launchd_jobs=read_launchd_status(),
                               silence_days=launchd_silence_days())
        if banner:
            print("\n" + banner)
        return
    if "--catchup" in sys.argv[1:]:
        # Detached multi-window auto-log fired by an interactive launch.
        _hold_awake()
        summary = run_catchup()
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # Distinguish "refused, another catch-up holds the lock" from "nothing
        # due" — both leave ran empty, and reading a refusal as a completed
        # no-op is how a silently-empty cohort goes unnoticed.
        ran = ", ".join(summary.get("ran") or []) or (
            "skipped — another catch-up is already running"
            if summary.get("skipped") else "nothing due")
        print(f"[{stamp}] catch-up auto-log: {ran}")
        return
    # The scheduled entry: stay awake until done, and defer network jobs
    # rather than burn the day when the Mac woke without a network.
    _hold_awake()
    with RunWatchdog(_save_running_state):
        summary = run_headless(online_fn=network_up, exits_rth_only=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ran = ", ".join(summary.get("ran") or []) or "nothing due"
    print(f"[{stamp}] maintenance: {ran}")
    if summary.get("cohort"):
        print(f"  {summary['cohort']}")


if __name__ == "__main__":
    main()
