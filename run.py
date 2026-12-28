#!/usr/bin/env python3
"""Launcher that auto-activates the venv before running the screener.

Usage (Mac/Linux):  python3 run.py [OPTIONS]
Usage (Windows):    python  run.py [OPTIONS]

Shortcut flags (expanded before forwarding):
  --default-scoring   Discovery scan + baseline weights + auto-log top 5 + unattended.
                      Equivalent to:
                        --mode discover --weights baseline --auto-log --log-top 5 --auto
                      Aliases: --default_scoring, -ds

  --spreads-scoring   Credit-spread scan + baseline + auto-log top 5 + unattended.
                      Aliases: --spreads_scoring, -sps
  --iron-scoring      Iron-condor scan + baseline + auto-log top 5 + unattended.
                      Aliases: --iron_scoring, -ics
  --sell-scoring      Short-premium (single-leg) scan + baseline + auto-log top 5 + unattended.
                      Aliases: --sell_scoring, -ss

  --5, --10, --N      Shorthand for --log-top N. Can be combined with any *-scoring
                      shortcut (the later value wins, so `--spreads-scoring --10` logs top 10).

  --logging-help, -lh  Print calibration guidance (what/when to log) and exit.
"""
import os
import re
import sys
import subprocess

# CPython only line-buffers stdout/stderr when it detects a tty at interpreter
# startup; some terminal/pty setups (observed: iTerm2 launching this script
# with an already-activated venv, so no subprocess re-launch below occurs)
# don't trip that detection, leaving output fully block-buffered. The
# interactive screener then looks completely hung — it's actually running
# fine, just invisible until an ~8KB buffer fills or the process exits.
# Force line buffering unconditionally so prompts and progress always show
# immediately, regardless of how this process ends up connected to a tty.
sys.stdout.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")
sys.stderr.reconfigure(line_buffering=True, encoding="utf-8", errors="replace")

_project_root = os.path.dirname(os.path.abspath(__file__))

# ── Logging-help doc (shown by --logging-help / -lh) ──────────────────────
_LOGGING_HELP = """\
Calibration logging guide                 (see docs/LOGGING_PLAN.md for full plan)
=========================

Goal: build a diverse paper-trade ledger so the weight optimizer and IC
analysis have signal across strategies, tickers, and score ranges — not
just "top-1 short premium on ORCL every day."

Auto-log defaults active (config.json)
--------------------------------------
  auto_log_skip_long_puts: true   — Long Puts (PF 0.69 in the ledger)
                                    are silently filtered from --auto-log.
                                    Auto-log line shows "filtered N Long Put(s)".
                                    Flip to false in config.json to re-enable.

Shortcut commands
-----------------
  python3 run.py --default-scoring   (alias -ds)
      Discovery scan, baseline weights, auto-log top 5. The workhorse.
      With auto_log_skip_long_puts on, this logs Long Calls only.

  python3 run.py --spreads-scoring   (alias -sps)
      Credit-spread scan. Bull Put + Bear Call. Currently the gating
      sample for spread calibration (need 30+ closed; currently 16).

  python3 run.py --iron-scoring      (alias -ics)
      Iron-condor scan. ICs are 49 DTE on opening so first closes don't
      arrive until ~mid-May. Use small batches (--5) to avoid stacking.

  python3 run.py --sell-scoring      (alias -ss)
      Short-premium single-leg scan. NAKED risk — only run when stress
      test is healthy (currently it's not; see #4 below).

  Any of the above accepts --5 / --10 / --N to override top-N.
      e.g.  python3 run.py --default-scoring --10

When to use what
----------------
1. ROTATE MODES DAILY, scan during market hours (10:00-15:30 ET).
   Outside RTH, yfinance returns 0/0 bid-ask and every contract fails
   the liquidity filter. Recommended rotation:
     Mon  -ds --10    (discover, long calls)
     Tue  -sps --10   (spreads — biggest calibration gap)
     Wed  -ics --5    (small IC batch — concentration concern)
     Thu  -ds --10    (more long calls, rotate ticker base)
     Fri  rest, OR -sps --5 if no naked exposure left

2. ONE POSITION PER TICKER PER SCAN — auto-enforced. Per-symbol dedup
   keeps the highest-scored leg only. ORCL+MU concentrated 85% of a
   $15k loss historically; this guard prevents the repeat.

3. LOG ACROSS THE SCORE DISTRIBUTION every 1-2 weeks: -ds --20 and
   manually pick rank 5/10/15/20. Without score variance in the x-axis,
   IC is mathematically flat regardless of strategy quality.

4. CHECK STRESS BEFORE ADDING NAKED RISK.
   Run `python3 -m src.check_pnl` first. If the -20%/-10% IV scenario
   loss exceeds book size, skip --sell-scoring and use defined-risk
   modes (-sps, -ics) only. Concentrated SPY/QQQ/IWM ICs amplify this
   stress — break correlations before adding more.

5. DON'T RE-RUN THE SAME SCAN TWICE IN A DAY. The ledger ends up with
   near-duplicate rows and the IC gets biased by a single day's regime.

6. DON'T --apply WEIGHTS until you cross ALL of:
     - 200+ closed trades
     - 30+ closed PER strategy you'll actually use
     - shrinkage ≥ 0.80 in --calibrate output
     - zero anomaly warnings in logs/calibration_*.warnings
   Preview anytime with `python3 -m src.backtester --calibrate` (read-only).

Daily/weekly automation (install via `crontab -e`)
--------------------------------------------------
  scripts/enforce_exits.sh        — closes anything past TP/stop/time-exit
  scripts/calibrate_snapshot.sh   — appends per-component IC drift to
                                    logs/calibration_history.tsv

Quick reference
---------------
  Healthy book, calibrating?     rotate modes, top 5-10 default
  Stress >> book?                 -sps or -ics only; never -ss
  IC looks flat/inverted?         sample deeper (--20), check warnings
  Where am I in the plan?         see docs/LOGGING_PLAN.md
  Want the full screener help?    python3 run.py --help
"""

# ── Shortcut-flag expansion ────────────────────────────────────────────────
# Each shortcut expands to a full arg list forwarded to the screener.
_SCORING_BASE = ["--weights", "baseline", "--auto-log", "--log-top", "5", "--auto"]
_SHORTCUT_EXPANSIONS: dict = {
    # discovery (existing)
    "--default-scoring":  ["--mode", "discover"] + _SCORING_BASE,
    "--default_scoring":  ["--mode", "discover"] + _SCORING_BASE,
    "-ds":                ["--mode", "discover"] + _SCORING_BASE,
    # credit spreads
    "--spreads-scoring":  ["--mode", "spreads"] + _SCORING_BASE,
    "--spreads_scoring":  ["--mode", "spreads"] + _SCORING_BASE,
    "-sps":               ["--mode", "spreads"] + _SCORING_BASE,
    # iron condors
    "--iron-scoring":     ["--mode", "iron"] + _SCORING_BASE,
    "--iron_scoring":     ["--mode", "iron"] + _SCORING_BASE,
    "-ics":               ["--mode", "iron"] + _SCORING_BASE,
    # short premium (single-leg)
    "--sell-scoring":     ["--mode", "sell"] + _SCORING_BASE,
    "--sell_scoring":     ["--mode", "sell"] + _SCORING_BASE,
    "-ss":                ["--mode", "sell"] + _SCORING_BASE,
}
_LOGGING_HELP_ALIASES = {"--logging-help", "--logging_help", "-lh"}
# --5 / --10 / --25 / etc. → --log-top N
_TOPN_PATTERN = re.compile(r"^--(\d+)$")

# Intercept --logging-help before venv checks / forwarding.
for _arg in sys.argv[1:]:
    if _arg in _LOGGING_HELP_ALIASES:
        sys.stdout.write(_LOGGING_HELP)
        sys.exit(0)

_argv = []
for _arg in sys.argv[1:]:
    if _arg in _SHORTCUT_EXPANSIONS:
        _argv.extend(_SHORTCUT_EXPANSIONS[_arg])
        continue
    _m = _TOPN_PATTERN.match(_arg)
    if _m:
        _argv.extend(["--log-top", _m.group(1)])
        continue
    _argv.append(_arg)

# Locate venv Python: .venv before venv, like src/__main__.py, and Windows before Unix. An old venv/ beside the current
# .venv/ used to win here, so the startup catch-up scan ran on another Python than the app that started it.
_VENV_DIR, _venv_python = next(
    ((folder, path) for folder in (".venv", "venv") for path in (
        os.path.join(_project_root, folder, "Scripts", "python.exe"), os.path.join(_project_root, folder, "bin", "python"))
     if os.path.isfile(path)),
    ("venv", os.path.join(_project_root, "venv", "bin", "python")))

# ── macOS venv-poisoning guard ────────────────────────────────────────────
# If the venv was created by a sandboxed shell (e.g. a coding-assistant CLI
# running under App Sandbox), every site-packages file inherits the kernel-set
# `com.apple.provenance` xattr AND the launching process lacks the entitlement
# macOS needs to approve those reads cheaply. The result: a ~1.5s Gatekeeper
# check per file on import, so `import pandas` hangs for minutes with zero
# output. The xattr cannot be removed (kernel-protected) — the only fix is
# to recreate the venv from a shell with proper entitlements (Terminal.app /
# iTerm / Ghostty). Note: presence of the xattr alone is NOT a failure —
# what matters is whether imports actually run fast. So we only abort if a
# real timed probe confirms the hang; a healthy venv sails through.
_STAMP_PATH = os.path.join(_project_root, _VENV_DIR, ".provenance_probe_ok")
# Strictness knobs:
#   _PROBE_BUDGET_S — if the bundled imports take longer than this, treat the venv as
#                     poisoned. Healthy native venv imports pandas+numpy+yfinance
#                     in ~1-3s; a provenance-poisoned venv takes 15-60s+. Anything
#                     above 6s is already a poor user experience.
#   _PROBE_TIMEOUT_S — hard ceiling. Beyond this we abort the subprocess.
# Windows module loading is naturally slower (antivirus, NTFS) — allow more headroom.
_PROBE_BUDGET_S = 15.0 if sys.platform == "win32" else 6.0
_PROBE_TIMEOUT_S = 30.0 if sys.platform == "win32" else 15.0

_FALLBACK_VENV = os.path.expanduser("~/.venvs/options/bin/python")
# Both probe verdicts are cached. Freshness is anchored on pyvenv.cfg (rewritten
# only when the venv is (re)created), NOT the venv directory mtime — writing a
# stamp into venv/ bumps the directory's mtime past the stamp, which silently
# self-invalidated the cache and forced the slow 15s probe on every launch.
_STAMP_BAD = os.path.join(_project_root, _VENV_DIR, ".provenance_probe_bad")
_PYVENV_CFG = os.path.join(_project_root, _VENV_DIR, "pyvenv.cfg")

def _venv_problem(python_path: str):
    """A venv whose base Python is gone, or None. A cached "ok" survives a moved folder, so this is never cached."""
    sys.path.insert(0, _project_root)
    try:
        from pathlib import Path

        from src.install_check import venv_problem
        return venv_problem(Path(python_path))
    except ImportError:
        return None
    finally:
        sys.path.remove(_project_root)


def _probe_imports(python_path: str) -> tuple[str, float]:
    """Probe how the given interpreter handles the screener's heaviest imports.

    Returns ("ok"|"error"|"slow"|"timeout", elapsed_seconds).
    """
    import time as _time
    t0 = _time.monotonic()
    try:
        completed = subprocess.run(
            [python_path, "-c", "import pandas, numpy, yfinance"],
            timeout=_PROBE_TIMEOUT_S,
            capture_output=True,
        )
    except subprocess.TimeoutExpired:
        return "timeout", _time.monotonic() - t0
    except OSError:
        return "error", _time.monotonic() - t0
    elapsed = _time.monotonic() - t0
    if completed.returncode != 0:
        return "error", elapsed
    if elapsed > _PROBE_BUDGET_S:
        return "slow", elapsed
    return "ok", elapsed

_checking_said = False


def _say_checking() -> None:
    """One line before an uncached import probe. The probe is a subprocess
    that can run for up to _PROBE_TIMEOUT_S with nothing on screen; on a first
    launch that was a blank terminal for several seconds before the menu."""
    global _checking_said
    if not _checking_said:
        _checking_said = True
        print("Checking the Python environment (a few seconds)…", flush=True)


def _probe_stamp_fresh(path: str) -> bool:
    """A cached probe verdict is fresh if it post-dates the venv's identity file
    (pyvenv.cfg) and this launcher. Anchored on pyvenv.cfg — NOT the venv
    directory mtime, which the stamp-write itself bumps (self-invalidating)."""
    try:
        sm = os.path.getmtime(path)
        anchor = (os.path.getmtime(_PYVENV_CFG) if os.path.exists(_PYVENV_CFG)
                  else os.path.getmtime(os.path.join(_project_root, _VENV_DIR)))
        return sm >= anchor and sm >= os.path.getmtime(__file__)
    except OSError:
        return False


def _venv_status() -> str:
    """Return "ok"|"error"|"slow"|"timeout" for the project venv (cached both ways)."""
    if _venv_problem(_venv_python):
        return "error"
    if sys.platform not in ("darwin", "win32"):
        # Other non-Darwin platforms: skip the cache + slow check, just probe import success.
        _say_checking()
        status, _ = _probe_imports(_venv_python)
        return status
    # macOS: quick sanity check that the venv has a lib tree.
    # Windows uses "Lib" (capital L); skip this check there.
    if sys.platform == "darwin" and not os.path.isdir(os.path.join(_project_root, _VENV_DIR, "lib")):
        return "error"
    if _probe_stamp_fresh(_STAMP_PATH):
        return "ok"
    if _probe_stamp_fresh(_STAMP_BAD):
        try:
            cached = open(_STAMP_BAD).read().strip()
        except OSError:
            cached = ""
        return cached or "slow"
    _say_checking()
    status, _ = _probe_imports(_venv_python)
    try:
        if status == "ok":
            open(_STAMP_PATH, "w").close()
            if os.path.exists(_STAMP_BAD):
                os.remove(_STAMP_BAD)
        else:
            with open(_STAMP_BAD, "w") as fh:
                fh.write(status)
            if os.path.exists(_STAMP_PATH):
                os.remove(_STAMP_PATH)
    except OSError:
        pass
    return status

_FALLBACK_STAMP = os.path.join(_project_root, "logs", ".fallback_venv_probe_ok")


def _fallback_ok(python_path: str) -> bool:
    """Probe an alternative interpreter, caching a pass so it isn't re-paid
    (~2s of blank screen) on every launch. Fresh while the stamp post-dates
    that venv's pyvenv.cfg and this launcher; an interpreter with no
    pyvenv.cfg is never cached."""
    if _venv_problem(python_path):
        return False
    cfg = os.path.join(os.path.dirname(os.path.dirname(python_path)), "pyvenv.cfg")
    import hashlib
    stamp = f"{_FALLBACK_STAMP}.{hashlib.sha1(python_path.encode()).hexdigest()[:8]}"
    try:
        sm = os.path.getmtime(stamp)
        if sm >= os.path.getmtime(cfg) and sm >= os.path.getmtime(__file__):
            return True
    except OSError:
        pass
    _say_checking()
    status, _ = _probe_imports(python_path)
    if status == "ok" and os.path.isfile(cfg):
        try:
            os.makedirs(os.path.dirname(stamp), exist_ok=True)
            open(stamp, "w").close()
        except OSError:
            pass
    return status == "ok"


def _alternative_interpreters() -> list:
    """Interpreters to try when venv/ is unusable, best first: the venv the
    user has already activated, a project-local .venv/, then this machine's
    ~/.venvs/options. Before this, someone who followed the common
    `python -m venv .venv && source .venv/bin/activate` habit got
    "Virtual environment not found" even though their interpreter was fine."""
    out = []
    if sys.prefix != sys.base_prefix:
        out.append(sys.executable)
    for cand in (os.path.join(_project_root, ".venv", "Scripts", "python.exe"),
                 os.path.join(_project_root, ".venv", "bin", "python"),
                 _FALLBACK_VENV):
        if os.path.isfile(cand) and cand not in out:
            out.append(cand)
    return out


def _print_rebuild_instructions():
    print()
    _win = sys.platform == "win32"
    # requirements-lock.txt pins numpy 2.4.3+ which requires Python 3.11+;
    # fall back to the loose requirements.txt on older interpreters.
    _lock = "requirements-lock.txt" if sys.version_info >= (3, 11) else "requirements.txt"
    if _win:
        print("Set up or repair everything at once:")
        print(f"  cd \"{_project_root}\"")
        print(r"  powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1")
        print()
        print("Or by hand (run from PowerShell or CMD — NOT a coding-CLI):")
        print(f"  cd \"{_project_root}\"")
        if os.path.isdir(os.path.join(_project_root, _VENV_DIR)):
            print(f"  rmdir /s /q {_VENV_DIR}")
        print(f"  python -m venv {_VENV_DIR}")
        print(f"  {_VENV_DIR}\\Scripts\\pip install -r {_lock}")
        print()
        print("Verify by re-running: python run.py")
    else:
        print("Fix (run from Terminal.app / iTerm / Ghostty — NOT a coding-CLI):")
        print(f"  cd {_project_root}")
        if os.path.isdir(os.path.join(_project_root, _VENV_DIR)):
            print(f"  rm -rf {_VENV_DIR}")
        print(f"  python3 -m venv {_VENV_DIR}")
        print(f"  {_VENV_DIR}/bin/pip install -r {_lock}")
        print()
        print("Verify by re-running: python3 run.py")

_project_venv_status = _venv_status() if os.path.isfile(_venv_python) else "missing"

# If the project venv is unhealthy in any way, try the auto-logger fallback
# (~/.venvs/options) before giving up. That venv is what cron uses for
# auto_log_*.sh, so it's typically healthy when the project venv isn't.
if _project_venv_status != "ok":
    fb_ok = False
    _fb_python = None
    for _cand in _alternative_interpreters():
        if _fallback_ok(_cand):
            fb_ok, _fb_python = True, _cand
            break
    if fb_ok and _project_venv_status == "missing":
        # No venv/ at all and a working interpreter found: nothing is wrong,
        # so say nothing. (Printing a "rebuild venv/" NOTICE on every launch
        # for a venv that was deliberately never created is just noise.)
        _venv_python = _fb_python
    elif fb_ok:
        reason = {
            "missing": "missing",
            "error":   "broken (imports fail)",
            "slow":    "slow to import (provenance poisoning)",
            "timeout": "timing out on imports",
        }.get(_project_venv_status, _project_venv_status)
        print(f"NOTICE: project venv is {reason} — falling back to {_fb_python}")
        print("        Rebuild venv/ when convenient (see README Setup section).")
        _lock_fb = "requirements-lock.txt" if sys.version_info >= (3, 11) else "requirements.txt"
        if sys.platform == "win32":
            print(f"          cd \"{_project_root}\" && rmdir /s /q venv && python -m venv venv")
            print(f"          venv\\Scripts\\pip install -r {_lock_fb}")
        else:
            print(f"          cd {_project_root} && rm -rf venv && python3 -m venv venv")
            print(f"          venv/bin/pip install -r {_lock_fb}")
        _venv_python = _fb_python
    else:
        if _project_venv_status == "missing":
            print("ERROR: no Python environment with the screener's dependencies was found.")
            print("       Looked for: venv/, .venv/, an activated venv, ~/.venvs/options.")
            print("       First-time setup is three commands:")
        elif _project_venv_status in ("slow", "timeout"):
            if sys.platform == "darwin":
                print("ERROR: venv imports are slow or hanging — macOS provenance poisoning.")
                print()
                print("Cause: this venv was created by a sandboxed shell, so every")
                print("site-packages file carries the kernel-set com.apple.provenance xattr.")
                print("macOS Gatekeeper does a per-file security check on import; with")
                print("~10k files in the venv that adds up to 5-60s+ of pure overhead at")
                print("every startup. The xattr cannot be removed (kernel-protected) — the")
                print("only durable fix is to recreate the venv from a non-sandboxed shell.")
            else:
                print("ERROR: venv imports are slow or hanging — the venv may be broken.")
                print()
                print("Cause: the installed packages may be corrupt or incompatible.")
                print("Recreating the venv is the fastest fix.")
        else:
            print("ERROR: project venv imports fail (broken install).")
            _gone = _venv_problem(_venv_python)
            if _gone:
                print(f"       {_gone}.")
        _print_rebuild_instructions()
        sys.exit(1)

# Load repo `.env` (stdlib-only, non-overriding) so POLYGON_API_KEY / ALPHAVANTAGE_API_KEY /
# DISCORD_WEBHOOK_URL / SEC_EDGAR_CONTACT are inherited whether we exec the venv or run in-process.
try:
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from src.paths import load_project_env as _load_project_env
    _load_project_env()
except Exception:
    pass

# If any equity-side flag was provided, dispatch directly to options_screener
# (preserves cron + every power-user shortcut). With no flags, route through
# src.launcher which shows the [1] STOCKS [2] CRYPTO menu.
_target_module = "src.launcher" if not _argv else "src.options_screener"

# If not already inside the venv, re-launch with the venv interpreter.
# -u: the child is a fresh interpreter that makes its own tty-buffering
# decision at startup — this process's own reconfigure() above doesn't
# carry over a fork/exec boundary, so it needs the same forcing directly.
# Run in-process only when the chosen interpreter IS this one. Keying on "some
# venv is active" ran the screener inside whatever venv happened to be
# activated, including one the probe above had just found broken.
if os.path.abspath(_venv_python) != os.path.abspath(sys.executable):
    _env = os.environ.copy()
    _env.setdefault("PYTHONIOENCODING", "utf-8")
    _env.setdefault("PYTHONUTF8", "1")        # read and write files as UTF-8 whatever the computer's code page
    sys.exit(subprocess.call(
        [_venv_python, "-u", "-m", _target_module] + _argv,
        cwd=_project_root,
        env=_env,
    ))

sys.argv = [sys.argv[0]] + _argv
if _argv:
    from src.options_screener import main
else:
    from src.launcher import main
main()
