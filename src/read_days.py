"""Run each registered final read on its date, keep its output, and post the verdict to Discord.

With no PC on, a read that needs someone to type its command would simply not happen. The always-on server runs
`python -m src.read_days run` each evening; a read whose date has come runs once, its full output is kept in
`data/read_days/`, and the last lines go to Discord. Nothing runs before its date, and each script also refuses to
read early on its own.

The sequential-read studies (`src/interim_reads.py`) make their own final looks in the nightly research job; this
module only announces a decision of theirs that ends a study (a stop or the final read), once.

Studies whose read has no estimator yet are listed by `missing_estimators()` and shown in the daily summary, so the
gap is visible months before the date rather than on it.

    python -m src.read_days run      # the scheduled job
    python -m src.read_days list     # what is due when (no outcomes)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.paths import repo_path

LOG_PATH = "data/read_days.jsonl"
OUT_DIR = "data/read_days"
TIMEOUT_SEC = 2 * 3600                  # per read; the cron job allows 300 minutes in all
DISCORD_TAIL = 1500
SHORT_MARKER = "INSUFFICIENT: only"      # what a read prints when its registered minimum sample was not there
MAX_ATTEMPTS = 3                        # a read that fails this many nights stops and asks for a hand
DONE = ("ran", "no_estimator", "gave_up", "not_needed")


@dataclass(frozen=True)
class ReadDay:
    id: str
    date: dt.date
    doc: str                                   # the registration or rule that fixes the read
    args: Optional[Tuple[str, ...]]            # python arguments; "{cache}" becomes a new empty folder; None = no estimator yet
    note: str = ""
    extends: Optional[dt.date] = None          # runs only if this study's read on that date printed SHORT_MARKER


READS: Tuple[ReadDay, ...] = (
    ReadDay("pead-and-revisions", dt.date(2027, 1, 15), "docs/PREREG_PEAD_AND_REVISIONS_20261124.md",
            ("-m", "scripts.estimate_revisions_test"),
            "Needs 4 non-overlapping estimate snapshots (merge the Mac's archive: docs/SERVER.md)."),
    ReadDay("pead-and-revisions", dt.date(2027, 3, 1), "docs/PREREG_PEAD_AND_REVISIONS_20261124.md",
            ("-m", "scripts.estimate_revisions_test"),
            "Registered extension: runs only if the 2027-01-15 read was short of 4 snapshots.",
            extends=dt.date(2027, 1, 15)),
    ReadDay("bull-put-decision-rule", dt.date(2027, 1, 15), "docs/DECISION_RULE_20261015.md",
            ("-m", "scripts.delta_matched_benchmark", "--cache", "{cache}", "--exit-through", "2027-01-15"),
            "Section 2: binding on Bull Put entries (already blocked)."),
    ReadDay("b1f-bear-call-forward", dt.date(2027, 1, 20), "docs/PREREG_EARNINGS_AND_BEAR_CALL_20261109.md",
            ("-m", "scripts.bear_call_absolute", "--cache", "{cache}", "--forward")),
    ReadDay("e2-earnings-forward", dt.date(2027, 3, 15), "docs/PREREG_EARNINGS_AND_BEAR_CALL_20261109.md",
            ("-m", "scripts.earnings_premium_dolt", "--forward")),
    ReadDay("discover-lens-forward", dt.date(2027, 5, 25), "docs/PREREG_DISCOVER_LENS_FORWARD_20261125.md",
            ("-m", "src.cli.main", "--json", "discover", "--forward")),
    ReadDay("screener-pop-forward", dt.date(2027, 6, 1), "docs/PREREG_SCREENER_POP_FORWARD_20261204.md",
            ("-m", "src.odds.pop_forward", "read")),
    ReadDay("decision-hub-picks-forward", dt.date(2027, 6, 1), "docs/PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md",
            ("-m", "src.decision_hub.pick_log", "--report")),
    ReadDay("crypto-coin-call", dt.date(2027, 6, 1), "docs/PREREG_CRYPTO_BTC_TREND_20261130.md",
            ("-m", "src.crypto_desk.coin_call_forward", "read"), "Descriptive: can only lower a label or a size."),
    ReadDay("chain-borrow-skew-velocity-forward", dt.date(2027, 6, 1), "docs/PREREG_CHAIN_BORROW_AND_SKEW_VELOCITY_20261228.md",
            ("-m", "src.odds.skew_velocity_forward", "read"), "150-symbol chain-derived implied borrow & non-earnings skew velocity."),
    ReadDay("insider-clusters-edgar-landmines", dt.date(2027, 6, 1), "docs/PREREG_INSIDER_CLUSTERS_AND_EDGAR_LANDMINES_20261228.md",
            ("-m", "src.insider.study_read", "read"), "Point-in-time Form 4 opportunistic cluster & EDGAR landmine evaluation."),
)
# crypto-playbooks-forward (one study per playbook) and crypto-liq-map-forward are read by the two-week reads
# (src/interim_reads.py), which make their final look on the read date; their decisions are announced above.

Runner = Callable[[Sequence[str], str], int]
Poster = Callable[[Dict[str, Any]], bool]


def _log_path(path: Optional[str]) -> Path:
    return Path(path or repo_path(LOG_PATH))


def load_log(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = _log_path(path)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _append(row: Dict[str, Any], path: Optional[str]) -> None:
    p = _log_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def _default_runner(args: Sequence[str], out_path: str) -> int:
    """Run `python <args>` from the repository, output to `out_path`."""
    root = repo_path(".")
    env = {**os.environ, "PYTHONPATH": root, "PYTHONUTF8": "1"}
    with open(out_path, "w", encoding="utf-8") as fh:
        try:
            return subprocess.run([sys.executable, *args], cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, timeout=TIMEOUT_SEC).returncode
        except subprocess.TimeoutExpired:
            fh.write(f"\n[read_days] stopped after {TIMEOUT_SEC // 60} minutes\n")
            return 124


def _default_poster(embed: Dict[str, Any]) -> bool:
    from src.notifications import send_discord_embed

    return send_discord_embed(embed)


def _tail(path: str, limit: int = DISCORD_TAIL) -> str:
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    return text if len(text) <= limit else "…" + text[-limit:]


def _embed(title: str, body: str, *, ok: bool) -> Dict[str, Any]:
    return {"title": title[:250], "description": body[:4000], "color": 0x2E7D32 if ok else 0xC62828}


def due(today: dt.date, *, log_path: Optional[str] = None) -> List[ReadDay]:
    done = {(r["id"], r["date"]) for r in load_log(log_path) if r.get("status") in DONE}
    return [r for r in READS if r.date <= today and (r.id, r.date.isoformat()) not in done]


def run(today: Optional[dt.date] = None, *, log_path: Optional[str] = None, out_dir: Optional[str] = None,
        runner: Optional[Runner] = None, poster: Optional[Poster] = None,
        interim_log: Optional[str] = None) -> Dict[str, Any]:
    """Run the reads whose date has come and announce study-ending interim decisions. Returns what happened."""
    today = today or dt.date.today()
    run_fn, post = runner or _default_runner, poster or _default_poster
    folder = Path(out_dir or repo_path(OUT_DIR))
    folder.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    result: Dict[str, Any] = {"ran": [], "failed": [], "no_estimator": [], "announced": []}
    for read in due(today, log_path=log_path):
        if read.args is None:
            post(_embed(f"Read due with no estimator: {read.id}",
                        f"Final read date {read.date.isoformat()} has come, but no estimator is written. {read.note}\n"
                        f"Registration: {read.doc}", ok=False))
            _append({"id": read.id, "date": read.date.isoformat(), "status": "no_estimator", "at": stamp}, log_path)
            result["no_estimator"].append(read.id)
            continue
        if read.extends is not None:
            earlier = [r for r in load_log(log_path) if r.get("id") == read.id
                       and r.get("date") == read.extends.isoformat() and r.get("status") in DONE]
            if not earlier:
                continue                                    # the first read has not finished yet
            if earlier[-1]["status"] == "ran" and not earlier[-1].get("short"):
                _append({"id": read.id, "date": read.date.isoformat(), "status": "not_needed", "at": stamp}, log_path)
                continue
        out = folder / f"{read.id}_{today.isoformat()}.txt"
        cache = folder / f"cache_{read.id}_{dt.datetime.now().strftime('%Y%m%d%H%M%S')}"
        args = [str(cache) if a == "{cache}" else a for a in read.args]
        if "{cache}" in read.args:
            cache.mkdir(parents=True, exist_ok=False)          # a new empty folder: never price from an old cache
        code = run_fn(args, str(out))
        ok = code == 0
        rel = os.path.relpath(out, repo_path("."))
        tries = 1 + sum(r.get("id") == read.id and r.get("status") == "failed" for r in load_log(log_path))
        status = "ran" if ok else ("gave_up" if tries >= MAX_ATTEMPTS else "failed")
        title = {"ran": "Final read", "failed": f"Final read FAILED (try {tries} of {MAX_ATTEMPTS}, again tomorrow)",
                 "gave_up": f"Final read FAILED {tries} times: run it by hand"}[status]
        post(_embed(f"{title}: {read.id} ({read.date.isoformat()})",
                    f"`python {' '.join(args)}` exit {code}. Full output: `{rel}`. Rule: {read.doc}\n```\n"
                    f"{_tail(str(out))}\n```", ok=ok))
        _append({"id": read.id, "date": read.date.isoformat(), "status": status, "at": stamp, "output": rel,
                 "exit": code, "short": ok and SHORT_MARKER in _tail(str(out), limit=10**7)}, log_path)
        result["ran" if ok else "failed"].append(read.id)
    result["announced"] = announce_interim(log_path=log_path, interim_log=interim_log, poster=post)
    return result


def announce_interim(*, log_path: Optional[str] = None, interim_log: Optional[str] = None,
                     poster: Optional[Poster] = None) -> List[str]:
    """Post each sequential-read decision that ends a study, once, with its registered read."""
    from src import interim_reads as ir

    post = poster or _default_poster
    seen = {r["id"] for r in load_log(log_path) if r.get("status") == "announced"}
    out = []
    for entry in ir.load_log(interim_log):
        if entry.get("decision") not in ir.STOPPED:
            continue
        key = f"interim:{entry['study']}:{entry['date']}"
        if key in seen:
            continue
        body = ir.describe(entry) + f"\nRegistration: docs/{entry.get('prereg', '')}\n```\n" + \
            json.dumps(entry.get("result") or {}, indent=1, default=str)[:3000] + "\n```"
        post(_embed(f"Study ended: {entry['study']}", body, ok=entry["decision"] in ("STOP_PASS", "FINAL_PASS")))
        _append({"id": key, "status": "announced", "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                log_path)
        out.append(entry["study"])
    return out


def upcoming(today: dt.date, days: int = 30, *, log_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Reads due within `days` (or overdue and not yet run), soonest first. Dates and names only."""
    pending = {(r.id, r.date) for r in due(dt.date.max, log_path=log_path)}
    return [{"id": r.id, "date": r.date.isoformat(), "days": (r.date - today).days, "estimator": r.args is not None,
             "only_if_short": r.extends.isoformat() if r.extends else None}
            for r in sorted(READS, key=lambda r: (r.date, r.id))
            if (r.id, r.date) in pending and (r.date - today).days <= days]


def missing_estimators() -> List[Dict[str, str]]:
    return [{"id": r.id, "date": r.date.isoformat(), "note": r.note} for r in READS if r.args is None]


def main(argv: Optional[Sequence[str]] = None) -> int:
    from src.paths import load_project_env

    load_project_env()
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["run"]:
        print(json.dumps(run(), indent=1))
        return 0
    today = dt.date.today()
    for r in upcoming(today, days=400):
        flag = "" if r["estimator"] else "  (no estimator yet)"
        if r["only_if_short"]:
            flag += f"  (only if the {r['only_if_short']} read is short)"
        print(f"{r['date']}  {r['id']}  in {r['days']} days{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
