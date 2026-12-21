"""One morning Discord message on the whole system: is everything recording, and what is coming up.

With no PC on, the phone is the only window. The 23:10 dead-man's switch alerts on failed nightly captures; this
covers the rest once a day: every server job (including the ones `src.scheduled_run` does not wrap), the capture
pipeline, each locked study's recorder, the sequential reads' decisions, the paper studies' counts, reads coming up,
estimators still missing, and disk space.

Counts, timestamps and decisions only: no running study's return, interval or statistic is ever computed here.

    python -m src.daily_digest            # print it
    python -m src.daily_digest --send     # post it to DISCORD_WEBHOOK_URL (the scheduled job)
"""
from __future__ import annotations

import datetime as dt
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from src.paths import repo_path

SERVER_LOGS = "logs/server"
CRONTAB = "scripts/server/crontab.txt"
FIELD_MAX = 1024
_STAMP = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})[^\]]*\] (.*)$")
GRACE = dt.timedelta(minutes=30)      # a start this late after its scheduled minute still counts
LOOKBACK_DAYS = 9


# ---- server jobs ------------------------------------------------------------------------------------------------

Schedule = Tuple[Set[int], Set[int], Set[int]]      # minutes, hours, weekdays (Monday = 0)


def _expand(field: str, lo: int, hi: int) -> Set[int]:
    out: Set[int] = set()
    for part in field.split(","):
        step = 1
        if "/" in part:
            part, every = part.split("/", 1)
            step = int(every)
        if part == "*":
            a, b = lo, hi
        elif "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
        else:
            a = b = int(part)
        out.update(range(a, b + 1, step))
    return out


def schedules(crontab: Optional[str] = None) -> Dict[str, List[Schedule]]:
    """The server jobs in the crontab (`$J <name> ...` lines) and when each is meant to start."""
    path = Path(crontab or repo_path(CRONTAB))
    out: Dict[str, List[Schedule]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 7 or line.lstrip().startswith("#") or parts[5] != "$J":
            continue
        minute, hour, _dom, _mon, dow = parts[:5]
        weekdays = {(d - 1) % 7 for d in _expand(dow, 0, 7)}          # cron Sunday is 0 or 7
        out.setdefault(parts[6], []).append((_expand(minute, 0, 59), _expand(hour, 0, 23), weekdays))
    return out


def last_due(specs: List[Schedule], now: dt.datetime) -> Optional[dt.datetime]:
    """The latest scheduled start at or before `now - GRACE`."""
    cutoff = now - GRACE
    best: Optional[dt.datetime] = None
    for back in range(LOOKBACK_DAYS):
        day = cutoff.date() - dt.timedelta(days=back)
        for minutes, hours, weekdays in specs:
            if day.weekday() not in weekdays:
                continue
            for h in hours:
                for m in minutes:
                    t = dt.datetime.combine(day, dt.time(h, m))
                    if t <= cutoff and (best is None or t > best):
                        best = t
        if best is not None:
            return best
    return best


def server_jobs(now: dt.datetime, *, log_dir: Optional[str] = None, crontab: Optional[str] = None
                ) -> Dict[str, Any]:
    """Runs and failures in logs/server over the last 24 hours, and jobs whose last scheduled start left no log.

    `now` is naive local server time (the server's clock is Eastern, as are the log stamps).
    """
    folder = Path(log_dir or repo_path(SERVER_LOGS))
    if not folder.is_dir():
        return {"present": False}
    since = now - dt.timedelta(hours=24)
    oldest = (now - dt.timedelta(days=LOOKBACK_DAYS)).date().isoformat()
    runs: Dict[str, int] = {}
    failures: List[str] = []
    skipped: Dict[str, int] = {}
    last: Dict[str, dt.datetime] = {}
    for path in sorted(folder.glob("*_*.log")):
        name, day = path.stem.rsplit("_", 1)
        if name == "update" or day < oldest:
            continue
        started: Optional[dt.datetime] = None
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _STAMP.match(line)
            if not m:
                continue
            at = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
            text = m.group(2)
            if text.startswith("start:"):
                started = at
                last[name] = max(last.get(name, at), at)
            elif text.startswith("the previous run is still going") and at >= since:
                skipped[name] = skipped.get(name, 0) + 1
            elif text.startswith("exit=") and (started or at) >= since:
                runs[name] = runs.get(name, 0) + 1
                code = text[5:].strip()
                if code != "0":
                    failures.append(f"{name} exit {code} (started {(started or at):%m-%d %H:%M})")
    overdue = []
    for name, specs in schedules(crontab).items():
        due = last_due(specs, now)
        seen = last.get(name)
        if due is not None and (seen is None or seen < due - dt.timedelta(minutes=5)):
            overdue.append(f"{name} (due {due:%m-%d %H:%M}, last start "
                           f"{seen:%m-%d %H:%M})" if seen else f"{name} (due {due:%m-%d %H:%M}, no start logged)")
    return {"present": True, "runs": sum(runs.values()), "jobs": len(runs), "failures": failures,
            "skipped": skipped, "overdue": overdue}


# ---- the sections -----------------------------------------------------------------------------------------------

def _safe(fn: Callable[[], Any]) -> Tuple[Any, Optional[str]]:
    try:
        return fn(), None
    except Exception as exc:  # noqa: BLE001 - one broken section must not cost the message
        return None, f"{type(exc).__name__}: {exc}"[:200]


def build(now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """Everything the message says, as data. Counts, timestamps and decisions only."""
    from zoneinfo import ZoneInfo

    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ZoneInfo("America/New_York"))
    today = now.date()
    out: Dict[str, Any] = {"asof": now.strftime("%Y-%m-%d %H:%M %Z")}

    def jobs() -> Dict[str, Any]:
        return server_jobs(now.replace(tzinfo=None))

    def pipeline() -> Dict[str, Any]:
        from src.capture_health import capture_health, pipe_status

        return pipe_status(capture_health())

    def studies() -> Dict[str, Any]:
        from src.mission_control import build_mission_control

        mc = build_mission_control(verify_scripts=False)
        return {"total": mc["summary"]["total_locked"], "gaps": mc["gap_alerts"],
                "cloud": mc.get("cloud_recorder") or {}}

    def interim() -> Dict[str, Any]:
        from src import interim_reads as ir

        return {"lines": [ir.describe(e) for e in ir.latest().values()], "next": ir.next_look(today).isoformat()}

    def paper() -> Dict[str, Any]:
        from src import o1_paper
        from src.crypto_desk import trend_etf_paper, trend_paper

        return {"o1": o1_paper.counts(), "trend": trend_paper.counts(), "trend_etf": trend_etf_paper.counts()}

    def reads() -> Dict[str, Any]:
        from src import read_days

        return {"upcoming": read_days.upcoming(today, days=30), "missing": read_days.missing_estimators()}

    def backup() -> Dict[str, Any]:
        from src import server_backup

        last = server_backup.last_backup()
        return {"set_up": (server_backup.store_path() / ".git").exists(),
                "age_hours": round((now - last).total_seconds() / 3600.0, 1) if last else None}

    for key, fn in (("jobs", jobs), ("pipeline", pipeline), ("studies", studies), ("interim", interim),
                    ("paper", paper), ("reads", reads), ("backup", backup)):
        value, err = _safe(fn)
        out[key] = value if err is None else {"error": err}
    usage = shutil.disk_usage(repo_path("."))
    out["disk_free_gb"] = round(usage.free / 1024 ** 3, 1)
    return out


def _clip(text: str) -> str:
    return text if len(text) <= FIELD_MAX else text[: FIELD_MAX - 1] + "…"


def problems(d: Dict[str, Any]) -> List[str]:
    """What needs attention; empty when everything recorded."""
    out: List[str] = []
    for key in ("jobs", "pipeline", "studies", "interim", "paper", "reads", "backup"):
        if isinstance(d.get(key), dict) and d[key].get("error"):
            out.append(f"{key} section failed: {d[key]['error']}")
    j = d.get("jobs") or {}
    if j.get("present"):
        out += [f"job failed: {f}" for f in j.get("failures", [])]
        out += [f"job overdue: {o}" for o in j.get("overdue", [])]
        out += [f"job still running from an earlier start: {k} x{v}" for k, v in (j.get("skipped") or {}).items()]
    p = d.get("pipeline") or {}
    if p.get("status") not in (None, "OK"):
        out.append(f"capture pipeline {p.get('status')}: {p.get('detail')}")
    for g in (d.get("studies") or {}).get("gaps", []):
        out.append(f"study recorder {g['label']}: {g['reason']}")
    cloud = (d.get("studies") or {}).get("cloud") or {}
    for key in ("stocks", "crypto"):
        c = cloud.get(key)
        if isinstance(c, dict) and c.get("health") in ("STALE", "PARTIAL"):
            parts = ", ".join(f"{p} {v}" for p, v in (c.get("parts") or {}).items() if v != "complete")
            out.append(f"cloud recorder {c['label']} {c['health']}" + (f": {parts}" if parts else ""))
    for r in (d.get("reads") or {}).get("upcoming", []):
        if r["days"] < 0:
            out.append(f"read overdue: {r['id']} ({r['date']})")
    b = d.get("backup") or {}
    if j.get("present") and "set_up" in b:            # on the server only
        if not b["set_up"]:
            out.append("off-site backup not set up (docs/SERVER.md)")
        elif b.get("age_hours") is None or b["age_hours"] > 48:
            out.append(f"off-site backup last pushed {b.get('age_hours')} hours ago")
    if d.get("disk_free_gb", 999) < 10:
        out.append(f"disk free {d['disk_free_gb']} GB")
    return out


def to_embed(d: Dict[str, Any]) -> Dict[str, Any]:
    issues = problems(d)
    fields: List[Dict[str, Any]] = []
    j = d.get("jobs") or {}
    if j.get("present"):
        fields.append({"name": "Server jobs, last 24h",
                       "value": _clip(f"{j['runs']} runs of {j['jobs']} jobs, {len(j['failures'])} failed, "
                                      f"{len(j['overdue'])} overdue")})
    else:
        fields.append({"name": "Server jobs", "value": "No server logs on this machine (logs/server)."})
    p = d.get("pipeline") or {}
    fields.append({"name": "Capture pipeline", "value": _clip(f"{p.get('status', '?')}: {p.get('detail', '')}")})
    s = d.get("studies") or {}
    if "total" in s:
        cloud = s.get("cloud") or {}
        jobs_ = [cloud[k] for k in ("stocks", "crypto") if isinstance(cloud.get(k), dict)]
        cloud_line = ("\nCloud recorder: " + "; ".join(
            f"{c['label']} {c.get('health', '?')}" + (f" (night {c['night']})" if c.get("night") else "")
            for c in jobs_)) if jobs_ else ""
        fields.append({"name": "Locked studies",
                       "value": _clip(f"{s['total']} locked, {len(s['gaps'])} with a capture gap{cloud_line}")})
    i = d.get("interim") or {}
    if "lines" in i:
        body = "\n".join(i["lines"]) or "No look made yet."
        fields.append({"name": f"Sequential reads (next look {i['next']})", "value": _clip(body)})
    pp = d.get("paper") or {}
    if "o1" in pp:
        o, t = pp["o1"], pp["trend"]
        fields.append({"name": "Paper studies (counts only)", "value": _clip(
            f"O1: {o['entered']} entered, {o['refused']} refused, {o['missed']} missed; {o['open']} open, "
            f"{o['closed']}/{o['closed_needed']} closed\n"
            f"Crypto trend: {t['completed_weeks']}/{t['weeks_needed']} weeks, {t['long_weeks']}/{t['long_weeks_needed']} "
            f"with a long, {t['open']} open"
            + (f"\nCrypto trend through ETFs: {e['completed_weeks']}/{e['weeks_needed']} weeks, "
               f"{e['long_weeks']}/{e['long_weeks_needed']} with a position, {e['open']} open" if (e := pp.get("trend_etf")) else ""))})
    r = d.get("reads") or {}
    if "upcoming" in r:
        lines = [f"{u['date']} {u['id']} ({'in ' + str(u['days']) + 'd' if u['days'] >= 0 else 'overdue'})"
                 + ("" if u["estimator"] else ", NO ESTIMATOR")
                 + (f", only if the {u['only_if_short']} read is short" if u.get("only_if_short") else "")
                 for u in r["upcoming"]]
        if r["missing"]:
            lines.append("No estimator yet: " + ", ".join(f"{m['id']} ({m['date']})" for m in r["missing"]))
        fields.append({"name": "Reads in the next 30 days", "value": _clip("\n".join(lines) or "None.")})
    if issues:
        fields.insert(0, {"name": f"Needs attention ({len(issues)})", "value": _clip("\n".join(f"- {x}" for x in issues))})
    return {"title": f"System check · {d['asof']} · {'ATTENTION' if issues else 'all recording'}",
            "color": 0xC62828 if issues else 0x2E7D32, "fields": fields[:25],
            "footer": {"text": f"Disk free {d.get('disk_free_gb')} GB{_backup_note(d.get('backup') or {})}"
                               " · counts and decisions only"}}


def _backup_note(b: Dict[str, Any]) -> str:
    if b.get("age_hours") is not None:
        return f" · backup {b['age_hours']:.0f}h ago"
    return " · no off-site backup" if b.get("set_up") is False else ""


def to_text(embed: Dict[str, Any]) -> str:
    parts = [embed["title"]]
    for f in embed["fields"]:
        parts += ["", f"## {f['name']}", f["value"]]
    parts += ["", embed["footer"]["text"]]
    return "\n".join(parts)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from src.paths import load_project_env

    load_project_env()
    args = list(sys.argv[1:] if argv is None else argv)
    embed = to_embed(build())
    if "--send" in args:
        from src.notifications import send_discord_embed

        if not send_discord_embed(embed):
            print("Discord delivery failed or DISCORD_WEBHOOK_URL is not set.", file=sys.stderr)
            print(to_text(embed))
            return 1
        return 0
    print(to_text(embed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
