"""`opt lab` — Quarantined Research, Ops Health, Playbook Registry & Real-Fill Tracker."""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from typing import Any, Dict, List, TextIO

import click
from rich.table import Table

from src.fill_experiment import fill_rate_summary, log_fill_markout, log_real_fill
from src.paths import repo_path
from src.radar.playbooks import list_playbooks
from .render import TIER_STYLE, make_console


@click.group("lab")
def lab_group() -> None:
    """Quarantined ops, playbook audit registry, forward readouts & real-fill harness."""


@lab_group.command("capture-health")
@click.option("--days", type=click.IntRange(1, 30), default=5, show_default=True)
@click.pass_context
def lab_capture_health(ctx: click.Context, days: int) -> None:
    """Compare scheduled receipts, archive coverage and paper marks by exchange session."""
    from src import cloud_records
    from src.capture_health import capture_health
    from src.doctor import REPAIR_COMMAND
    from src.install_check import live_task_problems

    report = capture_health(days=days)
    report["cloud"], report["cloud_crypto"] = cloud_records.store_status(), cloud_records.crypto_status()
    report["task_problems"] = live_task_problems()
    if (ctx.obj or {}).get("json"):
        click.echo(json.dumps(report, indent=2))
        return
    for name, problem in report["task_problems"].items():
        click.echo(f"{name} will not run: {problem}. Fix: {REPAIR_COMMAND}")
    if report["cloud"]:
        cloud, latest = report["cloud"], report["latest_completed_session"]
        behind = latest and str(cloud.get("session") or "") < latest
        click.echo(f"Cloud recorder · last night {cloud.get('session')} · chains {cloud.get('chains')} · estimates {cloud.get('estimates')}"
                   + (f" · nothing recorded for {latest} (`opt lab cloud-sync` downloads the newest nights)" if behind else ""))
    if report["cloud_crypto"]:
        crypto = report["cloud_crypto"]
        click.echo(f"Cloud crypto · last day {crypto.get('day')} (UTC) · "
                   + " · ".join(f"{part} {crypto.get(part)}" for part in ("crowding", "maps", "pullbacks")))
    if not report["sessions"]:
        click.echo("Exchange session calendar unavailable.")
        return
    from src.capture_health import ISSUE_LABELS

    job_labels = {"no_receipt": "No receipt", "never_scheduled": "Never ran", "pending": "Pending", "caught_up": "Caught up late"}
    table = Table("Session", "State", "Chain job", "Chain symbols", "Exit quotes usable", "Price symbols",
                  "SPY close", "Research job", "Marks / gaps")
    table.columns[0].no_wrap = True
    table.columns[0].min_width = 10
    for row in report["sessions"]:
        counts = [str(row[key]) if row[key] is not None else "—" for key in (
            "chain_symbols", "equity_symbols", "selector_usable_marks", "selector_gaps",
        )]
        spy = {True: "Recorded", False: "Missing", None: "Unavailable"}[row["spy_session_present"]]
        exits = row.get("exit_quotes") or {}
        usable = (f"{exits['checked'] - exits['not_recaptured'] - exits['one_sided']} / {exits['checked']}"
                  if exits.get("checked") else "—")
        state = {"verified": "Verified", "pending": "Pending"}.get(row["state"], f"{len(row['issues'])} issue(s)")
        table.add_row(row["session"], state, job_labels.get(row["chain_job"], row["chain_job"]), counts[0], usable,
                      counts[1], spy, job_labels.get(row["research_job"], row["research_job"]), f"{counts[2]} / {counts[3]}")
    make_console(no_color=bool((ctx.obj or {}).get("no_color"))).print(table)
    verified = report["verified_sessions"]
    click.echo(f"Verified sessions · {len(verified)} of {len(report['sessions'])}"
               + (f" ({', '.join(verified)})" if verified else ""))
    if report.get("first_receipt") is None:
        click.echo("No scheduled receipt has been written yet. Sessions before the first scheduled run show as skipped.")
    for kind, label in ISSUE_LABELS.items():
        cover = report["coverage"][kind]
        if not cover["sessions"]:
            click.echo(f"{label} · none")
            continue
        extra = (f" · {cover['contracts']} of {cover['checked']} open contracts unusable"
                 if kind == "unusable_exit_quote" and cover.get("checked") else "")
        click.echo(f"{label} · {cover['sessions']} session(s){extra}")
        for row in report["sessions"]:
            for reason in row["issues"].get(kind, ()):
                click.echo(f"  {row['session']} · {reason}")
    if report["unavailable_tables"]:
        click.echo("Unavailable tables · " + ", ".join(report["unavailable_tables"]))


@lab_group.command("cloud-sync")
@click.option("--setup", "url", metavar="URL", help="Clone the private records repository once, then import it")
@click.pass_context
def lab_cloud_sync(ctx: click.Context, url: str | None) -> None:
    """Download the nights recorded on GitHub and add the ones this PC lacks to the local archives."""
    from src import cloud_records

    if url:
        outcome = cloud_records.set_up(url)
        if outcome not in ("ok", "already_set_up"):
            raise click.ClickException(f"Set-up {outcome}")
    result = cloud_records.sync_and_import()
    if (ctx.obj or {}).get("json"):
        click.echo(json.dumps(result, indent=2))
    elif result["sync"] == "not_set_up":
        click.echo("No cloud records on this PC. Set up once: opt lab cloud-sync --setup URL (docs/CLOUD_RECORDING.md)")
    else:
        chains, estimates = result["chains"], result["estimates"]
        click.echo(f"Download · {result['sync']}")
        click.echo(f"Chains · {chains['files']} new night(s), {chains['symbols']} symbol records, {chains['followups']} follow-up quotes")
        click.echo(f"Estimates · {estimates['files']} new night(s), {estimates['symbols']} symbol records, "
                   f"{estimates['actions']} analyst actions")
        crypto = result.get("crypto") or {}
        if crypto:
            click.echo(f"Crypto · {crypto['files']} new day(s), {crypto['snapshots']} coin snapshots, {crypto['maps']} liquidation maps, "
                       f"{crypto['log_rows']} study rows")
        unread = sorted({day for part in (chains, estimates, crypto) for day in part.get("failed", ())})
        if unread:
            click.echo(f"Could not read · {', '.join(unread)}")
    if result["sync"] != "ok" or any(result.get(part, {}).get("failed") for part in ("chains", "estimates", "crypto")):
        raise click.exceptions.Exit(1)


@lab_group.command("replay-archive")
@click.pass_context
def lab_replay_archive(ctx: click.Context) -> None:
    """Rebuild the historical weekly quotes (SPY, QQQ, IWM at 15:45 ET) that Review can replay."""
    import sqlite3

    from src.topdown.opra_replay import REPLAY_DB, build

    try:
        report = build()
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise click.ClickException(f"OPRA cache or minute bars unavailable. {exc}") from exc
    if (ctx.obj or {}).get("json"):
        click.echo(json.dumps(report, indent=2))
        return
    for symbol, row in report["symbols"].items():
        click.echo(f"{symbol} · {row['dates']} dates {row['first']}..{row['last']} · "
                   f"{row['with_stock_price']} with a stock price · {row['rows']:,} quotes")
    click.echo(f"Saved {REPLAY_DB} at {report['built_at']}")


@lab_group.command("scan-audit")
@click.option("--ticker", "tickers", multiple=True, help="Limit the scan to one or more tickers.")
@click.option("--live", is_flag=True, help="Fetch Yahoo chains. Default: read local chain snapshots.")
@click.option("--out", type=click.File("w", encoding="utf-8", atomic=True),
              help="Save this scan and its coverage as JSON for paper research.")
@click.pass_context
def lab_scan_audit(ctx: click.Context, tickers: tuple[str, ...], live: bool, out: TextIO | None) -> None:
    """Inspect contract discovery coverage and capture the screen's decisions."""
    from src.notifications import filter_good_option_alerts
    from src.tui.options_engine import scan_options_desk

    obj = ctx.obj or {}
    coverage: dict[str, Any] = {}
    capture = out is not None or obj.get("json", False)
    inputs: list[dict[str, Any]] = []
    rows, note = scan_options_desk(
        symbols=tuple(dict.fromkeys(t.strip().upper() for t in tickers if t.strip())) or None,
        live=live, ohlcv_db=obj.get("ohlcv_db", "data/equity_ohlcv.db"), pulse_out=coverage,
        research_inputs=inputs if capture else None,
    )
    passed = {id(r) for r in filter_good_option_alerts(rows)}
    payload = {
        "schema_version": 1,
        "captured_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "scope": "Paper research. Screen decisions and displayed quotes only. Fills are unmeasured.",
        "source": "yahoo_request" if live else "chain_archive",
        "status": note,
        "coverage": coverage.get("coverage", []),
        "rows": [{**row.to_dict(), "passed_alert_screen": id(row) in passed} for row in rows],
        "selector_inputs": inputs,
    }
    if capture:
        raw = json.dumps(payload, indent=2, allow_nan=False)
        if out is not None:
            click.echo(raw, file=out)
        if obj.get("json") and (out is None or out.name != "<stdout>"):
            click.echo(raw)
        if obj.get("json") or (out is not None and out.name == "<stdout>"):
            return

    click.echo(note)
    table = Table("Ticker", "Coverage", "Expirations read", "Two-sided quotes", "Candidates")
    for item in payload["coverage"]:
        table.add_row(item["ticker"], item["status"], str(item.get("checked", 0)),
                      str(item.get("two_sided", 0)), str(item["candidates"]))
    make_console(no_color=bool(obj.get("no_color"))).print(table)
    click.echo(f"{len(passed)}/{len(rows)} displayed candidates passed the alert screen. Fills are unmeasured.")


@lab_group.command("scan-replay")
@click.argument("snapshot", type=click.File("r", encoding="utf-8"))
def lab_scan_replay(snapshot: TextIO) -> None:
    """Compare the current generic selector with a saved scan on identical quotes."""
    from src.tui.options_engine import replay_option_scan

    try:
        saved = json.load(snapshot)
        if saved.get("schema_version") != 1 or not saved.get("selector_inputs"):
            raise ValueError("Expected a version 1 scan audit with captured selector inputs.")
        comparison = replay_option_scan(saved)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(comparison, indent=2, allow_nan=False))


# ── Selector vs liquidity-first baseline (docs/PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md) ──

_STUDY_DB = "data/selector_study.db"


def _study_paths(f: Any) -> Any:
    f = click.option("--study-db", default=_STUDY_DB, show_default=True, help="Study database (research only).")(f)
    f = click.option("--chain-db", default="data/chain_archive.db", show_default=True)(f)
    f = click.option("--ohlcv-db", default="data/equity_ohlcv.db", show_default=True)(f)
    f = click.option("--today", default=None, help="Override today's date (YYYY-MM-DD, ET).")(f)
    return f


def _emit_study(ctx: click.Context, result: dict, as_json: bool) -> None:
    from src.selector_study import readout as _ro

    if as_json or (ctx.obj or {}).get("json"):
        click.echo(json.dumps(result, indent=2, allow_nan=False, default=str))
    elif "verdict" in result:
        click.echo(_ro.render(result))
    else:
        click.echo(json.dumps(result, indent=2, default=str))


@lab_group.group("study")
def lab_study() -> None:
    """Paper study: generic bull-put selector vs a matched liquidity-first baseline."""


@lab_study.command("capture")
@_study_paths
@click.option("--session", "sessions", multiple=True, help="Archived session(s). Default: every archived session.")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_study_capture(ctx: click.Context, study_db: str, chain_db: str, ohlcv_db: str, today: str | None,
                      sessions: tuple[str, ...], as_json: bool) -> None:
    """Capture archived sessions and build both arms. Idempotent; retries missing symbols."""
    from src.selector_study import capture, db, workflow

    today = today or workflow._et_today()
    conn = db.connect(repo_path(study_db))
    try:
        todo = list(sessions) or capture.archive_sessions(chain_db)
        earn = _earnings_today()
        out = [capture.capture_session(conn, s, chain_db=chain_db, earnings=earn if s == today else None)
               for s in todo if s <= today]
    finally:
        conn.close()
    _emit_study(ctx, {"captures": out}, as_json)


def _earnings_today() -> dict:
    try:
        from src.tui.options_engine import _load_earnings_map
        return _load_earnings_map()
    except Exception:
        return {}


@lab_study.command("mark")
@_study_paths
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_study_mark(ctx: click.Context, study_db: str, chain_db: str, ohlcv_db: str, today: str | None,
                   as_json: bool) -> None:
    """Record later archived quotes for every open study entry."""
    from src.selector_study import db, marks, workflow

    conn = db.connect(repo_path(study_db))
    try:
        out = marks.mark_entries(conn, chain_db=chain_db, ohlcv_db=ohlcv_db, today=today or workflow._et_today())
    finally:
        conn.close()
    _emit_study(ctx, {"marks": out}, as_json)


@lab_study.command("readout")
@_study_paths
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_study_readout(ctx: click.Context, study_db: str, chain_db: str, ohlcv_db: str, today: str | None,
                      as_json: bool) -> None:
    """Coverage, matching, outcomes and the week-clustered paired difference."""
    from src.selector_study import db, readout, workflow

    if not os.path.exists(repo_path(study_db)):
        raise click.ClickException(f"No study database at {study_db}. Run `opt lab study run` first.")
    conn = db.connect(repo_path(study_db))
    try:
        result = readout.build(conn, today=today or workflow._et_today())
    finally:
        conn.close()
    _emit_study(ctx, result, as_json)


@lab_study.command("run")
@_study_paths
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_study_run(ctx: click.Context, study_db: str, chain_db: str, ohlcv_db: str, today: str | None,
                  as_json: bool) -> None:
    """Capture every archived session, mark, and print the readout."""
    from src.selector_study import workflow

    today = today or workflow._et_today()
    out = workflow.run(study_db=repo_path(study_db), chain_db=chain_db, ohlcv_db=ohlcv_db, today=today,
                       earnings=_earnings_today())
    if as_json or (ctx.obj or {}).get("json"):
        click.echo(json.dumps(out, indent=2, allow_nan=False, default=str))
        return
    caps = [c for c in out["captures"] if not c.get("skipped")]
    click.echo(f"Captured {len(caps)} session(s); {len(out['captures']) - len(caps)} already frozen. "
               f"Marks written {out['marks']['written']} over {out['marks']['entries']} entries.")
    _emit_study(ctx, out["readout"], False)


@lab_study.command("history")
@click.option("--fetch", is_flag=True, help="Download missing weekly DoltHub chains first (resumable, slow).")
@click.option("--out-dir", default="data/selector_study_dolt", show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_study_history(ctx: click.Context, fetch: bool, out_dir: str, as_json: bool) -> None:
    """Historical hold-to-expiry companion on DoltHub EOD chains (2019-2026)."""
    from src.selector_study import dolt_history

    if fetch:
        dolt_history.fetch()
    out = dolt_history.run(out_dir=repo_path(out_dir))
    if as_json or (ctx.obj or {}).get("json"):
        click.echo(json.dumps(out, indent=2, allow_nan=False, default=str))
        return
    click.echo(f"Converted {out['convert'].get('chains')} chains · settle {out['settle']}")
    _emit_study(ctx, out["readout"], False)


@lab_study.command("call-comparison")
@click.option("--out", type=click.File("w", encoding="utf-8", atomic=True), help="Save the full candidate and outcome audit.")
@click.pass_context
def lab_call_comparison(ctx: click.Context, out: TextIO | None) -> None:
    """Replay the historical long-call experiment on local OPRA and stock bars."""
    import sqlite3

    from scripts.paper_call_comparison import evaluate

    try:
        report = evaluate()
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise click.ClickException(f"Historical sources unavailable. {exc}") from exc
    if out is not None:
        click.echo(json.dumps(report, indent=2, allow_nan=False), file=out)
        if out.name == "<stdout>":
            return
    brief = {key: value for key, value in report.items() if key != "cases"}
    if (ctx.obj or {}).get("json"):
        click.echo(json.dumps(brief, indent=2, allow_nan=False))
        return
    summary = brief["summary"]
    primary = summary["paired_crossed"]
    click.echo(f"Historical paper comparison · {' / '.join(brief['symbols'])} · {brief['clock_et']} ET")
    click.echo(f"Coverage {summary['coverage']} · {summary['identical']} identical picks")
    if primary["ci95"] is not None:
        low, high = primary["ci95"]
        click.echo(f"Tighter spread minus nearest strike · {primary['mean']:+.2%} [{low:+.2%}, {high:+.2%}] "
                   f"of baseline entry cost across {primary['weeks']} marked weeks")
    click.echo("See docs/PAPER_CALL_COMPARISON.md for the protocol. Use --json for all aggregate metrics.")


def _audit(ctx: click.Context, evaluate: Any, out: TextIO | None) -> dict | None:
    """Run a fixed historical estimator and write its full case audit, as `call-comparison` does."""
    import sqlite3

    try:
        report = evaluate()
    except (OSError, sqlite3.Error, ValueError, KeyError) as exc:
        raise click.ClickException(f"Historical sources unavailable. {exc}") from exc
    if out is not None:
        click.echo(json.dumps(report, indent=2, allow_nan=False), file=out)
        if out.name == "<stdout>":
            return None
    brief = {key: value for key, value in report.items() if key != "cases"}
    if "holds" in brief:
        brief["holds"] = {k: {x: y for x, y in v.items() if x != "cases"} for k, v in brief["holds"].items()}
    if (ctx.obj or {}).get("json"):
        click.echo(json.dumps(brief, indent=2, allow_nan=False))
        return None
    return brief


def _interval(stat: dict) -> str:
    if stat.get("mean") is None:
        return "unavailable"
    ci = stat.get("ci95")
    return f"{stat['mean']:+.2%}" + (f" [{ci[0]:+.2%}, {ci[1]:+.2%}]" if ci else " (too few dates for an interval)")


@lab_study.command("expiry-comparison")
@click.option("--out", type=click.File("w", encoding="utf-8", atomic=True), help="Save the full candidate and outcome audit.")
@click.pass_context
def lab_expiry_comparison(ctx: click.Context, out: TextIO | None) -> None:
    """Compare earlier and later call expirations over the same holding window."""
    from scripts.paper_expiry_comparison import evaluate

    brief = _audit(ctx, evaluate, out)
    if brief is None:
        return
    click.echo(f"Historical paper comparison · {' / '.join(brief['symbols'])} · {brief['clock_et']} ET")
    for label, hold in brief["holds"].items():
        summary = hold["summary"]
        click.echo(f"{hold['hold_days']}-day hold · {summary['matched_cases']} of {summary['planned']} matched · "
                   f"coverage {summary['coverage']}")
        click.echo(f"  Later minus earlier, per dollar paid · {_interval(summary['later_minus_earlier'])}")
        click.echo(f"  Wider spreads · {_interval(summary['later_minus_earlier_wider_spread'])}")
    click.echo(f"See {brief['protocol']} for the protocol. Use --json for all aggregate metrics.")


@lab_study.command("pullback-peers")
@click.option("--out", type=click.File("w", encoding="utf-8", atomic=True), help="Save the full signal and peer audit.")
@click.pass_context
def lab_pullback_peers(ctx: click.Context, out: TextIO | None) -> None:
    """Compare pullback-rule picks with same-sector peers over the same days."""
    from scripts.paper_pullback_peers import evaluate

    brief = _audit(ctx, evaluate, out)
    if brief is None:
        return
    for label, window in brief["windows"].items():
        click.echo(f"{label.title()} {window['start']}..{window['end']}")
        for key, name in (("primary", "Same-sector peers"), ("trend_peers", "Uptrend peers")):
            stat = window[key]
            click.echo(f"  {name} · {stat['trades_compared']} trades on {stat['signal_minus_peer']['dates']} dates · "
                       f"signal minus peers {_interval(stat['signal_minus_peer'])}")
    click.echo(f"See {brief['protocol']} for the protocol. Use --json for all aggregate metrics.")


@lab_study.command("demo")
@click.option("--dir", "directory", required=True, type=click.Path(file_okay=False),
              help="Empty scratch folder for the synthetic archive and study database.")
@click.option("--sessions", default=85, show_default=True)
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_study_demo(ctx: click.Context, directory: str, sessions: int, as_json: bool) -> None:
    """Run the full workflow on SYNTHETIC data. Never touches data/."""
    from src.selector_study import workflow

    if os.path.abspath(directory).startswith(os.path.abspath(repo_path("data"))):
        raise click.ClickException("Choose a folder outside data/ for synthetic files.")
    out = workflow.demo(directory, sessions=sessions)
    if as_json or (ctx.obj or {}).get("json"):
        click.echo(json.dumps(out, indent=2, allow_nan=False, default=str))
        return
    click.echo(f"Synthetic archive: {out['synthetic']['rows']} quotes, planted {out['synthetic']['planted']}")
    _emit_study(ctx, out["readout"], False)


@lab_group.command("health")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_health(ctx: click.Context, as_json: bool) -> None:
    """Check disk space, local DB freshness, and scheduled forward readout dates."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))

    free_gb = round(shutil.disk_usage(repo_path(".")).free / (1024 ** 3), 2)
    dbs = [
        "data/equity_ohlcv.db",
        "data/dolt_options.db",
        "data/estimates_archive.db",
        "data/chain_archive.db",
        "data/own_picks.db",
        "data/fills.db",
        "paper_trades.db",
    ]
    db_info = []
    for rel in dbs:
        p = repo_path(rel)
        exists = os.path.exists(p)
        mb = round(os.path.getsize(p) / (1024 ** 2), 2) if exists else 0.0
        db_info.append({"path": rel, "exists": exists, "size_mb": mb})

    from src.tui.state import DeskDataProvider

    health = DeskDataProvider().get_health()
    pipes = health.get("pipes") or {}
    dynamic_readouts = health.get("readouts") or []
    readouts: List[Dict[str, str]] = []
    for item in dynamic_readouts:
        if ":" in item:
            rd_s, rest = item.split(":", 1)
            readouts.append({"date": rd_s.strip(), "name": rest.strip(), "cmd": "python -m src.read_days list"})
    payload = {
        "disk_free_gb": free_gb,
        "worst": health.get("worst", "OK"),
        "pipes": pipes,
        "databases": db_info,
        "pending_readouts": readouts,
    }
    if use_json:
        click.echo(json.dumps(payload, indent=2))
        return

    console = make_console(no_color=no_color)
    console.print(f"[bold]Disk Free:[/bold] {free_gb:.2f} GB  |  [bold]Overall:[/bold] {health.get('worst', 'OK')}")
    if pipes:
        ptbl = Table(title="Pipeline Freshness LEDs", pad_edge=False)
        ptbl.add_column("Pipe")
        ptbl.add_column("Status")
        ptbl.add_column("Detail")
        for pname, pinfo in pipes.items():
            pst = str(pinfo.get("status") or "OK")
            ptbl.add_row(pname.upper(), pst, str(pinfo.get("detail") or ""))
        console.print(ptbl)
    tbl = Table(title="Local Databases", pad_edge=False)
    tbl.add_column("Database")
    tbl.add_column("Status")
    tbl.add_column("Size (MB)", justify="right")
    for d in db_info:
        tbl.add_row(d["path"], "OK" if d["exists"] else "missing", f"{d['size_mb']:.2f}")
    console.print(tbl)

    rtbl = Table(title="Scheduled Forward Readouts", pad_edge=False)
    rtbl.add_column("Unlock Date")
    rtbl.add_column("Study")
    rtbl.add_column("Command")
    for r in readouts:
        rtbl.add_row(r["date"], r["name"], r["cmd"])
    console.print(rtbl)


@lab_group.command("interim")
@click.option("--look", "do_look", is_flag=True, help="Make the look if one is due (the nightly research job does this).")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_interim(ctx: click.Context, do_look: bool, as_json: bool) -> None:
    """Sequential reads of the forward studies: each one's latest decision and counts, never a running estimate.

    docs/AMENDMENT_SEQUENTIAL_READS_20261216.md. A study that stopped shows its registered read.
    """
    from src import interim_reads as ir

    entries = ir.look() if do_look else list(ir.latest().values())
    if as_json or bool((ctx.obj or {}).get("json")):
        click.echo(json.dumps({"entries": entries, "next_look": ir.next_look(dt.date.today()).isoformat()},
                              indent=2, default=str))
        return
    if not entries:
        click.echo("No look made yet." if not do_look else "No look due today.")
    for entry in entries:
        click.echo(ir.describe(entry))
        if entry.get("result"):
            click.echo(json.dumps(entry["result"], indent=2, default=str))
    click.echo(f"Next look: {ir.next_look(dt.date.today()).isoformat()} ({ir.AMENDMENT})")


@lab_group.command("playbooks")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_playbooks(ctx: click.Context, as_json: bool) -> None:
    """List every playbook in configs/playbooks.json including CLOSED studies."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    pbs = list_playbooks(include_closed=True)
    if use_json:
        click.echo(json.dumps([p.__dict__ for p in pbs], indent=2))
        return
    console = make_console(no_color=no_color)
    tbl = Table(title="Playbook Evidence Registry (configs/playbooks.json)", pad_edge=False)
    tbl.add_column("Tier")
    tbl.add_column("ID", style="bold")
    tbl.add_column("Asset")
    tbl.add_column("Horizon")
    tbl.add_column("Result Doc")
    tbl.add_column("Notes")
    for p in pbs:
        style = TIER_STYLE.get(p.evidence_tier, "")
        tbl.add_row(f"[{style}]{p.evidence_tier}[/{style}]", p.id, p.asset_class, p.horizon_label, p.result or "—", p.notes[:68])
    console.print(tbl)


@lab_group.command("fills")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_fills(ctx: click.Context, as_json: bool) -> None:
    """Summarize empirical limit-order fill rates & realized concession `k` from data/fills.db."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    fills_db = (ctx.obj or {}).get("fills_db", "data/fills.db")
    from src.fill_experiment import o1_fill_verdict, o1_progress_line

    summary = fill_rate_summary(db_path=fills_db)
    o1 = o1_fill_verdict(fills_db)
    if use_json:
        click.echo(json.dumps({**summary, "o1": o1}, indent=2))
        return
    console = make_console(no_color=no_color)
    console.print(f"[bold]{o1_progress_line(o1)}[/bold]")
    console.print(f"[dim]{o1['reason']} · rule: {o1['prereg']} · log with a structure starting 'O1'[/dim]")
    mo = o1.get("markout") or {}
    if mo.get("filled_n") or mo.get("unfilled_n"):
        parts: list[str] = []
        if mo.get("filled_n"):
            ek = f"{mo['filled_mean_effective_k']:.2f}" if mo.get("filled_mean_effective_k") is not None else "—"
            ak = f"{mo['adverse_selection_k']:+.2f}" if mo.get("adverse_selection_k") is not None else "—"
            parts.append(f"filled n={mo['filled_n']} eff_k={ek} (adverse {ak} half-spreads)")
        if mo.get("unfilled_n"):
            um = f"{mo['unfilled_mean_markout']:+.2f}" if mo.get("unfilled_mean_markout") is not None else "—"
            parts.append(f"unfilled n={mo['unfilled_n']} missed_markout={um}")
        flag = " · ⚠ effective k > 0.35 after markout" if mo.get("adverse_selection_flag") else ""
        console.print(f"[dim]O1 markout (diagnostic): {' · '.join(parts)}{flag}[/dim]")
    console.print(f"[bold]Real-Fill Experiment (all structures):[/bold] {summary['total_filled']}/{summary['total_attempts']} filled")
    if summary["groups"]:
        tbl = Table(pad_edge=False)
        tbl.add_column("Broker")
        tbl.add_column("Structure")
        tbl.add_column("Filled/Att", justify="right")
        tbl.add_column("Fill Rate", justify="right")
        tbl.add_column("Mean Realized k", justify="right")
        for g in summary["groups"]:
            rk = f"{g['mean_realized_k']:.2f}" if g["mean_realized_k"] is not None else "—"
            tbl.add_row(g["broker"], g["structure"], f"{g['filled']}/{g['attempts']}", f"{g['fill_rate']*100:.0f}%", rk)
        console.print(tbl)


@lab_group.command("log-fill")
@click.option("--broker", type=click.Choice(["wealthsimple", "ibkr"], case_sensitive=False), required=True)
@click.option("--ticker", required=True)
@click.option("--structure", required=True)
@click.option("--side", type=click.Choice(["BUY", "SELL"], case_sensitive=False), required=True)
@click.option("--bid", type=float, required=True)
@click.option("--ask", type=float, required=True)
@click.option("--limit", "limit_posted", type=float, required=True)
@click.option("--filled/--unfilled", default=True)
@click.option("--fill-price", type=float, default=None)
@click.option("--wait-s", type=int, default=None)
@click.option("--mark-after", type=float, default=None, help="Combo mid observed a few minutes after fill/cancel.")
@click.option("--mark-mins", type=float, default=None, help="Minutes elapsed before observing --mark-after.")
@click.option("--note", default="")
@click.pass_context
def lab_log_fill(
    ctx: click.Context,
    broker: str,
    ticker: str,
    structure: str,
    side: str,
    bid: float,
    ask: float,
    limit_posted: float,
    filled: bool,
    fill_price: float,
    wait_s: int,
    mark_after: float | None,
    mark_mins: float | None,
    note: str,
) -> None:
    """Log one real broker limit-order fill attempt into data/fills.db."""
    fills_db = (ctx.obj or {}).get("fills_db", "data/fills.db")
    fid = log_real_fill(
        broker=broker,
        ticker=ticker,
        structure=structure,
        side=side,
        bid=bid,
        ask=ask,
        limit_posted=limit_posted,
        filled=filled,
        fill_price=fill_price,
        wait_seconds=wait_s,
        mark_after_mid=mark_after,
        mark_after_minutes=mark_mins,
        notes=note,
        db_path=fills_db,
    )
    click.echo(f"✓ Logged fill attempt #{fid} ({broker} {ticker.upper()} {structure}, filled={filled})")


@lab_group.command("log-markout")
@click.argument("fill_id", type=int)
@click.option("--mark", "mark_after", type=float, required=True, help="Combo mid observed after fill or cancel.")
@click.option("--mins", "mark_mins", type=float, default=5.0, show_default=True, help="Minutes after fill/cancel.")
@click.pass_context
def lab_log_markout(ctx: click.Context, fill_id: int, mark_after: float, mark_mins: float) -> None:
    """Attach a post-fill or post-cancel combo mid to a logged attempt to measure adverse selection."""
    fills_db = (ctx.obj or {}).get("fills_db", "data/fills.db")
    try:
        row = log_fill_markout(fill_id, mark_after_mid=mark_after, mark_after_minutes=mark_mins, db_path=fills_db)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"✓ Saved markout for attempt #{fill_id} ({row['ticker']} {row['structure']}, "
        f"filled={bool(row['filled'])}, mark={mark_after:.2f} @ {mark_mins:g}m)"
    )


CLOSED_STUDY_ARTIFACTS = (
    ("data/squeeze_prices.db", "CLOSED study: squeeze_equity raw closes (2026-11-24)"),
    ("data/squeeze_backtest.db", "CLOSED study: squeeze_equity FINRA SI panel (2026-11-24)"),
    ("data/squeeze_panel.pkl", "CLOSED study: squeeze_equity panel pickle"),
    ("data/squeeze_panel_partial.pkl", "CLOSED study: squeeze_equity partial pickle"),
    ("data/catalyst_pit.db", "CLOSED study: biotech_runup ClinicalTrials PIT cache (2026-11-24)"),
    ("data/paper_trades.db", "Empty 0-byte ghost file (real ledger is ./paper_trades.db)"),
)


@lab_group.command("cleanup")
@click.option("--confirm", is_flag=True, help="Actually delete listed closed-study caches (default is dry-run).")
@click.option("--json", "as_json", is_flag=True)
@click.pass_context
def lab_cleanup(ctx: click.Context, confirm: bool, as_json: bool) -> None:
    """Inspect (or with --confirm, reclaim) disk space used by CLOSED research caches."""
    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    found = []
    total_mb = 0.0
    for rel, reason in CLOSED_STUDY_ARTIFACTS:
        p = repo_path(rel)
        if os.path.exists(p):
            mb = round(os.path.getsize(p) / (1024 ** 2), 2)
            # Also count -wal / -shm sidecars if present
            sidecars = [s for s in (f"{p}-wal", f"{p}-shm") if os.path.exists(s)]
            total_mb += mb
            deleted = False
            if confirm:
                os.remove(p)
                for sc in sidecars:
                    try:
                        os.remove(sc)
                    except OSError:
                        pass
                deleted = True
            found.append({"path": rel, "size_mb": mb, "reason": reason, "deleted": deleted})

    payload = {
        "dry_run": not confirm,
        "reclaimable_mb": round(total_mb, 2),
        "files": found,
    }
    if use_json:
        click.echo(json.dumps(payload, indent=2))
        return
    console = make_console(no_color=no_color)
    if not found:
        console.print("[#5ec98d]No closed-study cache bloat found.[/]")
        return
    tbl = Table(title=f"Closed-Study Cache Inspector ({'DELETED' if confirm else 'DRY RUN'})", pad_edge=False)
    tbl.add_column("File")
    tbl.add_column("Size (MB)", justify="right")
    tbl.add_column("Why Reclaimable")
    for item in found:
        tbl.add_row(item["path"], f"{item['size_mb']:.1f}", item["reason"])
    console.print(tbl)
    if confirm:
        console.print(f"[#5ec98d]✓ Reclaimed {total_mb:.1f} MB.[/]")
    else:
        console.print(f"[bold]Total reclaimable:[/bold] {total_mb:.1f} MB — run `opt lab cleanup --confirm` to delete.")


@lab_group.command("server-check")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON.")
@click.pass_context
def lab_server_check(ctx: click.Context, as_json: bool) -> None:
    """Check always-on server readiness, forward paper clocks, and 2027-01-15 revisions spacing (counts only)."""
    from src.server_check import build_server_check

    use_json = as_json or bool((ctx.obj or {}).get("json"))
    no_color = bool((ctx.obj or {}).get("no_color"))
    rep = build_server_check()
    if use_json:
        click.echo(json.dumps(rep, indent=2))
        return

    console = make_console(no_color=no_color)
    srv = rep["server"]
    est = rep["estimates_jan15"]
    clocks = rep["paper_clocks"]
    srv_s = f"ACTIVE ({srv['log_files']} logs, latest {srv['latest_mtime_utc']})" if srv["deployed"] else "NOT DEPLOYED ON THIS HOST YET"
    est_s = f"READY ({est['spaced_count']}/{est['needed']} snapshots >=21d apart)" if est["ready_for_jan15"] else f"SHORT ({est['spaced_count']}/{est['needed']} spaced)"
    tbl = Table(title="Server & Forward Unlock Readiness (Counts Only)", pad_edge=False)
    tbl.add_column("Check", style="bold")
    tbl.add_column("Status")
    tbl.add_row("Always-On Server (logs/server)", srv_s)
    tbl.add_row("Crontab Kit (scripts/server/crontab.txt)", "OK" if rep["crontab_ready"] else "MISSING")
    tbl.add_row("Cloud Recorder Backup", "CONFIGURED" if rep["cloud_sync_configured"] else "NOT SET UP")
    tbl.add_row(f"Jan-15 Revisions Archive ({est['days_until_read']}d away)", est_s)
    tbl.add_row("O1 Paper Clock (starts 2026-12-21)", f"{clocks['o1_paper']['entered']} entered · {clocks['o1_paper']['closed']}/{clocks['o1_paper']['needed_closed']} closed")
    tbl.add_row("Crypto Trend Paper Clock (starts 2026-12-20)", f"{clocks['crypto_trend_paper']['weeks']}/{clocks['crypto_trend_paper']['needed_weeks']} weeks ({clocks['crypto_trend_paper']['long_weeks']} long)")
    tbl.add_row("O1 Real-Fill Sprint (k <= 0.35)", f"{clocks['o1_real_fills']['filled']}/{clocks['o1_real_fills']['needed']} ({clocks['o1_real_fills']['verdict']})")
    tbl.add_row("Disk Free", f"{rep['disk_free_gb']:.2f} GB")
    console.print(tbl)
    for i, step in enumerate(rep.get("next_steps") or [], 1):
        console.print(f"  {i}. {step}")
