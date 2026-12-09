"""Offline tests for `opt crypto`, `opt notify --crypto`, the Rich views and the dedicated TUI."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from click.testing import CliRunner
from rich.console import Console

from src.cli import crypto as crypto_cli
from src.cli import notify as notify_cli
from src.cli.main import cli
from src.crypto_desk import alerts as alerts_mod
from src.crypto_desk import live as live_mod
from src.crypto_desk import profile as profile_mod
from src.crypto_desk import render as r
from src.crypto_desk.payload import snapshot_payload
from src.notifications import AlertEvent
from tests.crypto_desk.test_live import env  # noqa: F401  (pytest fixture)


def _plain(view: Any, width: int = 200) -> str:
    out = io.StringIO()
    Console(width=width, no_color=True, file=out).print(view)
    return out.getvalue()


@pytest.fixture()
def run(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Any:  # noqa: F811
    monkeypatch.setattr(crypto_cli, "_desk", lambda: env["desk"])

    def _run(*args: str) -> Any:
        return CliRunner().invoke(cli, ["--no-color", *args], catch_exceptions=False)

    return _run


# ── Rail ──────────────────────────────────────────────────────────────────

def test_text_rail_orders_long_prices_left_to_right() -> None:
    t = r.rail_text({"side": "long", "entry": 100.0, "stop": 95.0, "liq": 80.0, "target": 112.0, "mark": 101.0}, 40).plain
    assert len(t) == 40
    assert t.startswith("█") and t.index("┃") < t.index("●") < t.rindex("┃")


def test_text_rail_puts_liquidation_on_the_right_for_shorts() -> None:
    t = r.rail_text({"side": "short", "entry": 100.0, "stop": 105.0, "liq": 120.0, "target": None, "mark": None}, 40).plain
    assert t.endswith("█") and not t.startswith("█")


def test_text_rail_without_liquidation_draws_no_crimson_zone() -> None:
    assert "█" not in r.rail_text({"side": "long", "entry": 100.0, "stop": 80.0, "liq": None}, 30).plain
    assert r.rail_text(None).plain == "" and r.rail_text({"entry": None}).plain == ""


def test_formatters_never_print_a_missing_number_as_zero() -> None:
    for fn in (r.usd, r.susd, r.px, r.pct, r.spct, r.num, r.hours):
        assert fn(None) == "n/a" and fn(float("nan")) == "n/a"


# ── CLI ───────────────────────────────────────────────────────────────────

def test_scan_prints_signals_rails_and_feeds(run: Any) -> None:
    res = run("crypto", "scan")
    assert res.exit_code == 0
    for token in ("AAA long", "Momentum", "macro deploy", "Hyperliquid perps", "Nothing needs you"):
        assert token in res.output


def test_bare_group_runs_the_scan_and_json_is_strict(run: Any) -> None:
    assert "AAA" in run("crypto").output
    d = json.loads(run("--json", "crypto", "scan").output)
    assert d["signals"] and d["shadow"]["read_date"] == "2027-06-01"


def test_stage_open_close_tag_round_trip(run: Any, env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:  # noqa: F811
    from src.crypto_desk import paper_book as pb

    res = run("crypto", "stage", "AAA", "--taker", "--open", "--reason", "test")
    assert res.exit_code == 0 and "Opened on paper as #" in res.output
    pid = pb.list_positions(db_path=env["paper_db"])[0]["id"]
    assert "AAA long" in run("crypto", "book").output
    assert "closed" in run("crypto", "close", str(pid)).output
    bad = run("crypto", "close", str(pid))
    assert bad.exit_code == 1 and "not open" in bad.output
    real_tag, real_export = pb.tag_position, pb.export_tax_csv
    monkeypatch.setattr(pb, "tag_position", lambda *a, **k: real_tag(*a, db_path=env["paper_db"]))
    monkeypatch.setattr(pb, "export_tax_csv", lambda p: real_export(p, db_path=env["paper_db"]))
    assert run("crypto", "tag", str(pid), "good_process").exit_code == 0
    assert run("crypto", "tag", str(pid), "vibes").exit_code == 1
    out = tmp_path / "t.csv"
    assert "Wrote 1" in run("crypto", "export", str(out)).output and out.is_file()


def test_open_without_a_reason_against_a_gate_fails_and_shows_why(run: Any, env: Dict[str, Any]) -> None:  # noqa: F811
    px = env["client"].assets["ETH"].mark_px
    res = run("crypto", "plan", "ETH", "long", "--stop", str(px * 0.95), "--open")
    assert res.exit_code == 1 and "reason" in res.output and "Blocked by" in res.output


def test_stage_unknown_signal_exits_with_a_message(run: Any) -> None:
    res = run("crypto", "stage", "ZZZ")
    assert res.exit_code == 1 and "No current Momentum signal for ZZZ" in res.output


def test_market_outage_is_a_clean_failure(run: Any, env: Dict[str, Any]) -> None:  # noqa: F811
    env["client"].fail.add("meta")
    res = run("crypto", "scan")
    assert res.exit_code == 1 and "unavailable" in res.output and "Traceback" not in res.output


@pytest.mark.parametrize("sub", ["carry", "wallet", "board"])
def test_other_views_render(run: Any, sub: str) -> None:
    assert run("crypto", sub).exit_code == 0


def test_profile_command_saves_and_refuses_private_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = str(tmp_path / "p.json")
    real_load, real_save = profile_mod.load_crypto_profile, profile_mod.save_crypto_profile
    monkeypatch.setattr(profile_mod, "load_crypto_profile", lambda: real_load(path))
    monkeypatch.setattr(profile_mod, "save_crypto_profile", lambda p: real_save(p, path))
    ok = CliRunner().invoke(cli, ["crypto", "profile", "--bankroll", "5000", "--fee-tier", "1"])
    assert ok.exit_code == 0 and real_load(path).bankroll_usd == 5000.0
    bad = CliRunner().invoke(cli, ["crypto", "profile", "--wallet", "0x" + "1a" * 32])
    assert bad.exit_code == 1 and real_load(path).hl_wallet_address is None


def test_commands_cheatsheet_lists_the_crypto_desk() -> None:
    assert "opt crypto" in CliRunner().invoke(cli, ["--no-color", "commands"]).output


# ── Notify ────────────────────────────────────────────────────────────────

@pytest.fixture()
def notify(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Dict[str, Any]:  # noqa: F811
    sent: Dict[str, List[Any]] = {"discord": [], "toast": []}
    cfg: Dict[str, Any] = {"discord_ok": True, "toast_ok": True, "sent": sent, "state": str(tmp_path / "s.json")}
    monkeypatch.setattr(live_mod, "CryptoDesk", lambda: env["desk"])
    ev = AlertEvent("liq:BTC:CRITICAL", "CRITICAL", "LIQ_PROXIMITY", "BTC long: critical", "3% away", "opt crypto wallet")
    monkeypatch.setattr(alerts_mod, "detect_crypto_events", lambda snap: [ev])
    real_load, real_save = alerts_mod.load_state, alerts_mod.save_state
    monkeypatch.setattr(alerts_mod, "load_state", lambda: real_load(cfg["state"]))
    monkeypatch.setattr(alerts_mod, "save_state", lambda st: real_save(st, cfg["state"]))
    monkeypatch.setattr(notify_cli, "send_discord_embed", lambda e: sent["discord"].append(e) or cfg["discord_ok"])
    monkeypatch.setattr(
        notify_cli, "send_desktop_notification", lambda *a, **k: sent["toast"].append(a) or (cfg["toast_ok"], "t"))
    return cfg


def test_dry_run_previews_without_sending_or_consuming_the_alert(notify: Dict[str, Any]) -> None:
    res = CliRunner().invoke(cli, ["notify", "--crypto", "--dry-run"])
    assert res.exit_code == 0 and json.loads(res.output)["events_new"] == ["BTC long: critical"]
    assert notify["sent"] == {"discord": [], "toast": []} and not Path(notify["state"]).exists()


def test_alert_is_sent_once_then_cools_down(notify: Dict[str, Any]) -> None:
    assert "1 new of 1" in CliRunner().invoke(cli, ["notify", "--crypto"]).output
    assert "0 new of 1" in CliRunner().invoke(cli, ["notify", "--crypto"]).output
    assert len(notify["sent"]["discord"]) == 1 and len(notify["sent"]["toast"]) == 1


def test_failed_delivery_is_an_error_and_is_retried(notify: Dict[str, Any]) -> None:
    notify["discord_ok"] = notify["toast_ok"] = False
    assert CliRunner().invoke(cli, ["notify", "--crypto"]).exit_code == 1
    notify["toast_ok"] = True
    assert "1 new of 1" in CliRunner().invoke(cli, ["notify", "--crypto"]).output


# ── TUI ───────────────────────────────────────────────────────────────────

def _pilot(coro: Any) -> None:
    asyncio.run(coro)


async def _settle(pilot: Any, app: Any) -> None:
    for _ in range(600):
        await pilot.pause(0.05)
        if not app._busy and app.data is not None:
            break


@pytest.mark.parametrize("size", [(140, 44), (80, 24)])
def test_tui_scans_shows_tabs_and_stays_separate_from_the_tfsa_desk(env: Dict[str, Any], size: Any) -> None:  # noqa: F811
    from src.crypto_desk.tui import CryptoDeskApp
    from src.tui.app import DeskApp

    assert not issubclass(CryptoDeskApp, DeskApp)

    async def go() -> None:
        app = CryptoDeskApp(env["desk"])
        async with app.run_test(size=size) as pilot:
            await _settle(pilot, app)
            assert app.data is not None and app.data["signals"]
            table = app.query_one("#sig-table")
            assert table.row_count == len(app.data["signals"]) + len(app.data["carry"])
            for key, tab in (("2", "signals"), ("3", "carry"), ("4", "book"), ("5", "lab"), ("1", "desk")):
                await pilot.press(key)
                await pilot.pause()
                assert app.query_one("TabbedContent").active == tab

    _pilot(go())


def test_tui_stage_and_open_on_paper(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.tui import CryptoDeskApp, TicketScreen

    async def go() -> None:
        app = CryptoDeskApp(env["desk"], initial_tab="signals")
        async with app.run_test(size=(140, 44)) as pilot:
            await _settle(pilot, app)
            row = next(i for i, (_, coin, side) in enumerate(app._rows) if coin == "AAA")
            app.query_one("#sig-table").move_cursor(row=row)
            app.action_stage()
            for _ in range(600):
                await pilot.pause(0.05)
                if isinstance(app.screen, TicketScreen):
                    break
            assert isinstance(app.screen, TicketScreen)
            app.screen.query_one("#reason").value = "test"
            app.screen.query_one("#reason").focus()
            await pilot.press("enter")
            for _ in range(600):
                await pilot.pause(0.05)
                if app.data and app.data["paper"]["open"]:
                    break
            assert [p["coin"] for p in app.data["paper"]["open"]] == ["AAA"]

    _pilot(go())


def test_tui_reports_an_outage_without_crashing(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.tui import CryptoDeskApp

    async def go() -> None:
        env["client"].fail.add("meta")
        app = CryptoDeskApp(env["desk"])
        async with app.run_test(size=(120, 36)) as pilot:
            for _ in range(600):
                await pilot.pause(0.05)
                if not app._busy:
                    break
            assert "unavailable" in str(app.query_one("#status").render())

    _pilot(go())


# ── Views ─────────────────────────────────────────────────────────────────

def test_views_render_a_full_snapshot(env: Dict[str, Any]) -> None:  # noqa: F811
    d = snapshot_payload(env["desk"].refresh())
    for view in (r.header_text, r.signals_table, r.carry_table, r.vehicles_table, r.odds_table, r.book_table, r.wallet_table,
                 r.board_table, r.alerts_text, r.pipes_text):
        assert _plain(view(d)).strip()
    assert "untested" in _plain(r.board_table(d))
    assert "Results stay unread until 2027-06-01" in _plain(r.board_table(d))


@pytest.mark.parametrize("width", [60, 80, 120, 170, 220])
def test_no_terminal_width_ever_hides_a_signal_number(env: Dict[str, Any], width: int) -> None:  # noqa: F811
    d = snapshot_payload(env["desk"].refresh())
    s = next(x for x in d["signals"] if x["coin"] == "AAA")
    text = " ".join(_plain(r.signals_table(d), width).split())
    assert "\u2026" not in text
    for token in ("AAA long", f"{s['leverage']:.2f}x", r.px(s["entry_px"]), r.px(s["liq_px"]), r.usd(s["risk_usd"])):
        assert token in text
    for view in (r.book_table, r.carry_table, r.board_table, r.wallet_table, r.vehicles_table):
        assert "\u2026" not in _plain(view(d), width)


def test_redirected_windows_output_does_not_crash_on_rail_characters(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    monkeypatch.setattr(crypto_cli.sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))

    class Ctx:
        obj = {"no_color": True}

    rail = r.rail_text({"side": "long", "entry": 100.0, "stop": 95.0, "liq": 80.0}, 20)
    crypto_cli._show(Ctx(), {}, rail)  # type: ignore[arg-type]
    crypto_cli.sys.stdout.flush()
    assert "\u2588" in raw.getvalue().decode("utf-8")


def test_tui_status_line_is_not_covered_by_the_footer(env: Dict[str, Any]) -> None:  # noqa: F811
    from textual.widgets import Footer

    from src.crypto_desk.tui import CryptoDeskApp

    async def go() -> None:
        app = CryptoDeskApp(env["desk"], auto_scan=False)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.2)
            status, footer = app.query_one("#status").region, app.query_one(Footer).region
            assert status.height == 1 and not status.overlaps(footer)

    _pilot(go())


def test_record_logs_the_forward_sample_without_showing_any_result(run: Any) -> None:
    res = run("crypto", "record")
    assert res.exit_code == 0 and "logged in total" in res.output
    assert not any(w in res.output.lower() for w in ("pnl", "win", "return"))


def test_recorder_task_script_uses_the_supported_interpreter_and_can_be_removed() -> None:
    from src.paths import repo_path

    text = Path(repo_path("scripts/install_crypto_task.ps1")).read_text(encoding="utf-8")
    assert ".venv\\Scripts\\pythonw.exe" in text and "-Uninstall" in text and "crypto record" in text


def test_levels_cli_and_panel_render_with_side_totals(run: Any, env: Dict[str, Any]) -> None:  # noqa: F811
    from tests.crypto_desk.test_levels_live import wire

    wire(env)
    res = run("crypto", "levels", "aaa", "--no-map")
    assert res.exit_code == 0 and "AAA levels" in res.output and "Price ladder" in res.output
    out = env["desk"].coin_levels("AAA", with_map=True)
    rendered = _plain(r.levels_panel(out))
    assert "Hyperliquid within 6 ATR:" in rendered and "longs below" in rendered and "shorts above" in rendered
    sw = run("crypto", "sweeps", "--coins", "AAA")
    assert sw.exit_code == 0 and "Intraday Sweep & Reclaim radar" in sw.output
    assert "intraday-odds" in run("crypto", "--help").output
