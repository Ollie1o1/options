"""Dedicated Option B terminal app (`opt crypto tui` / `opt desk --crypto`).

Separate from the TFSA desk on purpose: its own keys, colours and data, sharing only the engine.
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, Dict, List, Optional, Tuple

from rich.console import RenderableType
from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import DataTable, Footer, Input, Static, TabbedContent, TabPane

from src.crypto_desk import paper_book as pb
from src.crypto_desk import render as r
from src.crypto_desk.live import CryptoDesk, DeskError
from src.crypto_desk.payload import snapshot_payload, ticket_payload
from src.crypto_desk.staging import CarryTicket, LeverageTicket

AUTO_REFRESH_SEC = 60.0


class TicketScreen(ModalScreen[Optional[str]]):
    """Shows a staged ticket; returns a reason (or an empty string) to open it, or None to cancel."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    TicketScreen { align: center middle; }
    TicketScreen > Vertical { width: 92%; max-width: 124; height: auto; max-height: 92%; background: #1c0f0c; border: solid #ffb03b; padding: 1 2; }
    TicketScreen VerticalScroll { height: auto; max-height: 28; }
    """

    def __init__(self, ticket: Dict[str, Any]) -> None:
        super().__init__()
        self.ticket = ticket
        self.hard = [g for g in ticket["gates"] if g["hard"]]
        self.soft = [g for g in ticket["gates"] if not g["hard"]]

    def compose(self) -> ComposeResult:
        with Vertical():
            with VerticalScroll():
                yield Static(r.ticket_panel(self.ticket))
            if self.hard:
                yield Static(Text("This ticket cannot be opened, even on paper. Esc to go back.", style=r.CRIMSON))
            elif self.soft:
                yield Input(placeholder="Why trade against this? Enter opens it on paper, Esc cancels.", id="reason")
            else:
                yield Input(placeholder="Enter opens it on paper, Esc cancels.", id="reason")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if self.soft and not event.value.strip():
            event.input.placeholder = "A reason is required for this ticket."
            return
        self.dismiss(event.value.strip())

    def action_cancel(self) -> None:
        self.dismiss(None)


class PromptScreen(ModalScreen[Optional[str]]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]
    DEFAULT_CSS = """
    PromptScreen { align: center middle; }
    PromptScreen > Vertical { width: 80%; max-width: 90; height: auto; background: #1c0f0c; border: solid #ffb03b; padding: 1 2; }
    """

    def __init__(self, title: str, placeholder: str) -> None:
        super().__init__()
        self.title_text, self.placeholder = title, placeholder

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.title_text)
            yield Input(placeholder=self.placeholder, id="value")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip())

    def action_cancel(self) -> None:
        self.dismiss(None)


class CryptoDeskApp(App[None]):
    """Five-tab crypto cockpit."""

    TITLE = "Crypto desk"
    ENABLE_COMMAND_PALETTE = False
    BINDINGS = [
        Binding("1", "tab('desk')", "Desk", show=False),
        Binding("2", "tab('signals')", "Signals", show=False),
        Binding("3", "tab('carry')", "Carry", show=False),
        Binding("4", "tab('book')", "Book", show=False),
        Binding("5", "tab('lab')", "Lab", show=False),
        Binding("s", "scan", "Scan"),
        Binding("enter", "stage", "Stage", priority=False),
        Binding("p", "plan", "Plan a trade"),
        Binding("x", "close_position", "Close paper"),
        Binding("g", "tag", "Tag closed"),
        Binding("q", "quit", "Quit"),
    ]
    CSS = """
    Screen { background: #130907; color: #ecd5bd; }
    #ribbon { dock: top; height: 1; background: #271510; padding: 0 1; }
    #status { height: 1; background: #271510; color: #b08f7b; padding: 0 1; }
    TabbedContent { height: 1fr; }
    Tabs { background: #1c0f0c; }
    Tab { color: #b08f7b; }
    Tab.-active { color: #fff1e0; text-style: bold; }
    Tabs:focus Tab.-active { background: #4a271d; color: #fff1e0; }
    Input { background: #130907; border: tall #4a271d; }
    Input:focus { border: tall #ffb03b; }
    Underline > .underline--bar { color: #ffb03b; background: #4a271d; }
    VerticalScroll { padding: 1 2; }
    .block { margin-bottom: 1; height: auto; }
    DataTable { height: auto; max-height: 18; background: #130907; }
    DataTable > .datatable--header { background: #1c0f0c; color: #b08f7b; }
    DataTable > .datatable--cursor { background: #4a271d; color: #fff1e0; }
    Footer { background: #1c0f0c; }
    """

    def __init__(self, desk: Optional[CryptoDesk] = None, *, auto_scan: bool = True, initial_tab: str = "desk") -> None:
        super().__init__()
        self.desk = desk if desk is not None else CryptoDesk()
        self.auto_scan = auto_scan
        self.initial_tab = initial_tab
        self.data: Optional[Dict[str, Any]] = None
        self._busy = False
        self._rows: List[Tuple[str, str, Optional[str]]] = []

    # ── Layout ────────────────────────────────────────────────────────────

    def compose(self) -> ComposeResult:
        yield Static("Crypto desk", id="ribbon")
        with TabbedContent(initial=self.initial_tab):
            with TabPane("1 Desk", id="desk"):
                with VerticalScroll():
                    for name in ("desk-alerts", "desk-book", "desk-signals", "desk-risk", "desk-pipes"):
                        yield Static("", id=name, classes="block")
            with TabPane("2 Signals", id="signals"):
                with VerticalScroll():
                    yield DataTable(id="sig-table", cursor_type="row", zebra_stripes=False)
                    yield Static("", id="sig-detail", classes="block")
            with TabPane("3 Carry and options", id="carry"):
                with VerticalScroll():
                    for name in ("carry-table", "carry-vehicles", "carry-odds"):
                        yield Static("", id=name, classes="block")
            with TabPane("4 Book", id="book"):
                with VerticalScroll():
                    for name in ("book-paper", "book-wallet"):
                        yield Static("", id=name, classes="block")
            with TabPane("5 Lab", id="lab"):
                with VerticalScroll():
                    yield Static("", id="lab-board", classes="block")
        yield Static("", id="status")
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#sig-table", DataTable).add_columns("Coin", "Playbook", "Tier", "Rail", "Lev", "Liq away", "Risk", "EV", "Blocked by")
        if self.auto_scan:
            self.action_scan()
            self.set_interval(AUTO_REFRESH_SEC, self.action_scan)
        else:
            self.status("Press s to scan the market.")

    def status(self, text: str, *, bad: bool = False) -> None:
        self.query_one("#status", Static).update(Text(text, style=r.CRIMSON if bad else ""))

    # ── Scan ──────────────────────────────────────────────────────────────

    def action_scan(self) -> None:
        if self._busy:
            return
        self._busy = True
        self.status("Scanning the market. The first scan takes about a minute, later ones seconds.")
        self.run_worker(self._scan(), exclusive=True, group="scan")

    async def _scan(self) -> None:
        try:
            await asyncio.to_thread(self.desk.refresh, force=True)
            self.reload()
            self.status("Scanned. Enter stages a signal, p plans your own trade, x closes a paper position.")
        except DeskError as exc:
            self.status(str(exc), bad=True)
        except Exception as exc:
            self.status(f"The scan failed: {type(exc).__name__}", bad=True)
        finally:
            self._busy = False

    def reload(self) -> None:
        """Redraw every tab from the engine's last snapshot."""
        snap = self.desk.last
        if snap is None:
            return
        closed = pb.list_positions(status=("closed",), db_path=self.desk.paper_db)[:50]
        self.data = d = snapshot_payload(snap, closed)
        views: Dict[str, RenderableType] = {
            "ribbon": r.header_text(d), "desk-alerts": r.alerts_text(d), "desk-book": r.book_table(d),
            "desk-signals": r.decision_board(d, show_all=True), "desk-risk": r.high_risk_table(d), "desk-pipes": r.pipes_text(d),
            "carry-table": r.carry_table(d), "carry-vehicles": r.vehicles_table(d), "carry-odds": r.odds_table(d),
            "book-paper": r.book_table(d), "book-wallet": r.wallet_table(d), "lab-board": r.board_table(d),
        }
        for name, view in views.items():
            self.query_one(f"#{name}", Static).update(view)
        table = self.query_one("#sig-table", DataTable)
        cursor = table.cursor_row
        table.clear()
        self._rows = []
        for s in d["signals"]:
            self._rows.append((s["playbook_id"], s["coin"], s["side"]))
            table.add_row(
                Text(f"{s['coin']} {s['side']}", style="bold"), s["playbook"], r.tier_text(s["tier"]), r.rail_text(s["rail"], 20),
                f"{s['leverage']:.2f}x", Text(r.pct(s["liq_dist_frac"], 0), style=r.CRIMSON), r.usd(s["risk_usd"]),
                Text(r.susd(s["maker_ev_usd"]), style=r.signed_style(s["maker_ev_usd"])), r.gates_text(s["gates"]),
            )
        for o in (*d["carry"], *d["persistent_carry"]):
            self._rows.append((o["playbook_id"], o["coin"], None))
            table.add_row(
                Text(f"{o['coin']} carry", style="bold"), o["playbook"], r.tier_text(o["tier"]), "", "",
                Text(r.pct(o["perp_liq_dist_frac"], 0), style=r.CRIMSON), "", r.spct(o["net_capital_apr"]), r.gates_text(o["gates"]),
            )
        if self._rows and cursor is not None:
            table.move_cursor(row=min(cursor, len(self._rows) - 1))

    # ── Actions ───────────────────────────────────────────────────────────

    def action_tab(self, name: str) -> None:
        self.query_one(TabbedContent).active = name

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if self.data is None or event.cursor_row >= len(self._rows):
            return
        pid, coin, side = self._rows[event.cursor_row]
        pool = self.data["signals"] if side is not None else [*self.data["carry"], *self.data["persistent_carry"]]
        row = next((x for x in pool if x["coin"] == coin and x["playbook_id"] == pid), None)
        self.query_one("#sig-detail", Static).update(Text(row["rationale"] if row else "", style=r.MUTED))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        self.action_stage()

    def action_stage(self) -> None:
        table = self.query_one("#sig-table", DataTable)
        if not self._rows or table.cursor_row is None or table.cursor_row >= len(self._rows):
            self.status("No signal to stage.", bad=True)
            return
        pid, coin, side = self._rows[table.cursor_row]
        self._stage_with(lambda: self.desk.stage(pid, coin, side=side))

    def _stage_with(self, build: Callable[[], Any]) -> None:
        async def work() -> None:
            try:
                ticket: LeverageTicket | CarryTicket = await asyncio.to_thread(build)
            except (DeskError, ValueError) as exc:
                self.status(str(exc), bad=True)
                return
            reason = await self.push_screen_wait(TicketScreen(ticket_payload(ticket)))
            if reason is None:
                return
            try:
                pid = await asyncio.to_thread(self.desk.open_paper, ticket.ticket_id, override_reason=reason or None)
            except (DeskError, pb.PaperBookError) as exc:
                self.status(str(exc), bad=True)
                return
            self.reload()
            self.status(f"Opened on paper as #{pid}.")

        self.run_worker(work(), group="stage")

    def action_plan(self) -> None:
        async def work() -> None:
            raw = await self.push_screen_wait(
                PromptScreen("Plan your own trade: coin, side, stop price, optional target", "BTC long 58000 66000")
            )
            if not raw:
                return
            parts = raw.split()
            try:
                coin, side, stop = parts[0], parts[1].lower(), float(parts[2])
                target = float(parts[3]) if len(parts) > 3 else None
            except (IndexError, ValueError):
                self.status("Use: coin side stop [target], for example BTC long 58000.", bad=True)
                return
            self._stage_with(lambda: self.desk.stage_manual(coin, side, stop_px=stop, target_px=target))

        self.run_worker(work(), group="plan")

    def action_close_position(self) -> None:
        async def work() -> None:
            raw = await self.push_screen_wait(PromptScreen("Close which paper position?", "number, then an optional tag"))
            if not raw:
                return
            parts = raw.split()
            try:
                out = await asyncio.to_thread(self.desk.close_paper, int(parts[0]), tag=parts[1] if len(parts) > 1 else None)
            except (DeskError, pb.PaperBookError, ValueError) as exc:
                self.status(str(exc), bad=True)
                return
            self.reload()
            self.status(f"#{parts[0]} {out['status']}. Result {r.susd(out['realized_pnl_usd'])}.")

        self.run_worker(work(), group="close")

    def action_tag(self) -> None:
        async def work() -> None:
            raw = await self.push_screen_wait(
                PromptScreen(f"Tag a closed trade: number and one of {', '.join(pb.CLOSE_TAGS)}", "12 good_process")
            )
            if not raw:
                return
            parts = raw.split(maxsplit=2)
            try:
                self.desk.tag_paper(int(parts[0]), parts[1] if len(parts) > 1 else "", parts[2] if len(parts) > 2 else "")
            except (pb.PaperBookError, ValueError) as exc:
                self.status(str(exc), bad=True)
                return
            self.reload()
            self.status(f"Tagged #{parts[0]}.")

        self.run_worker(work(), group="tag")


def run_crypto_tui(initial_tab: str = "desk") -> None:
    CryptoDeskApp(initial_tab=initial_tab).run()


__all__ = ["CryptoDeskApp", "PromptScreen", "TicketScreen", "run_crypto_tui"]
