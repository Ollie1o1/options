"""The /desk page, compiled from its fragments into one `TERMINAL_HTML`.

One `<script>` tag, no external CDN: the shared chrome (`src/web_chrome.py`) is inlined through the same
placeholders the page always used. `PAGE_PARTS` is the page in order; each fragment module holds one area.
"""
from __future__ import annotations

from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js
from src.web_nav import with_nav
from src.web_desk.ui.js_book_forensics import JS_BOOK_ENTRY, JS_BOOK_EXEC_FORENSICS
from src.web_desk.ui.js_core import JS_CORE, JS_LOAD_ALL, JS_BOOT
from src.web_desk.ui.js_costs import COSTS_PANE, JS_COSTS
from src.web_desk.ui.js_mission_lab import JS_MISSION_LAB
from src.web_desk.ui.js_options_hub import JS_OPTIONS_HUB
from src.web_desk.ui.js_radar import JS_LIVE_SANDBOX, JS_CARD_RRG_RADAR, JS_DISCOVER
from src.web_desk.ui.js_today import JS_TODAY
from src.web_desk.ui.shell import SHELL_HEAD, SHELL_BODY, SHELL_TAIL
from src.web_desk.ui.styles import STYLES

PAGE_PARTS = (SHELL_HEAD, STYLES, SHELL_BODY, JS_CORE, JS_TODAY, JS_LIVE_SANDBOX, JS_BOOK_ENTRY, JS_CARD_RRG_RADAR, JS_LOAD_ALL, JS_MISSION_LAB, JS_BOOK_EXEC_FORENSICS, JS_OPTIONS_HUB, JS_DISCOVER, JS_COSTS, JS_BOOT, SHELL_TAIL)


def build_terminal_html() -> str:
    """Join the fragments and inline the shared CSS, theme switcher and UI kit."""
    page = "".join(PAGE_PARTS).replace("/*SHARED_CSS*/", SHARED_CSS).replace(
        "/*THEME_JS*/", theme_js("desk-bloomberg-theme", fn_name="cycleTheme", btn_id="b-theme")
    ).replace("/*UI_KIT_JS*/", UI_KIT_JS).replace("<!--COSTS_PANE-->\n", COSTS_PANE)
    return with_nav(page, "desk", onclick="openTab('{tab}')")


TERMINAL_HTML = build_terminal_html()

__all__ = ["PAGE_PARTS", "TERMINAL_HTML", "build_terminal_html"]
