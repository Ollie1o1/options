"""The /crypto page, compiled from its fragments into one `CRYPTO_HTML`.

One `<script>` tag, no external asset: the shared chrome (`src/web_chrome.py`) and the fan chart
(`src/ui_fan_chart.py`) are inlined through the same placeholders the page always used. `PAGE_PARTS` is the page
in order; each fragment module holds one area.
"""
from __future__ import annotations

from src.ui_fan_chart import FAN_CSS, FAN_JS
from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js
from src.web_nav import with_nav
from src.crypto_desk.ui.js_core import JS_CORE, JS_TABS_EVENTS, JS_BOOT
from src.crypto_desk.ui.js_coin import JS_COIN
from src.crypto_desk.ui.js_desk_book import JS_DESK_BOOK
from src.crypto_desk.ui.js_levels import JS_LEVELS_CHART
from src.crypto_desk.ui.js_levels_plan import JS_LEVELS_PLAN
from src.crypto_desk.ui.js_odds import JS_ODDS
from src.crypto_desk.ui.js_price_map import JS_PRICE_MAP
from src.crypto_desk.ui.js_replay import JS_REPLAY, JS_COMMAND_PALETTE
from src.crypto_desk.ui.shell import SHELL_HEAD, SHELL_BODY, SHELL_TAIL
from src.crypto_desk.ui.styles import STYLES

PAGE_PARTS = (SHELL_HEAD, STYLES, SHELL_BODY, JS_CORE, JS_DESK_BOOK, JS_ODDS, JS_LEVELS_CHART, JS_PRICE_MAP, JS_LEVELS_PLAN, JS_COIN, JS_REPLAY, JS_TABS_EVENTS, JS_COMMAND_PALETTE, JS_BOOT, SHELL_TAIL)


def build_crypto_html() -> str:
    """Join the fragments and inline the shared CSS/JS, the fan chart and the theme switcher."""
    page = "".join(PAGE_PARTS).replace("/*SHARED_CSS*/", SHARED_CSS).replace("/*FAN_CSS*/", FAN_CSS).replace("/*UI_KIT_JS*/", UI_KIT_JS).replace("/*FAN_JS*/", FAN_JS).replace("/*THEME_JS*/", theme_js("crypto-desk-theme"))
    return with_nav(page, "crypto")


CRYPTO_HTML = build_crypto_html()

__all__ = ["PAGE_PARTS", "CRYPTO_HTML", "build_crypto_html"]
