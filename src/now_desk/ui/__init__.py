"""The front page, compiled from its fragments into one `NOW_HTML` with the shared chrome inlined."""
from __future__ import annotations

from src.now_desk.ui.js_now import JS_NOW
from src.now_desk.ui.js_positions import JS_POSITIONS
from src.now_desk.ui.shell import JS_BOOT, JS_CORE, SHELL_BODY, SHELL_HEAD, SHELL_TAIL, STYLES
from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js
from src.web_nav import with_nav

PAGE_PARTS = (SHELL_HEAD, STYLES, SHELL_BODY, JS_CORE, JS_NOW, JS_POSITIONS, JS_BOOT, SHELL_TAIL)


def build_now_html() -> str:
    page = "".join(PAGE_PARTS).replace("/*SHARED_CSS*/", SHARED_CSS).replace("/*UI_KIT_JS*/", UI_KIT_JS)
    return with_nav(page.replace("/*THEME_JS*/", theme_js("decision-hub-theme")), "now")


NOW_HTML = build_now_html()

__all__ = ["PAGE_PARTS", "NOW_HTML", "build_now_html"]
