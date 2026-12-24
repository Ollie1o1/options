"""The /decide page, compiled from its fragments into one `DECIDE_HTML`.

One `<script>` tag, no external asset: the shared chrome (`src/web_chrome.py`) and the fan chart
(`src/ui_fan_chart.py`) are inlined through the same placeholders the page always used. `PAGE_PARTS` is the page
in order; each fragment module holds one area.
"""
from __future__ import annotations

from src.ui_fan_chart import FAN_CSS, FAN_JS
from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js
from src.web_nav import with_nav
from src.decision_hub.ui.js_cost_check import JS_COST_CHECK
from src.decision_hub.ui.js_core import JS_CORE, JS_TABS_EVENTS, JS_BOOT
from src.decision_hub.ui.js_eval_answer import EVAL_ANSWER_CSS, JS_EVAL_ANSWER
from src.decision_hub.ui.js_eval_scorecard import JS_EVAL_SCORECARD, JS_COMMAND_PALETTE
from src.decision_hub.ui.js_thesis_finder import JS_THESIS_FINDER
from src.decision_hub.ui.shell import SHELL_HEAD, SHELL_BODY, SHELL_TAIL
from src.decision_hub.ui.styles import STYLES

PAGE_PARTS = (SHELL_HEAD, STYLES, EVAL_ANSWER_CSS, SHELL_BODY, JS_CORE, JS_THESIS_FINDER, JS_COST_CHECK, JS_EVAL_ANSWER, JS_EVAL_SCORECARD, JS_TABS_EVENTS, JS_COMMAND_PALETTE, JS_BOOT, SHELL_TAIL)


def build_decide_html() -> str:
    """Join the fragments and inline the shared CSS/JS, the fan chart and the theme switcher."""
    page = "".join(PAGE_PARTS).replace("/*SHARED_CSS*/", SHARED_CSS).replace("/*FAN_CSS*/", FAN_CSS).replace("/*UI_KIT_JS*/", UI_KIT_JS).replace("/*FAN_JS*/", FAN_JS).replace("/*THEME_JS*/", theme_js("decision-hub-theme"))
    return with_nav(page, "decide")


DECIDE_HTML = build_decide_html()

__all__ = ["PAGE_PARTS", "DECIDE_HTML", "build_decide_html"]
