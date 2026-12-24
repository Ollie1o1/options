"""Module-size guardrail for the web cockpit pages (roadmap 2026-12-14, Phase 3B).

The three pages were split out of monoliths (4,930 / 3,494 / 2,149 lines) into fragment packages. These tests keep
them split: no UI module grows past the budget, and each compiled page stays one document with exactly one
`<script>` block that parses.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

from src.paths import repo_path

LINE_BUDGET = 1200
UI_DIRS = ("src/web_desk", "src/crypto_desk/ui", "src/decision_hub/ui", "src/now_desk")
FACADES = ("src/web_terminal.py", "src/crypto_desk/web_page.py", "src/decision_hub/web_page.py")


def _budgeted_files() -> list:
    files = [Path(repo_path(f)) for f in FACADES]
    for folder in UI_DIRS:
        files += sorted(Path(repo_path(folder)).rglob("*.py"))
    return files


def _pages() -> dict:
    from src.crypto_desk import ui as crypto_ui
    from src.decision_hub import ui as decide_ui
    from src.now_desk import ui as now_ui
    from src.web_desk import ui as desk_ui

    return {"desk": (desk_ui, desk_ui.TERMINAL_HTML, desk_ui.build_terminal_html),
            "crypto": (crypto_ui, crypto_ui.CRYPTO_HTML, crypto_ui.build_crypto_html),
            "decide": (decide_ui, decide_ui.DECIDE_HTML, decide_ui.build_decide_html),
            "now": (now_ui, now_ui.NOW_HTML, now_ui.build_now_html)}


def test_every_ui_module_stays_under_the_line_budget() -> None:
    files = _budgeted_files()
    assert len(files) >= 20
    over = {str(f.relative_to(repo_path("."))): n for f in files
            if (n := f.read_text(encoding="utf-8").count("\n")) > LINE_BUDGET}
    assert over == {}, f"split these before they grow past {LINE_BUDGET} lines: {over}"


@pytest.mark.parametrize("facade, const", [("src.web_terminal", "TERMINAL_HTML"),
                                           ("src.crypto_desk.web_page", "CRYPTO_HTML"),
                                           ("src.decision_hub.web_page", "DECIDE_HTML")])
def test_the_facades_reexport_the_compiled_pages(facade: str, const: str) -> None:
    import importlib

    module: ModuleType = importlib.import_module(facade)
    page = {"TERMINAL_HTML": "desk", "CRYPTO_HTML": "crypto", "DECIDE_HTML": "decide"}[const]
    assert getattr(module, const) is _pages()[page][1]


@pytest.mark.parametrize("page", ["desk", "crypto", "decide"])
def test_each_page_is_one_document_with_one_script_block(page: str) -> None:
    package, html, build = _pages()[page]
    assert build() == html
    assert html.startswith("<!doctype html>") and html.rstrip().endswith("</html>")
    assert html.count("<script") == 1 and html.count("</script>") == 1
    assert "/*" + "SHARED_CSS*/" not in html and "/*" + "THEME_JS*/" not in html and "/*" + "UI_KIT_JS*/" not in html
    assert len(package.PAGE_PARTS) >= 8


@pytest.mark.parametrize("page", ["desk", "crypto", "decide"])
def test_each_page_script_parses(page: str, tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    html = _pages()[page][1]
    js = tmp_path / f"{page}.js"
    js.write_text(html.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    res = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
