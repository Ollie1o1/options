"""`src/web_terminal.py` split into `src/web_desk/` (roadmap 2026-12-14, Phase 3A): zero behaviour change.

The page compiled from fragments was checked byte for byte against the pre-split `TERMINAL_HTML` when the split was
made; these tests keep the properties that check relied on.
"""
from __future__ import annotations

import inspect
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import src.web_terminal as facade
from src.web_desk import builders, server, ui


def test_the_facade_serves_the_same_objects_as_the_package() -> None:
    assert facade.TERMINAL_HTML is ui.TERMINAL_HTML
    assert facade.serve_web_terminal is server.serve_web_terminal
    assert facade.build_reports_index_html is server.build_reports_index_html
    public = [n for n, f in inspect.getmembers(builders, inspect.isfunction)
              if f.__module__ == builders.__name__ and not n.startswith("_")]
    assert len(public) >= 30
    for name in public:
        assert getattr(facade, name) is getattr(builders, name), name
        assert name in facade.__all__, name


def test_the_facade_stays_thin() -> None:
    lines = Path(facade.__file__).read_text(encoding="utf-8").count("\n")
    assert lines < 200, lines


def test_the_page_is_rebuilt_identically_from_its_parts() -> None:
    assert ui.build_terminal_html() == ui.TERMINAL_HTML
    joined = "".join(ui.PAGE_PARTS)
    assert joined.startswith("<!doctype html>") and joined.rstrip().endswith("</html>")
    for placeholder in ("/*SHARED_CSS*/", "/*THEME_JS*/", "/*UI_KIT_JS*/"):
        assert joined.count(placeholder) == 1, placeholder
        assert placeholder not in ui.TERMINAL_HTML


def test_one_script_tag_and_no_external_assets() -> None:
    html = ui.TERMINAL_HTML
    assert html.count("<script") == 1 and html.count("</script>") == 1
    assert not re.search(r"""<(script|link|img)[^>]+(src|href)\s*=\s*["']?(https?:)?//""", html, re.I)
    assert not re.search(r"cdn\.|unpkg\.com|jsdelivr|googleapis", html, re.I)


def test_the_page_script_parses(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    js = tmp_path / "desk.js"
    js.write_text(ui.TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    res = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]


def test_replacing_a_builder_on_the_facade_still_changes_the_warm_start(monkeypatch) -> None:
    calls: list = []
    monkeypatch.setattr(facade, "build_desk_overview", lambda: calls.append("overview"))
    monkeypatch.setattr(facade, "build_desk_options_intel", lambda: calls.append("intel"))
    queued: list = []
    facade.warm_desk_caches(run_async=queued.append)
    queued[0]()
    assert calls == ["overview", "intel"]
