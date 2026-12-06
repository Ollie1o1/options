"""The shared fan chart: drawn at its real width, labels never overlap, both pages use the same code."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.web_page import DECIDE_HTML
from src.ui_fan_chart import FAN_CSS, FAN_JS

NODE = shutil.which("node")

_STUBS = r"""
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const window = {addEventListener() {}};
const document = {getElementById() { return null; }};
const requestAnimationFrame = () => 0;
"""


def _spec(price: float, stop: float, p10: float) -> dict:
    fan = []
    for i in range(6):
        w = price * 0.02 * i
        fan.append({"date": f"2026-12-{10 + i:02d}", "p025": price - 2 * w, "p10": price - w if i < 5 else p10,
                    "p25": price - w / 2, "p50": price, "p75": price + w / 2, "p90": price + w, "p975": price + 2 * w})
    tape = [{"date": f"2026-11-{1 + i:02d}", "close": price * (1 + 0.01 * ((i % 5) - 2))} for i in range(25)]
    return {"tape": tape, "fan": fan, "price": price, "nowLabel": "NOW", "lineColor": "var(--long)",
            "events": [{"date": "2026-12-12", "label": "FOMC", "color": "var(--amber)"},
                       {"date": "2026-12-13", "label": "CPI", "color": "var(--amber)"}],
            "levels": [{"val": stop, "label": "STOP", "color": "var(--warn)", "dash": "4,3"}]}


def _render(spec: dict, widths: list[int], tmp_path: Path) -> list[str]:
    script = _STUBS + FAN_JS + f"\nconst spec = {json.dumps(spec)};\n" + \
        f"console.log(JSON.stringify({json.dumps(widths)}.map(w => fanSvg(spec, w))));\n"
    js = tmp_path / "fan.js"
    js.write_text(script, encoding="utf-8")
    res = subprocess.run([NODE, str(js)], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(res.stdout)


def test_both_pages_embed_the_shared_chart_once():
    for html in (DECIDE_HTML, CRYPTO_HTML):
        assert "/*FAN_JS*/" not in html and "/*FAN_CSS*/" not in html
        assert html.count("function fanSvg(") == 1
        assert FAN_CSS.splitlines()[0] in html


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_stop_next_to_band_edge_is_moved_apart_and_svg_has_real_width(tmp_path: Path):
    # A stop a hair below the 80% low edge: the case that used to print one label on top of the other.
    narrow_ok, wide = _render(_spec(728.08, 691.68, 693.80), [640, 1400], tmp_path)
    for svg, w in ((narrow_ok, 640), (wide, 1400)):
        assert f'width="{w}"' in svg and f'viewBox="0 0 {w} ' in svg
        right = re.findall(r'<text x="[\d.]+" y="([\d.]+)" style="fill:[^"]+">(80% |STOP )', svg)
        ys = sorted(float(y) for y, _ in right)
        assert len(ys) == 3
        assert all(b - a >= 12.9 for a, b in zip(ys, ys[1:])), ys
        # FOMC and CPI one day apart: one joined label when they would collide, two separate labels when there is room.
        if w == 640:
            assert "FOMC · CPI" in svg
        else:
            xs = [float(x) for x in re.findall(r'<text x="([\d.]+)" y="[\d.]+" text-anchor="middle"[^>]*>(?:FOMC|CPI)<', svg)]
            assert len(xs) == 2 and abs(xs[1] - xs[0]) > 3.5 * 6.6  # wider than half of both labels
        assert "$691.68" in svg and "$693.80" in svg


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_liquidation_legend_only_when_there_is_a_liquidation_price(tmp_path: Path):
    spec = _spec(46000.0, 42000.0, 39700.0)
    script = _STUBS + FAN_JS + f"\nconst spec = {json.dumps(spec)};\n" + \
        "console.log(JSON.stringify([fanChart(spec), fanChart({...spec, zone: {val: 31000, side: 'long', " \
        "color: 'var(--crimson)', label: 'Liquidation zone', tag: 'LIQ'}})]));\n"
    js = tmp_path / "legend.js"
    js.write_text(script, encoding="utf-8")
    without, with_zone = json.loads(subprocess.run([NODE, str(js)], capture_output=True, text=True, encoding="utf-8", check=True).stdout)
    assert "Liquidation zone" not in without
    assert "Liquidation zone" in with_zone and "LIQ $31,000.00" in with_zone
