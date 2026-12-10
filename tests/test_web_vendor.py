"""The vendored TradingView Lightweight Charts file: pinned, licensed, and served at one versioned URL by both servers."""
from __future__ import annotations

import hashlib
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Tuple

import pytest

from src import web_vendor as wv


def test_the_vendored_file_is_the_pinned_release() -> None:
    got = wv.vendor_asset(wv.LWC_URL)
    assert got is not None
    assert hashlib.sha256(got.body).hexdigest() == wv.LWC_SHA256
    assert got.body.lstrip().startswith(b"/*!") and b"Lightweight Charts\xe2\x84\xa2 v5.4.0" in got.body[:300]
    assert got.content_type == "application/javascript; charset=utf-8"
    assert got.headers["Cache-Control"] == "public, max-age=31536000, immutable"
    assert got.headers["X-Content-Type-Options"] == "nosniff"


def test_the_url_names_the_version_so_a_browser_cache_can_never_serve_a_stale_copy() -> None:
    assert wv.LWC_VERSION == "5.4.0"
    assert wv.LWC_URL == "/static/vendor/lightweight-charts-5.4.0.js"


@pytest.mark.parametrize("path", [
    "/static/vendor/lightweight-charts-5.3.0.js",
    "/static/vendor/../web_vendor.py",
    "/static/vendor/%2e%2e/web_vendor.py",
    "/static/vendor/lightweight-charts-5.4.0.js?x=1",
    "/static/vendor/",
    "/static/vendor/LIGHTWEIGHT_CHARTS_LICENSE.txt",
    "",
])
def test_only_the_exact_url_is_served(path: str) -> None:
    assert wv.vendor_asset(path) is None


def test_the_licence_ships_beside_the_file() -> None:
    lic = Path(wv.__file__).resolve().parent / "vendor" / "LIGHTWEIGHT_CHARTS_LICENSE.txt"
    assert "Apache License" in lic.read_text(encoding="utf-8")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get(url: str) -> Tuple[int, Any, bytes]:
    for _ in range(50):
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read()
        except urllib.error.URLError:
            threading.Event().wait(0.1)
    raise AssertionError("server did not start")


def test_the_stdlib_server_serves_it_and_nothing_beside_it() -> None:
    from src import web_terminal

    port = _free_port()
    threading.Thread(target=web_terminal.serve_web_terminal, kwargs={"port": port}, daemon=True).start()
    status, headers, body = _get(f"http://127.0.0.1:{port}{wv.LWC_URL}")
    assert status == 200 and hashlib.sha256(body).hexdigest() == wv.LWC_SHA256
    assert headers["Content-Type"] == "application/javascript; charset=utf-8"
    assert headers["Cache-Control"] == "public, max-age=31536000, immutable"
    assert _get(f"http://127.0.0.1:{port}/static/vendor/lightweight-charts-5.3.0.js")[0] == 404


def test_the_fastapi_app_serves_it() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api import app

    resp = TestClient(app).get(wv.LWC_URL)
    assert resp.status_code == 200 and hashlib.sha256(resp.content).hexdigest() == wv.LWC_SHA256
    assert TestClient(app).get("/static/vendor/lightweight-charts-5.3.0.js").status_code == 404
