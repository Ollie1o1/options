"""Startup readiness & zero-404 checks for `opt web` (`src/cli/main.py`, `src/web_terminal.py`, `src/api.py`)."""
from __future__ import annotations

import http.server
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from src.cli.main import _wait_for_health


def test_wait_for_health_blocks_until_server_answers_ok() -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv_holder: list[http.server.HTTPServer] = []

    def _delayed_start() -> None:
        time.sleep(0.25)
        srv = http.server.HTTPServer(("127.0.0.1", port), _Handler)
        srv_holder.append(srv)
        srv.serve_forever()

    t = threading.Thread(target=_delayed_start, daemon=True)
    t.start()
    try:
        t0 = time.monotonic()
        assert _wait_for_health("127.0.0.1", port, timeout_sec=3.0, poll_sec=0.05) is True
        assert time.monotonic() - t0 >= 0.20, "must wait until the server actually comes up"
    finally:
        if srv_holder:
            srv_holder[0].shutdown()
            srv_holder[0].server_close()


def test_wait_for_health_returns_false_when_server_never_starts() -> None:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    assert _wait_for_health("127.0.0.1", port, timeout_sec=0.2, poll_sec=0.05) is False


def test_serve_web_terminal_serves_favicon_without_404() -> None:
    from src import web_terminal

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    t = threading.Thread(
        target=web_terminal.serve_web_terminal,
        kwargs={"host": "127.0.0.1", "port": port},
        daemon=True,
    )
    t.start()
    assert _wait_for_health("127.0.0.1", port, timeout_sec=3.0, poll_sec=0.05) is True

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/favicon.ico", timeout=2.0) as resp:
        assert int(resp.status) == 200
        assert "svg" in (resp.headers.get("Content-Type") or "")
        assert b"<svg" in resp.read()


def test_fastapi_crypto_route_hands_the_query_string_to_the_crypto_app(monkeypatch: Any) -> None:
    # `opt web` serves /crypto through FastAPI; the 15M/5M candle buttons, intraday odds and plan cards read
    # their parameters from the query string, so dropping it silently serves the wrong answer.
    import pytest

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import src.crypto_desk.web as crypto_web
    from src.api import app

    seen: list[str] = []

    class _Recorder:
        def handle(self, method: str, raw_path: str, *, headers: Any, body: bytes = b"") -> Any:
            seen.append(raw_path)
            return crypto_web.Reply(200, b"{}")

    monkeypatch.setattr(crypto_web, "get_app", lambda: _Recorder())
    resp = TestClient(app).get("/crypto/api/candles/BTC?interval=15m")
    assert resp.status_code == 200
    assert seen == ["/crypto/api/candles/BTC?interval=15m"]


def test_api_routes_include_root_favicon_and_crypto_query_string() -> None:
    src_api = Path(__file__).resolve().parent.parent / "src" / "api.py"
    text = src_api.read_text(encoding="utf-8")
    assert '@app.get("/", response_class=HTMLResponse)' in text
    assert '@app.get("/favicon.ico")' in text
    crypto_block = text.split("async def crypto_desk_route", 1)[1].split("async def decision_hub_route", 1)[0]
    assert "request.url.query" in crypto_block


def test_web_cmd_supports_crypto_and_decide_route_flags(monkeypatch: Any) -> None:
    import webbrowser
    from click.testing import CliRunner

    import src.cli.main as cli_main

    opened: list[str] = []
    monkeypatch.setattr(cli_main, "_resolve_web_port", lambda host, port: (8000, True))
    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url) or True)

    runner = CliRunner()
    for args, expected in [
        (["web"], "http://127.0.0.1:8000/desk"),
        (["web", "--crypto"], "http://127.0.0.1:8000/crypto"),
        (["web", "--decide"], "http://127.0.0.1:8000/decide"),
    ]:
        opened.clear()
        res = runner.invoke(cli_main.cli, args, obj={})
        assert res.exit_code == 0, res.output
        assert opened == [expected]

