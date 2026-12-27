"""The stdlib HTTP server for /desk: routes, the reports index and the favicon.

Moved verbatim from `src/web_terminal.py`, which still re-exports `serve_web_terminal`.
"""
from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from src.web_chrome import SHARED_CSS
from src.web_vendor import vendor_asset
from src import web_pace as pace
from src.web_desk.builders import (
    build_desk_card,
    build_desk_discover,
    build_desk_option_costs,
    build_desk_execution_coach,
    build_desk_express,
    build_desk_live_options,
    build_desk_mission_control,
    build_desk_options_chain,
    build_desk_options_forensics,
    build_desk_options_intel,
    build_desk_options_replay_stats,
    build_desk_options_scan,
    build_desk_overview,
    build_desk_pending_markouts,
    build_desk_unified_portfolio,
    run_desk_alpha_refresh,
    run_desk_apply_rebalance,
    run_desk_close_option,
    run_desk_close_pick,
    run_desk_core_holdings,
    run_desk_fill_markout,
    run_desk_import_ws_csv,
    run_desk_live_quotes,
    run_desk_log_fill,
    run_desk_log_pick,
    run_desk_options_analyze,
    run_desk_options_replay_new,
    run_desk_options_replay_resolve,
    run_desk_paper_log_option,
    run_desk_price_update,
    run_desk_stage_ticket,
    run_desk_update_profile,
)
from src.web_desk.freshness import invalidate_desk_overview_cache
from src.web_desk.sides import build_desk_sides
from src.web_desk.ui import TERMINAL_HTML

# POSTs that only work something out. Every other one changes a list the desk shows, so the saved page is dropped.
DESK_READ_ONLY_POSTS = frozenset({
    "/desk/api/stage-ticket", "/desk/api/options/analyze", "/desk/api/options/replay/new", "/desk/api/options/replay/resolve",
})
DECIDE_WRITES = ("/decide/api/journal/", "/decide/api/log-fill", "/decide/api/refresh")


def build_reports_index_html() -> str:
    """Return `reports/index.html` when built, or a clean live index of local report artifacts."""
    import datetime as _dt
    import html as _html
    from pathlib import Path as _Path
    from src.paths import repo_path as _rp

    rep_dir = _Path(_rp("reports"))
    idx_file = rep_dir / "index.html"
    if idx_file.is_file():
        return idx_file.read_text(encoding="utf-8", errors="replace")

    rows: List[str] = []
    if rep_dir.is_dir():
        files = sorted(
            (p for p in rep_dir.iterdir() if p.is_file() and p.suffix.lower() in (".md", ".html", ".svg", ".json", ".tsv")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files[:60]:
            st = p.stat()
            ts = _dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            kb = f"{st.st_size / 1024:.1f} KB"
            rows.append(
                f"<tr><td><code>{_html.escape(p.name)}</code></td>"
                f"<td style='color:var(--muted)'>{_html.escape(ts)}</td>"
                f"<td style='text-align:right;color:var(--muted)'>{_html.escape(kb)}</td></tr>"
            )
    body_rows = "".join(rows) or "<tr><td colspan='3' style='color:var(--muted)'>No report files found in reports/.</td></tr>"
    return (
        "<!doctype html><html lang='en' data-theme='dark'><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        "<title>Options Desk — Local Reports</title>"
        f"<style>{SHARED_CSS}</style></head><body>"
        "<main class='wrap'><div class='box'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px'>"
        "<h2 style='margin:0'>Local Reports &amp; Track Record Artifacts</h2>"
        "<div style='display:flex;gap:8px'><a class='btn' href='/desk'>Back to Stocks Desk</a>"
        "<a class='btn' href='/guide#stocks'>Methodology Guide</a></div></div>"
        "<p class='muted'>No pre-built <code>reports/index.html</code> was found; showing local files in <code>reports/</code>. "
        "Open Markdown or JSON reports directly from your workspace, or rebuild the track record via <code>opt lab health</code>.</p>"
        "<table><thead><tr><th>File</th><th>Updated</th><th style='text-align:right'>Size</th></tr></thead>"
        f"<tbody>{body_rows}</tbody></table></div></main></body></html>"
    )


_FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="7" fill="#13161b"/>'
    b'<polygon points="16,5 27,16 16,27 5,16" fill="#f5a623"/>'
    b'</svg>'
)


def serve_web_terminal(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Zero-dependency stdlib ThreadingHTTPServer serving `/desk` and all live JSON endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(
            self, code: int, body: bytes, content_type: str, extra: Optional[Dict[str, str]] = None
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            if "Cache-Control" not in (extra or {}):
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}

        def _crypto(self, method: str) -> bool:
            """Serve the ring-fenced Option B desk; False when the path belongs to the TFSA desk."""
            from src.crypto_desk import web as crypto_web

            if not crypto_web.is_crypto_path(self.path):
                return False
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(n, 100_000)) if n > 0 else b""
            reply = crypto_web.get_app().handle(method, self.path, headers=dict(self.headers.items()), body=body)
            if reply is None:
                return False
            self._send(reply.status, reply.body, reply.content_type, reply.headers)
            return True

        def _decide(self, method: str) -> bool:
            """Serve the unified Decision Hub (`/decide`); False when the path belongs to another desk."""
            from src.decision_hub import web as decide_web

            if not decide_web.is_decide_path(self.path):
                return False
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(n, 100_000)) if n > 0 else b""
            reply = decide_web.get_app().handle(method, self.path, headers=dict(self.headers.items()), body=body)
            if reply is None:
                return False
            if method == "POST" and self.path.startswith(DECIDE_WRITES):
                invalidate_desk_overview_cache()
            self._send(reply.status, reply.body, reply.content_type, reply.headers)
            return True

        def _now(self) -> bool:
            """Serve the front page (`/` and `/now`); False when the path belongs to another desk."""
            from src.now_desk import web as now_web

            reply = now_web.get_app().handle("GET", self.path, headers=dict(self.headers.items()))
            if reply is None:
                return False
            self._send(reply.status, reply.body, reply.content_type, reply.headers)
            return True

        def do_GET(self) -> None:
            if not self.path.startswith("/health"):
                pace.ensure_loaded()
            if self.path.startswith(("/health", "/now/api/data")):      # background checks, nobody is waiting on these
                self._get()
                return
            with pace.request(), pace.turn(self.path):
                self._get()

        def do_POST(self) -> None:
            pace.ensure_loaded()
            with pace.request():
                self._post()

        def _get(self) -> None:
            if self.path == "/health":
                self._send(200, b'{"status":"ok"}', "application/json")
                return
            if self._crypto("GET") or self._decide("GET") or self._now():
                return
            parsed = urllib.parse.urlparse(self.path)
            asset = vendor_asset(parsed.path)
            if asset is not None:
                self._send(200, asset.body, asset.content_type, asset.headers)
                return
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)
            if path == "/desk":
                self._send(200, TERMINAL_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                self._send(200, _FAVICON_SVG, "image/svg+xml", {"Cache-Control": "public, max-age=86400"})
                return
            if path == "/desk/api/overview":
                ref = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
                try:
                    data = build_desk_overview(refresh=ref)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/live-options":
                side = qs.get("side", ["bull_put"])[0]
                try:
                    data = build_desk_live_options(side=side)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/quotes":
                raw_t = qs.get("tickers", [""])[0]
                syms = [x.strip().upper() for x in raw_t.split(",") if x.strip()]
                try:
                    data = run_desk_live_quotes(syms)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/express":
                try:
                    data = build_desk_express(
                        ticker=qs.get("ticker", ["SPY"])[0],
                        direction=qs.get("dir", ["BULLISH"])[0],
                        target_pct=float(qs.get("target", ["8"])[0]),
                        days=int(qs.get("days", ["30"])[0]),
                        risk_usd=float(qs.get("risk", ["500"])[0]),
                        account_type=qs.get("account", ["tfsa"])[0],
                        owns_100=qs.get("owns", ["0"])[0] in ("1", "true", "yes"),
                        allow_live=qs.get("live", ["1"])[0] not in ("0", "false"),
                    )
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/scan":
                try:
                    data = build_desk_options_scan(
                        strategy=qs.get("strategy", ["all"])[0],
                        query=qs.get("q", [""])[0],
                        live=qs.get("live", ["0"])[0] in ("1", "true", "yes"),
                        scope=qs.get("scope", ["auto"])[0],
                        tickers=qs.get("tickers", [""])[0],
                    )
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/costs":
                try:
                    data = build_desk_option_costs(days=int(qs.get("days", ["2"])[0]), budget=qs.get("budget", ["fit"])[0])
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/discover":
                try:
                    data = build_desk_discover()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/chain":
                try:
                    data = build_desk_options_chain(
                        ticker=qs.get("ticker", ["SPY"])[0],
                        expiration=qs.get("exp", [""])[0] or None,
                        band_pct=float(qs.get("band", ["0.12"])[0]),
                        live=qs.get("live", ["0"])[0] in ("1", "true", "yes"),
                    )
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/intel":
                try:
                    data = build_desk_options_intel()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/forensics":
                try:
                    lim = int(qs.get("limit", ["100"])[0])
                    data = build_desk_options_forensics(limit=lim)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/replay/stats":
                try:
                    data = build_desk_options_replay_stats()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/unified-portfolio":
                try:
                    data = build_desk_unified_portfolio()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/execution-coach":
                try:
                    data = build_desk_execution_coach()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/pending-markouts":
                try:
                    data = build_desk_pending_markouts()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/mission-control":
                try:
                    ver = qs.get("verify", ["1"])[0] not in ("0", "false")
                    data = build_desk_mission_control(verify_scripts=ver)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/reports":
                self._send(200, build_reports_index_html().encode("utf-8"), "text/html; charset=utf-8")
                return
            if path.startswith("/desk/api/sides/"):
                tk = urllib.parse.unquote(path.split("/desk/api/sides/", 1)[1]).strip()
                try:
                    self._send(200, json.dumps(build_desk_sides(tk)).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path.startswith("/desk/api/card/"):
                tk = urllib.parse.unquote(path.split("/desk/api/card/", 1)[1]).strip()
                try:
                    data = build_desk_card(tk)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def _post(self) -> None:
            if self._crypto("POST") or self._decide("POST"):
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            try:
                if path == "/desk/api/update-prices":
                    body = self._read_json()
                    data = run_desk_price_update(expand=bool(body.get("expand", False)))
                elif path == "/desk/api/alpha/refresh":
                    body = self._read_json()
                    data = run_desk_alpha_refresh(
                        chain_limit=int(body.get("chain_limit", 60)),
                        include_hotlist=bool(body.get("include_hotlist", True)),
                    )
                elif path == "/desk/api/log-pick":
                    data = run_desk_log_pick(self._read_json())
                elif path == "/desk/api/close-pick":
                    data = run_desk_close_pick(self._read_json())
                elif path == "/desk/api/import-ws-csv":
                    data = run_desk_import_ws_csv(self._read_json())
                elif path == "/desk/api/profile":
                    data = run_desk_update_profile(self._read_json())
                elif path == "/desk/api/rebalance-apply":
                    data = run_desk_apply_rebalance()
                elif path == "/desk/api/options/analyze":
                    data = run_desk_options_analyze(self._read_json())
                elif path == "/desk/api/options/paper-log":
                    data = run_desk_paper_log_option(self._read_json())
                elif path == "/desk/api/options/replay/new":
                    data = run_desk_options_replay_new(self._read_json())
                elif path == "/desk/api/options/replay/resolve":
                    data = run_desk_options_replay_resolve(self._read_json())
                elif path == "/desk/api/stage-ticket":
                    data = run_desk_stage_ticket(self._read_json())
                elif path == "/desk/api/log-fill":
                    data = run_desk_log_fill(self._read_json())
                elif path == "/desk/api/fill-markout":
                    data = run_desk_fill_markout(self._read_json())
                elif path == "/desk/api/core-holdings":
                    data = run_desk_core_holdings(self._read_json())
                elif path == "/desk/api/close-option":
                    data = run_desk_close_option(self._read_json())
                else:
                    self._send(404, b'{"error":"not found"}', "application/json")
                    return
                if path not in DESK_READ_ONLY_POSTS:
                    invalidate_desk_overview_cache()        # before the reply: the page reloads as soon as it has it
                self._send(200, json.dumps(data).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True
        request_queue_size = 128      # the standard 5 refuses connections when a page asks for several things at a busy moment

    srv = _ReusableThreadingHTTPServer((host, int(port)), _Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
