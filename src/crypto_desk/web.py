"""`/crypto` web cockpit: request handling shared by the stdlib server and the FastAPI app.

The desk engine is created on first use and refreshed on a background thread, so a page load never
waits for the market. Every request must come from this machine's own page: the Host header must be
local, and writes need a custom header that another website cannot send without a CORS preflight.
"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

from src.crypto_desk import paper_book as pb
from src.crypto_desk.live import CryptoDesk, DeskError
from src.crypto_desk.payload import call_payload, clean, profile_payload, snapshot_payload, ticket_payload


_WEATHER_TTL_S = 3600.0
_WEATHER_ERR_TTL_S = 30.0
_weather_cache: Dict[str, Any] = {}


def _clean_user_error(exc: BaseException | str) -> str:
    """Turn raw urllib3/DNS/socket errors into clean human-readable offline notices."""
    msg = str(exc or "").strip()
    if not msg:
        return type(exc).__name__ if isinstance(exc, BaseException) else "Request failed."
    low = msg.lower()
    if any(
        tok in low
        for tok in (
            "nameresolutionerror",
            "failed to resolve",
            "max retries exceeded",
            "httpsconnectionpool",
            "connection refused",
            "temporary failure in name resolution",
            "nodename nor servname",
        )
    ):
        prefix = msg.split(":", 1)[0].strip() if ":" in msg and len(msg.split(":", 1)[0]) <= 40 else ""
        detail = "Offline — cannot reach live crypto API right now."
        return f"{prefix}: {detail}" if prefix else detail
    return msg


def _cached_weather(key: str, build: Any) -> Dict[str, Any]:
    """A weather line, rebuilt at most hourly; a failure shows as unavailable, never as a made-up line."""
    import time as _t

    hit = _weather_cache.get(key)
    if hit is not None:
        ts, val = hit
        ttl = _WEATHER_ERR_TTL_S if val.get("error") else _WEATHER_TTL_S
        if _t.time() - ts < ttl:
            return dict(val)
    try:
        val = build()
    except Exception as exc:          # noqa: BLE001
        val = {"lines": [], "error": _clean_user_error(exc)}
    _weather_cache[key] = (_t.time(), val)
    return dict(val)
from src.crypto_desk.profile import CryptoProfile, assert_no_secret_fields, save_crypto_profile

from src.web_pace import wait_quiet

logger = logging.getLogger("crypto_web")

AUTO_REFRESH_SEC: float = 60.0
WRITE_HEADER = "x-crypto-desk"
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})
_PROFILE_FIELDS = frozenset(CryptoProfile().to_dict()) - {"updated_at"}


_PAGE_HEADERS: Dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
        "img-src 'self' data:; form-action 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


@dataclass
class Reply:
    status: int
    body: bytes
    content_type: str = "application/json"
    headers: Dict[str, str] = field(default_factory=dict)


def _json(data: Any, status: int = 200) -> Reply:
    return Reply(status, json.dumps(clean(data), allow_nan=False).encode("utf-8"))


def _error(message: str, status: int) -> Reply:
    return _json({"error": message}, status)


def _opt_float(body: Mapping[str, Any], key: str) -> Optional[float]:
    raw = body.get(key)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number.") from exc


class CryptoWebApp:
    """Owns one desk engine and its background refresh."""

    def __init__(
        self,
        desk: Optional[CryptoDesk] = None,
        *,
        run_async: Optional[Callable[[Callable[[], None]], None]] = None,
        allowed_hosts: frozenset[str] = _LOCAL_HOSTS,
        journal_alerts: Optional[Callable[[CryptoDesk], List[Dict[str, Any]]]] = None,
    ) -> None:
        self.desk = desk if desk is not None else CryptoDesk()
        self._journal_alerts = journal_alerts
        self._run_async = run_async or (lambda fn: threading.Thread(target=fn, daemon=True).start())
        self._flag = threading.Lock()
        self._refreshing = False
        self._started_at: Optional[float] = None
        self._last_error_at: Optional[float] = None
        self._error: str = ""
        self._allowed_hosts = allowed_hosts

    # ── Refresh ───────────────────────────────────────────────────────────

    def start_refresh(self, *, force: bool = False) -> bool:
        """Start a background refresh unless one is already running."""
        with self._flag:
            if self._refreshing:
                return False
            self._refreshing = True
            self._started_at = time.time()
            if force:
                self._error = ""
                self._last_error_at = None

        def work() -> None:
            try:
                if not force:       # nobody pressed anything: let the page that is opening have the machine first
                    wait_quiet(5.0)
                self.desk.refresh(force=force)
                self._error = ""
                self._last_error_at = None
            except DeskError as exc:
                self._error = _clean_user_error(exc)
                self._last_error_at = time.time()
            except Exception:
                logger.exception("crypto refresh failed")
                self._error = "The scan failed unexpectedly; see the server log."
                self._last_error_at = time.time()
            finally:
                with self._flag:
                    self._refreshing = False

        self._run_async(work)
        return True

    def overview(self) -> Dict[str, Any]:
        snap = self.desk.last
        age = self.desk.clock() - snap.asof_ms / 1000.0 if snap is not None else None
        in_backoff = (
            bool(self._error)
            and self._last_error_at is not None
            and (time.time() - self._last_error_at) < 30.0
        )
        if not in_backoff and (snap is None or (age is not None and age > AUTO_REFRESH_SEC)):
            self.start_refresh()
            snap = self.desk.last
        closed: List[Dict[str, Any]] = (
            pb.list_positions(status=("closed",), db_path=self.desk.paper_db)[:100] if snap is not None else []
        )
        journal: List[Dict[str, Any]] = []
        if self._journal_alerts is not None:
            try:
                journal = self._journal_alerts(self.desk)
            except Exception:
                logger.exception("decision journal alerts failed")
        return {
            "journal_alerts": journal,
            "refreshing": self._refreshing,
            "refresh_started_ms": int(self._started_at * 1000) if self._started_at and self._refreshing else None,
            "error": self._error,
            "close_tags": list(pb.CLOSE_TAGS),
            "snapshot": snapshot_payload(snap, closed) if snap is not None else None,
        }

    # ── Routing ───────────────────────────────────────────────────────────

    def handle(
        self,
        method: str,
        raw_path: str,
        *,
        headers: Mapping[str, str],
        body: bytes = b"",
    ) -> Optional[Reply]:
        """Reply to a `/crypto...` request, or None when the path belongs to another app."""
        parsed = urllib.parse.urlparse(raw_path)
        path = parsed.path.rstrip("/")
        if path != "/crypto" and not path.startswith("/crypto/"):
            return None
        hdrs = {k.lower(): v for k, v in headers.items()}
        host = hdrs.get("host", "").strip()
        name = host if host.startswith("[") and host.endswith("]") else host.rsplit(":", 1)[0] if ":" in host else host
        if name not in self._allowed_hosts:
            return _error("The crypto desk only answers on this machine.", 403)
        try:
            if method == "GET":
                return self._get(path, parsed.query)
            if method == "POST":
                if hdrs.get(WRITE_HEADER) != "1":
                    return _error("Missing desk header.", 403)
                if len(body) > 64_000:
                    return _error("Request too large.", 413)
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    return _error("Expected a JSON object.", 400)
                return self._post(path, data)
            return _error("Method not allowed.", 405)
        except (DeskError, pb.PaperBookError, ValueError) as exc:
            return _error(_clean_user_error(exc), 400)
        except Exception:
            logger.exception("crypto request failed: %s %s", method, path)
            return _error("Something failed on the desk server; see its log.", 500)

    def _get(self, path: str, query: str = "") -> Reply:
        if path == "/crypto":
            from src.crypto_desk.web_page import CRYPTO_HTML

            return Reply(200, CRYPTO_HTML.encode("utf-8"), "text/html; charset=utf-8", dict(_PAGE_HEADERS))
        if path == "/crypto/api/overview":
            return _json(self.overview())
        if path.startswith("/crypto/api/coin/"):
            return _json(self.desk.coin_detail(urllib.parse.unquote(path.rsplit("/", 1)[1])))
        if path.startswith("/crypto/api/call/"):
            call = self.desk.coin_call(urllib.parse.unquote(path.rsplit("/", 1)[1]))
            return _json(call_payload(call, logged=pb.call_log_count(db_path=self.desk.paper_db)))
        if path == "/crypto/api/levels-status":
            return _json(self.desk.liq_status())
        if path == "/crypto/api/sweeps":
            qs = urllib.parse.parse_qs(query)
            raw = qs.get("coins", [""])[0]
            coins = [c.strip() for c in raw.split(",") if c.strip()] or None
            return _json(clean(self.desk.scan_sweeps(coins)))
        if path.startswith("/crypto/api/intraday-odds/"):
            qs = urllib.parse.parse_qs(query)
            c = urllib.parse.unquote(path.rsplit("/", 1)[1])
            side = (qs.get("side", [""])[0] or "").strip().lower() or None
            stop_px = _opt_float({"v": qs.get("stop_px", [None])[0]}, "v")
            target_px = _opt_float({"v": qs.get("target_px", [None])[0]}, "v")
            return _json(clean(self.desk.coin_intraday_odds(c, side=side, stop_px=stop_px, target_px=target_px)))
        if path.startswith("/crypto/api/suggest/"):
            qs = urllib.parse.parse_qs(query)
            hold = _opt_float({"hold": qs.get("hold", [None])[0]}, "hold")
            return _json(clean(self.desk.suggest_plans(urllib.parse.unquote(path.rsplit("/", 1)[1]),
                                                       hold_hours=72.0 if hold is None else hold)))
        if path.startswith("/crypto/api/candles/"):
            qs = urllib.parse.parse_qs(query)
            read = self.desk.stored_candles if qs.get("stored", [""])[0] == "1" else self.desk.chart_candles
            return _json(clean(read(urllib.parse.unquote(path.rsplit("/", 1)[1]), (qs.get("interval", [""])[0] or "").strip())))
        if path == "/crypto/api/plans":
            return _json(clean(self.desk.plans()))
        if path == "/crypto/api/replay/stats":
            return _json(clean(self.desk.replay_stats()))
        if path == "/crypto/api/execution-coach":
            return _json(clean(self.desk.execution_coach()))
        if path.startswith("/crypto/api/plan-card/"):
            qs = urllib.parse.parse_qs(query)

            def num(key: str) -> Optional[float]:
                return _opt_float({key: qs.get(key, [None])[0]}, key)

            stop_px, target_px = num("stop"), num("target")
            if stop_px is None or target_px is None:
                return _error("A plan needs a stop and a target price.", 400)
            hold = num("hold")
            return _json(clean(self.desk.plan_card(
                urllib.parse.unquote(path.rsplit("/", 1)[1]),
                side=(qs.get("side", [""])[0] or "").strip().lower(),
                stop_px=stop_px,
                target_px=target_px,
                entry_px=num("entry"),
                hold_hours=72.0 if hold is None else hold,
                risk_pct=num("risk"),
                context_key=(qs.get("context", [""])[0] or "").strip() or None,
                target_context_key=(qs.get("target_context", [""])[0] or "").strip() or None,
            )))
        if path.startswith("/crypto/api/sides/"):
            return _json(clean(self.desk.coin_sides(urllib.parse.unquote(path.rsplit("/", 1)[1]))))
        if path.startswith("/crypto/api/levels/"):
            return _json(clean(self.desk.coin_levels(urllib.parse.unquote(path.rsplit("/", 1)[1]))))
        if path == "/crypto/api/weather":
            return _json(_cached_weather("crypto", self._weather))
        if path == "/crypto/api/profile":
            return _json(profile_payload(self.desk.profile()))
        if path == "/crypto/api/paper/export":
            fd, tmp = tempfile.mkstemp(suffix=".csv")
            os.close(fd)
            try:
                pb.export_tax_csv(tmp, db_path=self.desk.paper_db)
                with open(tmp, "rb") as fh:
                    data = fh.read()
            finally:
                os.unlink(tmp)
            return Reply(200, data, "text/csv; charset=utf-8",
                         {"Content-Disposition": 'attachment; filename="crypto_paper_trades.csv"'})
        return _error("Not found.", 404)

    def _weather(self) -> Dict[str, Any]:
        from src.crypto_desk.odds import mood as _mood

        lines = []
        for coin in ("BTC", "ETH"):
            r = self.desk.coin_regime(coin)
            calm = float(r["calmer_than"])
            lines.append(f"{coin}: a typical day moves about {r['vol_daily'] * 100:.1f}% (long-run average "
                         f"{r['vol_daily_usual'] * 100:.1f}%); {_mood(calm)}.")
        return {"lines": lines}

    def _with_tilt_guard(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Attach optional soft cooldown guard to staged crypto tickets (never raises)."""
        out = dict(payload)
        try:
            from src.trader_review import compute_tilt_cooldown

            out["tilt_guard"] = compute_tilt_cooldown(
                crypto_paper_db=self.desk.paper_db,
                crypto_profile_path=self.desk.profile_path,
            )
        except Exception:  # noqa: BLE001
            out["tilt_guard"] = {"triggered": False, "severity": "none", "reasons": []}
        return out

    def _post(self, path: str, d: Dict[str, Any]) -> Reply:
        if path == "/crypto/api/refresh":
            return _json({"started": self.start_refresh(force=True)})
        if path == "/crypto/api/stage":
            ticket = self.desk.stage(
                str(d.get("playbook_id") or ""), str(d.get("coin") or ""), side=d.get("side") or None,
                risk_pct=_opt_float(d, "risk_pct"), leverage=_opt_float(d, "leverage"), order_mode=d.get("order_mode") or None,
            )
            return _json(self._with_tilt_guard(ticket_payload(ticket)))
        if path == "/crypto/api/stage-manual":
            stop = _opt_float(d, "stop_px")
            if stop is None:
                raise ValueError("Enter a stop price.")
            manual = self.desk.stage_manual(
                str(d.get("coin") or ""), str(d.get("side") or ""), stop_px=stop, target_px=_opt_float(d, "target_px"),
                hold_hours=_opt_float(d, "hold_hours") or 72.0, risk_pct=_opt_float(d, "risk_pct"),
                leverage=_opt_float(d, "leverage"), order_mode=d.get("order_mode") or None,
            )
            return _json(self._with_tilt_guard(ticket_payload(manual)))
        if path == "/crypto/api/stage-call":
            return _json(self._with_tilt_guard(ticket_payload(self.desk.stage_call(
                str(d.get("coin") or ""), risk_pct=_opt_float(d, "risk_pct"), leverage=_opt_float(d, "leverage"),
                order_mode=d.get("order_mode") or None,
            ))))
        if path == "/crypto/api/simulate":
            hold_h = _opt_float(d, "hold_hours")
            v_drift = _opt_float(d, "view_drift_pct")
            v_vol = _opt_float(d, "view_vol_mult")
            compare_raw = d.get("compare_both")
            compare_both = True if compare_raw is None else bool(compare_raw)
            return _json(self.desk.simulate_trade(
                str(d.get("coin") or ""),
                side=str(d.get("side") or "long"),
                compare_both=compare_both,
                stop_px=_opt_float(d, "stop_px"),
                stop_pct=_opt_float(d, "stop_pct"),
                target_px=_opt_float(d, "target_px"),
                target_r=_opt_float(d, "target_r"),
                hold_hours=72.0 if hold_h is None else hold_h,
                risk_pct=_opt_float(d, "risk_pct"),
                leverage=_opt_float(d, "leverage"),
                order_mode=d.get("order_mode") or None,
                view_drift_pct=0.0 if v_drift is None else v_drift,
                view_vol_mult=1.0 if v_vol is None else v_vol,
            ))
        if path == "/crypto/api/plans/log":
            card = d.get("card")
            if not isinstance(card, dict):
                return _error("Expected the trade card to log.", 400)
            return _json(self.desk.log_plan(
                card,
                thesis_note=str(d["thesis_note"]) if d.get("thesis_note") is not None else None,
                setup_tag=str(d["setup_tag"]) if d.get("setup_tag") is not None else None,
                chart_read_stance=str(d["chart_read_stance"]) if d.get("chart_read_stance") is not None else None,
                chart_read_interval=str(d["chart_read_interval"]) if d.get("chart_read_interval") is not None else None,
            ))
        if path == "/crypto/api/replay/new":
            iv = str(d.get("interval") or "1h").strip().lower()
            coin_v = str(d.get("coin") or "").strip().upper() or None
            seed_f = _opt_float(d, "seed")
            return _json(clean(self.desk.replay_new(
                interval=iv, coin=coin_v, seed=int(seed_f) if seed_f is not None else None,
            )))
        if path == "/crypto/api/replay/commit":
            hb = _opt_float(d, "hold_bars")
            return _json(clean(self.desk.replay_commit(
                str(d.get("session_id") or ""),
                action=str(d.get("action") or ""),
                entry=_opt_float(d, "entry"),
                stop=_opt_float(d, "stop"),
                target=_opt_float(d, "target"),
                hold_bars=int(hb) if hb is not None else None,
                order_mode=str(d.get("order_mode") or "maker_alo"),
            )))
        if path == "/crypto/api/replay/step":
            st = _opt_float(d, "steps")
            return _json(clean(self.desk.replay_step(
                str(d.get("session_id") or ""),
                steps=1 if st is None else int(st),
            )))
        if path == "/crypto/api/levels-map":
            return _json({"started": self.desk.start_liq_sweep(force=True)})
        if path == "/crypto/api/odds":
            days = _opt_float(d, "days")
            lev = _opt_float(d, "leverage")
            return _json(clean(self.desk.coin_odds(
                str(d.get("coin") or ""), horizon_days=7 if days is None else int(days), side=d.get("side") or None,
                leverage=lev, stop_px=_opt_float(d, "stop_px"), target_px=_opt_float(d, "target_px"),
            )))
        if path == "/crypto/api/paper/open":
            pid = self.desk.open_paper(str(d.get("ticket_id") or ""), override_reason=str(d.get("reason") or "") or None)
            return _json({"position_id": pid})
        if path == "/crypto/api/high-risk/open":
            return _json({"position_id": self.desk.open_high_risk(str(d.get("coin") or ""), str(d.get("side") or ""))})
        if path == "/crypto/api/paper/close":
            return _json(self.desk.close_paper(int(d["id"]), tag=d.get("tag") or None, note=str(d.get("note") or "")))
        if path == "/crypto/api/paper/tag":
            self.desk.tag_paper(int(d["id"]), str(d.get("tag") or ""), str(d.get("note") or ""))
            return _json({"ok": True})
        if path == "/crypto/api/profile":
            return _json(self._save_profile(d))
        return _error("Not found.", 404)

    def _save_profile(self, d: Dict[str, Any]) -> Dict[str, Any]:
        assert_no_secret_fields(d)
        unknown = sorted(set(d) - _PROFILE_FIELDS)
        if unknown:
            raise ValueError(f"Unknown setting: {', '.join(unknown)}.")
        current = self.desk.profile()
        for key, val in d.items():
            if key in ("hl_wallet_address", "solana_wallet_address", "phantom_evm_address"):
                setattr(current, key, str(val).strip() or None if val is not None else None)
            elif key in ("default_order_mode", "preferred_dex_venue"):
                setattr(current, key, str(val))
            else:
                num = _opt_float(d, key)
                if num is None:
                    raise ValueError(f"{key} must be a number.")
                setattr(current, key, int(num) if key == "hl_fee_tier" else num)
        save_crypto_profile(current, self.desk.profile_path)
        return profile_payload(self.desk.profile())


_APP: Optional[CryptoWebApp] = None
_APP_LOCK = threading.Lock()


def get_app() -> CryptoWebApp:
    """Process-wide cockpit, created on the first `/crypto` request."""
    global _APP
    with _APP_LOCK:
        if _APP is None:
            from src.paths import load_project_env

            load_project_env()
            # The journal belongs to /decide; the served desk shows the same stop alerts, tests never read the real file
            from src.decision_hub.journal import crypto_position_alerts

            _APP = CryptoWebApp(journal_alerts=crypto_position_alerts)
        return _APP


def warm_levels_map(
    *,
    app_factory: Callable[[], Any] = get_app,
    run_async: Optional[Callable[[Callable[[], None]], None]] = None,
) -> None:
    """At server launch, start the Hyperliquid account read (about four minutes) so Levels has a map when opened.

    Runs off the launching thread; any failure is ignored, because opening the Levels tab starts the read anyway.
    """
    def work() -> None:
        try:
            app_factory().desk.start_liq_sweep()
        except Exception:  # noqa: BLE001 - a warm start is optional; the server must come up regardless
            pass

    (run_async or (lambda fn: threading.Thread(target=fn, daemon=True, name="liq-map-warm").start()))(work)


def is_crypto_path(raw_path: str) -> bool:
    path = urllib.parse.urlparse(raw_path).path
    return path == "/crypto" or path.startswith("/crypto/")


__all__ = ["AUTO_REFRESH_SEC", "CryptoWebApp", "Reply", "WRITE_HEADER", "get_app", "is_crypto_path", "warm_levels_map"]
