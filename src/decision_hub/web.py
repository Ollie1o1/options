"""`/decide` Unified Decision Hub HTTP handler shared by the stdlib server and FastAPI app.

Mirrors the security boundary of `src.crypto_desk.web`: local-only Host check, custom write header
(`X-Decision-Hub: 1`), strict JSON (`allow_nan=False`), zero external assets, frame-ancestors none.
"""
from __future__ import annotations

import json
import logging
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from src.crypto_desk.payload import clean
from src.decision_hub.engine import DecisionHub, DecisionHubError


_WEATHER_TTL_S = 3600.0
_weather_cache: Dict[str, Any] = {}
_THESIS_TTL_S = 300.0
_thesis_cache: Dict[str, Any] = {}


def _cached_weather(key: str, build: Any) -> Dict[str, Any]:
    """A weather line, rebuilt at most hourly; a failure shows as unavailable, never as a made-up line."""
    import time as _t

    hit = _weather_cache.get(key)
    if hit is not None and _t.time() - hit[0] < _WEATHER_TTL_S:
        return dict(hit[1])
    try:
        val = build()
    except Exception as exc:          # noqa: BLE001
        val = {"lines": [], "error": str(exc) or type(exc).__name__}
    _weather_cache[key] = (_t.time(), val)
    return dict(val)

logger = logging.getLogger("decision_hub_web")

WRITE_HEADER = "x-decision-hub"
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]", "::1"})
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


def _error(msg: str, status: int) -> Reply:
    return _json({"error": msg}, status)


def _opt_float(body: Mapping[str, Any], key: str) -> Optional[float]:
    raw = body.get(key)
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be a number.") from exc


class DecisionWebApp:
    """HTTP adapter around `DecisionHub`."""

    def __init__(
        self,
        hub: Optional[DecisionHub] = None,
        *,
        allowed_hosts: frozenset[str] = _LOCAL_HOSTS,
    ) -> None:
        self.hub = hub if hub is not None else DecisionHub()
        self._allowed_hosts = allowed_hosts

    def handle(
        self,
        method: str,
        raw_path: str,
        *,
        headers: Mapping[str, str],
        body: bytes = b"",
    ) -> Optional[Reply]:
        parsed = urllib.parse.urlparse(raw_path)
        path = parsed.path.rstrip("/")
        if path not in ("/decide", "/guide") and not path.startswith("/decide/"):
            return None
        hdrs = {k.lower(): v for k, v in headers.items()}
        host = hdrs.get("host", "").strip()
        name = host if host.startswith("[") and host.endswith("]") else host.rsplit(":", 1)[0] if ":" in host else host
        if name not in self._allowed_hosts:
            return _error("The decision hub only answers on this machine.", 403)
        qs = urllib.parse.parse_qs(parsed.query)
        try:
            if method == "GET":
                return self._get(path, qs)
            if method == "POST":
                if hdrs.get(WRITE_HEADER) != "1":
                    return _error("Missing decision hub header.", 403)
                if len(body) > 64_000:
                    return _error("Request too large.", 413)
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    return _error("Expected a JSON object.", 400)
                return self._post(path, data)
            return _error("Method not allowed.", 405)
        except (DecisionHubError, ValueError) as exc:
            return _error(str(exc), 400)
        except Exception:
            logger.exception("decision hub request failed: %s %s", method, path)
            return _error("Something failed on the decision hub; see the server log.", 500)

    def _get(self, path: str, qs: Dict[str, Any]) -> Reply:
        if path == "/decide":
            from src.decision_hub.web_page import DECIDE_HTML

            return Reply(200, DECIDE_HTML.encode("utf-8"), "text/html; charset=utf-8", dict(_PAGE_HEADERS))
        if path == "/guide":
            from src.decision_hub.guide_page import GUIDE_HTML

            return Reply(200, GUIDE_HTML.encode("utf-8"), "text/html; charset=utf-8", dict(_PAGE_HEADERS))
        if path == "/decide/api/finder":
            asset = (qs.get("asset") or ["all"])[0]
            return _json(self.hub.finder(asset_filter=str(asset)))
        if path == "/decide/api/journal":
            return _json(self.hub.journal_overview())
        if path == "/decide/api/freshness":
            return _json(self.hub.freshness())
        if path == "/decide/api/weather":
            return _json(_cached_weather("decide", self._weather))
        if path == "/decide/api/calendar":
            return _json(self._calendar())
        if path == "/decide/api/book-risk":
            return _json(self._book_risk(None))
        if path == "/decide/api/unified-portfolio":
            return _json(self._unified_portfolio())
        if path == "/decide/api/weekly-review":
            raw_days = str((qs.get("days") or ["7"])[0]).strip()
            try:
                days = max(0, min(3650, int(raw_days)))
            except ValueError:
                days = 7
            return _json(self._weekly_review(days=days))
        if path == "/decide/api/o1-fills":
            return _json(self.hub.o1_fill_progress())
        if path == "/decide/api/theses":
            use_ai = str((qs.get("ai") or ["0"])[0]).lower() in ("1", "true", "yes")
            refresh = str((qs.get("refresh") or ["0"])[0]).lower() in ("1", "true", "yes")
            return _json(self._theses(use_ai=use_ai, refresh=refresh))
        return _error("Not found.", 404)

    def _theses(self, *, use_ai: bool = False, refresh: bool = False) -> Dict[str, Any]:
        import time as _t

        key = f"theses:{int(use_ai)}"
        hit = _thesis_cache.get(key)
        if not refresh and hit is not None and (_t.time() - hit[0]) < _THESIS_TTL_S:
            return dict(hit[1])
        val = self.hub.catalyst_theses(use_ai=use_ai)
        _thesis_cache[key] = (_t.time(), val)
        return dict(val)

    def _calendar(self) -> Dict[str, Any]:
        """Upcoming 14-day macro + OpEx + Deribit expiry timeline and latest vol-structure context."""
        import datetime as _dt
        from src.odds import macro_calendar as mc
        from src.odds import vol_context_archive as vca

        today = _dt.date.today()
        end = today + _dt.timedelta(days=14)
        eq_events = mc.events_in_window(today - _dt.timedelta(days=1), end, asset_class="equity")
        cr_events = mc.events_in_window(today - _dt.timedelta(days=1), end, asset_class="crypto", include_pce=False)
        seen: set[tuple[str, str]] = set()
        merged = []
        for ev in [*eq_events, *cr_events]:
            key = (ev.date, ev.kind)
            if key in seen:
                continue
            seen.add(key)
            d_obj = _dt.date.fromisoformat(ev.date)
            merged.append({**ev.to_dict(), "days_away": (d_obj - today).days})
        merged.sort(key=lambda x: (x["date"], 0 if x["category"] == "macro" else 1, x["kind"]))
        mkt = vca.latest_market_context()
        return {"asof": today.isoformat(), "events": merged, "market_vol": mkt}

    def _book_risk(self, holdings: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        """Cross-asset joint 1-in-20 bad week + top-25% stressed-regime comparison."""
        from src.odds.equity_odds import EquityOddsError
        from src.odds.service import book_bad_week, default_holdings

        parsed: Dict[str, float] = {}
        if isinstance(holdings, Mapping):
            for k, v in holdings.items():
                tk = str(k).strip().upper()
                try:
                    amt = float(v)
                except (TypeError, ValueError):
                    continue
                if tk and amt > 0:
                    parsed[tk] = parsed.get(tk, 0.0) + amt
        if not parsed:
            try:
                parsed = default_holdings(ohlcv_db=self.hub.ohlcv_db)
            except Exception:  # noqa: BLE001
                parsed = {}
        if not parsed:
            return {"available": False, "reason": "No holdings configured yet. Enter holdings like SPY=5000, QQQ=3000, BTC=2000."}
        try:
            res = book_bad_week(parsed, ohlcv_db=self.hub.ohlcv_db, n_paths=10_000)
            res["available"] = True
            return res
        except EquityOddsError as exc:
            return {"available": False, "reason": str(exc), "holdings": parsed}

    def _unified_portfolio(self) -> Dict[str, Any]:
        """Unified cross-desk portfolio Greeks, BTC-SPY correlation heat & 4-scenario joint crisis stress test."""
        from src.portfolio_unified import build_unified_portfolio

        wallet_snap = None
        try:
            desk = self.hub._get_crypto_desk()
            snap = getattr(desk, "last", None) if desk is not None else None
            if snap is not None and getattr(snap, "wallet", None) is not None:
                wallet_snap = snap.wallet
        except Exception:  # noqa: BLE001
            wallet_snap = None
        return build_unified_portfolio(
            ohlcv_db=self.hub.ohlcv_db,
            journal_db=self.hub.journal_db,
            wallet_snapshot=wallet_snap,
        )

    def _weekly_review(self, *, days: int = 7) -> Dict[str, Any]:
        """Weekly Automated Quant Review & Behavioral Tilt Guard across both desks."""
        from src.trader_review import build_weekly_review

        return build_weekly_review(
            days=days,
            decision_journal_db=self.hub.journal_db,
        )

    def _weather(self) -> Dict[str, Any]:
        """How wild stocks and Bitcoin are now, one line each (src/odds/service.py, src/crypto_desk/odds.py)."""
        from src.odds.service import stock_weather

        lines = []
        try:
            lines.append(stock_weather(ohlcv_db=self.hub.ohlcv_db)["text"])
        except Exception:             # noqa: BLE001
            pass
        try:
            from src.crypto_desk.odds import mood as _mood

            desk = self.hub._get_crypto_desk()
            if desk is not None:
                r = desk.coin_regime("BTC")
                lines.append(f"BTC: a typical day moves about {r['vol_daily'] * 100:.1f}% (long-run average "
                             f"{r['vol_daily_usual'] * 100:.1f}%); {_mood(r['calmer_than'])}.")
        except Exception:             # noqa: BLE001
            pass
        return {"lines": lines}

    def _post(self, path: str, d: Dict[str, Any]) -> Reply:
        if path == "/decide/api/evaluate":
            h_days = _opt_float(d, "horizon_days")
            sp = _opt_float(d, "stop_pct")
            return _json(self.hub.evaluate_idea(
                symbol=str(d.get("symbol") or ""),
                asset_class=str(d.get("asset_class") or "auto"),
                direction=str(d.get("direction") or "bull"),
                horizon_days=14.0 if h_days is None else h_days,
                risk_usd=_opt_float(d, "risk_usd"),
                stop_pct=0.05 if sp is None else sp,
                target_pct=_opt_float(d, "target_pct"),
                leverage=_opt_float(d, "leverage"),
                account_type=str(d.get("account_type") or "") or None,
                vehicle_id=str(d.get("vehicle_id") or "") or None,
                refresh_live_quotes=bool(d.get("refresh_live_quotes", False)),
                signal_id=str(d.get("signal_id") or "") or None,
            ))
        if path == "/decide/api/refresh":
            return _json(self.hub.refresh_data(target=str(d.get("target") or "all")))
        if path == "/decide/api/stage-crypto":
            return _json(self.hub.stage_crypto(d))
        if path == "/decide/api/stage-crypto/open":
            return _json(self.hub.open_crypto_paper(d))
        if path == "/decide/api/journal/log":
            return _json(self.hub.log_entry(d))
        if path == "/decide/api/journal/close":
            return _json(self.hub.close_entry(d))
        if path == "/decide/api/journal/notify":
            return _json(self.hub.notify_open_positions(dry_run=bool(d.get("dry_run", False))))
        if path == "/decide/api/book-risk":
            return _json(self._book_risk(d.get("holdings") if isinstance(d.get("holdings"), Mapping) else None))
        if path == "/decide/api/log-fill":
            return _json(self.hub.log_fill_attempt(d))
        if path == "/decide/api/thesis/plan":
            return _json(self.hub.plan_thesis(d))
        return _error("Not found.", 404)


_APP: Optional[DecisionWebApp] = None
_APP_LOCK = threading.Lock()


def get_app() -> DecisionWebApp:
    global _APP
    with _APP_LOCK:
        if _APP is None:
            from src.paths import load_project_env

            load_project_env()
            _APP = DecisionWebApp()
        return _APP


def is_decide_path(raw_path: str) -> bool:
    path = urllib.parse.urlparse(raw_path).path.rstrip("/")
    return path in ("/decide", "/guide") or path.startswith("/decide/")


__all__ = ["DecisionWebApp", "Reply", "WRITE_HEADER", "get_app", "is_decide_path"]
