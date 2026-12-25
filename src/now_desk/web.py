"""`/now` and `/`: the front page and its small JSON blocks, answered only to this machine like the other desks."""
from __future__ import annotations

import datetime as dt
import logging
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from src.crypto_desk.web import _LOCAL_HOSTS, _PAGE_HEADERS, Reply, _error, _json
from src.now_desk import service

logger = logging.getLogger("now_web")
_MEMO_S = 8.0
_DATA_MEMO_S = 1.0      # the refresh notice must follow a finished update at once
LIVE_REFRESH_AFTER_S = 15 * 60
READ_AHEAD_DAYS = 10


class NowWebApp:
    """Reads the other desks' state. `decide` and `crypto` are their web apps, created on first use."""

    def __init__(self, *, decide: Any = None, crypto: Any = None, allowed_hosts: frozenset[str] = _LOCAL_HOSTS) -> None:
        self._decide, self._crypto, self._allowed_hosts = decide, crypto, allowed_hosts
        self._memo: Dict[str, Tuple[float, Any]] = {}
        self._locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @property
    def hub(self) -> Any:
        if self._decide is None:
            from src.decision_hub.web import get_app

            self._decide = get_app()
        return self._decide.hub

    @property
    def crypto(self) -> Any:
        if self._crypto is None:
            from src.crypto_desk.web import get_app

            self._crypto = get_app()
        return self._crypto

    def _once(self, key: str, build: Callable[[], Any]) -> Any:
        """The same value for a few seconds, built once however many blocks ask for it at the same time."""
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            hit = self._memo.get(key)
            if hit is not None and time.monotonic() - hit[0] < (_DATA_MEMO_S if key == "data" else _MEMO_S):
                return hit[1]
            val = build()
            self._memo[key] = (time.monotonic(), val)
            return val

    def _stocks(self) -> Dict[str, Any]:
        return dict(self._once("stocks", lambda: service.stocks_block(ohlcv_db=self.hub.ohlcv_db)))

    def _exits(self) -> List[Dict[str, Any]]:
        """Paper trades their rule has just closed; kept for the rest of this session so the notice is not missed."""
        done = self._memo.setdefault("exits", (0.0, []))[1]
        try:
            done += service.close_paper_exits(journal_db=self.hub.journal_db, ohlcv_db=self.hub.ohlcv_db, market_db=self.crypto.desk.market_db)
        except Exception:
            logger.exception("paper exits failed")
        return list(done)

    def _rows(self) -> List[Dict[str, Any]]:
        def build() -> List[Dict[str, Any]]:
            self._exits()
            return service.open_positions(crypto_desk=self.crypto.desk, ohlcv_db=self.hub.ohlcv_db, journal_db=self.hub.journal_db,
                                          crypto_paper_db=self.crypto.desk.paper_db)
        return list(self._once("rows", build))

    def positions(self) -> Dict[str, Any]:
        from src.portfolio_unified import build_unified_portfolio

        snap = self.crypto.desk.last
        book = build_unified_portfolio(ohlcv_db=self.hub.ohlcv_db, journal_db=self.hub.journal_db, wallet_snapshot=getattr(snap, "wallet", None))
        return service.positions_block(self._rows(), book)

    def attention(self) -> Dict[str, Any]:
        from src import read_days
        from src.crypto_desk.alerts import detect_crypto_events

        def quiet(what: str, fn: Callable[[], Any], empty: Any) -> Any:
            try:
                return fn()
            except Exception:
                logger.exception("front page: %s failed", what)
                failed.append(what)
                return empty

        failed: List[str] = []
        desk = self.crypto.desk
        rows = quiet("open positions", self._rows, [])
        items = service.attention_items(
            rows,
            stocks=quiet("stock answer", self._stocks, None),
            journal_alerts=quiet("journal alerts", lambda: self.hub.open_position_alerts(crypto_desk=desk), []),
            crypto_events=quiet("crypto alerts", lambda: [vars(e) for e in detect_crypto_events(desk.last)] if desk.last is not None else [], []),
            closed=self._exits(),
            reads=quiet("study dates", lambda: read_days.upcoming(dt.date.today(), READ_AHEAD_DAYS), []),
            jobs=quiet("job health", service.job_problems, []),
        )
        return {"items": items, "act": sum(i["level"] == "act" for i in items), "failed": failed,
                "facts": [{"key": "attention.act", "label": "Things that need you", "value": sum(i["level"] == "act" for i in items),
                           "href": "/now#tab=now"}]}

    def data(self) -> Dict[str, Any]:
        """What needs a refresh before the screens can be used; every page asks for this."""
        from src.data_status import data_status

        return dict(self._once("data", lambda: data_status(ohlcv_db=self.hub.ohlcv_db, chain_db=self.hub.chain_db, crypto_app=self.crypto)))

    def crypto_answer(self) -> Dict[str, Any]:
        desk = self.crypto.desk
        out = service.crypto_block(desk)
        if not out["live"]:
            self.crypto.start_refresh()
        return {**out, "refreshing": bool(self.crypto._refreshing), "error": self.crypto._error}

    def handle(self, method: str, raw_path: str, *, headers: Mapping[str, str]) -> Optional[Reply]:
        path = urllib.parse.urlparse(raw_path).path.rstrip("/") or "/"
        if path not in ("/", "/now") and not path.startswith("/now/"):
            return None
        host = {k.lower(): v for k, v in headers.items()}.get("host", "").strip()
        name = host if host.startswith("[") and host.endswith("]") else host.rsplit(":", 1)[0] if ":" in host else host
        if name not in self._allowed_hosts:
            return _error("The front page only answers on this machine.", 403)
        if method != "GET":
            return _error("Method not allowed.", 405)
        if path in ("/", "/now"):
            from src.now_desk.ui import NOW_HTML

            return Reply(200, NOW_HTML.encode("utf-8"), "text/html; charset=utf-8", dict(_PAGE_HEADERS))
        blocks: Dict[str, Callable[[], Dict[str, Any]]] = {
            "/now/api/attention": self.attention, "/now/api/stocks": self._stocks, "/now/api/crypto": self.crypto_answer,
            "/now/api/positions": self.positions, "/now/api/ideas": service.ideas_block, "/now/api/data": self.data,
        }
        build = blocks.get(path)
        if build is None:
            return _error("Not found.", 404)
        try:
            return _json(build())
        except Exception:
            logger.exception("front page request failed: %s", path)
            return _error("This part could not be worked out; see the server log.", 500)


_APP: Optional[NowWebApp] = None
_APP_LOCK = threading.Lock()


def get_app() -> NowWebApp:
    global _APP
    with _APP_LOCK:
        if _APP is None:
            _APP = NowWebApp()
        return _APP


__all__ = ["NowWebApp", "get_app"]
