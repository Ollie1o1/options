"""Offline tests for the registered study harness (`src.crypto_desk.study`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src.crypto_desk import feeds, study
from src.crypto_desk.db import cache_get, init_db, latest_validation_scoreboard, upsert_perp_candles
from src.crypto_desk.scanners import PLAYBOOK_FUNDING_CARRY, PLAYBOOK_XSECT_MOMENTUM
from src.crypto_desk.sync import DAY_MS
from src.paths import repo_path
from tests.crypto_desk.test_phase3_audit import _spot
from tests.crypto_desk.test_scanners import _make_perp


@pytest.fixture()
def db(tmp_path: Path) -> str:
    path = str(tmp_path / "market.db")
    init_db(path)
    return path


def _seed(db: str, coin: str, dollar_vlm: float, *, drift: float = 0.0, seed: int = 1, until: int = study.STUDY_END_MS) -> None:
    rng = np.random.default_rng(seed)
    n = (until - study.STUDY_START_MS) // DAY_MS
    px = 100.0 * np.exp(np.cumsum(rng.normal(drift, 0.02, n)))
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        t = study.STUDY_START_MS + i * DAY_MS
        c = float(px[i])
        rows.append({"coin": coin, "interval": "1d", "open_time_ms": t, "close_time_ms": t + DAY_MS - 1,
                     "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": dollar_vlm / c})
    # A bar that opened after the study ends must never enter the sample
    rows.append({"coin": coin, "interval": "1d", "open_time_ms": study.STUDY_END_MS, "close_time_ms": study.STUDY_END_MS,
                 "open": 1e9, "high": 1e9, "low": 1e9, "close": 1e9, "volume": 1e9})
    upsert_perp_candles(rows, db_path=db)


def test_only_coins_that_cleared_the_liquidity_floor_in_the_test_blocks_are_studied(db: str) -> None:
    _seed(db, "BTC", 5e8)
    _seed(db, "TINY", 1e6, seed=2)
    _seed(db, "GONE", 9e6, seed=3, until=study.OOS_START_MS + 50 * DAY_MS)
    spans = study.study_coins(["BTC", "TINY", "GONE"], db_path=db)
    assert set(spans) == {"BTC", "GONE"}
    assert spans["BTC"][-1][1] == study.STUDY_END_MS
    assert spans["GONE"][-1][1] < study.OOS_START_MS + 90 * DAY_MS


def test_study_never_sees_a_bar_after_its_fixed_end_date(db: str) -> None:
    _seed(db, "BTC", 5e8)
    df = study._study_candles("BTC", "1d", db)
    assert int(df["open_time_ms"].max()) == study.STUDY_END_MS - DAY_MS
    assert float(df["high"].max()) < 1e8


def test_windows_match_the_registration(db: str) -> None:
    for i, c in enumerate(("BTC", "AAA", "BBB", "CCC")):
        _seed(db, c, 5e7, seed=i + 1, drift=0.001 * (i - 1))
    reps = study.run_study(["BTC", "AAA", "BBB", "CCC"], hl_spot_coins={"BTC"}, delisted={"CCC"}, db_path=db)
    mom = reps[PLAYBOOK_XSECT_MOMENTUM]
    assert mom.oos_windows == 34
    assert mom.windows[0].test_start_ms == study.OOS_START_MS
    assert mom.windows[0].embargo_bars == 3
    assert mom.survivorship_caveat is False
    stored = {r["strategy_id"]: r for r in latest_validation_scoreboard(db_path=db)}
    assert set(stored) == set(reps)
    assert stored[PLAYBOOK_XSECT_MOMENTUM]["details"]["oos_days"] == mom.oos_days
    # No funding was cached, so no playbook may be promoted on price returns alone
    assert all(r.status in ("SPECULATIVE", "DEAD") for r in reps.values())
    assert reps[PLAYBOOK_FUNDING_CARRY].total_trades == 0


def test_run_without_persist_leaves_the_scoreboard_empty(db: str) -> None:
    _seed(db, "BTC", 5e8)
    study.run_study(["BTC"], hl_spot_coins=set(), delisted=set(), persist=False, db_path=db)
    assert latest_validation_scoreboard(db_path=db) == []


def test_native_spot_list_excludes_same_ticker_imposters() -> None:
    assets = {"TRUMP": _make_perp("TRUMP", 0.70), "PUMP": _make_perp("PUMP", 0.0026)}
    spots = [_spot("TRUMP", 0.00044, vlm=1e9), _spot("PUMP", 0.0026)]
    assert study.price_matched_spot_coins(assets, spots) == {"PUMP"}


def test_registration_and_ledger_entries_exist_for_the_study_and_the_forward_sample() -> None:
    ledger = json.loads(Path(repo_path("configs/research_ledger.json")).read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in ledger["studies"]}
    assert by_id["crypto-playbooks"]["prereg"] == "PREREG_CRYPTO_PLAYBOOKS_20261129.md"
    fwd = by_id["crypto-playbooks-forward"]
    assert fwd["status"] == "LOCKED" and fwd["read_date"] == "2027-06-01"
    assert Path(repo_path("docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md")).is_file()


class _NoHistory:
    """Hyperliquid stand-in: candles and funding are already seeded, so nothing is served."""

    def get_candle_snapshot(self, coin: str, interval: str, start_ms: int, end_ms: int) -> List[Dict[str, Any]]:
        return []

    def get_funding_history(self, coin: str, start_ms: int, end_ms: int, *, max_pages: int = 20) -> List[Dict[str, Any]]:
        return []


def _oi_page(ts_ms: int, cursor: str = "") -> Dict[str, Any]:
    return {"retCode": 0, "result": {"list": [{"timestamp": str(ts_ms), "openInterest": "5"}], "nextPageCursor": cursor}}


def _backfill_btc(db: str) -> None:
    study.backfill(_NoHistory(), ["BTC"], now_ms=study.STUDY_END_MS + DAY_MS, db_path=db)  # type: ignore[arg-type]


def _oi_done(db: str) -> Any:
    return cache_get("study_oi", "BTC", ttl_override=10**9, now_ts=study.STUDY_END_MS // 1000, db_path=db)


@pytest.mark.parametrize("second_page", [ConnectionError("reset"), {"retCode": 10006, "retMsg": "Too many visits!"}])
def test_backfill_never_records_a_failed_oi_download_as_finished(
    db: str, monkeypatch: pytest.MonkeyPatch, second_page: Any
) -> None:
    _seed(db, "BTC", 5e8)
    pages: List[Any] = [_oi_page(study.STUDY_END_MS - DAY_MS, "next"), second_page]

    def flaky(*_a: Any) -> Any:
        page = pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return page

    monkeypatch.setattr(feeds, "_default_get", flaky)
    with pytest.raises(feeds.OIDownloadError):
        _backfill_btc(db)
    assert _oi_done(db) is None

    pages[:] = [_oi_page(study.STUDY_END_MS - DAY_MS, "next"), _oi_page(study.STUDY_END_MS - 2 * DAY_MS)]
    _backfill_btc(db)
    assert _oi_done(db) == {"rows": 2}


def test_backfill_records_a_coin_bybit_never_listed_as_having_no_oi(db: str, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed(db, "BTC", 5e8)
    monkeypatch.setattr(feeds, "_default_get", lambda *_a: {"retCode": 10001, "retMsg": "params error: symbol invalid"})
    _backfill_btc(db)
    assert _oi_done(db) == {"rows": 0}


@pytest.mark.parametrize("coin, symbol", [("PUMP", "PUMPFUNUSDT"), ("JELLY", "JELLYJELLYUSDT"), ("LAYER", "SOLAYERUSDT")])
def test_bybit_oi_is_read_under_the_exchange_own_symbol(coin: str, symbol: str) -> None:
    asked: List[Any] = []

    def getter(_url: str, params: Any, *_a: Any) -> Any:
        asked.append(params["symbol"])
        return _oi_page(study.STUDY_END_MS - DAY_MS)

    feeds.fetch_bybit_oi_history(coin, end_ms=study.STUDY_END_MS, db_path=None, get_transport=getter)
    assert asked == [symbol]


def test_same_ticker_imposter_on_bybit_is_never_used_as_open_interest() -> None:
    def getter(*_a: Any) -> Any:
        return _oi_page(study.STUDY_END_MS - DAY_MS)

    assert feeds.fetch_bybit_oi_history("PURR", end_ms=study.STUDY_END_MS, db_path=None, get_transport=getter).empty
