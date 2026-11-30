"""Offline unit tests for `profile.py`, `db.py`, `feeds.py`, and Deribit 08:00 UTC fix."""
from __future__ import annotations

import datetime as dt
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import pytest

from src.crypto import data_fetching as crypto_df
from src.crypto_desk.db import (
    cache_delete,
    cache_get,
    cache_prune,
    cache_put,
    canonical_coin_key,
    connect,
    init_db,
    insert_oi_snapshots,
    latest_candle_ms,
    latest_funding_ms,
    latest_validation_scoreboard,
    list_tables,
    load_funding_history,
    load_oi_snapshots,
    load_perp_candles,
    record_validation_result,
    upsert_funding_history,
    upsert_perp_candles,
)
from src.crypto_desk.feeds import (
    fetch_bybit_oi_history,
    fetch_coingecko_market_caps,
    fetch_coinalyze_liquidation_history,
    fetch_coinalyze_oi_history,
    fetch_helius_solana_balances,
    get_deribit_dvol,
    get_fear_and_greed,
    get_historical_oi,
    get_kraken_futures_tickers,
    get_stablecoin_liquidity,
)
from src.crypto_desk.profile import (
    CryptoProfile,
    assert_no_secret_fields,
    load_crypto_profile,
    save_crypto_profile,
    validate_evm_address,
    validate_solana_address,
)


# ── 1. Profile & Read-Only Public Wallet Security Tests ───────────────────

def test_profile_validation_atomic_save_and_secret_rejection() -> None:
    valid_evm = "0xAbCdEf0123456789aBcDeF0123456789AbCdEf01"
    # System Program / valid 32-byte Solana pubkey (32 zero bytes = 32 '1's in Base58)
    # and a realistic non-zero 32-byte pubkey (Token Program ID)
    valid_sol = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
    assert validate_evm_address(valid_evm) == valid_evm
    assert validate_solana_address(valid_sol) == valid_sol

    # Reject EVM 32-byte private keys (with or without 0x)
    with pytest.raises(ValueError):
        validate_evm_address("0x" + "1a" * 32)
    with pytest.raises(ValueError):
        validate_evm_address("1a" * 32)
    # Reject mnemonics in either field
    mnemonic = "abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon abandon about"
    with pytest.raises(ValueError):
        validate_evm_address(mnemonic)
    with pytest.raises(ValueError):
        validate_solana_address(mnemonic)
    # Reject invalid Base58 chars ('0', 'O', 'I', 'l') and JSON byte-array keypairs
    with pytest.raises(ValueError):
        validate_solana_address("0" * 44)
    with pytest.raises(ValueError):
        validate_solana_address("[1,2,3,4,5,6]")
    # Reject 64-byte Solana secret keypair encoded in Base58
    with pytest.raises(ValueError):
        validate_solana_address("1" * 64)
    # Reject secret field names
    with pytest.raises(ValueError):
        assert_no_secret_fields({"private_key": "0x1234"})

    with tempfile.TemporaryDirectory() as td:
        prof_path = str(Path(td) / "crypto_profile.json")
        prof = CryptoProfile(
            bankroll_usd=25_000.0,
            risk_per_trade_pct=1.75,
            hl_wallet_address=valid_evm,
            solana_wallet_address=valid_sol,
        )
        saved = save_crypto_profile(prof, path=prof_path)
        assert Path(saved).is_file()
        loaded = load_crypto_profile(prof_path)
        assert loaded.bankroll_usd == 25_000.0
        assert loaded.risk_per_trade_pct == 1.75
        assert loaded.hl_wallet_address == valid_evm
        assert loaded.solana_wallet_address == valid_sol
        assert loaded.updated_at is not None

        # Corrupt file on disk never crashes load_crypto_profile
        bad_path = Path(td) / "corrupt.json"
        bad_path.write_text("{not valid json", encoding="utf-8")
        fallback = load_crypto_profile(str(bad_path))
        assert fallback.bankroll_usd == 10_000.0


# ── 2. SQLite WAL DB & Deterministic Windows Handle Cleanup Tests ─────────

def test_db_tables_crud_and_windows_tempdir_cleanup() -> None:
    # Using TemporaryDirectory explicitly verifies zero leaked SQLite file locks on Windows!
    with tempfile.TemporaryDirectory() as td:
        db_file = str(Path(td) / "crypto_market.db")
        init_db(db_file)
        tables = set(list_tables(db_file))
        assert {
            "kv_cache",
            "perp_candles",
            "funding_history",
            "oi_snapshots",
            "validation_scoreboard",
        }.issubset(tables)

        # KV cache TTL & prune
        cache_put("test_ns", "k1", {"v": 42}, ttl_sec=60, now_ts=1000, db_path=db_file)
        assert cache_get("test_ns", "k1", now_ts=1030, db_path=db_file) == {"v": 42}
        assert cache_get("test_ns", "k1", now_ts=1061, db_path=db_file) is None
        assert cache_prune(now_ts=1061, db_path=db_file) == 1
        cache_put("test_ns", "k2", [1, 2], ttl_sec=60, now_ts=1000, db_path=db_file)
        assert cache_delete("test_ns", "k2", db_path=db_file) == 1

        # Candles upsert & deduplication
        n_c = upsert_perp_candles(
            [
                {"coin": "BTC", "interval": "4h", "open_time_ms": 1700000000000, "close_time_ms": 1700014399999, "open": 90000, "high": 91000, "low": 89500, "close": 90500, "volume": 500},
                {"coin": "BTC", "interval": "4h", "open_time_ms": 1700014400000, "close_time_ms": 1700028799999, "open": 90500, "high": 92000, "low": 90400, "close": 91800, "volume": 650},
            ],
            db_path=db_file,
        )
        assert n_c == 2
        assert latest_candle_ms("BTC", "4h", db_path=db_file) == 1700014400000
        cdf = load_perp_candles("BTC", "4h", db_path=db_file)
        assert len(cdf) == 2
        assert float(cdf["close"].iloc[-1]) == 91800.0

        # Funding upsert
        upsert_funding_history(
            [{"coin": "BTC", "time_ms": 1700000000000, "funding_rate": 0.0000125, "premium": 0.0001}],
            db_path=db_file,
        )
        assert latest_funding_ms("BTC", db_path=db_file) == 1700000000000
        fdf = load_funding_history("BTC", db_path=db_file)
        assert len(fdf) == 1

        # OI snapshots
        insert_oi_snapshots(
            [{"coin": "SOL", "ts_ms": 1700000000000, "oi_base": 500000, "oi_usd": 100_000_000}],
            db_path=db_file,
        )
        odf = load_oi_snapshots("SOL", db_path=db_file)
        assert len(odf) == 1

        # Validation scoreboard
        record_validation_result(
            "xsect_mom_v1",
            universe_size=80,
            horizon="4h",
            oos_windows=6,
            oos_passing=5,
            status="VALIDATED",
            net_sharpe=1.45,
            run_ts=1000,
            db_path=db_file,
        )
        record_validation_result(
            "xsect_mom_v1",
            universe_size=95,
            horizon="4h",
            oos_windows=6,
            oos_passing=4,
            status="LEAD",
            net_sharpe=1.10,
            run_ts=2000,
            db_path=db_file,
        )
        board = latest_validation_scoreboard(db_path=db_file)
        assert len(board) == 1
        assert board[0]["status"] == "LEAD"
        assert board[0]["universe_size"] == 95
        with pytest.raises(ValueError):
            record_validation_result(
                "bad", universe_size=10, horizon="1d", oos_windows=1, oos_passing=0, status="BOGUS", db_path=db_file
            )


# ── 3. Deribit 08:00 UTC & `underlying_index` Fix Test ────────────────────

def test_deribit_options_chain_0800_utc_and_underlying_index() -> None:
    sample = {
        "result": [
            {
                "instrument_name": "BTC-2MAY26-100000-C",
                "underlying_price": 95000.0,
                "underlying_index": "BTC-2MAY26",
                "bid_price": 0.04,
                "ask_price": 0.042,
                "mark_price": 0.041,
                "mark_iv": 58.0,
                "bid_iv": 57.0,
                "ask_iv": 59.0,
                "volume": 120.0,
                "open_interest": 850.0,
            }
        ]
    }
    expected_exp_ms = int(
        dt.datetime(2026, 5, 2, 8, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000
    )
    with mock.patch.object(crypto_df._cache, "get", return_value=None), \
         mock.patch.object(crypto_df._cache, "put", return_value=None), \
         mock.patch.object(crypto_df, "_http_get", return_value=sample):
        df = crypto_df.get_options_chain("BTC")

    assert len(df) == 1
    assert "underlying_index" in df.columns
    assert "expiration_timestamp_ms" in df.columns
    assert df["underlying_index"].iloc[0] == "BTC-2MAY26"
    assert int(df["expiration_timestamp_ms"].iloc[0]) == expected_exp_ms


# ── 4. Supplemental Feeds Tests (Offline) ─────────────────────────────────

def test_deribit_dvol_kraken_fng_stablecoins_and_tiered_oi() -> None:
    with tempfile.TemporaryDirectory() as td:
        db_file = str(Path(td) / "feeds.db")

        # 4a. Deribit DVOL with cache hit verification
        dvol_calls = 0

        def dvol_get(url: str, params: Any, headers: Any, timeout: float) -> Any:
            nonlocal dvol_calls
            dvol_calls += 1
            base = 1_700_000_000_000
            return {
                "result": {
                    "data": [
                        [base + i * 86_400_000, 50.0, 52.0, 48.0, 45.0 + i * 0.5]
                        for i in range(40)
                    ]
                }
            }

        d1 = get_deribit_dvol("BTC", now_ms=1_704_000_000_000, db_path=db_file, get_transport=dvol_get)
        d2 = get_deribit_dvol("BTC", now_ms=1_704_000_100_000, db_path=db_file, get_transport=dvol_get)
        assert d1 is not None and d2 is not None
        assert dvol_calls == 1  # Second call served strictly from SQLite cache
        assert d1["current_dvol_pct"] == pytest.approx(64.5)
        assert d1["dvol_percentile_1y"] == pytest.approx(100.0)
        assert d1["dvol_zscore_90d"] is not None and d1["dvol_zscore_90d"] > 1.0

        # 4b. Kraken Futures tickers: linear PF_ preferred over inverse PI_; XBT -> BTC
        # Both PF_ (USD per 1 base coin per hr) and PI_ (base coin per $1 per hr) report absolute rates
        kraken_payload = {
            "result": "success",
            "tickers": [
                {
                    "tag": "perpetual",
                    "pair": "XBT:USD",
                    "symbol": "PI_XBTUSD",
                    "markPrice": 100000.0,
                    "indexPrice": 100000.0,
                    "openInterest": 50_000_000.0,
                    "fundingRate": 2e-10,  # Inverse absolute rate -> * 100000 = 0.00002
                    "suspended": False,
                },
                {
                    "tag": "perpetual",
                    "pair": "XBT:USD",
                    "symbol": "PF_XBTUSD",
                    "markPrice": 100000.0,
                    "indexPrice": 100000.0,
                    "openInterest": 1200.0,
                    "volumeQuote": 900_000_000.0,
                    "fundingRate": 1.5,              # Linear absolute $1.50/BTC/hr / $100k = 0.000015 relative/hr
                    "fundingRatePrediction": 1.8,    # $1.80/BTC/hr / $100k = 0.000018 relative/hr
                    "suspended": False,
                },
                {
                    "tag": "perpetual",
                    "pair": "ETH:USD",
                    "symbol": "PI_ETHUSD",
                    "markPrice": 3000.0,
                    "indexPrice": 3000.0,
                    "openInterest": 12_000_000.0,
                    "fundingRate": 1e-8,  # Inverse -> * 3000 = 0.00003 relative/hr
                    "suspended": False,
                },
                {
                    "tag": "perpetual",
                    "pair": "SOL:USD",
                    "symbol": "PF_SOLUSD",
                    "markPrice": 200.0,
                    "indexPrice": 200.0,
                    "openInterest": 50000.0,
                    "fundingRate": 50.0,  # Extreme outlier -> clamped to Kraken +0.25%/hr (0.0025) cap
                    "suspended": False,
                },
                {
                    "tag": "perpetual",
                    "pair": "AVAX:USD",
                    "symbol": "PF_AVAXUSD",
                    "markPrice": 30.0,
                    "indexPrice": 30.0,
                    "openInterest": 10000.0,
                    "fundingRate": 999.0,
                    "relativeFundingRate": 0.000025,  # Direct relativeFundingRate takes precedence if supplied
                    "suspended": False,
                },
            ],
        }
        kf = get_kraken_futures_tickers(
            now_ts=1000, db_path=db_file, get_transport=lambda *a: kraken_payload
        )
        assert kf["BTC"]["symbol"] == "PF_XBTUSD"
        assert kf["BTC"]["funding_rate_hourly"] == pytest.approx(0.000015)
        assert kf["BTC"]["predicted_funding_hourly"] == pytest.approx(0.000018)
        assert kf["BTC"]["oi_usd"] == pytest.approx(120_000_000.0)
        assert kf["ETH"]["symbol"] == "PI_ETHUSD"
        assert kf["ETH"]["funding_rate_hourly"] == pytest.approx(0.00003)
        assert kf["SOL"]["funding_rate_hourly"] == pytest.approx(0.0025)
        assert kf["AVAX"]["funding_rate_hourly"] == pytest.approx(0.000025)

        # 4c. DefiLlama stablecoin liquidity regime wrapper
        liq = get_stablecoin_liquidity(
            flow_fetcher=lambda: {
                "combined_z": 1.2,
                "combined_pct_7d": 0.015,
                "snapshot": {"USDT": {"circulating": 140e9}, "USDC": {"circulating": 60e9}},
            }
        )
        assert liq["regime"] == "EXPANDING"
        assert liq["usdt_circulating_usd"] == pytest.approx(140e9)

        # 4d. Fear & Greed Index
        fng_payload = {
            "data": [
                {"value": "22", "value_classification": "Extreme Fear", "timestamp": "1700086400"},
                {"value": "35", "value_classification": "Fear", "timestamp": "1700000000"},
            ]
        }
        fng = get_fear_and_greed(now_ts=1000, db_path=db_file, get_transport=lambda *a: fng_payload)
        assert fng is not None
        assert fng["value"] == 22
        assert fng["delta_7d"] == -13

        # 4e. Tiered historical OI: zero-key Bybit proxy cursor pagination
        bybit_pages = [
            {
                "retCode": 0,
                "result": {
                    "list": [{"openInterest": "1200.0", "timestamp": "1700014400000"}],
                    "nextPageCursor": "page2",
                },
            },
            {
                "retCode": 0,
                "result": {
                    "list": [{"openInterest": "1100.0", "timestamp": "1700000000000"}],
                    "nextPageCursor": "",
                },
            },
        ]
        idx = {"i": 0}

        def bybit_get(url: str, params: Any, headers: Any, timeout: float) -> Any:
            res = bybit_pages[idx["i"]]
            idx["i"] += 1
            return res

        oi_res = get_historical_oi(
            "SOL",
            interval="4h",
            days=7,
            end_ms=1_700_100_000_000,
            coinalyze_api_key="",
            db_path=db_file,
            get_transport=bybit_get,
        )
        assert oi_res["source"] == "bybit_proxy"
        assert oi_res["is_proxy"] is True
        assert oi_res["points"] == 2
        assert float(oi_res["df"]["oi_base"].iloc[0]) == pytest.approx(1100.0)

        # 4f. Optional Coinalyze takes precedence over Bybit when API key supplied
        cz_res = get_historical_oi(
            "ETH",
            interval="4h",
            days=7,
            end_ms=1_700_100_000_000,
            coinalyze_api_key="demo-cz-key",
            db_path=db_file,
            get_transport=lambda url, params, headers, timeout: [
                {"symbol": "ETHUSDT_PERP.A", "history": [{"t": 1700000000, "o": 1, "h": 2, "l": 1, "c": 5_000_000_000}]}
            ],
        )
        assert cz_res["source"] == "coinalyze"
        assert cz_res["is_proxy"] is True
        assert float(cz_res["df"]["oi_usd"].iloc[0]) == pytest.approx(5_000_000_000.0)

        # 4g. Seed 30 native HL OI snapshots -> native HL takes top priority (is_proxy=False)!
        insert_oi_snapshots(
            [
                {"coin": "SOL", "ts_ms": 1_700_000_000_000 + i * 3_600_000, "oi_base": 5000.0 + i, "oi_usd": 1e6}
                for i in range(30)
            ],
            venue="hyperliquid",
            db_path=db_file,
        )
        oi_native = get_historical_oi(
            "SOL",
            interval="4h",
            days=7,
            min_native_points=24,
            end_ms=1_700_200_000_000,
            db_path=db_file,
            get_transport=lambda *a: (_ for _ in ()).throw(AssertionError("Should use native HL DB")),
        )
        assert oi_native["source"] == "hyperliquid"
        assert oi_native["is_proxy"] is False
        assert oi_native["points"] == 30


def test_optional_keyed_feeds_graceful_fallback_and_helius_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COINALYZE_API_KEY", raising=False)
    monkeypatch.delenv("COINGECKO_API_KEY", raising=False)
    monkeypatch.delenv("HELIUS_API_KEY", raising=False)

    with tempfile.TemporaryDirectory() as td:
        db_file = str(Path(td) / "cg.db")
        assert fetch_coinalyze_liquidation_history("BTC") is None
        cg = fetch_coingecko_market_caps(["BTC"], db_path=db_file)
        assert cg["available"] is False

        # Coinalyze liquidation history + CoinGecko with keys & mocked transports
        liqs = fetch_coinalyze_liquidation_history(
            "BTC",
            api_key="cz-key",
            get_transport=lambda *a: [{"symbol": "BTCUSDT_PERP.A", "history": [{"t": 1700000000, "l": 12e6, "s": 3e6}]}],
        )
        assert liqs is not None and float(liqs["total_liqs"].iloc[0]) == pytest.approx(15e6)

        cg_ok = fetch_coingecko_market_caps(
            ["BTC"],
            api_key="cg-key",
            now_ts=1000,
            db_path=db_file,
            get_transport=lambda *a: [
                {"id": "bitcoin", "symbol": "btc", "market_cap": 2e12, "fully_diluted_valuation": 2.1e12, "market_cap_rank": 1, "current_price": 100000.0},
                {"id": "ethereum", "symbol": "eth", "market_cap": 4e11, "fully_diluted_valuation": 4e11, "market_cap_rank": 2, "current_price": 3500.0},
            ],
        )
        assert cg_ok["available"] is True
        assert list(cg_ok["coins"].keys()) == ["BTC"]

        # Network failures degrade gracefully without raising
        assert get_deribit_dvol("ETH", db_path=db_file, get_transport=lambda *a: (_ for _ in ()).throw(RuntimeError("offline"))) is None
        assert get_kraken_futures_tickers(db_path=db_file, get_transport=lambda *a: (_ for _ in ()).throw(RuntimeError("offline"))) == {}
        assert get_fear_and_greed(db_path=db_file, get_transport=lambda *a: (_ for _ in ()).throw(RuntimeError("offline"))) is None

    valid_sol = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
    hel_no_key = fetch_helius_solana_balances(valid_sol)
    assert hel_no_key["available"] is False

    # Invalid/secret Solana input raises ValueError even without API key
    with pytest.raises(ValueError):
        fetch_helius_solana_balances("1" * 64)

    # With API key + mocked RPC transport
    def helius_post(url: str, payload: Dict[str, Any], headers: Any, timeout: float) -> Any:
        if payload["method"] == "getBalance":
            return {"result": {"value": 2_500_000_000}}
        return {
            "result": {
                "value": [
                    {
                        "account": {
                            "data": {
                                "parsed": {
                                    "info": {
                                        "mint": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",
                                        "tokenAmount": {"uiAmount": 1250.5, "decimals": 6},
                                    }
                                }
                            }
                        }
                    }
                ]
            }
        }

    hel_ok = fetch_helius_solana_balances(valid_sol, api_key="test-key", post_transport=helius_post)
    assert hel_ok["available"] is True
    assert hel_ok["sol_balance"] == pytest.approx(2.5)
    assert hel_ok["spl_tokens"][0]["amount"] == pytest.approx(1250.5)


def test_review_regressions_coin_casing_db_concurrency_bybit_kpepe_and_secrets() -> None:
    # 1. Canonical coin normalization preserves HL k-prefixed 1000x coins without corrupting KAVA/KAS
    assert canonical_coin_key("kPEPE") == "kPEPE"
    assert canonical_coin_key("KPEPE") == "kPEPE"
    assert canonical_coin_key("kBONK") == "kBONK"
    assert canonical_coin_key("kava") == "KAVA"
    assert canonical_coin_key("KAVA") == "KAVA"
    assert canonical_coin_key("btc") == "BTC"
    assert canonical_coin_key("@142") == "@142"

    # 2. DB preserves 'kPEPE' verbatim in SQLite, handles limit=0, and survives multi-threaded load
    with tempfile.TemporaryDirectory() as td:
        db_file = str(Path(td) / "kpepe.db")
        init_db(db_file)
        upsert_perp_candles(
            [
                {
                    "coin": "kPEPE",
                    "interval": "4h",
                    "open_time_ms": 1_700_000_000_000,
                    "close_time_ms": 1_700_014_399_999,
                    "open": 0.01,
                    "high": 0.012,
                    "low": 0.009,
                    "close": 0.011,
                    "volume": 1_000_000.0,
                }
            ],
            db_path=db_file,
        )
        with connect(db_file) as conn:
            stored = conn.execute("SELECT coin FROM perp_candles").fetchone()["coin"]
        assert stored == "kPEPE"
        assert len(load_perp_candles("kPEPE", "4h", db_path=db_file)) == 1
        assert len(load_perp_candles("KPEPE", "4h", db_path=db_file)) == 1
        assert len(load_perp_candles("kPEPE", "4h", limit=0, db_path=db_file)) == 0

        # Concurrent WAL reads & writes across 6 threads
        errs: List[Exception] = []

        def worker(tid: int) -> None:
            try:
                for i in range(15):
                    cache_put("mt", f"k_{tid}_{i}", {"t": tid, "i": i}, db_path=db_file)
                    assert cache_get("mt", f"k_{tid}_{i}", db_path=db_file) == {"t": tid, "i": i}
            except Exception as exc:  # pragma: no cover
                errs.append(exc)

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert errs == []

        # 3. Bybit & Coinalyze map 'kPEPE' -> '1000PEPEUSDT' / '1000PEPEUSDT_PERP.A'
        bybit_syms: List[str] = []
        end_ms = 1_700_100_000_000
        df_bb = fetch_bybit_oi_history(
            "kPEPE",
            days=2,
            end_ms=end_ms,
            db_path=db_file,
            get_transport=lambda url, params, h, t: (
                bybit_syms.append(str(params["symbol"])),
                {
                    "retCode": 0,
                    "result": {
                        "list": [
                            {"openInterest": "500000", "timestamp": str(end_ms - 3_600_000)},
                            # Out-of-range old row should be filtered out
                            {"openInterest": "100", "timestamp": str(end_ms - 10 * 86_400_000)},
                        ],
                        "nextPageCursor": "",
                    },
                },
            )[1],
        )
        assert bybit_syms == ["1000PEPEUSDT"]
        assert len(df_bb) == 1
        assert len(load_oi_snapshots("kPEPE", venue="bybit", db_path=db_file)) == 1

        cz_syms: List[str] = []
        fetch_coinalyze_oi_history(
            "kPEPE",
            days=2,
            end_ms=end_ms,
            api_key="test-key",
            db_path=db_file,
            get_transport=lambda url, params, h, t: (
                cz_syms.append(str(params["symbols"])),
                [{"symbol": "1000PEPEUSDT_PERP.A", "history": [{"t": end_ms // 1000 - 3600, "c": 2e8}]}],
            )[1],
        )
        assert cz_syms == ["1000PEPEUSDT_PERP.A"]

    # 4. Profile secret defense catches nested dicts, byte-array lists, and 64-byte Solana Base58 secrets
    with pytest.raises(ValueError):
        assert_no_secret_fields({"nested": {"private_key": "0x" + "aa" * 32}})
    with pytest.raises(ValueError):
        assert_no_secret_fields({"keypair": list(range(64))})
    with pytest.raises(ValueError):
        assert_no_secret_fields({"wallet": "1" * 64})
    with pytest.raises(ValueError):
        assert_no_secret_fields({"wallet": "[" + ",".join(["12"] * 64) + "]"})

    # Bool coercion rejected & heat >= risk_per_trade enforced
    prof = CryptoProfile(bankroll_usd=True, risk_per_trade_pct=4.0, max_portfolio_heat_pct=2.0).validate()  # type: ignore[arg-type]
    assert prof.bankroll_usd == 10_000.0
    assert prof.max_portfolio_heat_pct >= prof.risk_per_trade_pct

    # 5. Stale deribit_chain cache lacking `underlying_index` transparently refreshes
    stale_cached = [{"instrument_name": "BTC-2MAY26-100000-C", "strike": 100000.0, "expiration": "2026-05-02"}]
    fresh_sample = {
        "result": [
            {
                "instrument_name": "BTC-2MAY26-100000-C",
                "underlying_price": 95000.0,
                "underlying_index": "BTC-2MAY26",
                "bid_price": 0.04,
                "ask_price": 0.042,
                "mark_price": 0.041,
                "mark_iv": 58.0,
                "volume": 10.0,
                "open_interest": 50.0,
            }
        ]
    }
    with mock.patch.object(crypto_df._cache, "get", return_value=stale_cached), \
         mock.patch.object(crypto_df._cache, "put", return_value=None), \
         mock.patch.object(crypto_df, "_http_get", return_value=fresh_sample) as mock_get:
        df_refreshed = crypto_df.get_options_chain("BTC")
    assert mock_get.call_count == 1
    assert df_refreshed["underlying_index"].iloc[0] == "BTC-2MAY26"

