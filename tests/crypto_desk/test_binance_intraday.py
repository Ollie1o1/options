"""Binance USDT-perp intraday history: parsing, storage, point-in-time loading and coverage (no network)."""
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import pytest

from src.crypto_desk import binance_intraday as bi

HEADER = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore"
ROWS = [
    "1601510400000,10773.00,10827.00,10773.00,10803.39,4581.931,1601511299999,49506884.81,12942,2718.245,29369426.06,0",
    "1601511300000,10803.39,10815.50,10792.16,10793.80,1416.032,1601512199999,15297457.06,5883,721.482,7794604.13,0",
]
M_HEADER = ("create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,"
            "sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio")
M_ROW_0 = "2021-03-01 00:00:00,BTCUSDT,29548.034,1335132796.93,1.836,1.315,1.906,1.449"
M_ROW_5 = "2021-03-01 00:05:00,BTCUSDT,29560.000,1336000000.00,1.800,1.300,1.900,0.950"


def _zip(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    return buf.getvalue()


def _bars(start_ms: int, n: int, step_ms: int = 900_000) -> str:
    lines = []
    for i in range(n):
        t = start_ms + i * step_ms
        lines.append(f"{t},100,101,99,100.5,10,{t + step_ms - 1},1000,5,4,400,0")
    return "\n".join(lines)


class FakeGet:
    """Serves zips and checksums by URL; anything else is a 404."""

    def __init__(self, files: Dict[str, bytes], bad_checksum: Tuple[str, ...] = ()) -> None:
        self.files = files
        self.bad = bad_checksum
        self.calls: List[str] = []

    def __call__(self, url: str, timeout: float = 60.0) -> Tuple[int, bytes]:
        self.calls.append(url)
        if url.endswith(".CHECKSUM"):
            blob = self.files.get(url[: -len(".CHECKSUM")])
            if blob is None:
                return 404, b""
            digest = "0" * 64 if url[: -len(".CHECKSUM")] in self.bad else hashlib.sha256(blob).hexdigest()
            return 200, f"{digest}  {url.rsplit('/', 1)[1][:-9]}".encode()
        blob = self.files.get(url)
        return (200, blob) if blob is not None else (404, b"")


def test_parse_klines_with_and_without_header():
    a = bi.parse_klines_csv("\n".join(ROWS))
    b = bi.parse_klines_csv("\n".join([HEADER] + ROWS))
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["open_time_ms", "open", "high", "low", "close", "volume", "quote_volume",
                               "taker_buy_quote"]
    assert a["open_time_ms"].dtype == "int64"
    assert a["close"].iloc[0] == pytest.approx(10803.39)


def test_parse_klines_drops_duplicate_bars():
    df = bi.parse_klines_csv("\n".join(ROWS + ROWS[:1]))
    assert len(df) == 2
    assert df["open_time_ms"].is_monotonic_increasing


def test_parse_metrics_maps_columns_and_dedupes():
    df = bi.parse_metrics_csv("\n".join([M_HEADER, M_ROW_0, M_ROW_0, M_ROW_5]))
    assert len(df) == 2
    assert list(df.columns) == ["ts_ms", "oi_base", "oi_usd", "top_ls_accounts", "top_ls_positions", "ls_accounts",
                                "taker_ls_vol"]
    assert int(df["ts_ms"].iloc[0]) == 1614556800000          # 2021-03-01 00:00 UTC
    assert df["oi_usd"].iloc[1] == pytest.approx(1336000000.0)
    assert df["taker_ls_vol"].iloc[1] == pytest.approx(0.95)


def test_to_hourly_drops_partial_hour():
    hour0 = 1601510400000
    full = bi.parse_klines_csv(_bars(hour0, 4))
    partial = bi.parse_klines_csv(_bars(hour0 + 3_600_000, 3))
    h = bi.to_hourly(pd.concat([full, partial], ignore_index=True))
    assert list(h["open_time_ms"]) == [hour0]
    row = h.iloc[0]
    assert row["open"] == 100 and row["high"] == 101 and row["low"] == 99 and row["close"] == 100.5
    assert row["volume"] == pytest.approx(40)


def _month_files(coin: str, month: str, text: str) -> Dict[str, bytes]:
    return {bi.kline_url(coin, month): _zip(f"{coin}USDT-15m-{month}.csv", text)}


def test_download_records_404_as_gap(tmp_path: Path):
    files = _month_files("BTC", "2020-10", _bars(1601510400000, 8))
    get = FakeGet(files)
    out = bi.download(["BTC"], "2020-10-01", "2020-11-30", tmp_path, workers=1, get=get, metrics=False)
    assert (tmp_path / "BTC" / "klines_15m_2020-10.parquet").exists()
    assert not (tmp_path / "BTC" / "klines_15m_2020-11.parquet").exists()
    assert "BTC klines 2020-11" in out["gaps"]


def test_checksum_mismatch_rejected(tmp_path: Path):
    files = _month_files("BTC", "2020-10", _bars(1601510400000, 8))
    get = FakeGet(files, bad_checksum=(bi.kline_url("BTC", "2020-10"),))
    out = bi.download(["BTC"], "2020-10-01", "2020-10-31", tmp_path, workers=1, get=get, metrics=False)
    assert not (tmp_path / "BTC" / "klines_15m_2020-10.parquet").exists()
    assert any("checksum" in e for e in out["errors"])


def test_download_skips_existing_files(tmp_path: Path):
    files = _month_files("BTC", "2020-10", _bars(1601510400000, 8))
    bi.download(["BTC"], "2020-10-01", "2020-10-31", tmp_path, workers=1, get=FakeGet(files), metrics=False)
    again = FakeGet(files)
    out = bi.download(["BTC"], "2020-10-01", "2020-10-31", tmp_path, workers=1, get=again, metrics=False)
    assert again.calls == []
    assert out["skipped"] == 1


def test_download_metrics_month_from_daily_files(tmp_path: Path):
    files = {bi.metrics_url("BTC", "2021-03-01"): _zip("m.csv", "\n".join([M_HEADER, M_ROW_0, M_ROW_5]))}
    out = bi.download(["BTC"], "2021-03-01", "2021-03-02", tmp_path, workers=1, get=FakeGet(files), klines=False)
    df = pd.read_parquet(tmp_path / "BTC" / "metrics_2021-03.parquet")
    assert len(df) == 2
    assert "BTC metrics 2021-03-02" in out["gaps"]


def test_load_klines_respects_window(tmp_path: Path):
    start = 1601510400000
    files = _month_files("BTC", "2020-10", _bars(start, 8))
    bi.download(["BTC"], "2020-10-01", "2020-10-31", tmp_path, workers=1, get=FakeGet(files), metrics=False)
    df = bi.load_klines("BTC", start + 900_000, start + 4 * 900_000, tmp_path)
    assert list(df["open_time_ms"]) == [start + 900_000, start + 2 * 900_000, start + 3 * 900_000]


def test_coverage_counts_missing_bars_without_prices(tmp_path: Path):
    start = 1601510400000
    text = "\n".join([_bars(start, 4), _bars(start + 6 * 900_000, 2)])      # bars 4 and 5 missing
    files = _month_files("BTC", "2020-10", text)
    bi.download(["BTC"], "2020-10-01", "2020-10-31", tmp_path, workers=1, get=FakeGet(files), metrics=False)
    cov = bi.coverage(tmp_path)["BTC"]
    assert cov["kline_bars"] == 6
    assert cov["kline_missing_bars"] == 2
    flat = repr(cov).lower()
    assert "close" not in flat and "price" not in flat


def test_cli_coverage_prints_counts(tmp_path: Path):
    from click.testing import CliRunner

    from src.cli.main import cli

    start = 1601510400000
    files = _month_files("BTC", "2020-10", _bars(start, 8))
    bi.download(["BTC"], "2020-10-01", "2020-10-31", tmp_path, workers=1, get=FakeGet(files), metrics=False)
    res = CliRunner().invoke(cli, ["crypto", "intraday-history", "coverage", "--data-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert '"kline_bars": 8' in res.output


def test_coverage_counts_gaps_across_month_edges(tmp_path: Path):
    oct_end = 1604102400000                  # 2020-10-31 00:00 UTC: Oct's last day
    files = {}
    files.update(_month_files("BTC", "2020-10", _bars(oct_end, 48)))          # half of Oct 31, then nothing
    files.update(_month_files("BTC", "2020-11", _bars(oct_end + 96 * 900_000 + 96 * 900_000, 4)))   # from Nov 2
    bi.download(["BTC"], "2020-10-01", "2020-11-30", tmp_path, workers=1, get=FakeGet(files), metrics=False)
    cov = bi.coverage(tmp_path)["BTC"]
    assert cov["kline_missing_bars"] == 48 + 96
