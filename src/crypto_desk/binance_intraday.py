"""Free Binance USDT-perp intraday history: 15-minute klines and 5-minute positioning metrics.

Source: Binance's public archive (data.binance.vision), monthly kline zips and daily metrics zips, each with a
SHA-256 checksum file. Stored as monthly parquet under `data/crypto_intraday/<COIN>/`:

  klines_15m_YYYY-MM.parquet   open_time_ms, open, high, low, close, volume, quote_volume, taker_buy_quote
  metrics_YYYY-MM.parquet      ts_ms, oi_base, oi_usd, top_ls_accounts, top_ls_positions, ls_accounts, taker_ls_vol

Point in time: a 15-minute bar is known at open_time_ms + 15 minutes; a metrics row at ts_ms (its create_time).
A missing month, day or bar stays missing: nothing is filled. `coverage()` reports counts and gaps, never prices,
so it can be run on a sealed research window.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

BASE_URL = "https://data.binance.vision/data/futures/um"
COINS: Tuple[str, ...] = ("BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "LINK", "AVAX", "LTC")
BAR_MS = 900_000
HOUR_MS = 3_600_000
KLINE_COLS: Tuple[str, ...] = ("open_time_ms", "open", "high", "low", "close", "volume", "quote_volume",
                               "taker_buy_quote")
METRIC_COLS: Tuple[str, ...] = ("ts_ms", "oi_base", "oi_usd", "top_ls_accounts", "top_ls_positions", "ls_accounts",
                                "taker_ls_vol")
_METRIC_SOURCE = {
    "sum_open_interest": "oi_base",
    "sum_open_interest_value": "oi_usd",
    "count_toptrader_long_short_ratio": "top_ls_accounts",
    "sum_toptrader_long_short_ratio": "top_ls_positions",
    "count_long_short_ratio": "ls_accounts",
    "sum_taker_long_short_vol_ratio": "taker_ls_vol",
}

Getter = Callable[..., Tuple[int, bytes]]


def default_data_dir() -> Path:
    """`CRYPTO_INTRADAY_DIR` when set (a worktree pointing at the main folder's data), else data/crypto_intraday."""
    env = os.environ.get("CRYPTO_INTRADAY_DIR")
    if env:
        return Path(env)
    from src.paths import repo_path

    return Path(repo_path("data/crypto_intraday"))


def symbol(coin: str) -> str:
    return f"{coin.upper()}USDT"


def kline_url(coin: str, month: str) -> str:
    s = symbol(coin)
    return f"{BASE_URL}/monthly/klines/{s}/15m/{s}-15m-{month}.zip"


def metrics_url(coin: str, day: str) -> str:
    s = symbol(coin)
    return f"{BASE_URL}/daily/metrics/{s}/{s}-metrics-{day}.zip"


def _http_get(url: str, timeout: float = 60.0) -> Tuple[int, bytes]:
    import requests

    r = requests.get(url, timeout=timeout)
    return r.status_code, r.content


# ── parsing ──────────────────────────────────────────────────────────────────


def parse_klines_csv(text: str) -> pd.DataFrame:
    """Binance futures kline CSV (with or without its header row) → the stored columns, sorted, one row a bar."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines and not lines[0][:1].isdigit():
        lines = lines[1:]
    if not lines:
        return pd.DataFrame({c: pd.Series(dtype="int64" if c == "open_time_ms" else "float64") for c in KLINE_COLS})
    raw = pd.read_csv(io.StringIO("\n".join(lines)), header=None, usecols=range(11))
    df = pd.DataFrame({
        "open_time_ms": raw[0].astype("int64"),
        "open": raw[1].astype(float),
        "high": raw[2].astype(float),
        "low": raw[3].astype(float),
        "close": raw[4].astype(float),
        "volume": raw[5].astype(float),
        "quote_volume": raw[7].astype(float),
        "taker_buy_quote": raw[10].astype(float),
    })
    df = df.drop_duplicates("open_time_ms", keep="first").sort_values("open_time_ms")
    return df.reset_index(drop=True)


def parse_metrics_csv(text: str) -> pd.DataFrame:
    """Binance futures metrics CSV (5-minute rows, often repeated) → one row per create_time, UTC ms."""
    raw = pd.read_csv(io.StringIO(text))
    ts = pd.to_datetime(raw["create_time"], utc=True)
    out = pd.DataFrame({"ts_ms": (ts.astype("int64") // 1_000_000).astype("int64")})
    for src, dst in _METRIC_SOURCE.items():
        out[dst] = pd.to_numeric(raw[src], errors="coerce").astype(float)
    out = out.drop_duplicates("ts_ms", keep="first").sort_values("ts_ms")
    return out.reset_index(drop=True)[list(METRIC_COLS)]


def to_hourly(k15: pd.DataFrame) -> pd.DataFrame:
    """Hourly bars from 15-minute bars; an hour missing any of its four bars is left out."""
    if k15.empty:
        return pd.DataFrame(columns=["open_time_ms", "open", "high", "low", "close", "volume"])
    d = k15.sort_values("open_time_ms").copy()
    d["hour"] = d["open_time_ms"] // HOUR_MS * HOUR_MS
    g = d.groupby("hour", sort=True)
    h = pd.DataFrame({
        "open_time_ms": g["open_time_ms"].min().index.astype("int64"),
        "n": g.size().to_numpy(),
        "open": g["open"].first().to_numpy(),
        "high": g["high"].max().to_numpy(),
        "low": g["low"].min().to_numpy(),
        "close": g["close"].last().to_numpy(),
        "volume": g["volume"].sum().to_numpy(),
    })
    return h[h["n"] == 4].drop(columns="n").reset_index(drop=True)


# ── download ─────────────────────────────────────────────────────────────────


def _months(start_day: str, end_day: str) -> List[str]:
    a = dt.date.fromisoformat(start_day).replace(day=1)
    b = dt.date.fromisoformat(end_day)
    out: List[str] = []
    while a <= b:
        out.append(a.strftime("%Y-%m"))
        a = (a.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return out


def _days_in(month: str, start_day: str, end_day: str) -> List[str]:
    first = dt.date.fromisoformat(f"{month}-01")
    lo = max(first, dt.date.fromisoformat(start_day))
    nxt = (first.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    hi = min(nxt - dt.timedelta(days=1), dt.date.fromisoformat(end_day))
    out: List[str] = []
    d = lo
    while d <= hi:
        out.append(d.isoformat())
        d += dt.timedelta(days=1)
    return out


def _fetch_verified(url: str, get: Getter) -> Tuple[Optional[bytes], Optional[str]]:
    """(csv bytes, None), (None, None) for a 404, or (None, error)."""
    status, blob = get(url, timeout=60.0)
    if status == 404:
        return None, None
    if status != 200:
        return None, f"{url}: HTTP {status}"
    c_status, c_blob = get(url + ".CHECKSUM", timeout=30.0)
    if c_status != 200:
        return None, f"{url}: checksum file HTTP {c_status}"
    expected = c_blob.decode("utf-8", "replace").split()[0].strip().lower() if c_blob.strip() else ""
    if hashlib.sha256(blob).hexdigest() != expected:
        return None, f"{url}: checksum mismatch"
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not names:
            return None, f"{url}: no CSV in zip"
        return z.read(names[0]), None


def _kline_job(coin: str, month: str, folder: Path, get: Getter) -> Dict[str, Any]:
    path = folder / f"klines_15m_{month}.parquet"
    if path.exists():
        return {"skipped": 1}
    data, err = _fetch_verified(kline_url(coin, month), get)
    if err:
        return {"error": err}
    if data is None:
        return {"gap": f"{coin} klines {month}"}
    df = parse_klines_csv(data.decode("utf-8"))
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return {"stored": 1}


def _metrics_job(coin: str, month: str, days: Sequence[str], folder: Path, get: Getter) -> Dict[str, Any]:
    path = folder / f"metrics_{month}.parquet"
    if path.exists():
        return {"skipped": 1}
    frames: List[pd.DataFrame] = []
    gaps: List[str] = []
    errors: List[str] = []
    for day in days:
        data, err = _fetch_verified(metrics_url(coin, day), get)
        if err:
            errors.append(err)
        elif data is None:
            gaps.append(f"{coin} metrics {day}")
        else:
            frames.append(parse_metrics_csv(data.decode("utf-8")))
    if errors:
        return {"errors": errors, "gaps": gaps}          # retry the whole month next time
    if frames:
        df = pd.concat(frames, ignore_index=True).drop_duplicates("ts_ms").sort_values("ts_ms")
        tmp = path.with_suffix(".tmp")
        df.reset_index(drop=True).to_parquet(tmp, index=False)
        tmp.replace(path)
    return {"stored": 1 if frames else 0, "gaps": gaps}


def download(
    coins: Iterable[str],
    start: str,
    end: str,
    data_dir: Path,
    *,
    workers: int = 8,
    get: Optional[Getter] = None,
    progress: Optional[Callable[[str], None]] = None,
    klines: bool = True,
    metrics: bool = True,
) -> Dict[str, Any]:
    """Download what is not stored yet. Returns counts, gaps (404s) and errors (bad checksums, HTTP errors)."""
    fetch = get or _http_get
    jobs: List[Tuple[Callable[..., Dict[str, Any]], Tuple[Any, ...]]] = []
    for coin in coins:
        folder = Path(data_dir) / coin.upper()
        folder.mkdir(parents=True, exist_ok=True)
        for month in _months(start, end):
            if klines:
                jobs.append((_kline_job, (coin.upper(), month, folder, fetch)))
            if metrics:
                jobs.append((_metrics_job, (coin.upper(), month, _days_in(month, start, end), folder, fetch)))
    out: Dict[str, Any] = {"stored": 0, "skipped": 0, "gaps": [], "errors": []}

    def run(job: Tuple[Callable[..., Dict[str, Any]], Tuple[Any, ...]]) -> Dict[str, Any]:
        fn, args = job
        try:
            return fn(*args)
        except Exception as exc:                      # one bad file must not stop the rest
            return {"error": f"{args[0]} {args[1]}: {type(exc).__name__}: {exc}"}

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        for i, res in enumerate(pool.map(run, jobs), 1):
            out["stored"] += int(res.get("stored", 0))
            out["skipped"] += int(res.get("skipped", 0))
            if res.get("gap"):
                out["gaps"].append(res["gap"])
            out["gaps"].extend(res.get("gaps", []))
            if res.get("error"):
                out["errors"].append(res["error"])
            out["errors"].extend(res.get("errors", []))
            if progress and i % 50 == 0:
                progress(f"{i}/{len(jobs)} files")
    out["gaps"].sort()
    for coin in coins:
        folder = Path(data_dir) / coin.upper()
        mine = [g for g in out["gaps"] if g.startswith(f"{coin.upper()} ")]
        (folder / "gaps.json").write_text(json.dumps(mine, indent=1), encoding="utf-8")
    return out


# ── loading ──────────────────────────────────────────────────────────────────


def _month_of(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m")


def _load(coin: str, prefix: str, key: str, start_ms: int, end_ms: int, data_dir: Path,
          cols: Sequence[str]) -> pd.DataFrame:
    folder = Path(data_dir) / coin.upper()
    months = _months(_month_of(start_ms) + "-01", dt.datetime.fromtimestamp(
        max(start_ms, end_ms - 1) / 1000.0, tz=dt.timezone.utc).date().isoformat())
    frames = [pd.read_parquet(folder / f"{prefix}_{m}.parquet") for m in months
              if (folder / f"{prefix}_{m}.parquet").exists()]
    if not frames:
        return pd.DataFrame({c: pd.Series(dtype="int64" if c == key else "float64") for c in cols})
    df = pd.concat(frames, ignore_index=True)
    df = df[(df[key] >= start_ms) & (df[key] < end_ms)]
    return df.drop_duplicates(key).sort_values(key).reset_index(drop=True)


def load_klines(coin: str, start_ms: int, end_ms: int, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """15-minute bars with open_time_ms in [start_ms, end_ms)."""
    return _load(coin, "klines_15m", "open_time_ms", start_ms, end_ms, data_dir or default_data_dir(), KLINE_COLS)


def load_metrics(coin: str, start_ms: int, end_ms: int, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """5-minute metrics with ts_ms in [start_ms, end_ms)."""
    return _load(coin, "metrics", "ts_ms", start_ms, end_ms, data_dir or default_data_dir(), METRIC_COLS)


def coverage(data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Per coin: stored months, bar and row counts, missing bars, first/last month, recorded gaps. No prices."""
    root = Path(data_dir or default_data_dir())
    out: Dict[str, Any] = {}
    if not root.exists():
        return out
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        k_files = sorted(folder.glob("klines_15m_*.parquet"))
        m_files = sorted(folder.glob("metrics_*.parquet"))
        times = [pd.read_parquet(f, columns=["open_time_ms"])["open_time_ms"] for f in k_files]
        all_t = pd.concat(times, ignore_index=True).drop_duplicates() if times else pd.Series(dtype="int64")
        bars = int(len(all_t))
        missing = int((int(all_t.max()) - int(all_t.min())) // BAR_MS + 1 - bars) if bars else 0
        rows = sum(len(pd.read_parquet(f, columns=["ts_ms"])) for f in m_files)
        gaps_file = folder / "gaps.json"
        gaps = json.loads(gaps_file.read_text(encoding="utf-8")) if gaps_file.exists() else []
        out[folder.name] = {
            "kline_months": len(k_files),
            "kline_first_month": k_files[0].stem[-7:] if k_files else None,
            "kline_last_month": k_files[-1].stem[-7:] if k_files else None,
            "kline_bars": bars,
            "kline_missing_bars": missing,
            "metrics_months": len(m_files),
            "metrics_rows": rows,
            "gaps": len(gaps),
        }
    return out
