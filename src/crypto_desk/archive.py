"""Read-only downloader for the Binance public archive (`data.binance.vision`), used only by the registered idea study.

Keeps delisted contracts. Nothing dated 2024-06 or later is ever requested. Files are parsed in memory and a
file counts as done only after its rows are stored, so an interrupted download resumes.
"""
from __future__ import annotations

import contextlib
import csv
import datetime as dt
import io
import re
import sqlite3
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import requests

from src.paths import repo_path

DAY_MS = 86_400_000
CUTOFF_MONTH = "2024-05"
BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision"
DB_PATH = "data/crypto_archive.db"
Get = Callable[[str], bytes]
Job = Tuple[str, str, str]  # symbol, kind ("kline" | "funding"), key

_EXCLUDED = frozenset({
    "USDCUSDT", "BUSDUSDT", "TUSDUSDT", "USDPUSDT", "FDUSDUSDT", "BTCDOMUSDT", "DEFIUSDT", "FOOTBALLUSDT", "BLUEBIRDUSDT",
})
_MONTH = re.compile(r"-(\d{4}-\d{2})\.zip$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS klines (symbol TEXT, day_ms INTEGER, o REAL, h REAL, l REAL, c REAL, qv REAL, PRIMARY KEY (symbol, day_ms));
CREATE TABLE IF NOT EXISTS funding (symbol TEXT, ts_ms INTEGER, rate REAL, PRIMARY KEY (symbol, ts_ms));
CREATE TABLE IF NOT EXISTS files (key TEXT PRIMARY KEY, rows INTEGER);
"""


def http_get(url: str) -> bytes:
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    return resp.content


def keep_symbols(symbols: Iterable[str]) -> List[str]:
    return sorted(s for s in symbols if s.endswith("USDT") and "_" not in s and s not in _EXCLUDED)


def keep_keys(keys: Iterable[str]) -> List[str]:
    out: List[str] = []
    for k in keys:
        m = _MONTH.search(k)
        if m is not None and m.group(1) <= CUTOFF_MONTH:
            out.append(k)
    return out


def list_keys(prefix: str, *, get: Get = http_get, delimiter: str = "/") -> List[str]:
    """Every child prefix or key below `prefix` (S3 listing pages followed)."""
    out: List[str] = []
    marker = ""
    while True:
        text = get(f"{BUCKET}?prefix={prefix}&delimiter={delimiter}&marker={marker}").decode("utf-8")
        page = [p for p in re.findall(r"<Prefix>([^<]+/)</Prefix>", text) if p != prefix] + re.findall(r"<Key>([^<]+)</Key>", text)
        out += page
        if "<IsTruncated>true" not in text or not page:
            return out
        nxt = re.search(r"<NextMarker>([^<]+)</NextMarker>", text)
        marker = nxt.group(1) if nxt else page[-1]


def build_jobs(*, get: Get = http_get, progress: Callable[[str], None] = lambda m: None) -> List[Job]:
    root = "data/futures/um/monthly"
    symbols = keep_symbols(p.split("/")[-2] for p in list_keys(f"{root}/klines/", get=get))
    jobs: List[Job] = []
    with ThreadPoolExecutor(12) as pool:
        for sym, k, f in pool.map(lambda s: (
            s, keep_keys(list_keys(f"{root}/klines/{s}/1d/", get=get)), keep_keys(list_keys(f"{root}/fundingRate/{s}/", get=get)),
        ), symbols):
            jobs += [(sym, "kline", x) for x in k] + [(sym, "funding", x) for x in f]
    progress(f"{len(symbols)} symbols, {len(jobs)} files")
    return jobs


def _rows(blob: bytes) -> List[List[str]]:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        text = z.read(z.namelist()[0]).decode("utf-8")
    return [r for r in csv.reader(io.StringIO(text)) if r and r[0].strip().isdigit()]


def parse_klines(blob: bytes) -> List[Tuple[int, float, float, float, float, float]]:
    return [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[7])) for r in _rows(blob)]


def parse_funding(blob: bytes) -> List[Tuple[int, float]]:
    return [(int(r[0]), float(r[2])) for r in _rows(blob)]


MAX_GAP_DAYS = 5


def gap_jobs(*, db_path: str = DB_PATH) -> List[Job]:
    """Daily-file jobs for holes of up to five days inside a coin's history (longer ones are contract changes)."""
    jobs: List[Job] = []
    with open_db(db_path) as conn:
        for (sym,) in conn.execute("SELECT DISTINCT symbol FROM klines ORDER BY symbol").fetchall():
            days = [r[0] for r in conn.execute("SELECT day_ms FROM klines WHERE symbol=? ORDER BY day_ms", (sym,))]
            for a, b in zip(days, days[1:]):
                n = (b - a) // DAY_MS - 1
                if not 0 < n <= MAX_GAP_DAYS:
                    continue
                for k in range(1, n + 1):
                    date = dt.datetime.fromtimestamp((a + k * DAY_MS) / 1000, dt.timezone.utc).strftime("%Y-%m-%d")
                    if date[:7] <= CUTOFF_MONTH:
                        jobs.append((sym, "kline", f"data/futures/um/daily/klines/{sym}/1d/{sym}-1d-{date}.zip"))
    return jobs


@contextlib.contextmanager
def open_db(db_path: str = DB_PATH):  # type: ignore[no-untyped-def]
    path = Path(repo_path(db_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(path, timeout=60.0)) as conn:
        conn.executescript(_SCHEMA)
        yield conn


def download(
    jobs: Sequence[Job], *, get: Get = http_get, db_path: str = DB_PATH, workers: int = 12,
    progress: Optional[Callable[[str], None]] = None,
) -> Tuple[int, int]:
    """Fetch every file not already stored. Returns (files stored, files failed)."""
    with open_db(db_path) as conn:
        have = {r[0] for r in conn.execute("SELECT key FROM files")}
        todo = [j for j in jobs if j[2] not in have]
        stored = failed = 0
        with ThreadPoolExecutor(workers) as pool:
            futs = {pool.submit(lambda j: get(f"{FILES}/{j[2]}"), j): j for j in todo}
            for fut in as_completed(futs):
                sym, kind, key = futs[fut]
                try:
                    blob = fut.result()
                    n = 0
                    if kind == "kline":
                        for row in parse_klines(blob):
                            conn.execute("INSERT OR REPLACE INTO klines VALUES (?,?,?,?,?,?,?)", (sym, *row))
                            n += 1
                    else:
                        for frow in parse_funding(blob):
                            conn.execute("INSERT OR REPLACE INTO funding VALUES (?,?,?)", (sym, *frow))
                            n += 1
                    conn.execute("INSERT OR REPLACE INTO files VALUES (?,?)", (key, n))
                    conn.commit()
                    stored += 1
                except Exception:
                    failed += 1
                if progress is not None and (stored + failed) % 1000 == 0:
                    progress(f"{stored + failed}/{len(todo)} files, {failed} failed")
    return stored, failed


__all__ = [
    "CUTOFF_MONTH", "DAY_MS", "DB_PATH", "build_jobs", "download", "gap_jobs", "keep_keys", "keep_symbols", "list_keys", "open_db",
    "parse_funding", "parse_klines",
]
