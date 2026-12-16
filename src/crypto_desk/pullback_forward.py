"""Forward study for daily long momentum pullbacks under a long lean.

Registration: docs/PREREG_CRYPTO_PULLBACK_FORWARD_20261209.md.

Two halves kept strictly separate:
- `record` (nightly): evaluates completed UTC daily bars on active liquid Hyperliquid perps using the exact
  `levels.py` H2 long rule (long coin-call lean, >= 3 ATR 20d up-leg set within 9 days, close > midpoint,
  30d mean notional volume >= $5M, >= 120 completed bars), and appends one immutable signal per unique
  `(coin, "long", extreme_day)` to `data/crypto_pullback_forward_log.jsonl`. Never reads future bars or
  computes outcomes.
- `read` (2027-06-01 and later only, once >= 30 filled trades across >= 12 distinct fill weeks exist): replays
  logged signals chronologically per coin using `levels_study.simulate_order`, applies registered 1x/2x costs
  and Hyperliquid hourly funding, and tests weekly sum of R. Strictly raises `ReadLocked` before `READ_DATE`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import levels as lv
from src.crypto_desk import levels_study as ls
from src.crypto_desk.coin_call import COINS as MAJOR_COINS
from src.crypto_desk.coin_call import lean as coin_lean
from src.crypto_desk.idea_study import cost_bps
from src.odds.pop_forward import ReadLocked
from src.paths import repo_path

READ_DATE = dt.date(2027, 6, 1)
FIRST_DATE = dt.date(2026, 12, 9)
DAY_MS = lv.DAY_MS

MIN_ADV = ls.MIN_ADV                      # $5M trailing 30-day mean daily notional volume
MIN_OI = 1_000_000.0                      # $1M Hyperliquid open interest floor
UNIVERSE_LIMIT = 150
ADV_DAYS = ls.ADV_DAYS                    # 30
MIN_BARS = ls.MIN_BARS                    # 120
LEAN_DAYS = ls.LEAN_DAYS                  # 100
ORDER_DAYS = ls.ORDER_DAYS                # 3
HOLD_DAYS = ls.HOLD_DAYS                  # 7
STOP_EXTRA_BPS = ls.STOP_EXTRA_BPS        # 25.0
CONFLUENCE_ATR = ls.CONFLUENCE_ATR        # 0.5
MIN_TRADES = 30
MIN_FILL_WEEKS = 12
T_BAR = 2.0

LOG = "data/crypto_pullback_forward_log.jsonl"
STUDY_ID = "crypto-pullback-forward"      # configs/research_ledger.json; the key of this study's heartbeat
MIN_SCANNED = 0.9                         # share of the universe a scan must read to vouch for a quiet night
REGISTRATION = "docs/PREREG_CRYPTO_PULLBACK_FORWARD_20261209.md"

EXCLUDED_COINS = frozenset({
    "USDC", "USDT", "DAI", "FDUSD", "USDE", "TUSD", "USDP", "BUSD", "PAXG", "XAUT",
})

UniverseLoader = Callable[[], List[Tuple[str, float]]]
BarsLoader = Callable[[str], pd.DataFrame]
FundingLoader = Callable[[str, int, int], float]


def _epoch_day(d: dt.date) -> int:
    return (d - dt.date(1970, 1, 1)).days


def _day_date(epoch_day: int) -> dt.date:
    return dt.date(1970, 1, 1) + dt.timedelta(days=int(epoch_day))


def _is_excluded_coin(coin: str) -> bool:
    s = str(coin or "").strip()
    return (not s) or (":" in s) or (s.upper() in EXCLUDED_COINS)


def _completed_daily_frame(df: pd.DataFrame, *, max_day: int) -> pd.DataFrame:
    """Clean, deduplicate, sort daily bars and restrict strictly to `day <= max_day`."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["day", "open", "high", "low", "close", "volume"])
    cols = ["open_time_ms", "open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in cols):
        return pd.DataFrame(columns=["day", "open", "high", "low", "close", "volume"])
    d = df[cols].apply(pd.to_numeric, errors="coerce")
    ok = (
        np.isfinite(d[["open_time_ms", "open", "high", "low", "close"]].to_numpy(dtype=float)).all(axis=1)
        & (d["close"].to_numpy(dtype=float) > 0.0)
    )
    d = d[ok].copy()
    if d.empty:
        return pd.DataFrame(columns=["day", "open", "high", "low", "close", "volume"])
    d["day"] = (d["open_time_ms"].to_numpy(dtype=np.int64) // DAY_MS).astype(np.int64)
    d = d[d["day"] <= int(max_day)].drop_duplicates("day", keep="last").sort_values("day")
    return d[["day", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _bars_from_clean(d: pd.DataFrame) -> lv.Bars:
    return lv.Bars(
        day=d["day"].to_numpy(dtype=np.int64),
        open=d["open"].to_numpy(dtype=float),
        high=d["high"].to_numpy(dtype=float),
        low=d["low"].to_numpy(dtype=float),
        close=d["close"].to_numpy(dtype=float),
    )


def _btc_above_sma100(btc_df: Optional[pd.DataFrame], *, signal_day: int) -> Optional[bool]:
    if btc_df is None or btc_df.empty:
        return None
    d = _completed_daily_frame(btc_df, max_day=signal_day)
    if len(d) < LEAN_DAYS:
        return None
    days = d["day"].to_numpy(dtype=np.int64)[-LEAN_DAYS:]
    need: np.ndarray = np.arange(signal_day - LEAN_DAYS + 1, signal_day + 1, dtype=np.int64)
    if not np.array_equal(days, need):
        return None
    closes = d["close"].to_numpy(dtype=float)[-LEAN_DAYS:]
    return bool(float(closes[-1]) > float(np.mean(closes)))


def evaluate_coin_signal(
    coin: str,
    bars_df: pd.DataFrame,
    *,
    signal_day: int,
    day_ntl_vlm: Optional[float] = None,
    btc_above_sma100: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Pure point-in-time H2 long pullback signal check at completed UTC `signal_day`."""
    if _is_excluded_coin(coin):
        return None
    d = _completed_daily_frame(bars_df, max_day=signal_day)
    if len(d) < MIN_BARS:
        return None
    days = d["day"].to_numpy(dtype=np.int64)
    need: np.ndarray = np.arange(signal_day - LEAN_DAYS + 1, signal_day + 1, dtype=np.int64)
    if not np.array_equal(days[-LEAN_DAYS:], need):
        return None

    vols = d["volume"].to_numpy(dtype=float)[-ADV_DAYS:]
    closes_30 = d["close"].to_numpy(dtype=float)[-ADV_DAYS:]
    if not (np.isfinite(vols).all() and np.isfinite(closes_30).all()):
        return None
    adv30_usd = float(np.mean(vols * closes_30))
    if not (math.isfinite(adv30_usd) and adv30_usd >= MIN_ADV):
        return None

    bars = _bars_from_clean(d)
    asof_day = int(signal_day) + 1
    a = lv.atr(bars)
    if a is None or not math.isfinite(a) or a <= 0.0:
        return None

    got_lean = coin_lean(bars.close[-LEAN_DAYS:])
    if got_lean.side != "long":
        return None

    leg = lv.find_leg(bars, "long", atr_=a, asof_day=asof_day)
    if leg is None:
        return None

    close_t = float(bars.close[-1])
    if not (close_t > leg.entry and leg.entry > leg.stop > 0.0 and leg.target > leg.entry):
        return None

    confluence = ls._confluence(bars, asof_day, leg, a)
    stop_frac = (leg.entry - leg.stop) / leg.entry
    return {
        "coin": coin,
        "signal_day": int(signal_day),
        "signal_date": _day_date(signal_day).isoformat(),
        "side": "long",
        "origin_day": int(leg.origin_day),
        "extreme_day": int(leg.extreme_day),
        "origin": round(float(leg.origin), 8),
        "extreme": round(float(leg.extreme), 8),
        "entry": round(float(leg.entry), 8),
        "stop": round(float(leg.stop), 8),
        "target": round(float(leg.target), 8),
        "atr": round(float(a), 8),
        "close_t": round(close_t, 8),
        "stop_frac": round(float(stop_frac), 6),
        "height_atr": round(float(leg.height_atr), 4),
        "adv30_usd": round(adv30_usd, 2),
        "day_ntl_vlm": round(float(day_ntl_vlm), 2) if day_ntl_vlm is not None else None,
        "confluence": bool(confluence),
        "is_major": coin.upper() in MAJOR_COINS,
        "btc_above_sma100": btc_above_sma100,
        "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def read_log(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path or repo_path(LOG))
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _default_loaders(now_ms: int) -> Tuple[UniverseLoader, BarsLoader]:
    from src.crypto_desk.hyperliquid import filter_liquid_universe
    from src.crypto_desk.live import CryptoDesk

    desk = CryptoDesk(record_shadow=False)

    def universe_loader() -> List[Tuple[str, float]]:
        assets, _ = desk.feeds.client.get_meta_and_asset_ctxs()
        liq = filter_liquid_universe(
            assets, min_day_vlm_usd=MIN_ADV, min_oi_usd=MIN_OI, limit=UNIVERSE_LIMIT,
        )
        return [(a.coin, float(a.day_ntl_vlm)) for a in liq if not _is_excluded_coin(a.coin)]

    def bars_loader(coin: str) -> pd.DataFrame:
        return desk._candles(coin, "1d", 200.0, 3600, now_ms)

    return universe_loader, bars_loader


def record(
    today: Optional[dt.date] = None,
    *,
    log_path: Optional[str] = None,
    universe_loader: Optional[UniverseLoader] = None,
    bars_loader: Optional[BarsLoader] = None,
    heartbeat: Optional[str] = None,
) -> Dict[str, Any]:
    """Scan active liquid Hyperliquid perps for completed UTC day `today - 1` and log new H2 long signals.

    Every finished scan also leaves a counts-only heartbeat (`src/capture_heartbeats.py`), signals or not, so a quiet
    night is told apart from a stalled job. It goes to `heartbeat` when given, else to the default file when this is
    the PC's own log (`log_path` left out). A caller logging elsewhere (the cloud runner, tests) gets none by default.
    """
    today = today or dt.datetime.now(dt.timezone.utc).date()
    signal_day = _epoch_day(today) - 1
    signal_date = _day_date(signal_day)
    log = Path(log_path or repo_path(LOG))
    prior_rows = read_log(str(log))

    if signal_date < FIRST_DATE:
        return {
            "signal_date": signal_date.isoformat(),
            "scanned": 0,
            "logged": 0,
            "total": len(prior_rows),
            "coins_with_signals": [],
        }

    now_ms = int(dt.datetime(today.year, today.month, today.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
    if universe_loader is None or bars_loader is None:
        def_u, def_b = _default_loaders(now_ms)
        universe_loader = universe_loader or def_u
        bars_loader = bars_loader or def_b

    seen_legs = {
        (str(r["coin"]), str(r.get("side") or "long"), int(r["extreme_day"]))
        for r in prior_rows
    }

    universe = universe_loader()
    btc_regime: Optional[bool] = None
    btc_cache: Optional[pd.DataFrame] = None
    try:
        btc_cache = bars_loader("BTC")
        btc_regime = _btc_above_sma100(btc_cache, signal_day=signal_day)
    except Exception:  # noqa: BLE001
        btc_regime = None

    scanned = 0
    new_rows: List[Dict[str, Any]] = []
    for coin, day_vlm in universe:
        if _is_excluded_coin(coin):
            continue
        try:
            df = btc_cache if (coin == "BTC" and btc_cache is not None) else bars_loader(coin)
        except Exception:  # noqa: BLE001
            continue
        scanned += 1
        sig = evaluate_coin_signal(
            coin, df, signal_day=signal_day, day_ntl_vlm=day_vlm, btc_above_sma100=btc_regime,
        )
        if sig is None:
            continue
        key = (str(sig["coin"]), str(sig["side"]), int(sig["extreme_day"]))
        if key in seen_legs:
            continue
        seen_legs.add(key)
        new_rows.append(sig)

    if new_rows:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    readable = sum(not _is_excluded_coin(coin) for coin, _ in universe)
    out: Dict[str, Any] = {
        "signal_date": signal_date.isoformat(),
        "scanned": scanned,
        "universe": readable,
        "logged": len(new_rows),
        "total": len(prior_rows) + len(new_rows),
        "coins_with_signals": [str(r["coin"]) for r in new_rows],
    }
    if heartbeat is not None or log_path is None:
        from src.capture_heartbeats import now_utc, write_heartbeat

        write_heartbeat(STUDY_ID, {
            "last_run_utc": now_utc(), "signal_date": out["signal_date"], "scanned": scanned,
            "universe": readable, "logged": len(new_rows), "source": "pc",
            "complete": bool(readable) and scanned >= MIN_SCANNED * readable,
        }, path=heartbeat)
    return out


def counts(log_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts-only progress summary; never reports fills, outcomes or returns."""
    rows = read_log(log_path)
    coins = sorted({str(r["coin"]) for r in rows})
    return {
        "registration": REGISTRATION,
        "read_date": READ_DATE.isoformat(),
        "min_trades": MIN_TRADES,
        "min_fill_weeks": MIN_FILL_WEEKS,
        "signals": len(rows),
        "unique_coins": len(coins),
        "coins": coins,
        "majors": sum(1 for r in rows if r.get("is_major")),
        "with_confluence": sum(1 for r in rows if r.get("confluence")),
        "first_signal": min((str(r["signal_date"]) for r in rows), default=None),
        "last_signal": max((str(r["signal_date"]) for r in rows), default=None),
    }


@dataclass(frozen=True)
class ForwardTrade:
    coin: str
    signal_day: int
    fill_day: int
    exit_day: int
    reason: str
    fill_px: float
    stop: float
    target: float
    exit_px: float
    gross_bps: float
    cost_bps: float
    funding_bps: float
    stop_bps: float
    confluence: bool
    is_major: bool
    btc_above_sma100: Optional[bool]

    @property
    def r(self) -> float:
        return (self.gross_bps - self.cost_bps + self.funding_bps) / self.stop_bps

    @property
    def r_2x(self) -> float:
        return (self.gross_bps - 2.0 * self.cost_bps + self.funding_bps) / self.stop_bps


def _funding_window_ms(fill_day: int, exit_day: int, exit_at: str) -> Tuple[int, int]:
    start_ms = int(fill_day) * DAY_MS
    end_ms = int(exit_day) * DAY_MS
    if exit_at == "intraday":
        end_ms += DAY_MS // 2
    elif exit_at == "close":
        end_ms += DAY_MS - 1
    return start_ms, end_ms


def _default_read_loaders(today: dt.date) -> Tuple[BarsLoader, FundingLoader]:
    from src.crypto_desk.db import load_funding_history
    from src.crypto_desk.live import CryptoDesk

    desk = CryptoDesk(record_shadow=False)
    now_ms = int(dt.datetime(today.year, today.month, today.day, tzinfo=dt.timezone.utc).timestamp() * 1000)

    def bars_loader(coin: str) -> pd.DataFrame:
        return desk._candles(coin, "1d", 400.0, 3600, now_ms)

    def funding_loader(coin: str, start_ms: int, end_ms: int) -> float:
        df = load_funding_history(coin, start_ms=start_ms + 1, end_ms=end_ms, db_path=desk.market_db)
        if df.empty:
            try:
                raw = desk.feeds.client.get_funding_history(coin, start_ms + 1, end_ms)
                return float(sum((float(x.get("funding_rate") or 0.0) for x in raw), 0.0))
            except Exception:  # noqa: BLE001
                return 0.0
        rates = pd.to_numeric(df["funding_rate"], errors="coerce").dropna()
        return float(rates.sum())

    return bars_loader, funding_loader


def _weekly_r_series(
    trades: Sequence[ForwardTrade],
    *,
    first_day: int,
    last_day: int,
    two_x: bool = False,
) -> np.ndarray:
    w0, w1 = lv.week_start(first_day), lv.week_start(last_day)
    n = max(1, (w1 - w0) // 7 + 1)
    out: np.ndarray = np.zeros(n, dtype=float)
    for tr in trades:
        k = (lv.week_start(tr.fill_day) - w0) // 7
        if 0 <= k < n:
            out[k] += tr.r_2x if two_x else tr.r
    return out


def _summarize_subset(trades: Sequence[ForwardTrade], *, first_day: int, last_day: int) -> Dict[str, Any]:
    rs = [tr.r for tr in trades]
    v1 = _weekly_r_series(trades, first_day=first_day, last_day=last_day, two_x=False)
    v2 = _weekly_r_series(trades, first_day=first_day, last_day=last_day, two_x=True)
    n_w = len(v1)
    mean1 = float(v1.mean()) if n_w else 0.0
    sd1 = float(v1.std(ddof=1)) if n_w > 1 else 0.0
    t_stat = mean1 / (sd1 / math.sqrt(n_w)) if sd1 > 0.0 else 0.0
    mean2 = float(v2.mean()) if n_w else 0.0
    ex_top5: Optional[float] = None
    if rs:
        drop = max(1, int(math.floor(0.05 * len(rs)))) if len(rs) >= 20 else 0
        kept = sorted(rs)[: len(rs) - drop] if drop else rs
        ex_top5 = float(sum(kept))
    return {
        "trades": len(trades),
        "weeks": n_w,
        "weekly_mean_r": round(mean1, 4),
        "weekly_mean_r_2x": round(mean2, 4),
        "weekly_sd_r": round(sd1, 4),
        "t": round(t_stat, 4),
        "sum_r": round(float(sum(rs)), 4),
        "sum_r_ex_top5pct": round(ex_top5, 4) if ex_top5 is not None else None,
        "avg_r": round(float(np.mean(rs)), 4) if rs else None,
        "win_rate": round(float(np.mean([r > 0.0 for r in rs])), 4) if rs else None,
        "median_stop_pct": round(float(np.median([tr.stop_bps / 100.0 for tr in trades])), 2) if trades else None,
        "exits": {k: sum(tr.reason == k for tr in trades) for k in ("target", "stop", "time", "missing")},
    }


def read(
    today: Optional[dt.date] = None,
    *,
    log_path: Optional[str] = None,
    bars_loader: Optional[BarsLoader] = None,
    funding_loader: Optional[FundingLoader] = None,
    interim: bool = False,
) -> Dict[str, Any]:
    """Replay logged H2 long pullback signals after READ_DATE. Strictly raises ReadLocked before 2027-06-01."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if today < READ_DATE and not interim:      # interim: docs/AMENDMENT_SEQUENTIAL_READS_20261216.md
        raise ReadLocked(
            f"Crypto pullback forward study is locked until {READ_DATE.isoformat()} "
            f"(today is {today.isoformat()}). Use counts() instead."
        )

    rows = read_log(log_path)
    last_completed_day = _epoch_day(today) - 1
    if not rows:
        return {
            "registration": REGISTRATION,
            "read_on": today.isoformat(),
            "verdict": "WAITING_SAMPLE",
            "signals": 0,
            "filled_trades": 0,
            "fill_weeks_active": 0,
            "min_trades": MIN_TRADES,
            "min_fill_weeks": MIN_FILL_WEEKS,
        }

    if bars_loader is None or funding_loader is None:
        def_b, def_f = _default_read_loaders(today)
        bars_loader = bars_loader or def_b
        funding_loader = funding_loader or def_f

    by_coin: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        by_coin.setdefault(str(r["coin"]), []).append(r)

    trades: List[ForwardTrade] = []
    skipped_busy = 0
    unresolved = 0
    unfilled = 0

    for coin in sorted(by_coin):
        sigs = sorted(by_coin[coin], key=lambda x: int(x["signal_day"]))
        try:
            raw_df = bars_loader(coin)
        except Exception:  # noqa: BLE001
            unresolved += len(sigs)
            continue
        d = _completed_daily_frame(raw_df, max_day=last_completed_day)
        if d.empty:
            unresolved += len(sigs)
            continue

        grid_start = int(sigs[0]["signal_day"])
        grid_end = max(last_completed_day, grid_start)
        n_grid = grid_end - grid_start + 1
        o_arr: np.ndarray = np.full(n_grid, np.nan, dtype=float)
        h_arr: np.ndarray = np.full(n_grid, np.nan, dtype=float)
        l_arr: np.ndarray = np.full(n_grid, np.nan, dtype=float)
        c_arr: np.ndarray = np.full(n_grid, np.nan, dtype=float)

        for day_v, ov, hv, lv_, cv in zip(
            d["day"].tolist(), d["open"].tolist(), d["high"].tolist(), d["low"].tolist(), d["close"].tolist()
        ):
            idx = int(day_v) - grid_start
            if 0 <= idx < n_grid:
                o_arr[idx], h_arr[idx], l_arr[idx], c_arr[idx] = float(ov), float(hv), float(lv_), float(cv)

        busy_until = -1
        for sig in sigs:
            s_day = int(sig["signal_day"])
            if s_day <= busy_until:
                skipped_busy += 1
                continue
            if s_day + ORDER_DAYS + HOLD_DAYS > last_completed_day:
                unresolved += 1
                continue
            t_idx = s_day - grid_start
            fill = ls.simulate_order(
                o_arr, h_arr, l_arr, c_arr, t_idx, "long",
                entry=float(sig["entry"]), stop=float(sig["stop"]), target=float(sig["target"]),
                order_days=ORDER_DAYS, hold_days=HOLD_DAYS, last_i=n_grid - 1,
            )
            if fill is None:
                busy_until = s_day + ORDER_DAYS
                unfilled += 1
                continue
            fill_day = grid_start + fill.fill_i
            exit_day = grid_start + fill.exit_i
            busy_until = exit_day

            gross_bps = (fill.exit_px / fill.fill_px - 1.0) * 1e4
            per_side = cost_bps(float(sig.get("adv30_usd") or MIN_ADV))
            trade_cost = 2.0 * per_side + (STOP_EXTRA_BPS if fill.reason == "stop" else 0.0)
            f_start, f_end = _funding_window_ms(fill_day, exit_day, fill.exit_at)
            try:
                rate_sum = float(funding_loader(coin, f_start, f_end))
            except Exception:  # noqa: BLE001
                rate_sum = 0.0
            funding_bps = -rate_sum * 1e4
            stop_px = float(sig["stop"])
            stop_bps = abs(fill.fill_px - stop_px) / fill.fill_px * 1e4
            if not (math.isfinite(stop_bps) and stop_bps > 0.0):
                continue
            trades.append(ForwardTrade(
                coin=coin,
                signal_day=s_day,
                fill_day=fill_day,
                exit_day=exit_day,
                reason=fill.reason,
                fill_px=fill.fill_px,
                stop=stop_px,
                target=float(sig["target"]),
                exit_px=fill.exit_px,
                gross_bps=gross_bps,
                cost_bps=trade_cost,
                funding_bps=funding_bps,
                stop_bps=stop_bps,
                confluence=bool(sig.get("confluence")),
                is_major=bool(sig.get("is_major")),
                btc_above_sma100=sig.get("btc_above_sma100"),
            ))

    fill_weeks_active = len({lv.week_start(tr.fill_day) for tr in trades})
    if len(trades) < MIN_TRADES or fill_weeks_active < MIN_FILL_WEEKS:
        return {
            "registration": REGISTRATION,
            "read_on": today.isoformat(),
            "verdict": "WAITING_SAMPLE",
            "signals": len(rows),
            "filled_trades": len(trades),
            "unfilled": unfilled,
            "skipped_busy": skipped_busy,
            "unresolved": unresolved,
            "fill_weeks_active": fill_weeks_active,
            "min_trades": MIN_TRADES,
            "min_fill_weeks": MIN_FILL_WEEKS,
        }

    first_day = min(int(r["signal_day"]) for r in rows)
    last_day = max(tr.fill_day for tr in trades)
    primary = _summarize_subset(trades, first_day=first_day, last_day=last_day)
    passed = bool(
        primary["weekly_mean_r"] > 0.0
        and primary["weekly_mean_r_2x"] > 0.0
        and primary["t"] >= T_BAR
    )
    return {
        "registration": REGISTRATION,
        "read_on": today.isoformat(),
        "verdict": "PASS" if passed else "CLOSED",
        "passed": passed,
        "signals": len(rows),
        "filled_trades": len(trades),
        "unfilled": unfilled,
        "skipped_busy": skipped_busy,
        "unresolved": unresolved,
        "fill_weeks_active": fill_weeks_active,
        "primary": primary,
        "diagnostics": {
            "majors": _summarize_subset([t for t in trades if t.is_major], first_day=first_day, last_day=last_day),
            "confluence": _summarize_subset([t for t in trades if t.confluence], first_day=first_day, last_day=last_day),
            "btc_above_sma100": _summarize_subset(
                [t for t in trades if t.btc_above_sma100 is True], first_day=first_day, last_day=last_day,
            ),
            "btc_below_sma100": _summarize_subset(
                [t for t in trades if t.btc_above_sma100 is False], first_day=first_day, last_day=last_day,
            ),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "counts"
    if cmd == "counts":
        print(json.dumps(counts(), indent=2))
        return 0
    if cmd == "record":
        print(json.dumps(record(), indent=2, default=str))
        return 0
    if cmd == "read":
        try:
            print(json.dumps(read(), indent=2))
            return 0
        except ReadLocked as exc:
            print(str(exc), file=sys.stderr)
            return 2
    print("Usage: python -m src.crypto_desk.pullback_forward [counts|record|read]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
