"""Blind Historical Bar-Replay Gym for the Crypto Desk (`src/crypto_desk/replay_gym.py`).

Samples historical, strictly non-locked windows from `data/crypto_intraday/`
(`15m`, `1h`, or `1d`), masks the coin identity and shifts chart timestamps so
future bars and historical dates cannot leak, overlays as-of `DRAW`/`BREAKS`
levels (`intraday_levels.py`) and as-of personalized Chart Read
(`chart_read.build_chart_read`), and grades every bar-by-bar decision:
  - Realized Net R vs Zero-Edge Expected R (Skill Alpha)
  - MAE / MFE in R-multiples & Edge Efficiency (`gross_r / mfe_r`)
  - `BREAKS` stop-trap check (stop placed near previous day's high/low)
  - Fee drag in R-multiples
  - Rolling 20-rep and 50-rep Skill Alpha stored in local SQLite

Guardrails:
  - Excludes all locked forward study windows (`>= 2026-11-25`) AND the
    `2022-07-01..2023-05-31` holdout reserved for `PREREG_CRYPTO_SESSION_ODDS_V2`.
  - Strictly zero lookahead: visible bars, levels, ATR, session-odds baseline,
    and Chart Read only see completed bars with `open_time_ms + bar_ms <= asof_ms`.
  - Future bars stay server-side until the user steps forward or resolves.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import random
import sqlite3
import threading
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import binance_intraday as bi
from src.crypto_desk import chart_read as cr
from src.crypto_desk import intraday_levels as il
from src.crypto_desk import plan_card as pc
from src.crypto_desk import report_cards as rc
from src.crypto_desk.pricing import FeeSchedule
from src.paths import repo_path

DEFAULT_REPLAY_DB = "data/crypto_replay.db"
MASK_EPOCH_SEC = 1_577_836_800  # 2020-01-01T00:00:00Z (neutral chart clock)
IMMEDIATE_FILL = 0.0005

# Strictly non-locked historical windows (excludes 2022-07..2023-05 holdout & >=2026-12 forward studies).
NON_LOCKED_WINDOWS: Tuple[Tuple[str, str], ...] = (
    ("2020-11-01", "2022-06-15"),
    ("2023-07-01", "2026-11-15"),
)

INTERVAL_CFG: Dict[str, Dict[str, int]] = {
    "15m": {
        "bar_ms": 900_000,
        "visible_bars": 120,
        "future_bars": 96,
        "default_hold_bars": 48,
        "context_days": 16,
    },
    "1h": {
        "bar_ms": 3_600_000,
        "visible_bars": 120,
        "future_bars": 72,
        "default_hold_bars": 48,
        "context_days": 22,
    },
    "1d": {
        "bar_ms": 86_400_000,
        "visible_bars": 90,
        "future_bars": 21,
        "default_hold_bars": 10,
        "context_days": 125,
    },
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS crypto_replay_reps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    coin TEXT NOT NULL,
    interval TEXT NOT NULL,
    asof_ms INTEGER NOT NULL,
    action TEXT NOT NULL,
    entry REAL,
    stop REAL,
    target REAL,
    order_mode TEXT,
    hold_bars INTEGER,
    status TEXT NOT NULL,
    exit_px REAL,
    gross_r REAL,
    fee_drag_r REAL,
    realized_r REAL,
    zero_edge_expected_r REAL,
    skill_alpha_r REAL,
    mae_r REAL,
    mfe_r REAL,
    edge_efficiency REAL,
    bars_held INTEGER,
    breaks_stop_trap INTEGER NOT NULL DEFAULT 0,
    breaks_trap_note TEXT DEFAULT '',
    chart_read_stance TEXT DEFAULT ''
);
"""


def _ms(day_iso: str) -> int:
    return int(dt.datetime.fromisoformat(day_iso + "T00:00:00+00:00").timestamp() * 1000)


def _utc_iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _to_daily(k15: pd.DataFrame) -> pd.DataFrame:
    """Complete 96-bar UTC daily bars from 15m klines (never fills missing days)."""
    if k15.empty:
        return pd.DataFrame(columns=["open_time_ms", "open", "high", "low", "close", "volume"])
    d = k15.sort_values("open_time_ms").copy()
    d["day"] = (d["open_time_ms"] // il.DAY_MS) * il.DAY_MS
    g = d.groupby("day", sort=True)
    out = pd.DataFrame({
        "open_time_ms": g["open_time_ms"].min().index.astype("int64"),
        "n": g.size().to_numpy(),
        "open": g["open"].first().to_numpy(),
        "high": g["high"].max().to_numpy(),
        "low": g["low"].min().to_numpy(),
        "close": g["close"].last().to_numpy(),
        "volume": g["volume"].sum().to_numpy(),
    })
    return out[out["n"] == 96].drop(columns="n").reset_index(drop=True)


def _resample_interval(k15: pd.DataFrame, interval: str) -> pd.DataFrame:
    if interval == "15m":
        cols = [c for c in ("open_time_ms", "open", "high", "low", "close", "volume") if c in k15.columns]
        return k15[cols].sort_values("open_time_ms").reset_index(drop=True)
    if interval == "1h":
        return bi.to_hourly(k15)
    if interval == "1d":
        return _to_daily(k15)
    raise ValueError(f"Unsupported replay interval: {interval!r}")


def _daily_atr(daily: pd.DataFrame, period: int = 14) -> float:
    if daily.empty:
        return 0.0
    hi = daily["high"].to_numpy(dtype=float)
    lo = daily["low"].to_numpy(dtype=float)
    cl = daily["close"].to_numpy(dtype=float)
    if len(cl) < 2:
        return float(max(0.0, hi[-1] - lo[-1]))
    prev_c = np.r_[cl[0], cl[:-1]]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    win = tr[-min(period, len(tr)):]
    val = float(np.mean(win))
    return val if math.isfinite(val) and val > 0 else float(cl[-1] * 0.03)


def _mask_bars(df: pd.DataFrame, *, offset_idx: int, bar_sec: int) -> List[Dict[str, Any]]:
    """Convert OHLCV DataFrame into masked LightweightCharts bars on a neutral time clock."""
    out: List[Dict[str, Any]] = []
    if df.empty:
        return out
    op = df["open"].to_numpy(dtype=float)
    hi = df["high"].to_numpy(dtype=float)
    lo = df["low"].to_numpy(dtype=float)
    cl = df["close"].to_numpy(dtype=float)
    for i in range(len(cl)):
        out.append({
            "t": int(MASK_EPOCH_SEC + (offset_idx + i) * bar_sec),
            "o": float(op[i]),
            "h": float(hi[i]),
            "l": float(lo[i]),
            "c": float(cl[i]),
        })
    return out


def _annotate_levels(lines: Sequence[il.Line], *, price: float, daily_atr: float) -> List[Dict[str, Any]]:
    """Annotate as-of `intraday_levels.Line` items with empirical DRAW / BREAKS report cards."""
    out: List[Dict[str, Any]] = []
    for ln in lines:
        key = f"line:{ln.kind}"
        card = rc.lookup(key)
        dist_frac = abs(ln.px - price) / price if price > 0 else 0.0
        dist_atr = abs(ln.px - price) / daily_atr if daily_atr > 0 else 0.0
        if dist_atr > 6.0 and ln.kind not in ("day_hl", "round"):
            continue
        out.append({
            "price": float(ln.px),
            "side": ln.side,
            "above": ln.px >= price,
            "kind": ln.kind,
            "label": ln.label,
            "card_key": key,
            "grade": str(card.get("grade") or "NO DIFFERENCE"),
            "finding": str(card.get("finding") or card.get("grade") or "NO DIFFERENCE"),
            "sentence": str(card.get("sentence") or ""),
            "dist_frac": round(dist_frac, 5),
            "dist_atr": round(dist_atr, 2),
        })
    return out[:18]


def _check_breaks_stop_trap(
    stop: float,
    levels: Sequence[Mapping[str, Any]],
    *,
    price: float,
    daily_atr: float,
) -> Tuple[bool, str]:
    """Flag stops sitting right on an empirical BREAKS line (previous day's high/low, +5.7pp break-through)."""
    tol = max(price * 0.0045, daily_atr * 0.20)
    for lv in levels:
        if str(lv.get("finding") or "") != "BREAKS":
            continue
        lpx = float(lv["price"])
        if abs(stop - lpx) <= tol:
            return (
                True,
                f"Stop ({stop:g}) sat within {abs(stop - lpx) / price * 100:.2f}% of {lv['label']} "
                f"({lpx:g}, BREAKS +5.7pp once touched).",
            )
    return False, ""


@dataclass
class _ActiveSession:
    session_id: str
    alias: str
    coin: str
    interval: str
    asof_ms: int
    bar_ms: int
    price: float
    atr: float
    atr_frac: float
    visible_bars: List[Dict[str, Any]]
    future_bars_raw: List[Dict[str, float]]       # server-side only; masked on step
    future_bars_masked: List[Dict[str, Any]]
    levels: List[Dict[str, Any]]
    chart_read: Dict[str, Any]
    hourly_asof: pd.DataFrame
    default_hold_bars: int
    fee_maker: float
    fee_taker: float
    # Mutable progression state
    committed: bool = False
    action: str = ""                               # "long" | "short" | "pass"
    entry: Optional[float] = None
    stop: Optional[float] = None
    target: Optional[float] = None
    order_mode: str = "maker_alo"
    hold_bars: int = 48
    cursor: int = 0                                # how many future bars revealed so far
    filled: bool = False
    fill_bar_idx: Optional[int] = None
    mae_r: float = 0.0
    mfe_r: float = 0.0
    zero_edge_expected_r: Optional[float] = None
    fee_drag_r: Optional[float] = None
    breaks_trap: bool = False
    breaks_trap_note: str = ""
    resolved: bool = False
    grading: Optional[Dict[str, Any]] = None
    saved_rep_id: Optional[int] = None

    def public_init_payload(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "alias": self.alias,
            "interval": self.interval,
            "bar_sec": self.bar_ms // 1000,
            "price": self.price,
            "atr": round(self.atr, 6),
            "atr_frac": round(self.atr_frac, 5),
            "visible_bars": list(self.visible_bars),
            "levels": list(self.levels),
            "chart_read": dict(self.chart_read),
            "default_hold_bars": self.default_hold_bars,
            "max_future_bars": len(self.future_bars_masked),
            "fee_maker_bps": round(self.fee_maker * 10_000, 2),
            "fee_taker_bps": round(self.fee_taker * 10_000, 2),
        }


def build_replay_session_from_bars(
    coin: str,
    interval: str,
    k15: pd.DataFrame,
    asof_ms: int,
    *,
    profile: Any = None,
    session_id: Optional[str] = None,
    alias: str = "MASKED PERP",
) -> _ActiveSession:
    """Build a strictly zero-lookahead replay session from 15m klines split at `asof_ms`. Pure."""
    if interval not in INTERVAL_CFG:
        raise ValueError(f"interval must be one of {tuple(INTERVAL_CFG)}, got {interval!r}")
    cfg = INTERVAL_CFG[interval]
    bar_ms = cfg["bar_ms"]

    # Strict causal partition: past bars have close_time <= asof_ms; future bars open >= asof_ms.
    k15_sorted = k15.sort_values("open_time_ms").drop_duplicates("open_time_ms").reset_index(drop=True)
    k15_past = k15_sorted[k15_sorted["open_time_ms"] + bi.BAR_MS <= asof_ms].reset_index(drop=True)
    k15_fut = k15_sorted[k15_sorted["open_time_ms"] >= asof_ms].reset_index(drop=True)
    if k15_past.empty or k15_fut.empty:
        raise ValueError("Insufficient history before or after asof_ms for replay.")

    past_bars_df = _resample_interval(k15_past, interval)
    fut_bars_df = _resample_interval(k15_fut, interval)
    if len(past_bars_df) < 25 or len(fut_bars_df) < 5:
        raise ValueError("Not enough complete resampled bars around asof_ms.")

    vis_df = past_bars_df.iloc[-cfg["visible_bars"]:].reset_index(drop=True)
    fut_df = fut_bars_df.iloc[:cfg["future_bars"]].reset_index(drop=True)
    price = float(vis_df["close"].iloc[-1])

    daily_past = _to_daily(k15_past)
    daily_atr = _daily_atr(daily_past)
    if daily_atr <= 0:
        daily_atr = price * 0.03
    atr_frac = daily_atr / price if price > 0 else 0.03

    lines = il.intraday_lines(k15_past, asof_ms=asof_ms, daily_atr=daily_atr)
    levels = _annotate_levels(lines, price=price, daily_atr=daily_atr)

    # Zero-lookahead Chart Read using masked alias & as-of screen
    screen_asof: Dict[str, Any] = {
        "coin": alias,
        "price": price,
        "atr": daily_atr,
        "atr_frac": atr_frac,
        "levels": [lv for lv in levels if lv["kind"] in ("day_hl", "week_hl")],
        "intraday_levels": levels,
    }
    read = cr.build_chart_read(alias, interval, vis_df, screen_asof, profile=profile)

    fees = FeeSchedule.for_profile(profile) if profile is not None else FeeSchedule()
    bar_sec = bar_ms // 1000
    vis_masked = _mask_bars(vis_df, offset_idx=0, bar_sec=bar_sec)
    fut_masked = _mask_bars(fut_df, offset_idx=len(vis_masked), bar_sec=bar_sec)
    fut_raw = [
        {"o": float(r["open"]), "h": float(r["high"]), "l": float(r["low"]), "c": float(r["close"])}
        for _, r in fut_df.iterrows()
    ]
    hourly_asof = bi.to_hourly(k15_past)

    return _ActiveSession(
        session_id=session_id or uuid.uuid4().hex[:12],
        alias=alias,
        coin=coin.upper(),
        interval=interval,
        asof_ms=int(asof_ms),
        bar_ms=bar_ms,
        price=price,
        atr=daily_atr,
        atr_frac=atr_frac,
        visible_bars=vis_masked,
        future_bars_raw=fut_raw,
        future_bars_masked=fut_masked,
        levels=levels,
        chart_read=read,
        hourly_asof=hourly_asof,
        default_hold_bars=min(cfg["default_hold_bars"], len(fut_raw)),
        fee_maker=float(fees.effective_perp_maker),
        fee_taker=float(fees.effective_perp_taker),
    )


def _available_coins(data_dir: Path) -> List[str]:
    if not data_dir.exists():
        return []
    out: List[str] = []
    for c in bi.COINS:
        folder = data_dir / c
        if folder.is_dir() and any(folder.glob("klines_15m_*.parquet")):
            out.append(c)
    return out


class CryptoReplayGym:
    """Stateful manager for blind historical bar-replay sessions and SQLite rep statistics."""

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        data_dir: Optional[Path] = None,
        max_sessions: int = 64,
    ) -> None:
        self.db_path = db_path or DEFAULT_REPLAY_DB
        self.data_dir = Path(data_dir) if data_dir is not None else bi.default_data_dir()
        self._max_sessions = max(4, int(max_sessions))
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, _ActiveSession]" = OrderedDict()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        full = Path(repo_path(self.db_path))
        full.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(full), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript(_SCHEMA)
            yield conn
            conn.commit()
        finally:
            conn.close()

    def register_session(self, sess: _ActiveSession) -> Dict[str, Any]:
        with self._lock:
            self._sessions[sess.session_id] = sess
            self._sessions.move_to_end(sess.session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        return sess.public_init_payload()

    def new_session(
        self,
        *,
        interval: str = "1h",
        coin: Optional[str] = None,
        profile: Any = None,
        seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Sample a fresh masked non-locked window from `data/crypto_intraday/`."""
        iv = interval if interval in INTERVAL_CFG else "1h"
        cfg = INTERVAL_CFG[iv]
        rng = random.Random(seed)
        coins = _available_coins(self.data_dir)
        if not coins:
            raise ValueError(
                "No Binance intraday parquet files found in data/crypto_intraday/. "
                "Download history with: opt crypto intraday-history download"
            )
        if coin and coin.upper() in coins:
            cand_coins = [coin.upper()]
        else:
            cand_coins = list(coins)

        last_err: Optional[Exception] = None
        for attempt in range(12):
            chosen_coin = rng.choice(cand_coins)
            win_lo_s, win_hi_s = rng.choice(NON_LOCKED_WINDOWS)
            lo_ms = _ms(win_lo_s)
            hi_ms = _ms(win_hi_s)
            # Align asof_ms to bar boundary
            span_bars = max(1, (hi_ms - lo_ms) // cfg["bar_ms"])
            asof_ms = lo_ms + rng.randint(0, span_bars) * cfg["bar_ms"]
            start_ms = asof_ms - cfg["context_days"] * il.DAY_MS
            end_ms = asof_ms + (cfg["future_bars"] + 8) * cfg["bar_ms"]
            try:
                k15 = bi.load_klines(chosen_coin, start_ms, end_ms, data_dir=self.data_dir)
                alias = f"BLIND-{rng.randint(100, 999)}"
                sess = build_replay_session_from_bars(
                    chosen_coin, iv, k15, asof_ms, profile=profile, alias=alias,
                )
                return self.register_session(sess)
            except Exception as exc:
                last_err = exc
                continue
        raise ValueError(f"Could not sample a complete non-locked replay window: {last_err}")

    def _get(self, session_id: str) -> _ActiveSession:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise ValueError("Replay session not found or expired. Start a new blind rep.")
            return sess

    def commit(
        self,
        session_id: str,
        *,
        action: str,
        entry: Optional[float] = None,
        stop: Optional[float] = None,
        target: Optional[float] = None,
        hold_bars: Optional[int] = None,
        order_mode: str = "maker_alo",
    ) -> Dict[str, Any]:
        """Lock the user's Long / Short / Pass decision before stepping forward."""
        sess = self._get(session_id)
        if sess.committed:
            raise ValueError("Decision already committed for this rep. Step forward or start a new rep.")
        act = str(action or "").strip().lower()
        if act not in ("long", "short", "pass"):
            raise ValueError("action must be 'long', 'short', or 'pass'.")
        hb = int(hold_bars) if (hold_bars is not None and int(hold_bars) > 0) else sess.default_hold_bars
        hb = max(1, min(hb, len(sess.future_bars_raw)))

        if act == "pass":
            sess.committed = True
            sess.action = "pass"
            sess.hold_bars = hb
            return {
                "ok": True,
                "session_id": sess.session_id,
                "action": "pass",
                "hold_bars": hb,
                "breaks_stop_trap": False,
                "breaks_trap_note": "",
            }

        entry_px = float(entry) if (entry is not None and math.isfinite(float(entry)) and float(entry) > 0) else sess.price
        if stop is None or target is None:
            raise ValueError("Long/Short decisions require both a stop and a target price.")
        stop_px = float(stop)
        target_px = float(target)
        if not (math.isfinite(stop_px) and math.isfinite(target_px) and stop_px > 0 and target_px > 0):
            raise ValueError("Stop and target must be finite positive numbers.")
        sign = 1 if act == "long" else -1
        if sign * (stop_px - entry_px) >= 0 or sign * (target_px - entry_px) <= 0:
            raise ValueError("Stop and target must sit on opposite sides of entry for this side.")

        mode = "taker" if str(order_mode).lower() == "taker" else "maker_alo"
        stop_dist = abs(entry_px - stop_px) / entry_px
        reward_r = abs(target_px - entry_px) / abs(entry_px - stop_px)
        fee_one_way = sess.fee_taker if mode == "taker" else sess.fee_maker
        slip_bps = 4.0 if mode == "taker" else 2.0
        cost_frac = 2.0 * fee_one_way + slip_bps / 10_000.0
        fee_drag_r = cost_frac / stop_dist if stop_dist > 0 else 0.0

        # Zero-Edge Expected R strictly as-of `asof_ms` (zero lookahead!)
        zero_edge_r: Optional[float] = None
        hold_hours = min(pc.MAX_HOLD_HOURS, max(1.0, hb * (sess.bar_ms / 3_600_000.0)))
        try:
            card = pc.build_plan_card(
                pc.PlanInputs(
                    coin=sess.coin,
                    side=act,
                    entry=entry_px,
                    stop=stop_px,
                    target=target_px,
                    hold_hours=hold_hours,
                    order_mode=mode,
                    slip_bps=slip_bps,
                ),
                hourly=sess.hourly_asof,
                now_ms=sess.asof_ms,
                n_paths=2_000,
            )
            nl = card.get("no_lean") or {}
            if nl.get("available") and nl.get("expected_r") is not None:
                zero_edge_r = float(nl["expected_r"])
        except Exception:
            zero_edge_r = None
        if zero_edge_r is None:
            # Pure driftless geometry expectation minus fee drag: 0 - fee_drag_r
            p_geo = 1.0 / (1.0 + reward_r)
            zero_edge_r = p_geo * reward_r - (1.0 - p_geo) - fee_drag_r

        trap, trap_note = _check_breaks_stop_trap(stop_px, sess.levels, price=sess.price, daily_atr=sess.atr)

        sess.committed = True
        sess.action = act
        sess.entry = entry_px
        sess.stop = stop_px
        sess.target = target_px
        sess.order_mode = mode
        sess.hold_bars = hb
        sess.fee_drag_r = round(fee_drag_r, 4)
        sess.zero_edge_expected_r = round(zero_edge_r, 4)
        sess.breaks_trap = trap
        sess.breaks_trap_note = trap_note
        if abs(entry_px / sess.price - 1.0) <= IMMEDIATE_FILL:
            sess.filled = True
            sess.fill_bar_idx = None

        return {
            "ok": True,
            "session_id": sess.session_id,
            "action": act,
            "entry": entry_px,
            "stop": stop_px,
            "target": target_px,
            "order_mode": mode,
            "hold_bars": hb,
            "reward_r": round(reward_r, 2),
            "fee_drag_r": sess.fee_drag_r,
            "zero_edge_expected_r": sess.zero_edge_expected_r,
            "breaks_stop_trap": trap,
            "breaks_trap_note": trap_note,
        }

    def step(self, session_id: str, *, steps: int = 1) -> Dict[str, Any]:
        """Reveal the next `steps` future bars (`steps <= 0` resolves to completion) and grade once decided."""
        sess = self._get(session_id)
        if not sess.committed:
            raise ValueError("Commit a Long, Short, or Pass decision before stepping forward.")
        if sess.resolved:
            return {
                "session_id": sess.session_id,
                "new_bars": [],
                "cursor": sess.cursor,
                "resolved": True,
                "grading": sess.grading,
                "reveal": {"coin": sess.coin, "asof_utc": _utc_iso(sess.asof_ms), "interval": sess.interval},
                "stats": self.stats(),
            }

        target_cursor = (
            sess.hold_bars
            if steps <= 0
            else min(sess.hold_bars, sess.cursor + int(steps))
        )
        new_bars: List[Dict[str, Any]] = []

        if sess.action == "pass":
            for i in range(sess.cursor, target_cursor):
                new_bars.append(sess.future_bars_masked[i])
                sess.cursor = i + 1
            if sess.cursor >= sess.hold_bars:
                self._finalize_pass(sess)
        else:
            side = 1 if sess.action == "long" else -1
            assert sess.entry is not None and sess.stop is not None and sess.target is not None
            entry, stop, target = sess.entry, sess.stop, sess.target
            risk = abs(entry - stop)
            for i in range(sess.cursor, target_cursor):
                b = sess.future_bars_raw[i]
                new_bars.append(sess.future_bars_masked[i])
                sess.cursor = i + 1
                just_filled = False
                if not sess.filled:
                    if b["l"] <= entry <= b["h"]:
                        sess.filled = True
                        sess.fill_bar_idx = i
                        just_filled = True
                    else:
                        continue
                # Conservative bar exit check: stop before target; fill bar can only stop.
                stop_open = b["o"] <= stop if side > 0 else b["o"] >= stop
                stop_hit = b["l"] <= stop if side > 0 else b["h"] >= stop
                if stop_hit or (stop_open and not just_filled):
                    px = b["o"] if (stop_open and not just_filled) else stop
                    sess.mae_r = min(sess.mae_r, side * (px - entry) / risk)
                    self._finalize_trade(sess, status="stop", exit_px=px)
                    break
                if just_filled:
                    adv = b["l"] if side > 0 else b["h"]
                    sess.mae_r = min(sess.mae_r, side * (adv - entry) / risk)
                    sess.mfe_r = max(sess.mfe_r, side * (b["c"] - entry) / risk)
                    continue
                tgt_open = b["o"] >= target if side > 0 else b["o"] <= target
                tgt_hit = b["h"] >= target if side > 0 else b["l"] <= target
                if tgt_hit or tgt_open:
                    px = b["o"] if tgt_open else target
                    if not tgt_open:
                        adv = b["l"] if side > 0 else b["h"]
                        sess.mae_r = min(sess.mae_r, side * (adv - entry) / risk)
                    sess.mfe_r = max(sess.mfe_r, side * (px - entry) / risk)
                    self._finalize_trade(sess, status="target", exit_px=px)
                    break
                adv = b["l"] if side > 0 else b["h"]
                fav = b["h"] if side > 0 else b["l"]
                sess.mae_r = min(sess.mae_r, side * (adv - entry) / risk)
                sess.mfe_r = max(sess.mfe_r, side * (fav - entry) / risk)

            if not sess.resolved and sess.cursor >= sess.hold_bars:
                if not sess.filled:
                    self._finalize_trade(sess, status="unfilled", exit_px=None)
                else:
                    last_c = sess.future_bars_raw[sess.cursor - 1]["c"]
                    sess.mae_r = min(sess.mae_r, side * (last_c - entry) / risk)
                    sess.mfe_r = max(sess.mfe_r, side * (last_c - entry) / risk)
                    self._finalize_trade(sess, status="time", exit_px=last_c)

        out: Dict[str, Any] = {
            "session_id": sess.session_id,
            "new_bars": new_bars,
            "cursor": sess.cursor,
            "hold_bars": sess.hold_bars,
            "filled": sess.filled,
            "resolved": sess.resolved,
            "live_mae_r": round(sess.mae_r, 3) if sess.filled else None,
            "live_mfe_r": round(sess.mfe_r, 3) if sess.filled else None,
        }
        if sess.resolved:
            out["grading"] = sess.grading
            out["reveal"] = {"coin": sess.coin, "asof_utc": _utc_iso(sess.asof_ms), "interval": sess.interval}
            out["stats"] = self.stats()
        return out

    def _finalize_pass(self, sess: _ActiveSession) -> None:
        window = sess.future_bars_raw[:sess.cursor]
        hi = max(b["h"] for b in window)
        lo = min(b["l"] for b in window)
        end_c = window[-1]["c"]
        up_atr = (hi - sess.price) / sess.atr if sess.atr > 0 else 0.0
        dn_atr = (sess.price - lo) / sess.atr if sess.atr > 0 else 0.0
        end_ret = (end_c / sess.price - 1.0) if sess.price > 0 else 0.0
        sess.resolved = True
        sess.grading = {
            "status": "pass",
            "exit_px": round(end_c, 6),
            "gross_r": None,
            "fee_drag_r": 0.0,
            "realized_r": None,
            "zero_edge_expected_r": None,
            "skill_alpha_r": None,
            "mae_r": None,
            "mfe_r": None,
            "edge_efficiency": None,
            "bars_held": sess.cursor,
            "breaks_stop_trap": False,
            "breaks_trap_note": "",
            "pass_max_up_atr": round(up_atr, 2),
            "pass_max_dn_atr": round(dn_atr, 2),
            "pass_end_ret_pct": round(end_ret * 100.0, 2),
        }
        self._save_rep(sess)

    def _finalize_trade(self, sess: _ActiveSession, *, status: str, exit_px: Optional[float]) -> None:
        side = 1 if sess.action == "long" else -1
        assert sess.entry is not None and sess.stop is not None
        risk = abs(sess.entry - sess.stop)
        if exit_px is None:
            gross_r: Optional[float] = None
            realized_r: Optional[float] = None
            skill_alpha: Optional[float] = None
            mae_out: Optional[float] = None
            mfe_out: Optional[float] = None
            eff: Optional[float] = None
            bars_held = 0
        else:
            gross_r = side * (exit_px - sess.entry) / risk
            fee_r = float(sess.fee_drag_r or 0.0)
            realized_r = gross_r - fee_r
            skill_alpha = (
                realized_r - float(sess.zero_edge_expected_r)
                if sess.zero_edge_expected_r is not None
                else None
            )
            mae_out = sess.mae_r
            mfe_out = sess.mfe_r
            eff = (gross_r / mfe_out) if (mfe_out > 1e-9) else None
            start_idx = sess.fill_bar_idx if sess.fill_bar_idx is not None else 0
            bars_held = max(1, sess.cursor - start_idx)

        sess.resolved = True
        sess.grading = {
            "status": status,
            "exit_px": round(exit_px, 6) if exit_px is not None else None,
            "gross_r": round(gross_r, 4) if gross_r is not None else None,
            "fee_drag_r": sess.fee_drag_r,
            "realized_r": round(realized_r, 4) if realized_r is not None else None,
            "zero_edge_expected_r": sess.zero_edge_expected_r,
            "skill_alpha_r": round(skill_alpha, 4) if skill_alpha is not None else None,
            "mae_r": round(mae_out, 4) if mae_out is not None else None,
            "mfe_r": round(mfe_out, 4) if mfe_out is not None else None,
            "edge_efficiency": round(eff, 4) if eff is not None else None,
            "bars_held": bars_held,
            "breaks_stop_trap": sess.breaks_trap,
            "breaks_trap_note": sess.breaks_trap_note,
        }
        self._save_rep(sess)

    def _save_rep(self, sess: _ActiveSession) -> None:
        g = sess.grading or {}
        now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
        stance = str((sess.chart_read or {}).get("stance") or "")[:80]
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO crypto_replay_reps (
                    ts_ms, session_id, coin, interval, asof_ms, action,
                    entry, stop, target, order_mode, hold_bars, status, exit_px,
                    gross_r, fee_drag_r, realized_r, zero_edge_expected_r, skill_alpha_r,
                    mae_r, mfe_r, edge_efficiency, bars_held,
                    breaks_stop_trap, breaks_trap_note, chart_read_stance
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    now_ms, sess.session_id, sess.coin, sess.interval, sess.asof_ms, sess.action,
                    sess.entry, sess.stop, sess.target, sess.order_mode, sess.hold_bars,
                    str(g.get("status") or ""), g.get("exit_px"),
                    g.get("gross_r"), g.get("fee_drag_r"), g.get("realized_r"),
                    g.get("zero_edge_expected_r"), g.get("skill_alpha_r"),
                    g.get("mae_r"), g.get("mfe_r"), g.get("edge_efficiency"),
                    g.get("bars_held"),
                    1 if g.get("breaks_stop_trap") else 0,
                    str(g.get("breaks_trap_note") or ""),
                    stance,
                ),
            )
            sess.saved_rep_id = int(cur.lastrowid or 0)

    def stats(self, *, limit: int = 50) -> Dict[str, Any]:
        """Compute rolling 20/50 Skill Alpha, BREAKS trap rate, MAE/MFE, and recent rep history."""
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM crypto_replay_reps ORDER BY id DESC LIMIT 500").fetchall()]

        trades = [r for r in rows if r["action"] in ("long", "short") and r["realized_r"] is not None]
        passes = [r for r in rows if r["action"] == "pass"]
        unfilled = [r for r in rows if r["status"] == "unfilled"]

        def _rolling(subset: Sequence[Mapping[str, Any]], window: int) -> Dict[str, Any]:
            sl = list(subset[:window])
            n = len(sl)
            if not n:
                return {"window": window, "n": 0, "ready": False, "mean_realized_r": None,
                        "mean_zero_edge_r": None, "mean_skill_alpha_r": None, "win_rate": None}
            rr = [float(x["realized_r"]) for x in sl if x["realized_r"] is not None]
            zr = [float(x["zero_edge_expected_r"]) for x in sl if x["zero_edge_expected_r"] is not None]
            sa = [float(x["skill_alpha_r"]) for x in sl if x["skill_alpha_r"] is not None]
            wins = sum(1 for v in rr if v > 0)
            return {
                "window": window,
                "n": n,
                "ready": n >= window,
                "mean_realized_r": round(sum(rr) / len(rr), 3) if rr else None,
                "mean_zero_edge_r": round(sum(zr) / len(zr), 3) if zr else None,
                "mean_skill_alpha_r": round(sum(sa) / len(sa), 3) if sa else None,
                "win_rate": round(wins / len(rr), 3) if rr else None,
            }

        rr_all = [float(x["realized_r"]) for x in trades]
        sa_all = [float(x["skill_alpha_r"]) for x in trades if x["skill_alpha_r"] is not None]
        maes = [float(x["mae_r"]) for x in trades if x["mae_r"] is not None]
        mfes = [float(x["mfe_r"]) for x in trades if x["mfe_r"] is not None]
        effs = [float(x["edge_efficiency"]) for x in trades if x["edge_efficiency"] is not None]
        traps = sum(1 for x in trades if int(x.get("breaks_stop_trap") or 0) == 1)

        # Cumulative skill alpha curve (oldest to newest)
        cum = 0.0
        alpha_curve: List[float] = []
        for x in reversed(trades[:100]):
            if x["skill_alpha_r"] is not None:
                cum += float(x["skill_alpha_r"])
                alpha_curve.append(round(cum, 3))

        return {
            "total_reps": len(rows),
            "trade_reps": len(trades),
            "pass_reps": len(passes),
            "unfilled_reps": len(unfilled),
            "win_rate": round(sum(1 for v in rr_all if v > 0) / len(rr_all), 3) if rr_all else None,
            "mean_realized_r": round(sum(rr_all) / len(rr_all), 3) if rr_all else None,
            "mean_skill_alpha_r": round(sum(sa_all) / len(sa_all), 3) if sa_all else None,
            "breaks_trap_rate": round(traps / len(trades), 3) if trades else None,
            "median_mae_r": round(float(median(maes)), 3) if maes else None,
            "median_mfe_r": round(float(median(mfes)), 3) if mfes else None,
            "median_edge_efficiency": round(float(median(effs)), 3) if effs else None,
            "rolling_20": _rolling(trades, 20),
            "rolling_50": _rolling(trades, 50),
            "alpha_curve": alpha_curve,
            "recent_reps": rows[:limit],
        }


__all__ = [
    "CryptoReplayGym",
    "DEFAULT_REPLAY_DB",
    "INTERVAL_CFG",
    "NON_LOCKED_WINDOWS",
    "build_replay_session_from_bars",
]
