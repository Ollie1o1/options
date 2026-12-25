"""Real option-chain loader, intraday equity OHLC high/low reader, and local freshness inspector.

Reads real per-contract quotes from `data/chain_archive.db` (`chain_snapshots`) with optional
opt-in live CBOE quote refresh (`src.cboe_client.fetch_chain`), and reads real intraday
`high`/`low` bars from `data/equity_ohlcv.db` (`ohlcv`).

Strict safety rules:
  - Never fabricates quotes or fills in one-sided/missing bid-ask quotes.
  - Never compares split/dividend-adjusted equity OHLCV closes directly against raw option strikes;
    always uses the chain's own unadjusted `spot` when selecting strikes and computing moneyness.
  - Never queries locked forward-study databases.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
from statistics import median
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from src.paths import repo_path

DEFAULT_CHAIN_DB: str = "data/chain_archive.db"
DEFAULT_OHLCV_DB: str = "data/equity_ohlcv.db"
DEFAULT_DOLT_DB: str = "data/dolt_options.db"

# Wealthsimple USD published option fee schedule (verified in config.json paper_trading)
_WS_INDEX_FEES: Dict[str, float] = {
    "SPX": 1.00,
    "SPXW": 1.00,
    "VIX": 1.00,
    "RUT": 0.50,
    "XSP": 0.25,
}


def option_commission_per_contract(broker: str, symbol: str = "") -> float:
    """Return realistic per-contract option commission in USD for the operator's broker profile.

    - Wealthsimple USD (`wealthsimple_usd`): $0.00 on equity/ETF options; exchange fee on index options.
    - IBKR Canada (`ibkr_canada` / `ibkr`): $0.65/contract baseline.
    """
    b = str(broker or "wealthsimple_usd").strip().lower()
    sym = str(symbol or "").strip().upper()
    if "wealthsimple" in b:
        return float(_WS_INDEX_FEES.get(sym, 0.0))
    return 0.65


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _clean_iv(val: Any) -> Optional[float]:
    f = _opt_float(val)
    if f is None or f <= 0.0:
        return None
    if f > 5.0:
        f = f / 100.0
    return f if 0.02 <= f <= 4.0 else None


def _normalize_full_chain(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    ref_date: dt.date,
    quote_source: str,
    snap_date: str,
) -> Tuple[
    Dict[str, List[Dict[str, Any]]],
    Dict[str, List[Dict[str, Any]]],
    Optional[float],
    Optional[str],
    Dict[str, int],
]:
    """Filter raw CBOE / archive rows into two-sided calls & puts grouped by expiration with drop stats."""
    by_exp_calls: Dict[str, List[Dict[str, Any]]] = {}
    by_exp_puts: Dict[str, List[Dict[str, Any]]] = {}
    spots: List[float] = []
    latest_ts: Optional[str] = None
    raw_count = 0
    two_sided_count = 0
    dropped_one_sided = 0
    dropped_expired = 0

    for r in raw_rows:
        t_raw = str(r.get("type") or "").strip().lower()
        ot = "call" if t_raw.startswith("c") else "put" if t_raw.startswith("p") else ""
        if not ot:
            continue
        raw_count += 1
        sp = _opt_float(r.get("spot"))
        if sp is not None and sp > 0.0:
            spots.append(sp)
        exp = str(r.get("expiration") or "")[:10]
        if len(exp) != 10:
            dropped_expired += 1
            continue
        try:
            dte = (dt.date.fromisoformat(exp) - ref_date).days
        except ValueError:
            dropped_expired += 1
            continue
        if dte <= 0:
            dropped_expired += 1
            continue
        k = _opt_float(r.get("strike"))
        bid = _opt_float(r.get("bid"))
        ask = _opt_float(r.get("ask"))
        # Strict two-sided quote requirement: never invent missing bids/asks
        if k is None or bid is None or ask is None or k <= 0.0 or bid <= 0.0 or ask < bid:
            dropped_one_sided += 1
            continue
        mid = 0.5 * (bid + ask)
        if mid <= 0.0:
            dropped_one_sided += 1
            continue
        half_sp = max(0.0, 0.5 * (ask - bid))
        spread_bps = ((ask - bid) / mid) * 10_000.0
        snap_ts = str(r.get("snapshot_ts") or "") or None
        if snap_ts and (latest_ts is None or snap_ts > latest_ts):
            latest_ts = snap_ts
        item: Dict[str, Any] = {
            "contract": str(r.get("contract") or ""),
            "type": ot,
            "strike": k,
            "expiration": exp,
            "dte": int(dte),
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "half_spread": half_sp,
            "spread_bps": spread_bps,
            "iv": _clean_iv(r.get("iv")),
            "delta": _opt_float(r.get("delta")),
            "theta": _opt_float(r.get("theta")),
            "open_interest": int(_opt_float(r.get("open_interest")) or 0),
            "volume": int(_opt_float(r.get("volume")) or 0),
            "spot": sp,
            "snap_date": snap_date,
            "quote_as_of": snap_ts or snap_date,
            "quote_source": quote_source,
            "provider_source": str(r.get("source") or quote_source),
        }
        if ot == "call":
            by_exp_calls.setdefault(exp, []).append(item)
        else:
            by_exp_puts.setdefault(exp, []).append(item)
        two_sided_count += 1

    for exp in by_exp_calls:
        by_exp_calls[exp].sort(key=lambda c: float(c["strike"]))
    for exp in by_exp_puts:
        by_exp_puts[exp].sort(key=lambda c: float(c["strike"]))
    chain_spot = float(median(spots)) if spots else None
    all_exps = set(by_exp_calls.keys()) | set(by_exp_puts.keys())
    stats = {
        "raw_rows": raw_count,
        "two_sided_rows": two_sided_count,
        "dropped_one_sided": dropped_one_sided,
        "dropped_expired": dropped_expired,
        "expirations": len(all_exps),
    }
    return by_exp_calls, by_exp_puts, chain_spot, latest_ts, stats


def _normalize_chain_rows(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    opt_type: str,
    ref_date: dt.date,
    quote_source: str,
    snap_date: str,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Optional[float], Optional[str]]:
    """Filter raw CBOE / archive rows to two-sided quotes of `opt_type` grouped by expiration."""
    calls, puts, chain_spot, latest_ts, _stats = _normalize_full_chain(
        raw_rows, ref_date=ref_date, quote_source=quote_source, snap_date=snap_date
    )
    by_exp = calls if opt_type == "call" else puts
    return by_exp, chain_spot, latest_ts


def _pick_atm_contract(
    contracts: Sequence[Dict[str, Any]],
    *,
    spot: float,
    max_rel_dist: float = 0.08,
) -> Optional[Dict[str, Any]]:
    near = [c for c in contracts if abs(float(c["strike"]) - spot) / spot <= max_rel_dist]
    if not near:
        return None
    liquid = [c for c in near if int(c.get("open_interest") or 0) >= 10]
    pool = liquid if liquid else near
    # Among contracts very close to ATM (<=1.5%), avoid dead/wide odd strikes when an adjacent strike is tight
    atm_band = [c for c in pool if abs(float(c["strike"]) - spot) / spot <= 0.015]
    if len(atm_band) >= 2:
        return min(
            atm_band,
            key=lambda c: (
                abs(float(c["strike"]) - spot) / spot * 4.0 + min(float(c["spread_bps"]), 2000.0) / 10_000.0,
                -int(c.get("open_interest") or 0),
            ),
        )
    return min(
        pool,
        key=lambda c: (
            abs(float(c["strike"]) - spot),
            float(c["spread_bps"]),
            -int(c.get("open_interest") or 0),
        ),
    )


def _select_long_option(
    by_exp: Mapping[str, List[Dict[str, Any]]],
    *,
    spot: float,
    horizon_days: float,
) -> Optional[Dict[str, Any]]:
    target_dte = max(90, int(round(horizon_days + 30.0)))
    min_dte = max(21, int(round(horizon_days + 7.0)))
    max_dte = max(210, target_dte + 90)

    candidates: List[Tuple[int, int, Dict[str, Any]]] = []
    for _exp, contracts in by_exp.items():
        if not contracts:
            continue
        dte = int(contracts[0]["dte"])
        if not (min_dte <= dte <= max_dte):
            continue
        pick = _pick_atm_contract(contracts, spot=spot, max_rel_dist=0.08)
        if pick is not None:
            candidates.append((abs(dte - target_dte), dte, pick))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], -x[1]))
    chosen = dict(candidates[0][2])
    chosen["chain_spot"] = spot
    return chosen


def _select_debit_vertical(
    by_exp: Mapping[str, List[Dict[str, Any]]],
    *,
    spot: float,
    is_bull: bool,
    horizon_days: float,
    target_dist_frac: Optional[float],
) -> Optional[Dict[str, Any]]:
    sign = 1.0 if is_bull else -1.0
    target_dte = max(45, int(round(horizon_days + 15.0)))
    min_dte = max(21, int(round(horizon_days + 7.0)))
    max_dte = max(180, target_dte + 75)
    tgt_move = max(0.04, min(0.25, float(target_dist_frac))) if (target_dist_frac and target_dist_frac > 0.0) else 0.08
    want_short_k = spot * (1.0 + sign * tgt_move)

    candidates: List[Tuple[int, int, Dict[str, Any]]] = []
    for _exp, contracts in by_exp.items():
        if len(contracts) < 2:
            continue
        dte = int(contracts[0]["dte"])
        if not (min_dte <= dte <= max_dte):
            continue
        long_leg = _pick_atm_contract(contracts, spot=spot, max_rel_dist=0.06)
        if long_leg is None:
            continue
        k_long = float(long_leg["strike"])
        otm_pool = [
            c for c in contracts
            if (is_bull and float(c["strike"]) > k_long) or (not is_bull and float(c["strike"]) < k_long)
        ]
        if not otm_pool:
            continue
        # Filter to economically sensible vertical spreads (debit > $0.05 and < 90% of width)
        valid_shorts: List[Dict[str, Any]] = []
        for s_leg in otm_pool:
            width = abs(float(s_leg["strike"]) - k_long)
            net_mid = float(long_leg["mid"]) - float(s_leg["mid"])
            if width >= max(1.0, spot * 0.015) and 0.05 <= net_mid < 0.90 * width:
                valid_shorts.append(s_leg)
        if not valid_shorts:
            continue
        short_leg = min(
            valid_shorts,
            key=lambda c: (abs(float(c["strike"]) - want_short_k), float(c["spread_bps"])),
        )
        width = abs(float(short_leg["strike"]) - k_long)
        net_mid = float(long_leg["mid"]) - float(short_leg["mid"])
        net_bid = max(0.0, float(long_leg["bid"]) - float(short_leg["ask"]))
        net_ask = float(long_leg["ask"]) - float(short_leg["bid"])
        half_sp = max(0.005, net_ask - net_mid)
        spread_bps = ((2.0 * half_sp) / net_mid) * 10_000.0 if net_mid > 0.0 else 0.0
        iv_vals = [x for x in (long_leg.get("iv"), short_leg.get("iv")) if x is not None]
        iv_avg = sum(float(x) for x in iv_vals) / len(iv_vals) if iv_vals else None

        candidates.append((
            abs(dte - target_dte),
            dte,
            {
                "type": long_leg["type"],
                "expiration": long_leg["expiration"],
                "dte": dte,
                "long_leg": long_leg,
                "short_leg": short_leg,
                "long_strike": k_long,
                "short_strike": float(short_leg["strike"]),
                "width": width,
                "net_bid": net_bid,
                "net_ask": net_ask,
                "net_mid": net_mid,
                "net_cross": net_ask,
                "half_spread": half_sp,
                "spread_bps": spread_bps,
                "iv": iv_avg,
                "open_interest": min(int(long_leg["open_interest"]), int(short_leg["open_interest"])),
                "chain_spot": spot,
                "snap_date": long_leg["snap_date"],
                "quote_as_of": long_leg["quote_as_of"],
                "quote_source": long_leg["quote_source"],
                "provider_source": long_leg["provider_source"],
            },
        ))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], -x[1]))
    return candidates[0][2]


def _select_bull_put_spread(
    by_exp_puts: Mapping[str, List[Dict[str, Any]]],
    *,
    spot: float,
) -> Optional[Dict[str, Any]]:
    """Select the cleanest 60–120 DTE 5%-wide Bull Put Credit Spread matching the registered O1 rule.

    Requires finite delta within ±0.08 of -0.25 on the short put (no moneyness fallback), a liquid two-sided
    long put ~5% of spot below the short strike, positive natural credit, and round-trip friction <= 25%.
    """
    d_lo, d_hi, tgt_dte = 60, 120, 90
    tgt_delta, delta_tol, wing_pct, max_fric = 0.25, 0.08, 0.05, 0.25

    candidates: List[Tuple[int, float, Dict[str, Any]]] = []
    for _exp, puts in by_exp_puts.items():
        if len(puts) < 2:
            continue
        dte = int(puts[0]["dte"])
        if not (d_lo <= dte <= d_hi):
            continue
        short_pool = [
            c for c in puts
            if float(c["strike"]) <= spot
            and float(c["bid"]) >= 0.05
            and c.get("delta") is not None
            and math.isfinite(float(c["delta"]))
            and abs(abs(float(c["delta"])) - tgt_delta) <= delta_tol
        ]
        if not short_pool:
            continue
        short_leg = min(short_pool, key=lambda c: abs(abs(float(c["delta"])) - tgt_delta))
        ks = float(short_leg["strike"])
        tgt_kl = ks - max(1.0, spot * wing_pct)
        long_pool = [
            c for c in puts
            if float(c["strike"]) < ks
            and float(c["bid"]) >= 0.02
            and tgt_kl > 0.0
            and abs(float(c["strike"]) - tgt_kl) / tgt_kl <= 0.06
        ]
        if not long_pool:
            continue
        long_leg = min(long_pool, key=lambda c: abs(float(c["strike"]) - tgt_kl))
        kl = float(long_leg["strike"])
        width = ks - kl
        cr_mid = float(short_leg["mid"]) - float(long_leg["mid"])
        cr_cross = float(short_leg["bid"]) - float(long_leg["ask"])
        cr_ask = float(short_leg["ask"]) - float(long_leg["bid"])
        if width <= 0.0 or cr_mid <= 0.05 or cr_cross <= 0.0 or cr_mid >= width:
            continue
        rt = (float(short_leg["ask"]) - float(short_leg["bid"])) + (float(long_leg["ask"]) - float(long_leg["bid"]))
        fric = rt / cr_cross
        if fric > max_fric:
            continue
        half_sp = max(0.005, 0.5 * rt)
        spread_bps = (rt / cr_mid) * 10_000.0
        iv_vals = [x for x in (short_leg.get("iv"), long_leg.get("iv")) if x is not None]
        iv_avg = sum(float(x) for x in iv_vals) / len(iv_vals) if iv_vals else None
        candidates.append((
            abs(dte - tgt_dte),
            fric,
            {
                "type": "put",
                "expiration": short_leg["expiration"],
                "dte": dte,
                "short_leg": short_leg,
                "long_leg": long_leg,
                "short_strike": ks,
                "long_strike": kl,
                "width": width,
                "credit_mid": cr_mid,
                "credit_cross": cr_cross,
                "credit_ask": cr_ask,
                "half_spread": half_sp,
                "spread_bps": spread_bps,
                "friction_pct": fric,
                "short_delta": float(short_leg["delta"]),
                "iv": iv_avg,
                "open_interest": min(int(short_leg["open_interest"]), int(long_leg["open_interest"])),
                "chain_spot": spot,
                "snap_date": short_leg["snap_date"],
                "quote_as_of": short_leg["quote_as_of"],
                "quote_source": short_leg["quote_source"],
                "provider_source": short_leg["provider_source"],
            },
        ))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]


def _load_archive_rows(
    symbol: str,
    *,
    chain_db: str,
    max_snap_age_days: int,
    today: dt.date,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    full = repo_path(chain_db)
    if not os.path.exists(full):
        return [], None
    try:
        con = sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=10.0)
        con.row_factory = sqlite3.Row
        try:
            row = con.execute(
                "SELECT MAX(snap_date) AS mx FROM chain_snapshots WHERE symbol = ?",
                (symbol,),
            ).fetchone()
            if row is None or not row["mx"]:
                return [], None
            snap_date = str(row["mx"])[:10]
            try:
                snap_dt = dt.date.fromisoformat(snap_date)
            except ValueError:
                return [], None
            age_days = (today - snap_dt).days
            if age_days < -1 or age_days > max_snap_age_days:
                return [], None
            rows = [
                dict(r)
                for r in con.execute(
                    """
                    SELECT contract, type, strike, expiration, bid, ask, iv, delta, theta,
                           open_interest, volume, spot, snapshot_ts, source
                    FROM chain_snapshots
                    WHERE symbol = ? AND snap_date = ?
                    """,
                    (symbol, snap_date),
                ).fetchall()
            ]
            return rows, snap_date
        finally:
            con.close()
    except sqlite3.Error:
        return [], None


def load_equity_option_quotes(
    symbol: str,
    *,
    direction: str = "bull",
    horizon_days: float = 14.0,
    target_dist_frac: Optional[float] = None,
    fallback_spot: Optional[float] = None,
    chain_db: Optional[str] = DEFAULT_CHAIN_DB,
    refresh_live: bool = False,
    cboe_fetcher: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
    max_snap_age_days: int = 21,
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Load real ~90 DTE long option and debit vertical spread quotes for `symbol`.

    Prefers live CBOE when `refresh_live=True`, otherwise reads `data/chain_archive.db` with
    zero network calls. Never fabricates quotes; returns `long_option=None` / `debit_vertical=None`
    when no real two-sided quotes are available so callers can fall back to theoretical BS honestly.
    """
    sym = str(symbol or "").strip().upper()
    is_bull = str(direction or "bull").strip().lower() in ("bull", "bullish", "long", "up", "buy", "call")
    opt_type = "call" if is_bull else "put"
    ref_today = today or dt.date.today()

    raw_rows: List[Dict[str, Any]] = []
    quote_source = "theoretical_bs"
    snap_date = ref_today.isoformat()

    if refresh_live:
        fetcher = cboe_fetcher
        if fetcher is None:
            from src import cboe_client

            def _live_fetch(s: str) -> List[Dict[str, Any]]:
                cboe_client.clear_cache()
                return cboe_client.fetch_chain(s, timeout=12)

            fetcher = _live_fetch
        try:
            live_rows = fetcher(sym) or []
            if live_rows:
                raw_rows = list(live_rows)
                quote_source = "live_cboe"
                snap_date = ref_today.isoformat()
        except Exception:
            raw_rows = []

    if not raw_rows and chain_db:
        arch_rows, arch_date = _load_archive_rows(
            sym, chain_db=chain_db, max_snap_age_days=max_snap_age_days, today=ref_today
        )
        if arch_rows and arch_date:
            raw_rows = arch_rows
            quote_source = "archived_chain"
            snap_date = arch_date

    if not raw_rows:
        return {
            "available": False,
            "quote_source": "theoretical_bs",
            "snap_date": None,
            "quote_as_of": None,
            "chain_spot": None,
            "long_option": None,
            "debit_vertical": None,
            "bull_put_spread": None,
            "by_exp_calls": {},
            "by_exp_puts": {},
            "chain_stats": {
                "raw_rows": 0,
                "two_sided_rows": 0,
                "dropped_one_sided": 0,
                "dropped_expired": 0,
                "expirations": 0,
            },
        }

    ref_date = dt.date.fromisoformat(snap_date) if quote_source == "archived_chain" else ref_today
    by_exp_calls, by_exp_puts, chain_spot, latest_ts, chain_stats = _normalize_full_chain(
        raw_rows, ref_date=ref_date, quote_source=quote_source, snap_date=snap_date
    )
    by_exp = by_exp_calls if opt_type == "call" else by_exp_puts

    # Guard against comparing split/dividend-adjusted closes against raw option strikes:
    # always prefer `chain_spot` from chain_snapshots/CBOE. Also reject stale archived snapshots
    # whose spot diverges wildly (>35%) from fallback_spot (e.g., across an intervening stock split).
    eff_spot = chain_spot
    if (
        eff_spot is not None
        and quote_source == "archived_chain"
        and fallback_spot is not None
        and fallback_spot > 0.0
        and abs(eff_spot / float(fallback_spot) - 1.0) > 0.35
    ):
        eff_spot = None
    elif eff_spot is None and fallback_spot is not None and fallback_spot > 0.0 and (by_exp_calls or by_exp_puts):
        all_k = [float(c["strike"]) for cs in list(by_exp_calls.values()) + list(by_exp_puts.values()) for c in cs]
        if all_k:
            k_min, k_max = min(all_k), max(all_k)
            if k_min <= fallback_spot <= k_max:
                eff_spot = float(fallback_spot)

    if eff_spot is None or eff_spot <= 0.0 or (not by_exp_calls and not by_exp_puts):
        return {
            "available": False,
            "quote_source": "theoretical_bs",
            "snap_date": snap_date,
            "quote_as_of": latest_ts or snap_date,
            "chain_spot": chain_spot,
            "long_option": None,
            "debit_vertical": None,
            "bull_put_spread": None,
            "by_exp_calls": {},
            "by_exp_puts": {},
            "chain_stats": chain_stats,
        }

    long_opt = _select_long_option(by_exp, spot=eff_spot, horizon_days=horizon_days) if by_exp else None
    vert_opt = (
        _select_debit_vertical(
            by_exp, spot=eff_spot, is_bull=is_bull, horizon_days=horizon_days, target_dist_frac=target_dist_frac
        )
        if by_exp
        else None
    )
    bull_put = _select_bull_put_spread(by_exp_puts, spot=eff_spot) if (is_bull and by_exp_puts) else None
    any_real = long_opt is not None or vert_opt is not None or bull_put is not None
    return {
        "available": any_real,
        "quote_source": quote_source if any_real else "theoretical_bs",
        "snap_date": snap_date,
        "quote_as_of": latest_ts or snap_date,
        "chain_spot": eff_spot,
        "long_option": long_opt,
        "debit_vertical": vert_opt,
        "bull_put_spread": bull_put,
        "by_exp_calls": by_exp_calls,
        "by_exp_puts": by_exp_puts,
        "chain_stats": chain_stats,
    }


def load_equity_intraday_hl(
    ticker: str,
    dates: Sequence[str],
    closes: Sequence[float] | np.ndarray,
    *,
    ohlcv_db: Optional[str] = DEFAULT_OHLCV_DB,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Read real intraday `high` and `low` from `data/equity_ohlcv.db` aligned to `(dates, closes)`.

    Verifies >=95% date coverage and close consistency on the latest matched bar so synthetic
    in-memory test histories never accidentally mix with real database bars.
    """
    if not ohlcv_db or not dates or len(dates) != len(closes):
        return None, None
    full = repo_path(ohlcv_db)
    if not os.path.exists(full):
        return None, None
    sym = str(ticker or "").strip().upper()
    if not sym:
        return None, None

    try:
        con = sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=10.0)
        try:
            rows = con.execute(
                "SELECT date, close, high, low FROM ohlcv WHERE ticker = ? ORDER BY date ASC",
                (sym,),
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return None, None

    if not rows:
        return None, None

    by_date: Dict[str, Tuple[float, float, float]] = {}
    for d_raw, c_raw, h_raw, l_raw in rows:
        c_v, h_v, l_v = _opt_float(c_raw), _opt_float(h_raw), _opt_float(l_raw)
        if c_v and h_v and l_v and c_v > 0.0 and h_v > 0.0 and l_v > 0.0:
            by_date[str(d_raw)[:10]] = (c_v, max(h_v, c_v), min(l_v, c_v))

    n = len(dates)
    c_arr = np.asarray(closes, dtype=float)
    hi: np.ndarray = np.empty(n, dtype=float)
    lo: np.ndarray = np.empty(n, dtype=float)
    matched = 0
    last_db_c: Optional[float] = None
    last_in_c: Optional[float] = None

    for idx, d_str in enumerate(dates):
        hit = by_date.get(str(d_str)[:10])
        if hit is not None:
            db_c, db_h, db_l = hit
            hi[idx] = db_h
            lo[idx] = db_l
            matched += 1
            last_db_c = db_c
            last_in_c = float(c_arr[idx])
        else:
            hi[idx] = float(c_arr[idx])
            lo[idx] = float(c_arr[idx])

    if matched < max(20, int(0.95 * n)):
        return None, None
    if last_db_c is None or last_in_c is None or last_in_c <= 0.0:
        return None, None
    if abs(last_db_c / last_in_c - 1.0) > 0.02:
        return None, None
    return hi, lo


def load_upcoming_earnings_days(
    symbol: str,
    *,
    dolt_db: str = DEFAULT_DOLT_DB,
    chain_db: str = DEFAULT_CHAIN_DB,
    today: Optional[dt.date] = None,
) -> Optional[int]:
    """Return calendar days to next known earnings date for `symbol`, or None if unknown."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    ref = today or dt.date.today()
    iso = ref.isoformat()

    for db_path, sql in (
        (dolt_db, "SELECT MIN(date) FROM earnings_cal WHERE symbol = ? AND date >= ?"),
        (chain_db, "SELECT MIN(event_date) FROM archive_earnings WHERE symbol = ? AND event_date >= ?"),
    ):
        full = repo_path(db_path)
        if not os.path.exists(full):
            continue
        try:
            con = sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=5.0)
            try:
                row = con.execute(sql, (sym, iso)).fetchone()
                if row and row[0]:
                    ev_dt = dt.date.fromisoformat(str(row[0])[:10])
                    return int((ev_dt - ref).days)
            finally:
                con.close()
        except (sqlite3.Error, ValueError):
            continue
    return None


def inspect_local_freshness(
    *,
    ohlcv_db: Optional[str] = DEFAULT_OHLCV_DB,
    chain_db: Optional[str] = DEFAULT_CHAIN_DB,
    equity_hub: Optional[Any] = None,
    crypto_snap: Optional[Any] = None,
    crypto_refreshing: bool = False,
    now_ts: Optional[float] = None,
) -> Dict[str, Any]:
    """Fast unified freshness report across equity OHLCV, option chain archive, and crypto desk."""
    now = float(now_ts if now_ts is not None else dt.datetime.now(dt.timezone.utc).timestamp())
    today = dt.datetime.fromtimestamp(now, tz=ZoneInfo("America/New_York")).date()

    # 1. equity_ohlcv.db (PK seek on SPY to avoid scanning 3M+ rows)
    eq_last: Optional[str] = None
    eq_symbols: Optional[int] = None
    eq_mtime: Optional[int] = None
    if equity_hub is not None and getattr(equity_hub, "ohlcv", None):
        spy = equity_hub.ohlcv.get("SPY")
        if spy is not None and spy[0]:
            eq_last = str(spy[0][-1])[:10]
        eq_symbols = len(equity_hub.ohlcv)
    if ohlcv_db:
        full_eq = repo_path(ohlcv_db)
        if os.path.exists(full_eq):
            try:
                eq_mtime = int(os.path.getmtime(full_eq) * 1000)
                if eq_last is None:
                    con = sqlite3.connect(f"file:{full_eq}?mode=ro", uri=True, timeout=5.0)
                    try:
                        r = con.execute("SELECT MAX(date) FROM ohlcv WHERE ticker = 'SPY'").fetchone()
                        if r and r[0]:
                            eq_last = str(r[0])[:10]
                    finally:
                        con.close()
            except (OSError, sqlite3.Error):
                pass
    eq_age_days: Optional[int] = None
    if eq_last:
        try:
            eq_age_days = max(0, (today - dt.date.fromisoformat(eq_last)).days)
        except ValueError:
            eq_age_days = None
    eq_status = "empty" if eq_last is None else ("ok" if (eq_age_days or 0) <= 4 else "stale")

    # 2. chain_archive.db
    ch_last: Optional[str] = None
    ch_symbols = 0
    ch_mtime: Optional[int] = None
    if chain_db:
        full_ch = repo_path(chain_db)
        if os.path.exists(full_ch):
            try:
                ch_mtime = int(os.path.getmtime(full_ch) * 1000)
                con = sqlite3.connect(f"file:{full_ch}?mode=ro", uri=True, timeout=5.0)
                try:
                    # One index seek per symbol: a plain MAX / COUNT DISTINCT reads all 1.5M index rows (2.4 s).
                    r = con.execute(
                        "WITH RECURSIVE s(sym) AS (SELECT MIN(symbol) FROM chain_snapshots UNION ALL "
                        "SELECT (SELECT MIN(symbol) FROM chain_snapshots WHERE symbol > s.sym) FROM s WHERE s.sym IS NOT NULL) "
                        "SELECT MAX((SELECT MAX(snap_date) FROM chain_snapshots WHERE symbol = s.sym)), COUNT(*) "
                        "FROM s WHERE sym IS NOT NULL"
                    ).fetchone()
                    if r and r[0]:
                        ch_last = str(r[0])[:10]
                        ch_symbols = int(r[1] or 0)
                finally:
                    con.close()
            except (OSError, sqlite3.Error):
                pass
    ch_age_days: Optional[int] = None
    if ch_last:
        try:
            ch_age_days = max(0, (today - dt.date.fromisoformat(ch_last)).days)
        except ValueError:
            ch_age_days = None
    ch_status = "empty" if ch_last is None else ("ok" if (ch_age_days or 0) <= 4 else "stale")

    # 3. Crypto live snapshot
    cr_asof_ms: Optional[int] = None
    cr_age_sec: Optional[float] = None
    cr_universe = 0
    cr_status = "empty"
    if crypto_snap is not None:
        cr_asof_ms = int(getattr(crypto_snap, "asof_ms", 0) or 0) or None
        cr_universe = len(getattr(crypto_snap, "universe", ()) or ())
        if cr_asof_ms is not None:
            cr_age_sec = max(0.0, now - cr_asof_ms / 1000.0)
        snap_st = str(getattr(crypto_snap, "status", "LIVE") or "LIVE").upper()
        if cr_age_sec is not None and cr_age_sec > 900.0:
            cr_status = "stale"
        elif snap_st == "DEGRADED":
            cr_status = "stale"
        else:
            cr_status = "ok"
    elif crypto_refreshing:
        cr_status = "refreshing"

    # One verdict for every page: the same function the /desk badge uses, over the same dates.
    verdict: Optional[Dict[str, Any]] = None
    try:
        from src.data_status import typical_chain_date
        from src.web_desk.freshness import build_freshness_banner

        verdict = build_freshness_banner(
            ohlcv_last=eq_last, chain_last=(typical_chain_date(chain_db) if chain_db else None) or ch_last, ohlcv_db=ohlcv_db,
            now_utc=dt.datetime.fromtimestamp(now, tz=dt.timezone.utc),
        )
    except Exception:  # noqa: BLE001 - the dates above still show when the verdict cannot be worked out
        verdict = None

    return {
        "asof_ms": int(now * 1000),
        "verdict": verdict,
        "equity_ohlcv": {
            "status": eq_status,
            "last_date": eq_last,
            "age_days": eq_age_days,
            "symbols": eq_symbols,
            "mtime_ms": eq_mtime,
        },
        "chain_archive": {
            "status": ch_status,
            "last_date": ch_last,
            "age_days": ch_age_days,
            "symbols": ch_symbols,
            "mtime_ms": ch_mtime,
        },
        "crypto_snapshot": {
            "status": cr_status,
            "asof_ms": cr_asof_ms,
            "age_sec": cr_age_sec,
            "universe_count": cr_universe,
            "refreshing": bool(crypto_refreshing),
        },
    }


__all__ = [
    "DEFAULT_CHAIN_DB",
    "DEFAULT_DOLT_DB",
    "DEFAULT_OHLCV_DB",
    "inspect_local_freshness",
    "load_equity_intraday_hl",
    "load_equity_option_quotes",
    "load_upcoming_earnings_days",
    "option_commission_per_contract",
]
