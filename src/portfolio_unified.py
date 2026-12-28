"""Unified Cross-Desk Portfolio Greeks, Correlation-Adjusted Risk Heat & Joint Crisis Stress Test.

Aggregates open exposure read-only across all trading sleeves:
  1. TFSA Core      — `data/tfsa_profile.json::core_holdings`
  2. Equity Picks   — `data/own_picks.db::picks` (`status='OPEN'`)
  3. Options Book   — `paper_trades.db::trades` (`status='OPEN'`)
  4. Crypto Sleeve  — `data/crypto_paper.db::positions` (`book='desk'`, `status='open'`)
                      + optional read-only Hyperliquid wallet snapshot (`WalletSnapshot`)
  5. My journal     — `data/decision_journal.db::decisions` (`status='open'`), counted in the picks or crypto sleeve

Hard guardrails:
  - Strictly read-only on all SQLite DBs (`?mode=ro`) and NEVER reads locked forward-study
    books (`shadow`, `coin_calls`, `pick_log`, `lens_forward`, etc.).
  - NEVER compares split/dividend-adjusted `equity_ohlcv.db` closes raw against option strikes;
    open options are priced from archived two-sided `chain_snapshots` (unadjusted `spot` +
    Greeks) or the trade's own recorded unadjusted `spot_price` + Black-Scholes formulas.
  - NEVER fabricates quotes or correlation numbers when local history is missing — reports
    exact availability and sample sizes transparently.
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.profile import DEFAULT_CRYPTO_PROFILE_PATH, load_crypto_profile
from src.paths import repo_path
from src.profile import DEFAULT_PROFILE_PATH, load_profile
from src.options_forensics import _legs_for_trade
from src.utils import bs_call, bs_delta, bs_gamma, bs_put, bs_theta, bs_vega, is_short_position

CASH_ETFS: frozenset[str] = frozenset({"SGOV", "BIL", "SHV", "CBIL.TO", "USFR", "TFLO", "CASH.TO", "TBIL"})
BROAD_INDEX_ETFS: frozenset[str] = frozenset({"SPY", "QQQ", "IWM", "DIA", "VTI", "VOO", "XSP.TO", "VFV.TO"})
DEFAULT_RFR: float = 0.043


@dataclass(frozen=True)
class CrisisScenario:
    id: str
    label: str
    spy_pct: float      # decimal, e.g. -0.03
    vix_pts: float      # VIX point shift, e.g. +5.0
    btc_pct: float      # decimal, e.g. -0.07
    tone: str           # bad | warn | good | info


JOINT_CRISIS_SCENARIOS: Tuple[CrisisScenario, ...] = (
    CrisisScenario("pullback_3_5_7", "SPY -3% / VIX +5 / BTC -7%", -0.03, +5.0, -0.07, "warn"),
    CrisisScenario("crisis_7_15_15", "SPY -7% / VIX +15 / BTC -15%", -0.07, +15.0, -0.15, "bad"),
    CrisisScenario("rally_5_m4_12", "SPY +5% / VIX -4 / BTC +12%", +0.05, -4.0, +0.12, "good"),
    CrisisScenario("crush_1_m5_2", "SPY +1% / VIX -5 / BTC +2%", +0.01, -5.0, +0.02, "info"),
)


@dataclass(frozen=True)
class _OptionLegSpec:
    opt_type: str       # "call" | "put"
    strike: float
    sign: float         # +1 long, -1 short
    iv: float           # decimal, e.g. 0.30
    delta: float
    gamma: float
    theta: float        # daily $/share
    vega: float         # $/share per +1% IV


def _ro_connect(db_path: str) -> Optional[sqlite3.Connection]:
    p = Path(db_path)
    if not p.is_file():
        return None
    try:
        con = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con
    except sqlite3.Error:
        return None


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _load_equity_series(ticker: str, ohlcv_db: str) -> pd.Series:
    """Load daily close series indexed by YYYY-MM-DD from `equity_ohlcv.db` (read-only)."""
    con = _ro_connect(ohlcv_db)
    if con is None:
        return pd.Series(dtype=float)
    try:
        rows = con.execute(
            "SELECT date, close FROM ohlcv WHERE ticker=? AND close > 0 ORDER BY date",
            (ticker.upper(),),
        ).fetchall()
    except sqlite3.Error:
        return pd.Series(dtype=float)
    finally:
        con.close()
    if not rows:
        return pd.Series(dtype=float)
    idx = [str(r[0])[:10] for r in rows]
    vals = [float(r[1]) for r in rows]
    s = pd.Series(vals, index=idx, dtype=float)
    return s[~s.index.duplicated(keep="last")]


def _load_crypto_daily_series(
    coin: str,
    *,
    crypto_market_db: str,
    crypto_intraday_dir: str,
) -> pd.Series:
    """Load UTC daily close series for a crypto coin from `crypto_market.db` or `data/crypto_intraday/`."""
    c_up = coin.upper()
    parts: List[pd.Series] = []

    con = _ro_connect(crypto_market_db)
    if con is not None:
        try:
            from src.crypto_desk.db import candles_of

            where, names = candles_of(con, c_up)
            rows = con.execute(
                f"SELECT open_time_ms, close FROM perp_candles WHERE {where} AND interval='1d' AND close > 0 "
                "ORDER BY open_time_ms, rowid",
                names,
            ).fetchall()
            if rows:
                dates = [
                    dt.datetime.fromtimestamp(int(r[0]) / 1000.0, tz=dt.timezone.utc).date().isoformat()
                    for r in rows
                ]
                s = pd.Series([float(r[1]) for r in rows], index=dates, dtype=float)
                parts.append(s[~s.index.duplicated(keep="last")])
        except sqlite3.Error:
            pass
        finally:
            con.close()

    # Supplement with latest 6 monthly 15m parquet files ONLY if crypto_market.db has < 95 days
    existing_days = sum(len(p) for p in parts)
    c_dir = Path(crypto_intraday_dir) / c_up
    if existing_days < 95 and c_dir.is_dir():
        files = sorted(c_dir.glob("klines_15m_*.parquet"))[-6:]
        dfs: List[pd.DataFrame] = []
        for f in files:
            try:
                df = pd.read_parquet(f, columns=["open_time_ms", "close"])
                if not df.empty:
                    dfs.append(df)
            except Exception:
                continue
        if dfs:
            cat = pd.concat(dfs, ignore_index=True).sort_values("open_time_ms")
            ts = pd.to_datetime(cat["open_time_ms"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
            s_pq = pd.Series(cat["close"].astype(float).values, index=ts.values, dtype=float)
            s_pq = s_pq[s_pq > 0]
            s_pq = s_pq[~s_pq.index.duplicated(keep="last")]
            if not s_pq.empty:
                parts.append(s_pq)

    if not parts:
        return pd.Series(dtype=float)
    combined = pd.concat(parts).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def _log_returns(s: pd.Series) -> pd.Series:
    if len(s) < 2:
        return pd.Series(dtype=float)
    r = np.log(s / s.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    return r


def compute_rolling_btc_spy_correlation(
    spy_close: pd.Series,
    btc_close: pd.Series,
) -> Dict[str, Any]:
    """Compute exact 30d and 90d Pearson correlations between BTC and SPY daily log returns."""
    if spy_close.empty or btc_close.empty:
        return {
            "corr_30d": None,
            "corr_90d": None,
            "beta_btc_to_spy_90d": None,
            "overlap_days": 0,
            "asof": None,
            "regime": "UNAVAILABLE",
        }
    df = pd.DataFrame({"spy": spy_close, "btc": btc_close}).dropna().sort_index()
    if len(df) < 10:
        return {
            "corr_30d": None,
            "corr_90d": None,
            "beta_btc_to_spy_90d": None,
            "overlap_days": int(len(df)),
            "asof": str(df.index[-1]) if not df.empty else None,
            "regime": "INSUFFICIENT",
        }
    rets = np.log(df / df.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    n = len(rets)
    c30: Optional[float] = None
    c90: Optional[float] = None
    beta90: Optional[float] = None
    if n >= 20:
        sub30 = rets.iloc[-min(30, n):]
        if float(sub30["spy"].std()) > 1e-12 and float(sub30["btc"].std()) > 1e-12:
            val = float(sub30["spy"].corr(sub30["btc"]))
            if math.isfinite(val):
                c30 = round(val, 3)
    if n >= 30:
        sub90 = rets.iloc[-min(90, n):]
        var_spy = float(sub90["spy"].var())
        if var_spy > 1e-12 and float(sub90["btc"].std()) > 1e-12:
            val90 = float(sub90["spy"].corr(sub90["btc"]))
            cov_b = float(sub90["spy"].cov(sub90["btc"]))
            if math.isfinite(val90):
                c90 = round(val90, 3)
            if math.isfinite(cov_b / var_spy):
                beta90 = round(max(-1.0, min(5.0, cov_b / var_spy)), 3)

    ref = c30 if c30 is not None else c90
    if ref is None:
        regime = "UNAVAILABLE"
    elif ref >= 0.55:
        regime = "TIGHT_COUPLING"
    elif ref >= 0.25:
        regime = "MODERATE_COUPLING"
    elif ref <= -0.15:
        regime = "INVERSE_HEDGE"
    else:
        regime = "DECOUPLED"

    return {
        "corr_30d": c30,
        "corr_90d": c90,
        "beta_btc_to_spy_90d": beta90,
        "overlap_days": int(n),
        "asof": str(rets.index[-1]) if n > 0 else None,
        "regime": regime,
    }


def _estimate_beta(
    asset_close: pd.Series,
    bench_close: pd.Series,
    *,
    window: int = 90,
    min_obs: int = 20,
    clamp: Tuple[float, float] = (-2.0, 4.0),
) -> Tuple[Optional[float], int]:
    """OLS beta of asset daily log returns on benchmark daily log returns."""
    if asset_close.empty or bench_close.empty:
        return None, 0
    df = pd.DataFrame({"a": asset_close, "b": bench_close}).dropna().sort_index()
    if len(df) < min_obs + 1:
        return None, max(0, len(df) - 1)
    rets = np.log(df / df.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
    sub = rets.iloc[-min(window, len(rets)):]
    if len(sub) < min_obs:
        return None, len(sub)
    var_b = float(sub["b"].var())
    if var_b <= 1e-12:
        return None, len(sub)
    beta = float(sub["a"].cov(sub["b"]) / var_b)
    if not math.isfinite(beta):
        return None, len(sub)
    return round(max(clamp[0], min(clamp[1], beta)), 3), int(len(sub))


def _latest_archived_contract(
    con: Optional[sqlite3.Connection],
    symbol: str,
    expiration: str,
    opt_type: str,
    strike: float,
    *,
    since: str = "",
) -> Optional[Dict[str, Any]]:
    """The latest stored two-sided quote and Greeks of one contract, from the day `since` on: an older one says less than
    the trade's own entry figures."""
    if con is None:
        return None
    try:
        row = con.execute(
            """
            SELECT snap_date, spot, bid, ask, iv, delta, gamma, theta, vega
            FROM chain_snapshots
            WHERE symbol=? AND expiration=? AND LOWER(type)=?
              AND ABS(strike - ?) < 1e-4 AND snap_date >= ?
              AND bid IS NOT NULL AND ask IS NOT NULL AND bid > 0 AND ask >= bid
            ORDER BY snap_date DESC
            LIMIT 1
            """,
            (symbol.upper(), str(expiration)[:10], opt_type.lower(), float(strike), since),
        ).fetchone()
    except sqlite3.Error:
        return None
    if row is None:
        return None
    return dict(row)


def _latest_archived_spot(con: Optional[sqlite3.Connection], symbol: str) -> Tuple[Optional[float], str]:
    """The last share price stored with a stock's option quotes, and its day."""
    if con is None:
        return None, ""
    try:
        row = con.execute("SELECT spot, snap_date FROM chain_snapshots WHERE symbol=? AND spot > 0 ORDER BY snap_date DESC LIMIT 1",
                          (symbol.upper(),)).fetchone()
    except sqlite3.Error:
        return None, ""
    return (float(row[0]), str(row[1])[:10]) if row else (None, "")


def _bs_leg_spec(
    opt_type: str,
    strike: float,
    sign: float,
    spot: float,
    t_years: float,
    iv: float,
    r: float = DEFAULT_RFR,
    *,
    archived: Optional[Mapping[str, Any]] = None,
) -> _OptionLegSpec:
    """Construct a single option leg spec from archived two-sided quote or exact BS."""
    ot = "put" if str(opt_type).lower().startswith("p") else "call"
    sigma = _safe_float(archived.get("iv")) if archived else None
    if sigma is None or sigma <= 0.01:
        sigma = iv if (math.isfinite(iv) and iv > 0.01) else 0.30
    if sigma > 3.0:
        sigma = sigma / 100.0
    sigma = max(0.05, min(3.0, sigma))

    t_eff = max(t_years, 1.0 / 365.0)
    d = _safe_float(archived.get("delta")) if archived else None
    g = _safe_float(archived.get("gamma")) if archived else None
    th = _safe_float(archived.get("theta")) if archived else None
    vg = _safe_float(archived.get("vega")) if archived else None

    if d is None:
        d = float(bs_delta(ot, spot, strike, t_eff, r, sigma))
    if g is None:
        g = float(bs_gamma(spot, strike, t_eff, r, sigma))
    if th is None:
        th = float(bs_theta(ot, spot, strike, t_eff, r, sigma))
    if vg is None:
        vg = float(bs_vega(spot, strike, t_eff, r, sigma))

    return _OptionLegSpec(
        opt_type=ot,
        strike=float(strike),
        sign=float(sign),
        iv=float(sigma),
        delta=float(d),
        gamma=float(g),
        theta=float(th),
        vega=float(vg),
    )


def _infer_option_legs_and_shares(
    trade: Mapping[str, Any],
    *,
    chain_con: Optional[sqlite3.Connection],
    asof_date: dt.date,
) -> Tuple[float, float, List[_OptionLegSpec], float, str]:
    """Return `(spot, t_years, legs, attached_shares_per_contract, spot_source)`.

    Strictly NEVER uses adjusted `equity_ohlcv.db` closes against option strikes.
    """
    ticker = str(trade.get("ticker") or "").upper().strip()
    strat = str(trade.get("strategy_name") or "")
    strat_l = strat.lower()
    exp_str = str(trade.get("expiration") or "")[:10]
    ot = "put" if str(trade.get("opt_type") or "").lower().startswith("p") or "put" in strat_l else "call"
    k1 = _safe_float(trade.get("strike"))
    entry_iv = _safe_float(trade.get("entry_iv")) or 0.30
    if entry_iv > 3.0:
        entry_iv /= 100.0

    # Days to expiration
    t_years = 30.0 / 365.0
    if len(exp_str) == 10:
        try:
            dte = max(1, (dt.date.fromisoformat(exp_str) - asof_date).days)
            t_years = dte / 365.0
        except ValueError:
            pass

    # Every leg with its sign, read the way the ledger stores it (short strike in `strike`, wing in `long_strike`, a
    # condor's four strikes in their own columns).
    if "covered call" in strat_l and k1 and k1 > 0:
        leg_specs = [(k1, "call", -1)]
    else:
        _, leg_specs = _legs_for_trade({**trade, "type": trade.get("type") or trade.get("opt_type") or ot})
    opened = str(trade.get("date") or trade.get("entry_date") or "")[:10]
    archived = [_latest_archived_contract(chain_con, ticker, exp_str, t, k, since=opened) if exp_str else None for k, t, _ in leg_specs]
    arc1 = next((a for a in archived if a), None)

    spot = _safe_float(arc1.get("spot")) if arc1 else None
    spot_src = f"chain_archive:{arc1['snap_date']}" if (spot and spot > 0 and arc1) else ""
    if not spot or spot <= 0:
        spot = _safe_float(trade.get("spot_price"))
        spot_src = "trade_entry_spot" if (spot and spot > 0) else ""
    if not spot or spot <= 0:
        spot, day = _latest_archived_spot(chain_con, ticker)
        spot_src = f"chain_archive:{day}" if spot else ""
    if not spot or spot <= 0:
        spot = k1 or 0.0
        spot_src = "strike_fallback" if spot > 0 else "missing"

    if not leg_specs or spot <= 0:
        return spot, t_years, [], 0.0, spot_src

    attached_shares = 100.0 if "covered call" in strat_l else 0.0
    legs: List[_OptionLegSpec] = [
        _bs_leg_spec(t, k, float(sign), spot, t_years, entry_iv, archived=arc)
        for (k, t, sign), arc in zip(leg_specs, archived)
    ]

    return float(spot), float(t_years), legs, attached_shares, spot_src


def _reprice_option_shock(
    spot: float,
    t_years: float,
    legs: Sequence[_OptionLegSpec],
    attached_shares_per_ct: float,
    qty: float,
    *,
    d_spot_pct: float,
    d_iv_pts: float,
    r: float = DEFAULT_RFR,
) -> float:
    """Exact Black-Scholes shock revaluation across all legs + attached shares (USD)."""
    s_new = max(0.01, spot * (1.0 + d_spot_pct))
    t_eff = max(t_years, 1.0 / 365.0)
    total_per_share = attached_shares_per_ct / 100.0 * (s_new - spot)
    for lg in legs:
        fn = bs_call if lg.opt_type == "call" else bs_put
        p0 = float(fn(spot, lg.strike, t_eff, r, lg.iv))
        sig_new = max(0.05, min(4.0, lg.iv + d_iv_pts / 100.0))
        p1 = float(fn(s_new, lg.strike, t_eff, r, sig_new))
        total_per_share += lg.sign * (p1 - p0)
    return float(total_per_share * 100.0 * qty)


def _extract_wallet_dict(wallet_snapshot: Any) -> Optional[Dict[str, Any]]:
    """Normalize either a `WalletSnapshot` dataclass or plain mapping into a dict."""
    if wallet_snapshot is None:
        return None
    if isinstance(wallet_snapshot, Mapping):
        return dict(wallet_snapshot)
    status = getattr(wallet_snapshot, "status", None)
    if status is None:
        return None
    pos_list: List[Dict[str, Any]] = []
    for p in getattr(wallet_snapshot, "positions", ()) or ():
        pos_list.append({
            "coin": getattr(p, "coin", ""),
            "side": getattr(p, "side", "long"),
            "size": getattr(p, "size", 0.0),
            "entry_px": getattr(p, "entry_px", 0.0),
            "mark_px": getattr(p, "mark_px", None),
            "value_usd": getattr(p, "value_usd", 0.0),
            "leverage": getattr(p, "leverage", 1.0),
            "margin_mode": getattr(p, "margin_mode", "isolated"),
            "margin_used_usd": getattr(p, "margin_used_usd", 0.0),
            "liq_px": getattr(p, "liq_px", None),
            "hourly_carry_usd": getattr(p, "hourly_carry_usd", None),
            "risk_to_stop_usd": getattr(p, "risk_to_stop_usd", None),
        })
    return {
        "status": str(status),
        "note": str(getattr(wallet_snapshot, "note", "") or ""),
        "address": getattr(wallet_snapshot, "address", None),
        "account_value_usd": _safe_float(getattr(wallet_snapshot, "account_value_usd", None)),
        "open_risk_usd": _safe_float(getattr(wallet_snapshot, "open_risk_usd", 0.0)) or 0.0,
        "hourly_carry_usd": _safe_float(getattr(wallet_snapshot, "hourly_carry_usd", None)),
        "positions": pos_list,
        "spot_balances": list(getattr(wallet_snapshot, "spot_balances", ()) or ()),
    }


def _try_cached_hl_wallet() -> Optional[Dict[str, Any]]:
    """Read already-cached Hyperliquid wallet snapshot from active CryptoDesk without blocking."""
    try:
        from src.crypto_desk import web as crypto_web

        app = getattr(crypto_web, "_APP", None)
        desk = getattr(app, "desk", None) if app is not None else None
        snap = getattr(desk, "snapshot", None) if desk is not None else None
        if snap is not None and getattr(snap, "wallet", None) is not None:
            return _extract_wallet_dict(snap.wallet)
    except Exception:
        pass
    return None


def _open_journal_rows(db_path: str) -> List[Dict[str, Any]]:
    con = _ro_connect(db_path)
    if con is None:
        return []
    try:
        return [dict(r) for r in con.execute(
            "SELECT id, mode, asset_class, symbol, direction, vehicle, entry_px, stop_px, max_risk_usd "
            "FROM decisions WHERE status='open' ORDER BY id")]
    except sqlite3.Error:
        return []
    finally:
        con.close()


def build_unified_portfolio(
    *,
    profile_path: str = DEFAULT_PROFILE_PATH,
    crypto_profile_path: str = DEFAULT_CRYPTO_PROFILE_PATH,
    ohlcv_db: Optional[str] = None,
    chain_archive_db: Optional[str] = None,
    own_picks_db: Optional[str] = None,
    paper_trades_db: Optional[str] = None,
    crypto_paper_db: Optional[str] = None,
    crypto_market_db: Optional[str] = None,
    crypto_intraday_dir: Optional[str] = None,
    wallet_snapshot: Optional[Any] = None,
    include_cached_wallet: bool = True,
    asof_date: Optional[dt.date] = None,
    journal_db: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the unified cross-desk portfolio Greek, correlation-heat & joint-crisis snapshot."""
    today = asof_date or dt.date.today()
    ohlcv_path = ohlcv_db or repo_path("data/equity_ohlcv.db")
    chain_path = chain_archive_db or repo_path("data/chain_archive.db")
    picks_path = own_picks_db or repo_path("data/own_picks.db")
    opts_path = paper_trades_db or repo_path("paper_trades.db")
    cr_paper_path = crypto_paper_db or repo_path("data/crypto_paper.db")
    cr_mkt_path = crypto_market_db or repo_path("data/crypto_market.db")
    cr_intra_path = crypto_intraday_dir or repo_path("data/crypto_intraday")

    prof = load_profile(profile_path)
    c_prof = load_crypto_profile(crypto_profile_path)

    # Load benchmarks for betas & BTC-SPY rolling correlation
    spy_series = _load_equity_series("SPY", ohlcv_path)
    btc_series = _load_crypto_daily_series(
        "BTC", crypto_market_db=cr_mkt_path, crypto_intraday_dir=cr_intra_path
    )
    corr_block = compute_rolling_btc_spy_correlation(spy_series, btc_series)

    eq_cache: Dict[str, pd.Series] = {"SPY": spy_series}
    cr_cache: Dict[str, pd.Series] = {"BTC": btc_series}
    eq_beta_cache: Dict[str, Tuple[float, bool]] = {"SPY": (1.0, True)}
    cr_spy_beta_cache: Dict[str, Tuple[float, bool]] = {}
    cr_btc_beta_cache: Dict[str, Tuple[float, bool]] = {"BTC": (1.0, True)}

    def _get_eq_series(tk: str) -> pd.Series:
        t = tk.upper()
        if t not in eq_cache:
            eq_cache[t] = _load_equity_series(t, ohlcv_path)
        return eq_cache[t]

    def _get_eq_beta(tk: str) -> Tuple[float, bool]:
        t = tk.upper()
        if t in CASH_ETFS:
            return 0.0, True
        if t in eq_beta_cache:
            return eq_beta_cache[t]
        b, _ = _estimate_beta(_get_eq_series(t), spy_series, window=90, min_obs=20, clamp=(-2.0, 4.0))
        res = (b, True) if b is not None else (1.0, False)
        eq_beta_cache[t] = res
        return res

    def _get_cr_series(coin: str) -> pd.Series:
        c = coin.upper()
        if c not in cr_cache:
            cr_cache[c] = _load_crypto_daily_series(
                c, crypto_market_db=cr_mkt_path, crypto_intraday_dir=cr_intra_path
            )
        return cr_cache[c]

    def _get_cr_betas(coin: str) -> Tuple[float, bool, float, bool]:
        """Return `(beta_to_spy, spy_est, beta_to_btc, btc_est)`."""
        c = coin.upper()
        if c not in cr_spy_beta_cache:
            b_spy, _ = _estimate_beta(_get_cr_series(c), spy_series, window=90, min_obs=20, clamp=(-1.0, 5.0))
            if b_spy is not None:
                cr_spy_beta_cache[c] = (b_spy, True)
            elif corr_block["beta_btc_to_spy_90d"] is not None:
                cr_spy_beta_cache[c] = (float(corr_block["beta_btc_to_spy_90d"]), False)
            else:
                cr_spy_beta_cache[c] = (1.5, False)
        if c not in cr_btc_beta_cache:
            b_btc, _ = _estimate_beta(_get_cr_series(c), btc_series, window=90, min_obs=20, clamp=(0.3, 2.5))
            cr_btc_beta_cache[c] = (b_btc, True) if b_btc is not None else (1.2, False)
        bs, bse = cr_spy_beta_cache[c]
        bb, bbe = cr_btc_beta_cache[c]
        return bs, bse, bb, bbe

    positions: List[Dict[str, Any]] = []
    # Keep per-position repricing closures / structs for exact joint scenario stress test
    reprice_items: List[Dict[str, Any]] = []

    # ── 1. TFSA Core (`core_holdings`) ──────────────────────────────────────
    core_missing_px: List[str] = []
    for raw_tk, raw_sh in sorted((prof.core_holdings or {}).items()):
        tk = str(raw_tk).upper().strip()
        sh = _safe_float(raw_sh) or 0.0
        if not tk or sh <= 0:
            continue
        ser = _get_eq_series(tk)
        px = float(ser.iloc[-1]) if not ser.empty else None
        if px is None or px <= 0:
            core_missing_px.append(tk)
            continue
        beta_spy, beta_est = _get_eq_beta(tk)
        d_usd = sh * px
        spy_d_usd = d_usd * beta_spy
        positions.append({
            "sleeve": "tfsa_core",
            "symbol": tk,
            "label": f"{tk} Core ({sh:g} sh)",
            "side": "LONG",
            "qty": round(sh, 6),
            "spot": round(px, 4),
            "notional_usd": round(abs(d_usd), 2),
            "delta_usd": round(d_usd, 2),
            "beta_to_spy": beta_spy,
            "beta_estimated": beta_est,
            "spy_beta_delta_usd": round(spy_d_usd, 2),
            "theta_day_usd": 0.0,
            "vega_1pct_usd": 0.0,
            "gamma_1pct_usd": 0.0,
            "open_risk_usd": 0.0,
            "source": "tfsa_profile",
        })
        reprice_items.append({
            "sleeve": "tfsa_core",
            "kind": "linear_eq",
            "symbol": tk,
            "delta_usd": d_usd,
            "beta_spy": beta_spy,
        })

    # ── 2. Equity Picks (`own_picks.db`) ────────────────────────────────────
    picks_con = _ro_connect(picks_path)
    if picks_con is not None:
        try:
            tables = {r[0] for r in picks_con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "picks" in tables:
                rows = picks_con.execute(
                    "SELECT pick_id, ticker, side, entry_price, shares, stop_price, playbook_id "
                    "FROM picks WHERE UPPER(status)='OPEN'"
                ).fetchall()
                for r in rows:
                    tk = str(r["ticker"] or "").upper().strip()
                    sh = _safe_float(r["shares"]) or 0.0
                    epx = _safe_float(r["entry_price"]) or 0.0
                    if not tk or sh <= 0 or epx <= 0:
                        continue
                    side = "SHORT" if str(r["side"] or "").upper() == "SHORT" else "LONG"
                    sign = -1.0 if side == "SHORT" else 1.0
                    ser = _get_eq_series(tk)
                    px = float(ser.iloc[-1]) if not ser.empty else epx
                    px_src = "ohlcv" if not ser.empty else "entry_fallback"
                    beta_spy, beta_est = _get_eq_beta(tk)
                    d_usd = sign * sh * px
                    spy_d_usd = d_usd * beta_spy
                    spx = _safe_float(r["stop_price"])
                    if spx is not None and spx > 0 and sign * (px - spx) > 0:
                        risk_usd = abs(px - spx) * sh
                    elif spx is not None and spx > 0 and sign * (epx - spx) > 0:
                        risk_usd = abs(epx - spx) * sh
                    else:
                        risk_usd = abs(d_usd) * 0.10
                    positions.append({
                        "sleeve": "equity_picks",
                        "symbol": tk,
                        "label": f"{tk} {side} ({sh:g} sh · {r['playbook_id'] or 'pick'})",
                        "side": side,
                        "qty": round(sh, 6),
                        "spot": round(px, 4),
                        "notional_usd": round(abs(d_usd), 2),
                        "delta_usd": round(d_usd, 2),
                        "beta_to_spy": beta_spy,
                        "beta_estimated": beta_est,
                        "spy_beta_delta_usd": round(spy_d_usd, 2),
                        "theta_day_usd": 0.0,
                        "vega_1pct_usd": 0.0,
                        "gamma_1pct_usd": 0.0,
                        "open_risk_usd": round(risk_usd, 2),
                        "source": f"own_picks:{px_src}",
                    })
                    reprice_items.append({
                        "sleeve": "equity_picks",
                        "kind": "linear_eq",
                        "symbol": tk,
                        "delta_usd": d_usd,
                        "beta_spy": beta_spy,
                    })
        except sqlite3.Error:
            pass
        finally:
            picks_con.close()

    # ── 3. Options Book (`paper_trades.db` + archived `chain_snapshots`) ────
    opts_con = _ro_connect(opts_path)
    chain_con = _ro_connect(chain_path)
    try:
        if opts_con is not None:
            tables = {r[0] for r in opts_con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "trades" in tables:
                rows = opts_con.execute("SELECT * FROM trades WHERE UPPER(status)='OPEN'").fetchall()
                for row in rows:
                    tr = dict(row)
                    tk = str(tr.get("ticker") or "").upper().strip()
                    qty = _safe_float(tr.get("quantity")) or 1.0
                    if not tk or qty <= 0:
                        continue
                    spot, t_years, legs, att_sh, spot_src = _infer_option_legs_and_shares(
                        tr, chain_con=chain_con, asof_date=today
                    )
                    if spot <= 0 or (not legs and att_sh <= 0):
                        continue
                    beta_spy, beta_est = _get_eq_beta(tk)
                    net_delta_sh = att_sh + sum(lg.sign * lg.delta * 100.0 for lg in legs)
                    net_gamma_sh = sum(lg.sign * lg.gamma * 100.0 for lg in legs)
                    net_theta_ct = sum(lg.sign * lg.theta * 100.0 for lg in legs)
                    net_vega_ct = sum(lg.sign * lg.vega * 100.0 for lg in legs)

                    d_usd = net_delta_sh * qty * spot
                    spy_d_usd = d_usd * beta_spy
                    # Dollar gamma per +1% spot move: d(Delta$)/d(1% spot) = Gamma * 100 * qty * S * (0.01 * S)
                    g_1pct_usd = net_gamma_sh * qty * spot * (0.01 * spot)
                    th_day_usd = net_theta_ct * qty
                    vg_1pct_usd = net_vega_ct * qty

                    max_loss = _safe_float(tr.get("max_loss_usd"))
                    if max_loss is not None and max_loss > 0:
                        risk_usd = max_loss
                    else:
                        epx = _safe_float(tr.get("entry_price")) or 0.0
                        k1 = _safe_float(tr.get("strike")) or 0.0
                        k2 = _safe_float(tr.get("long_strike"))
                        if k2 is not None and abs(k2 - k1) > 1e-6 and is_short_position(str(tr.get("strategy_name") or "")):
                            risk_usd = max(0.0, (abs(k1 - k2) - max(0.0, epx)) * 100.0 * qty)
                        else:
                            risk_usd = abs(epx) * 100.0 * qty

                    strat = str(tr.get("strategy_name") or "Option")
                    exp = str(tr.get("expiration") or "")[:10]
                    iv_sens = 1.0 if tk in BROAD_INDEX_ETFS else max(0.6, min(1.5, abs(beta_spy)))
                    positions.append({
                        "sleeve": "options",
                        "symbol": tk,
                        "label": f"{tk} {strat} {exp} ({qty:g}x)",
                        "side": "SHORT" if d_usd < 0 else "LONG",
                        "qty": round(qty, 4),
                        "spot": round(spot, 4),
                        "notional_usd": round(abs(d_usd), 2),
                        "delta_usd": round(d_usd, 2),
                        "beta_to_spy": beta_spy,
                        "beta_estimated": beta_est,
                        "spy_beta_delta_usd": round(spy_d_usd, 2),
                        "theta_day_usd": round(th_day_usd, 2),
                        "vega_1pct_usd": round(vg_1pct_usd, 2),
                        "gamma_1pct_usd": round(g_1pct_usd, 2),
                        "open_risk_usd": round(risk_usd, 2),
                        "source": f"paper_trades:{spot_src}",
                    })
                    reprice_items.append({
                        "sleeve": "options",
                        "kind": "option_bs",
                        "symbol": tk,
                        "spot": spot,
                        "t_years": t_years,
                        "legs": legs,
                        "att_sh": att_sh,
                        "qty": qty,
                        "beta_spy": beta_spy,
                        "iv_sens": iv_sens,
                    })
    except sqlite3.Error:
        pass
    finally:
        if opts_con is not None:
            opts_con.close()
        if chain_con is not None:
            chain_con.close()

    # ── 4A. Crypto Paper Book (`data/crypto_paper.db`, desk book ONLY) ──────
    cr_con = _ro_connect(cr_paper_path)
    if cr_con is not None:
        try:
            tables = {r[0] for r in cr_con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "positions" in tables:
                rows = cr_con.execute(
                    """
                    SELECT id, coin, kind, side, qty, entry_px, last_mark_px, stop_px, liq_px,
                           margin_usd, spot_qty, spot_entry_px, last_spot_px, planned_risk_usd, leverage
                    FROM positions
                    WHERE LOWER(book)='desk' AND LOWER(status)='open'
                    """
                ).fetchall()
                for r in rows:
                    coin = str(r["coin"] or "").upper().strip()
                    qty = _safe_float(r["qty"]) or 0.0
                    kind = str(r["kind"] or "leverage").lower()
                    side = "SHORT" if str(r["side"] or "").lower() == "short" else "LONG"
                    sign = -1.0 if side == "SHORT" else 1.0
                    ser = _get_cr_series(coin) if coin else pd.Series(dtype=float)
                    px = (
                        _safe_float(r["last_mark_px"])
                        or (float(ser.iloc[-1]) if not ser.empty else None)
                        or _safe_float(r["entry_px"])
                        or 0.0
                    )
                    if not coin or px <= 0:
                        continue
                    b_spy, b_spy_est, b_btc, _ = _get_cr_betas(coin)
                    if kind == "carry":
                        spot_q = _safe_float(r["spot_qty"]) or 0.0
                        spot_px = _safe_float(r["last_spot_px"]) or _safe_float(r["spot_entry_px"]) or px
                        d_usd = spot_q * spot_px - qty * px
                        notional = abs(spot_q * spot_px) + abs(qty * px)
                    else:
                        d_usd = sign * qty * px
                        notional = abs(d_usd)
                    spy_d_usd = d_usd * b_spy
                    planned_rk = _safe_float(r["planned_risk_usd"]) or 0.0
                    margin = _safe_float(r["margin_usd"]) or 0.0
                    stop_px = _safe_float(r["stop_px"])
                    liq_px = _safe_float(r["liq_px"])
                    if planned_rk > 0:
                        risk_usd = planned_rk
                    elif stop_px is not None and stop_px > 0 and sign * (px - stop_px) > 0:
                        risk_usd = abs(px - stop_px) * qty
                    elif margin > 0:
                        risk_usd = margin
                    else:
                        risk_usd = abs(d_usd) * 0.15

                    lev = _safe_float(r["leverage"]) or 1.0
                    positions.append({
                        "sleeve": "crypto",
                        "symbol": coin,
                        "label": f"{coin} {side} {kind} ({lev:g}x paper)",
                        "side": side,
                        "qty": round(qty, 6),
                        "spot": round(px, 4),
                        "notional_usd": round(notional, 2),
                        "delta_usd": round(d_usd, 2),
                        "beta_to_spy": b_spy,
                        "beta_to_btc": b_btc,
                        "beta_estimated": b_spy_est,
                        "spy_beta_delta_usd": round(spy_d_usd, 2),
                        "theta_day_usd": 0.0,
                        "vega_1pct_usd": 0.0,
                        "gamma_1pct_usd": 0.0,
                        "open_risk_usd": round(risk_usd, 2),
                        "liq_px": round(liq_px, 4) if liq_px else None,
                        "source": "crypto_paper",
                    })
                    reprice_items.append({
                        "sleeve": "crypto",
                        "kind": "crypto_pos",
                        "symbol": coin,
                        "label": f"{coin} {side} (paper)",
                        "delta_usd": d_usd,
                        "spot": px,
                        "side": side,
                        "beta_btc": b_btc,
                        "margin_usd": margin if (kind != "carry" and margin > 0) else None,
                        "liq_px": liq_px if kind != "carry" else None,
                    })
        except sqlite3.Error:
            pass
        finally:
            cr_con.close()

    # ── 4C. My decision journal (`data/decision_journal.db`) ────────────────
    # It stores the money at risk and the stop, not a share count: size is worked back from those two. An option's
    # exposure cannot be, so only its risk is counted and its delta stays out rather than being guessed.
    held = {(str(p["symbol"]), str(p["side"])) for p in positions if p["sleeve"] != "tfsa_core"}
    for jr in _open_journal_rows(journal_db or repo_path("data/decision_journal.db")):
        sym = str(jr.get("symbol") or "").upper().strip()
        side = "SHORT" if str(jr.get("direction") or "").lower() == "bear" else "LONG"
        if not sym or (sym, side) in held:
            continue          # the same trade is already open in the book it was placed on
        crypto = str(jr.get("asset_class") or "").lower() == "crypto"
        sign = -1.0 if side == "SHORT" else 1.0
        entry, stop = _safe_float(jr.get("entry_px")) or 0.0, _safe_float(jr.get("stop_px"))
        risk = _safe_float(jr.get("max_risk_usd")) or 0.0
        ser = _get_cr_series(sym) if crypto else _get_eq_series(sym)
        px = float(ser.iloc[-1]) if not ser.empty else entry
        vehicle = str(jr.get("vehicle") or "other").lower()
        is_option = vehicle not in ("shares", "spot_1x", "hl_perp")
        qty = risk / abs(entry - stop) if (not is_option and stop and entry > 0 and abs(entry - stop) > 1e-12) else 0.0
        d_usd = sign * qty * px
        lost = max(0.0, sign * (entry - px) * qty)
        risk_usd = risk if is_option else max(risk, lost)       # past its stop, a position has already cost more
        b_btc = 0.0
        if crypto:
            beta, beta_est, b_btc, _ = _get_cr_betas(sym)
        else:
            beta, beta_est = _get_eq_beta(sym)
        sleeve = "crypto" if crypto else "equity_picks"
        positions.append({
            "sleeve": sleeve, "symbol": sym,
            "label": f"{sym} {side} ({jr.get('mode') or 'paper'} journal #{jr.get('id')})",
            "side": side, "qty": round(qty, 6), "spot": round(px, 6), "notional_usd": round(abs(d_usd), 2),
            "delta_usd": round(d_usd, 2), "beta_to_spy": beta, "beta_to_btc": b_btc, "beta_estimated": beta_est,
            "spy_beta_delta_usd": round(d_usd * beta, 2), "theta_day_usd": 0.0, "vega_1pct_usd": 0.0,
            "gamma_1pct_usd": 0.0, "open_risk_usd": round(risk_usd, 2), "exposure_known": not is_option,
            "source": "decision_journal:" + ("entry_fallback" if ser.empty else "daily_close"),
        })
        if qty <= 0:
            continue
        if crypto:
            reprice_items.append({"sleeve": sleeve, "kind": "crypto_pos", "symbol": sym, "label": f"{sym} {side} (journal)",
                                  "delta_usd": d_usd, "spot": px, "side": side, "beta_btc": b_btc,
                                  "margin_usd": None, "liq_px": None})
        else:
            reprice_items.append({"sleeve": sleeve, "kind": "linear_eq", "symbol": sym, "delta_usd": d_usd, "beta_spy": beta})

    # ── 4B. Read-Only Hyperliquid Wallet Snapshot (optional) ────────────────
    w_dict = _extract_wallet_dict(wallet_snapshot)
    if w_dict is None and include_cached_wallet:
        w_dict = _try_cached_hl_wallet()

    wallet_status = "NOT_CONFIGURED"
    wallet_equity: Optional[float] = None
    if w_dict is not None:
        wallet_status = str(w_dict.get("status") or "UNKNOWN").upper()
        if wallet_status == "LIVE":
            wallet_equity = _safe_float(w_dict.get("account_value_usd"))
            for wp in w_dict.get("positions") or []:
                coin = str(wp.get("coin") or "").upper().strip()
                val = _safe_float(wp.get("value_usd")) or 0.0
                if not coin or val <= 0:
                    continue
                side = "SHORT" if str(wp.get("side") or "").lower() == "short" else "LONG"
                sign = -1.0 if side == "SHORT" else 1.0
                px = _safe_float(wp.get("mark_px")) or _safe_float(wp.get("entry_px")) or 0.0
                size = _safe_float(wp.get("size")) or 0.0
                b_spy, b_spy_est, b_btc, _ = _get_cr_betas(coin)
                d_usd = sign * val
                spy_d_usd = d_usd * b_spy
                h_carry = _safe_float(wp.get("hourly_carry_usd"))
                daily_carry = (h_carry * 24.0) if h_carry is not None else 0.0
                margin = _safe_float(wp.get("margin_used_usd")) or 0.0
                risk_stop = _safe_float(wp.get("risk_to_stop_usd"))
                risk_usd = risk_stop if (risk_stop is not None and risk_stop > 0) else (margin if margin > 0 else val * 0.20)
                liq_px = _safe_float(wp.get("liq_px"))
                lev = _safe_float(wp.get("leverage")) or 1.0
                positions.append({
                    "sleeve": "crypto",
                    "symbol": coin,
                    "label": f"{coin} {side} ({lev:g}x HL wallet)",
                    "side": side,
                    "qty": round(size, 6),
                    "spot": round(px, 4),
                    "notional_usd": round(val, 2),
                    "delta_usd": round(d_usd, 2),
                    "beta_to_spy": b_spy,
                    "beta_to_btc": b_btc,
                    "beta_estimated": b_spy_est,
                    "spy_beta_delta_usd": round(spy_d_usd, 2),
                    "theta_day_usd": round(daily_carry, 2),
                    "vega_1pct_usd": 0.0,
                    "gamma_1pct_usd": 0.0,
                    "open_risk_usd": round(risk_usd, 2),
                    "liq_px": round(liq_px, 4) if liq_px else None,
                    "source": "hl_wallet",
                })
                reprice_items.append({
                    "sleeve": "crypto",
                    "kind": "crypto_pos",
                    "symbol": coin,
                    "label": f"{coin} {side} (HL wallet)",
                    "delta_usd": d_usd,
                    "spot": px,
                    "side": side,
                    "beta_btc": b_btc,
                    "margin_usd": margin if (str(wp.get("margin_mode") or "").lower() == "isolated" and margin > 0) else None,
                    "liq_px": liq_px,
                })
            # Also include non-stablecoin spot balances from HL wallet if valuation is provided
            for sb in w_dict.get("spot_balances") or []:
                coin = str(sb.get("coin") or "").upper().strip()
                if not coin or coin in ("USDC", "USDT", "USD", "USDE", "DAI"):
                    continue
                sb_val = _safe_float(sb.get("value_usd"))
                if sb_val is None or sb_val <= 1.0:
                    continue
                b_spy, b_spy_est, b_btc, _ = _get_cr_betas(coin)
                positions.append({
                    "sleeve": "crypto",
                    "symbol": coin,
                    "label": f"{coin} Spot (HL wallet)",
                    "side": "LONG",
                    "qty": round(_safe_float(sb.get("total")) or 0.0, 6),
                    "spot": round(_safe_float(sb.get("mark_px")) or 0.0, 4),
                    "notional_usd": round(sb_val, 2),
                    "delta_usd": round(sb_val, 2),
                    "beta_to_spy": b_spy,
                    "beta_to_btc": b_btc,
                    "beta_estimated": b_spy_est,
                    "spy_beta_delta_usd": round(sb_val * b_spy, 2),
                    "theta_day_usd": 0.0,
                    "vega_1pct_usd": 0.0,
                    "gamma_1pct_usd": 0.0,
                    "open_risk_usd": 0.0,
                    "liq_px": None,
                    "source": "hl_wallet_spot",
                })
                reprice_items.append({
                    "sleeve": "crypto",
                    "kind": "crypto_pos",
                    "symbol": coin,
                    "label": f"{coin} Spot (HL wallet)",
                    "delta_usd": sb_val,
                    "spot": _safe_float(sb.get("mark_px")) or 0.0,
                    "side": "LONG",
                    "beta_btc": b_btc,
                    "margin_usd": None,
                    "liq_px": None,
                })
    elif c_prof.hl_wallet_address:
        wallet_status = "CONFIGURED_OFFLINE"

    # ── Aggregate Sleeve Breakdown & Portfolio Greeks ───────────────────────
    sleeve_keys = ("tfsa_core", "equity_picks", "options", "crypto")
    sleeves: Dict[str, Dict[str, Any]] = {}
    for sk in sleeve_keys:
        s_pos = [p for p in positions if p["sleeve"] == sk]
        sleeves[sk] = {
            "count": len(s_pos),
            "gross_notional_usd": round(sum(float(p["notional_usd"]) for p in s_pos), 2),
            "net_delta_usd": round(sum(float(p["delta_usd"]) for p in s_pos), 2),
            "spy_beta_delta_usd": round(sum(float(p["spy_beta_delta_usd"]) for p in s_pos), 2),
            "theta_day_usd": round(sum(float(p["theta_day_usd"]) for p in s_pos), 2),
            "vega_1pct_usd": round(sum(float(p["vega_1pct_usd"]) for p in s_pos), 2),
            "gamma_1pct_usd": round(sum(float(p["gamma_1pct_usd"]) for p in s_pos), 2),
            "open_risk_usd": round(sum(float(p["open_risk_usd"]) for p in s_pos), 2),
        }

    net_delta_usd = round(sum(s["net_delta_usd"] for s in sleeves.values()), 2)
    spy_beta_delta_usd = round(sum(s["spy_beta_delta_usd"] for s in sleeves.values()), 2)
    options_theta_usd = sleeves["options"]["theta_day_usd"]
    crypto_carry_usd = sleeves["crypto"]["theta_day_usd"]
    theta_day_usd = round(options_theta_usd + crypto_carry_usd, 2)
    vega_1pct_usd = round(sum(s["vega_1pct_usd"] for s in sleeves.values()), 2)
    gamma_1pct_usd = round(sum(s["gamma_1pct_usd"] for s in sleeves.values()), 2)

    # ── Combined Cross-Desk Risk Heat (BTC-SPY Correlation Adjusted) ────────
    equity_desk_capital = float(prof.tfsa_usd) + float(prof.taxable_usd)
    # Only count crypto capital when a live wallet is connected or crypto positions are open;
    # an unconfigured default paper bankroll must never dilute equity-only risk heat.
    crypto_active = (wallet_equity is not None and wallet_equity > 0) or sleeves["crypto"]["count"] > 0
    crypto_desk_capital = (
        float(wallet_equity)
        if (wallet_equity is not None and wallet_equity > 0)
        else (float(c_prof.bankroll_usd) if crypto_active else 0.0)
    )
    total_capital_usd = max(100.0, equity_desk_capital + crypto_desk_capital)

    eq_tactical_risk = float(sleeves["equity_picks"]["open_risk_usd"]) + float(sleeves["options"]["open_risk_usd"])
    cr_tactical_risk = float(sleeves["crypto"]["open_risk_usd"])
    naive_sum_risk = eq_tactical_risk + cr_tactical_risk

    eq_tactical_delta = float(sleeves["equity_picks"]["spy_beta_delta_usd"]) + float(sleeves["options"]["spy_beta_delta_usd"])
    cr_delta = float(sleeves["crypto"]["spy_beta_delta_usd"])
    sign_eq = 1.0 if eq_tactical_delta >= 0 else -1.0
    sign_cr = 1.0 if cr_delta >= 0 else -1.0

    rho_raw = corr_block["corr_30d"] if corr_block["corr_30d"] is not None else (
        corr_block["corr_90d"] if corr_block["corr_90d"] is not None else 0.0
    )
    rho_signed = float(rho_raw) * sign_eq * sign_cr
    # Correlation-adjusted combined risk: sqrt(R_eq^2 + R_cr^2 + 2 * rho_eff * R_eq * R_cr)
    combined_risk_usd = math.sqrt(
        max(0.0, eq_tactical_risk ** 2 + cr_tactical_risk ** 2 + 2.0 * rho_signed * eq_tactical_risk * cr_tactical_risk)
    )
    combined_heat_pct = (combined_risk_usd / total_capital_usd) * 100.0
    naive_heat_pct = (naive_sum_risk / total_capital_usd) * 100.0
    cap_pct = float(min(prof.max_portfolio_heat_pct, c_prof.max_portfolio_heat_pct))
    heat_util = (combined_heat_pct / cap_pct) if cap_pct > 0 else 0.0

    if combined_risk_usd <= 0.0:
        heat_status = "COOL"
    elif heat_util >= 1.0:
        heat_status = "HOT"
    elif heat_util >= 0.75:
        heat_status = "ELEVATED"
    elif heat_util >= 0.40:
        heat_status = "NORMAL"
    else:
        heat_status = "COOL"

    # Also compute diversification benefit vs naive sum
    div_savings_usd = max(0.0, naive_sum_risk - combined_risk_usd)
    spy_beta_exposure_pct = (spy_beta_delta_usd / total_capital_usd) * 100.0

    # ── 4-Scenario Joint Crisis Stress Test Matrix ──────────────────────────
    scenarios_out: List[Dict[str, Any]] = []
    worst_loss_usd = 0.0
    worst_scenario_label = ""
    for sc in JOINT_CRISIS_SCENARIOS:
        s_pnl: Dict[str, float] = {k: 0.0 for k in sleeve_keys}
        liq_breaches: List[str] = []
        for item in reprice_items:
            sl = str(item["sleeve"])
            kind = str(item["kind"])
            if kind == "linear_eq":
                d_s = float(item["beta_spy"]) * sc.spy_pct
                pnl = float(item["delta_usd"]) * d_s
            elif kind == "option_bs":
                d_s = float(item["beta_spy"]) * sc.spy_pct
                d_iv = float(item["iv_sens"]) * sc.vix_pts
                pnl = _reprice_option_shock(
                    float(item["spot"]),
                    float(item["t_years"]),
                    item["legs"],
                    float(item["att_sh"]),
                    float(item["qty"]),
                    d_spot_pct=d_s,
                    d_iv_pts=d_iv,
                )
            else:
                d_c = float(item["beta_btc"]) * sc.btc_pct
                pnl = float(item["delta_usd"]) * d_c
                liq_px = item.get("liq_px")
                spot_c = float(item.get("spot") or 0.0)
                if liq_px is not None and spot_c > 0:
                    shocked_px = max(0.0, spot_c * (1.0 + d_c))
                    side_c = str(item.get("side") or "LONG")
                    breached = (shocked_px <= float(liq_px)) if side_c == "LONG" else (shocked_px >= float(liq_px))
                    if breached:
                        liq_breaches.append(str(item["label"]))
                        if item.get("margin_usd") is not None:
                            pnl = max(pnl, -float(item["margin_usd"]))
            s_pnl[sl] += pnl

        total_pnl = sum(s_pnl.values())
        tactical_pnl = s_pnl["equity_picks"] + s_pnl["options"] + s_pnl["crypto"]
        total_pct = (total_pnl / total_capital_usd) * 100.0
        if total_pnl < worst_loss_usd:
            worst_loss_usd = total_pnl
            worst_scenario_label = sc.label

        scenarios_out.append({
            "id": sc.id,
            "label": sc.label,
            "tone": sc.tone,
            "spy_pct": sc.spy_pct,
            "vix_pts": sc.vix_pts,
            "btc_pct": sc.btc_pct,
            "tfsa_core_pnl_usd": round(s_pnl["tfsa_core"], 2),
            "equity_picks_pnl_usd": round(s_pnl["equity_picks"], 2),
            "options_pnl_usd": round(s_pnl["options"], 2),
            "crypto_pnl_usd": round(s_pnl["crypto"], 2),
            "tactical_pnl_usd": round(tactical_pnl, 2),
            "total_pnl_usd": round(total_pnl, 2),
            "total_pnl_pct": round(total_pct, 2),
            "liq_breaches": liq_breaches,
            "liq_breach_count": len(liq_breaches),
        })

    return {
        "asof": today.isoformat(),
        "total_positions": len(positions),
        "capital": {
            "tfsa_usd": round(float(prof.tfsa_usd), 2),
            "taxable_usd": round(float(prof.taxable_usd), 2),
            "equity_desk_usd": round(equity_desk_capital, 2),
            "crypto_desk_usd": round(crypto_desk_capital, 2),
            "crypto_paper_bankroll_usd": round(float(c_prof.bankroll_usd), 2),
            "total_capital_usd": round(total_capital_usd, 2),
            "wallet_status": wallet_status,
        },
        "greeks": {
            "net_delta_usd": net_delta_usd,
            "spy_beta_delta_usd": spy_beta_delta_usd,
            "spy_beta_exposure_pct": round(spy_beta_exposure_pct, 1),
            "theta_day_usd": theta_day_usd,
            "options_theta_day_usd": options_theta_usd,
            "crypto_carry_day_usd": crypto_carry_usd,
            "vega_1pct_usd": vega_1pct_usd,
            "gamma_1pct_usd": gamma_1pct_usd,
        },
        "correlation": corr_block,
        "heat": {
            "equity_tactical_risk_usd": round(eq_tactical_risk, 2),
            "crypto_tactical_risk_usd": round(cr_tactical_risk, 2),
            "naive_sum_risk_usd": round(naive_sum_risk, 2),
            "combined_risk_usd": round(combined_risk_usd, 2),
            "diversification_savings_usd": round(div_savings_usd, 2),
            "naive_heat_pct": round(naive_heat_pct, 2),
            "combined_heat_pct": round(combined_heat_pct, 2),
            "cap_pct": round(cap_pct, 2),
            "utilization_pct": round(heat_util * 100.0, 1),
            "corr_used": round(float(rho_raw), 3),
            "corr_effective_signed": round(rho_signed, 3),
            "status": heat_status,
            "badge_text": f"X-HEAT {combined_heat_pct:.1f}%/{cap_pct:.0f}% · {heat_status}",
            "worst_crisis_pnl_usd": round(worst_loss_usd, 2),
            "worst_crisis_label": worst_scenario_label or JOINT_CRISIS_SCENARIOS[1].label,
        },
        "sleeves": sleeves,
        "scenarios": scenarios_out,
        "positions": positions,
        "warnings": (
            [f"Missing OHLCV price for TFSA core holdings: {', '.join(core_missing_px)}"]
            if core_missing_px
            else []
        ),
    }


__all__ = [
    "CrisisScenario",
    "JOINT_CRISIS_SCENARIOS",
    "build_unified_portfolio",
    "compute_rolling_btc_spy_correlation",
]
