"""Blind Options Chain Surface Replay Gym (`src/options_replay_gym.py`).

Samples masked historical `(symbol, entry_date, expiration)` snapshots from
`data/chain_archive.db` (`chain_snapshots` + `chain_followups`) that have a
subsequent archived follow-up snapshot, builds the strictly as-of surface
(GEX walls, IV smile, term structure, IV/RV, skew, and `build_chain_surface_read`),
and lets the trader choose a vehicle (`pass`, `shares`, `debit_vertical`,
`covered_call`, `bull_put`) + limit concession `k`, then resolves against the
real archived follow-up quotes.

Guardrails:
  - Strictly read-only on `data/chain_archive.db` and `data/equity_ohlcv.db`.
  - Never fabricates or interpolates missing/one-sided quotes (`bid > 0` and `ask >= bid`).
  - Never compares split/dividend-adjusted `equity_ohlcv.db` closes raw against option strikes
    (spot comes exclusively from the archived chain rows; OHLCV is used only for log-return RV20 <= entry_date).
  - Never reads or surfaces any locked forward study table (`selector_study.db`, etc.).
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
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.options_chart_read import build_chain_surface_read
from src.paths import repo_path
from src.profile import DEFAULT_PROFILE_PATH, load_profile

DEFAULT_OPTIONS_REPLAY_DB = "data/options_replay.db"
DEFAULT_CHAIN_DB = "data/chain_archive.db"
DEFAULT_OHLCV_DB = "data/equity_ohlcv.db"
VALID_VEHICLES: Tuple[str, ...] = ("pass", "shares", "debit_vertical", "covered_call", "bull_put")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS options_replay_reps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_ms INTEGER NOT NULL,
    session_id TEXT NOT NULL,
    ticker TEXT NOT NULL,
    entry_date TEXT NOT NULL,
    followup_date TEXT NOT NULL,
    expiration TEXT NOT NULL,
    dte_entry INTEGER NOT NULL,
    vehicle TEXT NOT NULL,
    limit_k REAL NOT NULL,
    within_o1_k INTEGER NOT NULL DEFAULT 1,
    spot_entry REAL NOT NULL,
    spot_followup REAL NOT NULL,
    spot_ret_pct REAL NOT NULL,
    max_risk_usd REAL,
    pnl_usd REAL,
    pnl_cross_usd REAL,
    ror_pct REAL,
    slip_usd REAL,
    best_vehicle TEXT DEFAULT '',
    best_ror_pct REAL,
    chart_read_stance TEXT DEFAULT ''
);
"""


def _opt_f(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _two_sided(bid: Any, ask: Any) -> Optional[Tuple[float, float, float]]:
    b, a = _opt_f(bid), _opt_f(ask)
    if b is None or a is None or b <= 0.0 or a < b:
        return None
    return b, a, 0.5 * (b + a)


def _norm_iv(v: Any) -> Optional[float]:
    x = _opt_f(v)
    if x is None or x <= 0.0:
        return None
    if x > 5.0:
        x = x / 100.0
    return x if 0.02 <= x <= 4.0 else None


def _rv20_asof(ohlcv_db: str, symbol: str, asof_date: str) -> Optional[float]:
    """Annualized 20-session close-to-close realized vol (%) strictly using bars <= asof_date."""
    full = repo_path(ohlcv_db)
    if not os.path.isfile(full):
        return None
    try:
        con = sqlite3.connect(Path(full).resolve().as_uri() + "?mode=ro", uri=True, timeout=10.0)
        try:
            rows = con.execute(
                "SELECT close FROM ohlcv WHERE ticker = ? AND date <= ? ORDER BY date DESC LIMIT 22",
                (symbol.upper(), asof_date[:10]),
            ).fetchall()
        finally:
            con.close()
        if len(rows) < 15:
            return None
        closes = np.array([float(r[0]) for r in reversed(rows) if r[0] and float(r[0]) > 0], dtype=float)
        if len(closes) < 15:
            return None
        rets = np.diff(np.log(closes))
        rv = float(np.std(rets, ddof=1) * math.sqrt(252.0) * 100.0)
        return round(rv, 2) if math.isfinite(rv) and rv > 0 else None
    except Exception:
        return None


def _build_surface_from_rows(
    alias: str,
    entry_date: str,
    expiration: str,
    spot: float,
    all_snap_rows: Sequence[Mapping[str, Any]],
    exp_rows: Sequence[Mapping[str, Any]],
    *,
    rv20_pct: Optional[float] = None,
    profile: Any = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Construct masked as-of surface metrics (GEX, IV Smile, Term, Skew) and Chain Surface Read."""
    d_ent = dt.date.fromisoformat(entry_date[:10])
    d_exp = dt.date.fromisoformat(expiration[:10])
    dte = max(1, (d_exp - d_ent).days)

    # 1. GEX across all expirations on entry_date + term structure
    gex_map: Dict[float, float] = {}
    iv_by_exp: Dict[str, List[Tuple[float, float]]] = {}
    for r in all_snap_rows:
        k = _opt_f(r.get("strike"))
        ot = str(r.get("type") or "").strip().lower()
        exp_s = str(r.get("expiration") or "")[:10]
        if k is None or k <= 0 or ot not in ("call", "put"):
            continue
        gm = _opt_f(r.get("gamma"))
        oi = _opt_f(r.get("open_interest"))
        if gm is not None and oi is not None and oi > 0:
            sign = 1.0 if ot == "call" else -1.0
            gex_m = sign * gm * oi * 100.0 * (spot ** 2) * 0.01 / 1e6
            gex_map[k] = gex_map.get(k, 0.0) + gex_m
        iv_v = _norm_iv(r.get("iv"))
        if iv_v is not None and len(exp_s) == 10:
            iv_by_exp.setdefault(exp_s, []).append((abs(k - spot), iv_v))

    gex_by_strike = [
        {"strike": round(k, 2), "gex_m": round(v, 3)}
        for k, v in sorted(gex_map.items())
        if abs(k / spot - 1.0) <= 0.15
    ]
    net_gex_m = round(sum(gex_map.values()), 2) if gex_map else None
    gex_regime = "PINNING" if (net_gex_m is not None and net_gex_m > 0) else (
        "AMPLIFYING" if (net_gex_m is not None and net_gex_m < 0) else "UNKNOWN"
    )
    call_wall = max(gex_by_strike, key=lambda x: x["gex_m"])["strike"] if gex_by_strike else None
    put_wall = min(gex_by_strike, key=lambda x: x["gex_m"])["strike"] if gex_by_strike else None
    gamma_flip: Optional[float] = None
    for i in range(1, len(gex_by_strike)):
        g0, g1 = gex_by_strike[i - 1]["gex_m"], gex_by_strike[i]["gex_m"]
        if (g0 < 0 <= g1) or (g0 > 0 >= g1):
            gamma_flip = round(0.5 * (gex_by_strike[i - 1]["strike"] + gex_by_strike[i]["strike"]), 2)
            break

    term_points: List[Tuple[int, float]] = []
    for exp_s, pts in sorted(iv_by_exp.items()):
        try:
            di = (dt.date.fromisoformat(exp_s) - d_ent).days
        except ValueError:
            continue
        if di <= 0:
            continue
        pts.sort(key=lambda x: x[0])
        med_iv = float(np.median([v for _, v in pts[:4]])) * 100.0
        term_points.append((di, round(med_iv, 1)))
    term_points.sort(key=lambda x: x[0])

    # 2. Target expiration smile, ATM IV, 25d skew, median spread
    smile_map: Dict[float, List[float]] = {}
    atm_ivs: List[Tuple[float, float]] = []
    put_25d: List[Tuple[float, float]] = []
    call_25d: List[Tuple[float, float]] = []
    spreads: List[float] = []
    for r in exp_rows:
        k = _opt_f(r.get("strike"))
        ot = str(r.get("type") or "").strip().lower()
        q = _two_sided(r.get("bid"), r.get("ask"))
        iv_v = _norm_iv(r.get("iv"))
        dl = _opt_f(r.get("delta"))
        if k is None or k <= 0 or q is None:
            continue
        b, a, mid = q
        if mid > 0:
            spreads.append((a - b) / mid)
        if iv_v is not None:
            if abs(k / spot - 1.0) <= 0.15:
                smile_map.setdefault(k, []).append(iv_v * 100.0)
            atm_ivs.append((abs(k - spot), iv_v * 100.0))
            if dl is not None:
                if ot == "put" and -0.40 <= dl <= -0.10:
                    put_25d.append((abs(abs(dl) - 0.25), iv_v * 100.0))
                elif ot == "call" and 0.10 <= dl <= 0.40:
                    call_25d.append((abs(abs(dl) - 0.25), iv_v * 100.0))

    smile_points = [(round(k, 2), round(float(np.mean(vs)), 1)) for k, vs in sorted(smile_map.items())]
    atm_ivs.sort(key=lambda x: x[0])
    atm_iv_pct = round(float(np.median([v for _, v in atm_ivs[:4]])), 1) if atm_ivs else None
    skew_25d_vp: Optional[float] = None
    if put_25d and call_25d:
        put_25d.sort(key=lambda x: x[0])
        call_25d.sort(key=lambda x: x[0])
        skew_25d_vp = round(put_25d[0][1] - call_25d[0][1], 1)
    iv_vs_rv = round(atm_iv_pct / rv20_pct, 2) if (atm_iv_pct and rv20_pct and rv20_pct > 0) else None
    em_pct = round((atm_iv_pct / 100.0) * math.sqrt(dte / 365.0) * 100.0, 2) if atm_iv_pct else None
    em_usd = round(spot * (em_pct / 100.0), 2) if em_pct else None
    med_spread = round(float(median(spreads)), 4) if spreads else None

    surface: Dict[str, Any] = {
        "ticker": alias,
        "spot": round(spot, 2),
        "expiration": f"T+{dte}d",
        "dte": dte,
        "atm_iv_pct": atm_iv_pct,
        "rv20_pct": rv20_pct,
        "iv_vs_rv": iv_vs_rv,
        "skew_25d_vp": skew_25d_vp,
        "expected_move_usd": em_usd,
        "expected_move_pct": em_pct,
        "median_spread_pct": med_spread,
        "net_gex_m": net_gex_m,
        "gex_regime": gex_regime,
        "gamma_flip": gamma_flip,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "gex_by_strike": gex_by_strike,
        "smile_points": smile_points,
        "term_points": term_points,
        "earnings_days": None,
    }
    chart_read = build_chain_surface_read(surface, profile=profile)
    return surface, chart_read


def _pick_contract_near_delta(
    contracts: Sequence[Mapping[str, Any]],
    *,
    opt_type: str,
    target_abs_delta: float,
    spot: float,
    moneyness_fallback: float,
) -> Optional[Mapping[str, Any]]:
    """Pick the contract with valid two-sided quote nearest `target_abs_delta` (or moneyness fallback)."""
    cands = [
        r for r in contracts
        if str(r.get("type") or "").strip().lower() == opt_type
        and _two_sided(r.get("bid"), r.get("ask")) is not None
        and _opt_f(r.get("strike")) is not None
    ]
    if not cands:
        return None
    with_delta = [r for r in cands if _opt_f(r.get("delta")) is not None]
    if with_delta:
        return min(with_delta, key=lambda r: abs(abs(float(r["delta"])) - target_abs_delta))
    tgt_k = spot * moneyness_fallback
    return min(cands, key=lambda r: abs(float(r["strike"]) - tgt_k))


def _build_vehicle_candidates(
    spot: float,
    exp_rows: Sequence[Mapping[str, Any]],
    *,
    followup_map: Mapping[Tuple[float, str], Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Build the 5 replay vehicles strictly from valid two-sided quotes (only selecting legs present in follow-up)."""
    # Restrict option candidates to legs that ALSO have a valid two-sided follow-up quote so resolution is honest.
    resolvable = [
        r for r in exp_rows
        if _opt_f(r.get("strike")) is not None
        and str(r.get("type") or "").strip().lower() in ("call", "put")
        and _two_sided(r.get("bid"), r.get("ask")) is not None
        and (round(float(r["strike"]), 4), str(r["type"]).strip().lower()) in followup_map
        and _two_sided(
            followup_map[(round(float(r["strike"]), 4), str(r["type"]).strip().lower())].get("bid"),
            followup_map[(round(float(r["strike"]), 4), str(r["type"]).strip().lower())].get("ask"),
        ) is not None
    ]

    vehicles: Dict[str, Dict[str, Any]] = {
        "pass": {
            "key": "pass",
            "label": "Pass (Sit Out)",
            "tfsa_legal": True,
            "is_credit": False,
            "available": True,
            "summary": "Keep capital in cash / no trade taken.",
            "max_risk_usd": 0.0,
            "bid": 0.0,
            "ask": 0.0,
            "mid": 0.0,
            "friction_pct": 0.0,
            "legs": [],
        },
        "shares": {
            "key": "shares",
            "label": "Shares (100 sh)",
            "tfsa_legal": True,
            "is_credit": False,
            "available": spot > 0,
            "summary": f"Buy 100 shares @ ${spot:.2f} (100% delta, zero theta/vega).",
            "max_risk_usd": round(spot * 100.0 * 0.07, 2),  # 7% reference stop risk
            "notional_usd": round(spot * 100.0, 2),
            "bid": round(spot, 2),
            "ask": round(spot, 2),
            "mid": round(spot, 2),
            "friction_pct": 0.0005,
            "legs": [],
        },
    }

    # 3. Debit Vertical (Bull Call: long ~0.60d call, short ~0.30d call with K_short > K_long)
    long_c = _pick_contract_near_delta(resolvable, opt_type="call", target_abs_delta=0.60, spot=spot, moneyness_fallback=0.98)
    dv_ok = False
    if long_c is not None:
        k_l = float(long_c["strike"])
        higher_calls = [
            r for r in resolvable
            if str(r.get("type") or "").strip().lower() == "call" and float(r["strike"]) > k_l
        ]
        short_c = _pick_contract_near_delta(higher_calls, opt_type="call", target_abs_delta=0.30, spot=spot, moneyness_fallback=1.05)
        if short_c is not None:
            ql = _two_sided(long_c["bid"], long_c["ask"])
            qs = _two_sided(short_c["bid"], short_c["ask"])
            if ql and qs:
                mid = ql[2] - qs[2]
                bid_nat = ql[0] - qs[1]
                ask_nat = ql[1] - qs[0]
                if mid > 0.02 and ask_nat >= bid_nat:
                    k_s = float(short_c["strike"])
                    half = 0.5 * (ask_nat - bid_nat)
                    vehicles["debit_vertical"] = {
                        "key": "debit_vertical",
                        "label": f"Debit Vertical ({k_l:g}/{k_s:g}C)",
                        "tfsa_legal": False,
                        "is_credit": False,
                        "available": True,
                        "summary": f"Buy {k_l:g}C / Sell {k_s:g}C · Mid debit ${mid:.2f} (max width ${k_s - k_l:g}).",
                        "max_risk_usd": round(mid * 100.0, 2),
                        "bid": round(max(0.01, bid_nat), 3),
                        "ask": round(ask_nat, 3),
                        "mid": round(mid, 3),
                        "half_spread": round(half, 4),
                        "friction_pct": round((2.0 * half) / mid, 4) if mid > 0 else 0.0,
                        "legs": [
                            {"opt_type": "call", "strike": k_l, "sign": +1, "bid": ql[0], "ask": ql[1], "mid": ql[2]},
                            {"opt_type": "call", "strike": k_s, "sign": -1, "bid": qs[0], "ask": qs[1], "mid": qs[2]},
                        ],
                    }
                    dv_ok = True
    if not dv_ok:
        vehicles["debit_vertical"] = {
            "key": "debit_vertical", "label": "Debit Vertical", "tfsa_legal": False, "is_credit": False,
            "available": False, "summary": "Unavailable (insufficient two-sided call strikes with follow-up quotes).",
            "max_risk_usd": 0.0, "bid": 0.0, "ask": 0.0, "mid": 0.0, "friction_pct": 0.0, "legs": [],
        }

    # 4. Covered Call (100 shares + short ~0.28d OTM call)
    otm_calls = [
        r for r in resolvable
        if str(r.get("type") or "").strip().lower() == "call" and float(r["strike"]) >= spot
    ]
    cc_leg = _pick_contract_near_delta(otm_calls or resolvable, opt_type="call", target_abs_delta=0.28, spot=spot, moneyness_fallback=1.04)
    if cc_leg is not None:
        qc = _two_sided(cc_leg["bid"], cc_leg["ask"])
        if qc is not None:
            k_cc = float(cc_leg["strike"])
            half = 0.5 * (qc[1] - qc[0])
            vehicles["covered_call"] = {
                "key": "covered_call",
                "label": f"Covered Call (+100sh / -{k_cc:g}C)",
                "tfsa_legal": True,
                "is_credit": True,
                "available": True,
                "summary": f"Long 100sh @ ${spot:.2f} + Short {k_cc:g}C @ ${qc[2]:.2f} credit (TFSA OK).",
                "max_risk_usd": round(max(1.0, (spot * 0.07 - qc[2]) * 100.0), 2),
                "bid": round(qc[0], 3),
                "ask": round(qc[1], 3),
                "mid": round(qc[2], 3),
                "half_spread": round(half, 4),
                "friction_pct": round((2.0 * half) / qc[2], 4) if qc[2] > 0 else 0.0,
                "legs": [
                    {"opt_type": "call", "strike": k_cc, "sign": -1, "bid": qc[0], "ask": qc[1], "mid": qc[2]},
                ],
            }
    if "covered_call" not in vehicles:
        vehicles["covered_call"] = {
            "key": "covered_call", "label": "Covered Call", "tfsa_legal": True, "is_credit": True,
            "available": False, "summary": "Unavailable (no liquid OTM call with follow-up quote).",
            "max_risk_usd": 0.0, "bid": 0.0, "ask": 0.0, "mid": 0.0, "friction_pct": 0.0, "legs": [],
        }

    # 5. Bull Put Credit Spread (short ~0.25d put + long lower strike put ~3-7% lower)
    otm_puts = [
        r for r in resolvable
        if str(r.get("type") or "").strip().lower() == "put" and float(r["strike"]) <= spot
    ]
    short_p = _pick_contract_near_delta(otm_puts or resolvable, opt_type="put", target_abs_delta=0.25, spot=spot, moneyness_fallback=0.95)
    bp_ok = False
    if short_p is not None:
        k_sp = float(short_p["strike"])
        lower_puts = [
            r for r in resolvable
            if str(r.get("type") or "").strip().lower() == "put" and float(r["strike"]) < k_sp
        ]
        if lower_puts:
            target_lp = k_sp * 0.95
            long_p = min(lower_puts, key=lambda r: abs(float(r["strike"]) - target_lp))
            qsp = _two_sided(short_p["bid"], short_p["ask"])
            qlp = _two_sided(long_p["bid"], long_p["ask"])
            if qsp and qlp:
                k_lp = float(long_p["strike"])
                mid_cr = qsp[2] - qlp[2]
                bid_nat = qsp[0] - qlp[1]   # crossed credit received
                ask_nat = qsp[1] - qlp[0]
                width = k_sp - k_lp
                if mid_cr > 0.02 and width > mid_cr and ask_nat >= bid_nat:
                    half = 0.5 * (ask_nat - bid_nat)
                    vehicles["bull_put"] = {
                        "key": "bull_put",
                        "label": f"Bull Put (-{k_sp:g}/+{k_lp:g}P)",
                        "tfsa_legal": False,
                        "is_credit": True,
                        "available": True,
                        "summary": f"Sell {k_sp:g}P / Buy {k_lp:g}P · Mid credit ${mid_cr:.2f} · Max risk ${(width - mid_cr) * 100:.0f}.",
                        "max_risk_usd": round((width - mid_cr) * 100.0, 2),
                        "width": round(width, 2),
                        "bid": round(max(0.01, bid_nat), 3),
                        "ask": round(ask_nat, 3),
                        "mid": round(mid_cr, 3),
                        "half_spread": round(half, 4),
                        "friction_pct": round((2.0 * half) / mid_cr, 4) if mid_cr > 0 else 0.0,
                        "legs": [
                            {"opt_type": "put", "strike": k_sp, "sign": -1, "bid": qsp[0], "ask": qsp[1], "mid": qsp[2]},
                            {"opt_type": "put", "strike": k_lp, "sign": +1, "bid": qlp[0], "ask": qlp[1], "mid": qlp[2]},
                        ],
                    }
                    bp_ok = True
    if not bp_ok:
        vehicles["bull_put"] = {
            "key": "bull_put", "label": "Bull Put", "tfsa_legal": False, "is_credit": True,
            "available": False, "summary": "Unavailable (insufficient two-sided put strikes with follow-up quotes).",
            "max_risk_usd": 0.0, "bid": 0.0, "ask": 0.0, "mid": 0.0, "friction_pct": 0.0, "legs": [],
        }

    return vehicles


def _resolve_vehicle_pnl(
    veh: Mapping[str, Any],
    *,
    spot_entry: float,
    spot_followup: float,
    followup_map: Mapping[Tuple[float, str], Mapping[str, Any]],
    limit_k: float,
) -> Dict[str, Any]:
    """Compute realized P&L at limit `k` and at crossed spread (`k=1.0`) on `followup_date`."""
    key = str(veh["key"])
    if not veh.get("available"):
        return {"key": key, "label": veh["label"], "available": False, "pnl_usd": None, "pnl_cross_usd": None, "ror_pct": None, "slip_usd": None}
    if key == "pass":
        return {"key": "pass", "label": veh["label"], "available": True, "pnl_usd": 0.0, "pnl_cross_usd": 0.0, "ror_pct": 0.0, "slip_usd": 0.0}
    if key == "shares":
        slip_per_sh = spot_entry * max(0.0, limit_k) * 0.0005
        pnl = (spot_followup - (spot_entry + slip_per_sh)) * 100.0
        pnl_cross = (spot_followup - spot_entry * 1.0005) * 100.0
        car = max(1.0, float(veh.get("max_risk_usd") or spot_entry * 7.0))
        return {
            "key": "shares",
            "label": veh["label"],
            "available": True,
            "pnl_usd": round(pnl, 2),
            "pnl_cross_usd": round(pnl_cross, 2),
            "ror_pct": round(pnl / car * 100.0, 2),
            "slip_usd": round(slip_per_sh * 100.0, 2),
        }

    legs = veh.get("legs") or []
    is_credit = bool(veh.get("is_credit"))
    mid_entry = float(veh["mid"])
    half_entry = float(veh.get("half_spread") or 0.0)
    fill_entry = (mid_entry - limit_k * half_entry) if is_credit else (mid_entry + limit_k * half_entry)
    cross_entry = (mid_entry - half_entry) if is_credit else (mid_entry + half_entry)

    # Compute follow-up option mark (mid & crossed)
    v_mid_fup = 0.0
    v_cross_fup = 0.0
    for lg in legs:
        k_val = round(float(lg["strike"]), 4)
        ot = str(lg["opt_type"]).lower()
        sign = int(lg["sign"])
        fq = followup_map.get((k_val, ot))
        q = _two_sided(fq.get("bid"), fq.get("ask")) if fq else None
        if q is None:
            return {"key": key, "label": veh["label"], "available": False, "pnl_usd": None, "pnl_cross_usd": None, "ror_pct": None, "slip_usd": None}
        b_f, a_f, m_f = q
        v_mid_fup += sign * m_f
        # Closing a long leg (+1) sells at bid; closing a short leg (-1) buys at ask.
        v_cross_fup += (b_f if sign > 0 else -a_f)

    if key == "covered_call":
        # +100 shares + short call
        stock_pnl = (spot_followup - spot_entry) * 100.0
        opt_pnl_mid = (fill_entry + v_mid_fup) * 100.0     # v_mid_fup is negative (-call_mid)
        opt_pnl_cross = (cross_entry + v_cross_fup) * 100.0
        pnl = stock_pnl + opt_pnl_mid
        pnl_cross = stock_pnl + opt_pnl_cross
    else:
        v0_fill = -fill_entry if is_credit else +fill_entry
        v0_cross = -cross_entry if is_credit else +cross_entry
        pnl = (v_mid_fup - v0_fill) * 100.0
        pnl_cross = (v_cross_fup - v0_cross) * 100.0

    slip_usd = abs(fill_entry - mid_entry) * 100.0
    car = max(1.0, float(veh.get("max_risk_usd") or 100.0))
    return {
        "key": key,
        "label": veh["label"],
        "available": True,
        "pnl_usd": round(pnl, 2),
        "pnl_cross_usd": round(pnl_cross, 2),
        "ror_pct": round(pnl / car * 100.0, 2),
        "slip_usd": round(slip_usd, 2),
    }


@dataclass
class _OptionsReplaySession:
    session_id: str
    alias: str
    ticker: str
    entry_date: str
    followup_date: str
    expiration: str
    dte_entry: int
    dte_followup: int
    spot_entry: float
    spot_followup: float
    atm_iv_entry: Optional[float]
    atm_iv_followup: Optional[float]
    surface: Dict[str, Any]
    chart_read: Dict[str, Any]
    vehicles: Dict[str, Dict[str, Any]]
    followup_map: Dict[Tuple[float, str], Dict[str, Any]]
    resolved: bool = False
    resolution: Optional[Dict[str, Any]] = None

    def public_init_payload(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "alias": self.alias,
            "dte_entry": self.dte_entry,
            "hold_days": max(1, (dt.date.fromisoformat(self.followup_date) - dt.date.fromisoformat(self.entry_date)).days),
            "surface": dict(self.surface),
            "chart_read": dict(self.chart_read),
            "vehicles": [self.vehicles[k] for k in VALID_VEHICLES],
        }


class OptionsReplayGym:
    """Blind Options Chain Surface Replay Gym backed by `data/chain_archive.db` and local SQLite."""

    def __init__(
        self,
        *,
        db_path: Optional[str] = None,
        chain_db: str = DEFAULT_CHAIN_DB,
        ohlcv_db: str = DEFAULT_OHLCV_DB,
        profile_path: str = DEFAULT_PROFILE_PATH,
        max_sessions: int = 64,
    ) -> None:
        self.db_path = db_path or DEFAULT_OPTIONS_REPLAY_DB
        self.chain_db = chain_db
        self.ohlcv_db = ohlcv_db
        self.profile_path = profile_path
        self._max_sessions = max(4, int(max_sessions))
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, _OptionsReplaySession]" = OrderedDict()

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

    def register_session(self, sess: _OptionsReplaySession) -> Dict[str, Any]:
        with self._lock:
            self._sessions[sess.session_id] = sess
            self._sessions.move_to_end(sess.session_id)
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)
        return sess.public_init_payload()

    def new_session(self, *, seed: Optional[int] = None, ticker: Optional[str] = None) -> Dict[str, Any]:
        """Sample a masked archived chain snapshot that has a real archived follow-up quote date."""
        full_ch = repo_path(self.chain_db)
        if not os.path.isfile(full_ch):
            raise ValueError(f"Chain archive not found: {self.chain_db}")
        rng = random.Random(seed)
        prof = load_profile(self.profile_path)

        con = sqlite3.connect(Path(full_ch).resolve().as_uri() + "?mode=ro", uri=True, timeout=15.0)
        con.row_factory = sqlite3.Row
        try:
            tables = {str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "chain_snapshots" not in tables:
                raise ValueError("chain_snapshots table missing from chain archive.")
            has_fup = "chain_followups" in tables

            sym_clause = "WHERE symbol = ?" if ticker else ""
            params: Tuple[Any, ...] = (ticker.upper().strip(),) if ticker else ()
            pairs = con.execute(
                f"SELECT symbol, snap_date FROM ("
                f"  SELECT symbol, snap_date, COUNT(*) AS n FROM chain_snapshots {sym_clause} "
                f"  GROUP BY symbol, snap_date HAVING n >= 16"
                f") ORDER BY symbol, snap_date",
                params,
            ).fetchall()
            by_sym: Dict[str, List[str]] = {}
            for r in pairs:
                by_sym.setdefault(str(r["symbol"]), []).append(str(r["snap_date"])[:10])

            candidates: List[Tuple[str, str, str]] = []
            for sym, dlist in by_sym.items():
                if len(dlist) < 2:
                    continue
                for i in range(len(dlist) - 1):
                    d0 = dt.date.fromisoformat(dlist[i])
                    # Prefer a follow-up 3..14 calendar days later; fallback to latest available
                    later = [d for d in dlist[i + 1:] if 3 <= (dt.date.fromisoformat(d) - d0).days <= 14]
                    fup = later[-1] if later else dlist[-1]
                    if fup > dlist[i]:
                        candidates.append((sym, dlist[i], fup))

            if not candidates:
                raise ValueError("No archived symbols have at least two snapshot dates for replay.")
            rng.shuffle(candidates)

            for sym, entry_d, fup_d in candidates[:20]:
                all_ent = [
                    dict(r) for r in con.execute(
                        "SELECT symbol, snap_date, type, strike, expiration, bid, ask, iv, delta, gamma, theta, vega, open_interest, spot "
                        "FROM chain_snapshots WHERE symbol = ? AND snap_date = ?",
                        (sym, entry_d),
                    ).fetchall()
                ]
                spots = [float(r["spot"]) for r in all_ent if _opt_f(r.get("spot")) and float(r["spot"]) > 0]
                if not spots:
                    continue
                spot_ent = float(np.median(spots))
                d0 = dt.date.fromisoformat(entry_d)

                # Choose an expiration with 14..95 DTE and the richest valid quotes
                by_exp: Dict[str, List[Dict[str, Any]]] = {}
                for r in all_ent:
                    ex = str(r.get("expiration") or "")[:10]
                    if len(ex) != 10:
                        continue
                    try:
                        di = (dt.date.fromisoformat(ex) - d0).days
                    except ValueError:
                        continue
                    if 14 <= di <= 95 and _two_sided(r.get("bid"), r.get("ask")) is not None:
                        by_exp.setdefault(ex, []).append(r)
                if not by_exp:
                    continue
                chosen_exp = max(by_exp.items(), key=lambda kv: (len(kv[1]), -abs((dt.date.fromisoformat(kv[0]) - d0).days - 35)))[0]
                exp_rows = by_exp[chosen_exp]

                # Load follow-up quotes for (sym, chosen_exp) on fup_d from chain_followups + chain_snapshots
                fup_map: Dict[Tuple[float, str], Dict[str, Any]] = {}
                fup_spots: List[float] = []
                fup_ivs: List[Tuple[float, float]] = []
                fup_tables = (["chain_followups", "chain_snapshots"] if has_fup else ["chain_snapshots"])
                for tbl in fup_tables:
                    frows = con.execute(
                        f"SELECT type, strike, bid, ask, iv, spot FROM {tbl} "
                        f"WHERE symbol = ? AND snap_date = ? AND substr(expiration, 1, 10) = ?",
                        (sym, fup_d, chosen_exp),
                    ).fetchall()
                    for fr in frows:
                        fd = dict(fr)
                        k = _opt_f(fd.get("strike"))
                        ot = str(fd.get("type") or "").strip().lower()
                        sp = _opt_f(fd.get("spot"))
                        if sp and sp > 0:
                            fup_spots.append(sp)
                        if k is not None and ot in ("call", "put"):
                            fup_map[(round(k, 4), ot)] = fd
                            iv_v = _norm_iv(fd.get("iv"))
                            if iv_v is not None and sp and sp > 0:
                                fup_ivs.append((abs(k - sp), iv_v * 100.0))

                if not fup_spots or len(fup_map) < 4:
                    continue
                spot_fup = float(np.median(fup_spots))
                fup_ivs.sort(key=lambda x: x[0])
                atm_iv_fup = round(float(np.median([v for _, v in fup_ivs[:4]])), 1) if fup_ivs else None

                alias = f"CHAIN-{rng.randint(10, 99)}"
                rv20 = _rv20_asof(self.ohlcv_db, sym, entry_d)
                surface, chart_read = _build_surface_from_rows(
                    alias, entry_d, chosen_exp, spot_ent, all_ent, exp_rows, rv20_pct=rv20, profile=prof,
                )
                vehicles = _build_vehicle_candidates(spot_ent, exp_rows, followup_map=fup_map)
                avail_opts = sum(1 for k in ("debit_vertical", "covered_call", "bull_put") if vehicles[k]["available"])
                if avail_opts < 1:
                    continue

                d_exp = dt.date.fromisoformat(chosen_exp)
                d_fup = dt.date.fromisoformat(fup_d)
                sess = _OptionsReplaySession(
                    session_id=uuid.uuid4().hex[:12],
                    alias=alias,
                    ticker=sym,
                    entry_date=entry_d,
                    followup_date=fup_d,
                    expiration=chosen_exp,
                    dte_entry=max(1, (d_exp - d0).days),
                    dte_followup=max(0, (d_exp - d_fup).days),
                    spot_entry=round(spot_ent, 2),
                    spot_followup=round(spot_fup, 2),
                    atm_iv_entry=surface.get("atm_iv_pct"),
                    atm_iv_followup=atm_iv_fup,
                    surface=surface,
                    chart_read=chart_read,
                    vehicles=vehicles,
                    followup_map=fup_map,
                )
                return self.register_session(sess)
        finally:
            con.close()

        raise ValueError("Could not find a replayable chain pair with valid two-sided follow-up quotes.")

    def resolve(self, session_id: str, *, vehicle: str, limit_k: float = 0.25) -> Dict[str, Any]:
        """Grade the chosen vehicle + limit concession `k` against real archived follow-up quotes."""
        with self._lock:
            sess = self._sessions.get(session_id)
        if sess is None:
            raise ValueError("Options replay session not found or expired. Load a new blind chain.")
        if sess.resolved and sess.resolution is not None:
            return sess.resolution

        veh_key = str(vehicle or "").strip().lower()
        if veh_key not in VALID_VEHICLES:
            raise ValueError(f"vehicle must be one of {VALID_VEHICLES}, got {vehicle!r}")
        k_val = float(limit_k)
        if not math.isfinite(k_val) or not (-0.5 <= k_val <= 1.0):
            raise ValueError("limit_k must be between -0.5 and 1.0.")
        chosen_spec = sess.vehicles[veh_key]
        if not chosen_spec.get("available"):
            raise ValueError(f"Vehicle {veh_key!r} is unavailable for this chain snapshot.")

        comparison: List[Dict[str, Any]] = []
        chosen_res: Optional[Dict[str, Any]] = None
        for k_v in VALID_VEHICLES:
            r = _resolve_vehicle_pnl(
                sess.vehicles[k_v],
                spot_entry=sess.spot_entry,
                spot_followup=sess.spot_followup,
                followup_map=sess.followup_map,
                limit_k=k_val,
            )
            r["chosen"] = (k_v == veh_key)
            r["tfsa_legal"] = bool(sess.vehicles[k_v].get("tfsa_legal"))
            comparison.append(r)
            if k_v == veh_key:
                chosen_res = r

        assert chosen_res is not None
        avail_cmp = [c for c in comparison if c["available"] and c["ror_pct"] is not None]
        best = max(avail_cmp, key=lambda c: float(c["ror_pct"])) if avail_cmp else None
        spot_ret_pct = round((sess.spot_followup / sess.spot_entry - 1.0) * 100.0, 2) if sess.spot_entry > 0 else 0.0
        within_o1 = k_val <= 0.35

        now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
        stance = str((sess.chart_read or {}).get("stance") or "")[:80]
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO options_replay_reps (
                    ts_ms, session_id, ticker, entry_date, followup_date, expiration,
                    dte_entry, vehicle, limit_k, within_o1_k, spot_entry, spot_followup,
                    spot_ret_pct, max_risk_usd, pnl_usd, pnl_cross_usd, ror_pct, slip_usd,
                    best_vehicle, best_ror_pct, chart_read_stance
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    now_ms, sess.session_id, sess.ticker, sess.entry_date, sess.followup_date,
                    sess.expiration, sess.dte_entry, veh_key, round(k_val, 3), 1 if within_o1 else 0,
                    sess.spot_entry, sess.spot_followup, spot_ret_pct,
                    chosen_spec.get("max_risk_usd"), chosen_res.get("pnl_usd"),
                    chosen_res.get("pnl_cross_usd"), chosen_res.get("ror_pct"),
                    chosen_res.get("slip_usd"),
                    str(best["key"]) if best else "",
                    best["ror_pct"] if best else None,
                    stance,
                ),
            )

        res_payload: Dict[str, Any] = {
            "ok": True,
            "session_id": sess.session_id,
            "chosen": chosen_res,
            "limit_k": round(k_val, 3),
            "within_o1_k": within_o1,
            "comparison": comparison,
            "best_vehicle": best["key"] if best else None,
            "reveal": {
                "ticker": sess.ticker,
                "entry_date": sess.entry_date,
                "followup_date": sess.followup_date,
                "expiration": sess.expiration,
                "dte_entry": sess.dte_entry,
                "dte_followup": sess.dte_followup,
                "spot_entry": sess.spot_entry,
                "spot_followup": sess.spot_followup,
                "spot_ret_pct": spot_ret_pct,
                "atm_iv_entry": sess.atm_iv_entry,
                "atm_iv_followup": sess.atm_iv_followup,
            },
            "stats": self.stats(),
        }
        sess.resolved = True
        sess.resolution = res_payload
        return res_payload

    def stats(self, *, limit: int = 50) -> Dict[str, Any]:
        """Return rolling 20/50 Options Replay Gym stats and recent reps."""
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM options_replay_reps ORDER BY id DESC LIMIT 500").fetchall()]
        trades = [r for r in rows if r["vehicle"] != "pass" and r["pnl_usd"] is not None]
        passes = [r for r in rows if r["vehicle"] == "pass"]

        def _roll(sub: Sequence[Mapping[str, Any]], w: int) -> Dict[str, Any]:
            sl = list(sub[:w])
            n = len(sl)
            if not n:
                return {"window": w, "n": 0, "ready": False, "win_rate": None, "mean_ror_pct": None, "mean_k": None}
            rors = [float(x["ror_pct"]) for x in sl if x["ror_pct"] is not None]
            ks = [float(x["limit_k"]) for x in sl if x["limit_k"] is not None]
            wins = sum(1 for x in sl if float(x["pnl_usd"] or 0.0) > 0)
            return {
                "window": w,
                "n": n,
                "ready": n >= w,
                "win_rate": round(wins / n, 3),
                "mean_ror_pct": round(sum(rors) / len(rors), 2) if rors else None,
                "mean_k": round(sum(ks) / len(ks), 3) if ks else None,
            }

        pnls = [float(x["pnl_usd"]) for x in trades]
        rors = [float(x["ror_pct"]) for x in trades if x["ror_pct"] is not None]
        ks = [float(x["limit_k"]) for x in trades if x["limit_k"] is not None]
        o1_ok = sum(1 for x in trades if int(x.get("within_o1_k") or 0) == 1)
        return {
            "total_reps": len(rows),
            "trade_reps": len(trades),
            "pass_reps": len(passes),
            "total_pnl_usd": round(sum(pnls), 2) if pnls else 0.0,
            "win_rate": round(sum(1 for p in pnls if p > 0) / len(pnls), 3) if pnls else None,
            "mean_ror_pct": round(sum(rors) / len(rors), 2) if rors else None,
            "mean_k": round(sum(ks) / len(ks), 3) if ks else None,
            "o1_k_pass_rate": round(o1_ok / len(trades), 3) if trades else None,
            "rolling_20": _roll(trades, 20),
            "rolling_50": _roll(trades, 50),
            "recent_reps": rows[:limit],
        }


__all__ = [
    "DEFAULT_CHAIN_DB",
    "DEFAULT_OHLCV_DB",
    "DEFAULT_OPTIONS_REPLAY_DB",
    "OptionsReplayGym",
    "VALID_VEHICLES",
]
