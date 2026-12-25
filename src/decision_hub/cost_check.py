"""What an option trade needs to pay for itself over 1 to 3 sessions, and the same exposure in shares.

The trade is bought at the quoted ask and sold at the bid (a credit spread the other way round), with the quoted
implied volatility left unchanged. The answer is the share-price move at which that round trip breaks even, how often
the move-size odds say a move that large happens, and what trading costs against shares. It needs a real quote; without
one there is no answer. The 1 to 3 session odds failed their check (`docs/RESULT_ODDS_SHORT_HORIZON_20261221.md`), and
the block says so.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.decision_hub.scenarios import RISK_FREE_RATE, bs_option_price

SESSIONS = (1, 2, 3)
SHARE_RT_BPS = 6.0                 # the round trip the scenario matrix assumes for shares; no share quote is read
REACH_SHOWN_BELOW = 0.40           # the study's reach chances came true as stated only below about 40%
STALE_DAYS = 4
MOVE_LIMITS = (-0.30, 0.60)        # moves searched, in the trade's favour
Leg = Tuple[float, float]          # (+1 bought / -1 sold, strike)


def _legs(v: Mapping[str, Any]) -> List[Leg]:
    if v.get("strike") is not None:
        return [(1.0, float(v["strike"]))]
    return [(1.0, float(v["long_strike"])), (-1.0, float(v["short_strike"]))]


def _quoted(v: Mapping[str, Any]) -> bool:
    need = ("mid", "half_spread", "iv", "dte", "chain_spot", "opt_type")
    return bool(v.get("is_real_quote")) and all(v.get(k) is not None for k in need) and (
        v.get("strike") is not None or (v.get("long_strike") is not None and v.get("short_strike") is not None))


def pick_vehicle(vehicles: Sequence[Mapping[str, Any]], selected_id: str) -> Optional[Mapping[str, Any]]:
    """The selected option when it has a real quote; when shares are selected, a long option to compare them with."""
    chosen = next((v for v in vehicles if str(v.get("id")) == selected_id), None)
    if chosen is not None and chosen.get("opt_type"):
        return chosen if _quoted(chosen) else None
    return next((v for v in vehicles if v.get("vehicle_kind") == "long_option" and v.get("available") and _quoted(v)), None)


def break_even_move(v: Mapping[str, Any], *, sign: float, elapsed_days: int, commission: float) -> Tuple[Optional[float], float]:
    """(favourable move that pays for the round trip, dollars made on one contract if the price does not move).

    The move is None when no move up to 60% pays for it in that time, or when the option has expired by then."""
    spot, iv, dte = float(v["chain_spot"]), float(v["iv"]), float(v["dte"])
    legs, kind = _legs(v), str(v["opt_type"])
    mid = -float(v["mid"]) if v.get("is_credit") else float(v["mid"])
    fees = 2.0 * len(legs) * commission / 100.0
    cost = 2.0 * float(v["half_spread"]) + fees

    def model(s: float, days: float) -> float:
        return sum(q * bs_option_price(kind, s, k, max(0.0, days) / 365.0, RISK_FREE_RATE, iv) for q, k in legs)

    gap, left = mid - model(spot, dte), dte - elapsed_days
    keep = gap * (left / dte) if dte > 0 else 0.0       # the quote's distance from the model fades by expiry

    def net(move: float) -> float:
        return model(spot * (1.0 + sign * move), left) + keep - mid - cost

    flat = net(0.0) * 100.0
    lo, hi = MOVE_LIMITS
    if left <= 0 or net(hi) < 0.0:
        return None, flat
    if net(lo) >= 0.0:
        return lo, flat
    for _ in range(60):
        m = 0.5 * (lo + hi)
        lo, hi = (lo, m) if net(m) >= 0.0 else (m, hi)
    return hi, flat


def hold_break_even(v: Mapping[str, Any], *, direction: str, today: dt.date, exit_day: dt.date, sessions: int,
                    commission: float) -> Optional[Dict[str, Any]]:
    """The same break-even on the planned exit day; None without a real quote. Time runs from the day of the quote."""
    if not _quoted(v):
        return None
    try:
        start = min(today, dt.date.fromisoformat(str(v.get("quote_as_of") or "")[:10]))
    except ValueError:
        start = today
    sign = 1.0 if direction == "bull" else -1.0
    move, flat = break_even_move(v, sign=sign, elapsed_days=max(1, (exit_day - start).days), commission=commission)
    return {"sessions": sessions, "date": exit_day.isoformat(), "move_frac": None if move is None else sign * move,
            "flat_usd": round(flat * float(v.get("contracts") or 1), 2)}


def _delta_shares(v: Mapping[str, Any]) -> float:
    """Shares that gain or lose as much as one contract on a small move."""
    s, iv, t = float(v["chain_spot"]), float(v["iv"]), float(v["dte"]) / 365.0
    up, dn = (sum(q * bs_option_price(str(v["opt_type"]), x, k, t, RISK_FREE_RATE, iv) for q, k in _legs(v))
              for x in (s * 1.001, s * 0.999))
    return abs(up - dn) / (0.002 * s) * 100.0


def delta_notional_usd(v: Mapping[str, Any]) -> Optional[float]:
    """Dollars of the share or coin that move as much as this option trade does on a small move; None when unknown."""
    if v.get("delta_notional_usd") is not None:
        return float(v["delta_notional_usd"]) or None
    try:
        return _delta_shares(v) * float(v["contracts"]) * float(v["chain_spot"]) or None
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None


def _odds(ticker: str, ohlcv_db: Optional[str]) -> Tuple[Any, Optional[str], Optional[str]]:
    """(simulated paths, date of the last close, why there are none)."""
    from src.odds import equity_model as em
    from src.odds.equity_odds import ETFS
    from src.odds.earnings import reaction_indices
    from src.odds.service import earnings_history, next_earnings
    from src.paths import repo_path

    hist = em.load_history(ticker, ohlcv_db or repo_path(em.DEFAULT_DB))
    if hist.empty:
        return None, None, f"No stored price history for {ticker}."
    dates = hist["date"].tolist()
    asof = dt.date.fromisoformat(str(dates[-1])[:10])
    react: List[int] = []
    if ticker not in ETFS:
        soon = next_earnings(ticker, asof)
        ahead = em.sessions_between(asof, asof + dt.timedelta(days=14))[:max(SESSIONS)]
        if soon is not None and ahead and soon <= ahead[-1]:
            return None, asof.isoformat(), (f"{ticker} reports on {soon.isoformat()}. Option prices will reset then, so no "
                                           "chance is shown.")
        react = list(reaction_indices(dates, list(earnings_history(ticker)[0])))
    fc = em.forecast(hist, len(dates) - 1, max(SESSIONS), seed=em.seed_for(ticker, asof.isoformat()), reaction_idx=react)
    if fc is None:
        return None, asof.isoformat(), f"{ticker} needs {em.MIN_RETURNS} sessions of stored history."
    return fc.paths, asof.isoformat(), None


def chances(paths: Any, move: float, sessions: int, sign: float) -> Tuple[Optional[float], float]:
    """(chance the move is reached at some point, chance the price closes past it). No first chance for a move of 0 or less."""
    level = math.log1p(sign * move)
    end = paths.close[:, sessions - 1]
    closes = float(np.mean(end >= level) if sign > 0 else np.mean(end <= level))
    if move <= 0.0:
        return None, closes
    far = paths.high[:, :sessions].max(axis=1) if sign > 0 else paths.low[:, :sessions].min(axis=1)
    return float(np.mean(far >= level) if sign > 0 else np.mean(far <= level)), closes


def build_cost_check(
    ticker: str, *, direction: str, vehicles: Sequence[Mapping[str, Any]], selected_id: str, commission: float,
    ohlcv_db: Optional[str] = None, today: Optional[dt.date] = None,
    odds: Optional[Callable[[str, Optional[str]], Tuple[Any, Optional[str], Optional[str]]]] = None,
) -> Dict[str, Any]:
    """The cost check block for Evaluate; {"available": False, "reason": ...} when there is no real quote to work from."""
    try:
        v = pick_vehicle(vehicles, selected_id)
        if v is None:
            return {"available": False, "reason": "No real option quote for this trade, so its cost cannot be checked."}
        t, sign = ticker.upper(), 1.0 if direction == "bull" else -1.0
        quoted = str(v.get("quote_as_of") or "")[:10]
        try:
            start = dt.date.fromisoformat(quoted)
        except ValueError:
            return {"available": False, "reason": "The option quote has no date, so its cost cannot be checked."}
        from src.odds.equity_model import sessions_between
        from src.odds.equity_odds import evidence

        paths, hist_day, problem = (odds or _odds)(t, ohlcv_db)
        ahead = sessions_between(start, start + dt.timedelta(days=14))
        spot, rows = float(v["chain_spot"]), []
        for h in SESSIONS:
            day = ahead[h - 1]
            move, flat = break_even_move(v, sign=sign, elapsed_days=(day - start).days, commission=commission)
            row: Dict[str, Any] = {"sessions": h, "date": day.isoformat(), "move_frac": None, "price": None,
                                   "p_reach": None, "p_close": None, "reach_untrusted": False, "flat_usd": round(flat, 2)}
            if move is not None:
                row.update(move_frac=sign * move, price=spot * (1.0 + sign * move))
                if paths is not None:
                    reach, row["p_close"] = chances(paths, move, h, sign)
                    row["reach_untrusted"] = reach is not None and reach >= REACH_SHOWN_BELOW
                    row["p_reach"] = None if row["reach_untrusted"] else reach
            rows.append(row)
        n_legs = len(_legs(v))
        trade_cost = 2.0 * float(v["half_spread"]) * 100.0 + 2.0 * n_legs * commission
        shares = _delta_shares(v)
        at_risk = float(v.get("one_contract_cost_usd") or 0.0)
        ev = evidence(t, SESSIONS[-1])
        return {
            "available": True, "ticker": t, "direction": direction, "vehicle_id": v.get("id"), "vehicle": v.get("name"),
            "is_comparison": str(v.get("id")) != selected_id, "quote_as_of": v.get("quote_as_of"),
            "quote_old": ((today or dt.date.today()) - start).days > STALE_DAYS, "prices_as_of": hist_day,
            "trade_cost_usd": round(trade_cost, 2),
            "trade_cost_pct": round(trade_cost / at_risk * 100.0, 1) if at_risk > 0 else None,
            "at_risk_usd": round(at_risk, 2), "rows": rows, "odds_problem": problem,
            "shares": {"count": round(shares, 1), "capital_usd": round(shares * spot, 2),
                       "trade_cost_usd": round(shares * spot * SHARE_RT_BPS / 1e4, 2), "move_frac": sign * SHARE_RT_BPS / 1e4,
                       "p_close": chances(paths, SHARE_RT_BPS / 1e4, SESSIONS[-1], sign)[1] if paths is not None else None},
            "evidence": {"label": ev["label"], "text": ev["text"], "doc": ev["result_doc"]},
        }
    except Exception as exc:          # noqa: BLE001 - an added view; Evaluate still answers without it
        return {"available": False, "reason": str(exc) or type(exc).__name__}


__all__ = ["SESSIONS", "SHARE_RT_BPS", "break_even_move", "build_cost_check", "chances", "delta_notional_usd", "hold_break_even",
           "pick_vehicle"]
