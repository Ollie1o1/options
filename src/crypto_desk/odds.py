"""Crypto Odds: how far and how fast a coin may move, and what that means for a trade.

Every number comes from the registered Odds model (`odds_model`, checked in
docs/RESULT_CRYPTO_ODDS_CALIBRATION_20261204.md). The model has no drift, so it never says which way a coin will go;
it says how likely a price level is to be touched, which decides whether a stop survives ordinary swings and whether a
leveraged position gets liquidated. The plain-language lines are built only from those numbers.

Pure: the caller supplies the daily history, the live price and the venue's terms.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import odds_model as om
from src.crypto_desk.pricing import HL_PERP_TIER0_TAKER, isolated_liquidation_price
from src.paths import repo_path

HORIZONS: Tuple[int, ...] = (1, 3, 7, 14, 30)
TESTED_DAYS = 7
LEVERAGE_LADDER: Tuple[float, ...] = (2.0, 3.0, 5.0, 10.0, 20.0)
LIQ_LIMIT = 0.05            # one week in twenty
NOISE_TOUCH = 0.20          # a stop hit one week in five by ordinary swings
NOISY_STOP = 0.40           # a stop at least this likely to be touched is "inside normal noise"
LEDGER_ID = "crypto-odds-calibration"
LEDGER_PATH = "configs/research_ledger.json"
CHECKED_COINS: Tuple[str, ...] = ("BTC", "ETH")
RESULT_DOC = "docs/RESULT_CRYPTO_ODDS_CALIBRATION_20261204.md"
# When the model said X, how often it happened (BTC and ETH pooled, 3,744 touch forecasts, 2020-2026)
RELIABILITY: Tuple[Tuple[str, float, float], ...] = (
    ("under 10%", 0.041, 0.058), ("10-20%", 0.146, 0.151), ("20-30%", 0.247, 0.227), ("30-40%", 0.352, 0.318),
    ("40-50%", 0.450, 0.435), ("50-60%", 0.548, 0.526), ("60-70%", 0.649, 0.600), ("70-80%", 0.731, 0.730),
)


class OddsError(ValueError):
    """The inputs cannot give odds (bad levels, too little history)."""


def _pct(x: float, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


def _money(x: float) -> str:
    if x >= 1000:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:,.2f}"
    return f"${x:.4g}"


def _often(p: float) -> str:
    """A probability in words people use: "about 1 time in 3 (33%)" or "37% of the time"."""
    if p < 0.005:
        return "almost never (under 0.5%)"
    for n in (2, 3, 4, 5, 10, 20, 50, 100):
        if abs(p - 1.0 / n) <= 0.12 / n:
            return f"about 1 time in {n} ({_pct(p)})"
    return f"{_pct(p)} of the time"


def mood(calmer_than: float) -> str:
    """How today's volatility ranks among the last four years, in words."""
    c = float(calmer_than)
    if c >= 0.99:
        return "calmer than any day in the last four years"
    if c >= 0.6:
        return f"calmer than {_pct(c)} of days in the last four years"
    if c <= 0.01:
        return "wilder than any day in the last four years"
    if c <= 0.4:
        return f"wilder than {_pct(1 - c)} of days in the last four years"
    return "about usual for the last four years"


def evidence(coin: str, horizon_days: int, ledger: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """What the calibration check says about these numbers, read from the research ledger each time."""
    led: Mapping[str, Any]
    if ledger is None:
        try:
            led = json.loads(Path(repo_path(LEDGER_PATH)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            led = {}
    else:
        led = ledger
    status = next((s.get("status") for s in led.get("studies", []) if s.get("id") == LEDGER_ID), None)
    if status == "VALIDATED" and coin in CHECKED_COINS:
        label = "checked"
        text = ("These odds passed a registered check on 312 weeks from 2020 to 2026: the weekly ranges held the share "
                "of weeks they claimed, and the touch odds beat counting how often the same thing happened in the last "
                "four years, by a small margin. Rare big moves happened a little more often than stated.")
    elif status == "VALIDATED":
        label = "descriptive"
        text = (f"{coin} was not part of the registered check (its history is short). In 118 weeks it looked similar, "
                "but treat these numbers as rough.")
    else:
        label = "unchecked"
        text = "These odds have not passed their registered check. Treat them as rough."
    if horizon_days != TESTED_DAYS:
        text += f" Only the {TESTED_DAYS}-day horizon was checked; {horizon_days} days uses the same model, unchecked."
    return {
        "label": label, "ledger_status": status or "UNTESTED", "text": text, "result_doc": RESULT_DOC,
        "reliability": [{"said": b, "avg_said": s, "happened": h} for b, s, h in RELIABILITY] if label == "checked" else [],
    }


def _side_sign(side: str) -> int:
    s = str(side).lower()
    if s not in ("long", "short"):
        raise OddsError("Side must be long or short.")
    return 1 if s == "long" else -1


def _liq_frac(price: float, side: str, leverage: float, max_leverage: int) -> Optional[float]:
    """Distance to the conservative liquidation price as a fraction of entry; None when it cannot be liquidated."""
    est = isolated_liquidation_price(price, side, leverage, max_leverage=max_leverage)
    if est.liq_px <= 0.0 or est.liq_dist_frac <= 0.0 or not math.isfinite(est.liq_dist_frac):
        return None
    return float(est.liq_dist_frac)


def _touch_at(paths: om.Paths, sign: int, dist: float) -> float:
    """Chance of a move of `dist` against a position of `sign` (1 long, -1 short) within the horizon."""
    level = math.log(1.0 - dist) if sign == 1 else math.log(1.0 + dist)
    if sign == 1 and dist >= 1.0:
        return 0.0
    return om.prob_touch(paths, level)


def _adverse_quantile(paths: om.Paths, sign: int, p: float) -> float:
    """The adverse move (fraction of entry) touched with probability `p`."""
    if sign == 1:
        return float(1.0 - math.exp(np.quantile(paths.low.min(axis=1), p)))
    return float(math.exp(np.quantile(paths.high.max(axis=1), 1.0 - p)) - 1.0)


def leverage_table(paths: om.Paths, price: float, side: str, max_leverage: int) -> Dict[str, Any]:
    """Liquidation chance at each rung, and the highest leverage that stays under `LIQ_LIMIT`."""
    sign = _side_sign(side)
    rows = []
    for lev in LEVERAGE_LADDER:
        if lev > max_leverage:
            continue
        d = _liq_frac(price, side, lev, max_leverage)
        rows.append({"leverage": lev, "liq_dist": d, "p_liq": 0.0 if d is None else _touch_at(paths, sign, d)})
    best: Optional[float] = None
    lev = 1.0
    while lev <= max_leverage + 1e-9:
        d = _liq_frac(price, side, lev, max_leverage)
        if d is None or _touch_at(paths, sign, d) <= LIQ_LIMIT:
            best = lev
        else:
            break
        lev += 0.5
    return {"side": "long" if sign == 1 else "short", "rows": rows, "max_safe_leverage": best, "limit": LIQ_LIMIT}


def trade_paths(paths: om.Paths, *, sign: int, stop: float, target: Optional[float], liq: Optional[float],
                seed: int) -> Dict[str, np.ndarray]:
    """Per path: the exit (target, stop, liquidation or time), its day and the price return on the position."""
    n, h = paths.close.shape
    never = h + 1
    adverse = paths.low if sign == 1 else -paths.high
    favour = paths.high if sign == 1 else -paths.low

    def first(hit: np.ndarray) -> np.ndarray:
        return np.where(hit.any(axis=1), hit.argmax(axis=1), never)

    def lvl(d: float, against: bool) -> float:
        return (math.log(1.0 - d) if sign == 1 else -math.log(1.0 + d)) if against else (
            math.log(1.0 + d) if sign == 1 else -math.log(1.0 - d))

    loss_is_liq = liq is not None and liq < stop
    loss_d = liq if (liq is not None and loss_is_liq) else stop
    d_loss = first(adverse <= lvl(loss_d, True))
    d_win = first(favour >= lvl(target, False)) if target is not None else np.full(n, never)
    flip = np.random.default_rng(seed).random(n) < 0.5
    win = (d_win < d_loss) | ((d_win == d_loss) & (d_win < never) & flip)
    lose = ~win & (d_loss < never)
    ret = sign * (np.exp(paths.close[:, -1]) - 1.0)
    if target is not None:
        ret = np.where(win, target, ret)
    loss_ret = -(1.0 if loss_is_liq else stop)
    ret = np.where(lose, loss_ret, ret)
    days = np.where(win, d_win + 1, np.where(lose, d_loss + 1, h)).astype(float)
    return {"ret": ret, "days": days, "win": win, "lose": lose, "loss_is_liq": np.full(n, loss_is_liq)}


def _band_px(paths: om.Paths, price: float) -> Dict[str, Tuple[float, float]]:
    out = {}
    for c in (0.5, 0.8, 0.95):
        lo, hi = om.band(paths, c)
        out[str(int(c * 100))] = (price * math.exp(lo), price * math.exp(hi))
    return out


def _regime(returns: np.ndarray, fit: om.GarchFit) -> Dict[str, Any]:
    """How wild this week is, against the last four years."""
    return {"vol_daily": fit.daily_vol_next, "vol_daily_usual": fit.daily_vol_long_run,
            "vol_annual": math.sqrt(fit.s2_next * 365.0), "vol_annual_usual": math.sqrt(fit.var_mean * 365.0),
            "calmer_than": float(np.mean(om.conditional_variance(returns, fit) > fit.s2_next)), "fit_fallback": fit.fallback}


def _returns_for(coin: str, daily: pd.DataFrame, now_ms: int) -> np.ndarray:
    returns = om.history_returns(daily, now_ms)
    if len(returns) < om.MIN_RETURNS:
        raise OddsError(f"{coin} needs {om.MIN_RETURNS} days of history; {len(returns)} are available.")
    return returns


def coin_regime(coin: str, daily: pd.DataFrame, *, now_ms: int) -> Dict[str, Any]:
    """The `regime` part of `build_odds` alone: price history is all it needs, no live price and no option chain."""
    returns = _returns_for(coin.upper(), daily, now_ms)
    return _regime(returns, om.fit_garch(returns))


def build_odds(
    coin: str, daily: pd.DataFrame, *, price: float, now_ms: int, horizon_days: int = TESTED_DAYS,
    side: Optional[str] = None, leverage: Optional[float] = None, stop_px: Optional[float] = None,
    target_px: Optional[float] = None, max_leverage: int = 20, funding_hourly: Optional[float] = None,
    fee_round_trip: float = 2.0 * HL_PERP_TIER0_TAKER, market: Optional[Mapping[str, Any]] = None,
    ledger: Optional[Mapping[str, Any]] = None, n_paths: int = om.N_PATHS,
) -> Dict[str, Any]:
    """The Odds screen for one coin: range, how wild the week is, stop and leverage odds, and the trade if given."""
    coin = coin.upper()
    if not (math.isfinite(price) and price > 0):
        raise OddsError("No usable price.")
    days = int(horizon_days)
    if days < 1 or days > max(HORIZONS):
        raise OddsError(f"Horizon must be 1 to {max(HORIZONS)} days.")
    returns = _returns_for(coin, daily, now_ms)
    fit = om.fit_garch(returns)
    seed = om.seed_for(coin, now_ms // om.DAY_MS * om.DAY_MS)
    paths = om.simulate(fit, days, n_paths=n_paths, seed=seed)

    regime = _regime(returns, fit)
    calmer_than = float(regime["calmer_than"])
    end = paths.close[:, -1]
    typical = float(np.std(np.exp(end) - 1.0))
    usual = math.sqrt(fit.var_mean * days)

    # Compact 45-day tape + daily GARCH fan cone for SVG probability cone rendering.
    import datetime as _dt
    asof_d = _dt.datetime.fromtimestamp(int(now_ms) / 1000.0, tz=_dt.timezone.utc).date()
    day_floor = (int(now_ms) // om.DAY_MS) * om.DAY_MS
    recent_df = daily[daily["open_time_ms"] < day_floor].sort_values("open_time_ms").tail(45)
    tape: List[Dict[str, Any]] = []
    if not recent_df.empty:
        last_cl = float(recent_df["close"].iloc[-1])
        sc = (price / last_cl) if last_cl > 0 else 1.0
        for ts, cl in zip(recent_df["open_time_ms"].tolist(), recent_df["close"].tolist()):
            if math.isfinite(float(cl)) and float(cl) > 0:
                d_s = _dt.datetime.fromtimestamp(int(ts) / 1000.0, tz=_dt.timezone.utc).date().isoformat()
                tape.append({"date": d_s, "close": round(float(cl) * sc, 4)})
    if not tape or tape[-1]["date"] != asof_d.isoformat():
        tape.append({"date": asof_d.isoformat(), "close": round(price, 4)})
    qs = (0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975)
    fan: List[Dict[str, Any]] = [{
        "date": asof_d.isoformat(), "step": 0,
        "p025": round(price, 4), "p10": round(price, 4), "p25": round(price, 4), "p50": round(price, 4),
        "p75": round(price, 4), "p90": round(price, 4), "p975": round(price, 4),
    }]
    step_idx = list(range(days)) if days <= 20 else sorted({int(round(k * (days - 1) / 19.0)) for k in range(20)})
    for d_i in step_idx:
        qv = np.quantile(paths.close[:, d_i], qs)
        fan.append({
            "date": (asof_d + _dt.timedelta(days=d_i + 1)).isoformat(),
            "step": d_i + 1,
            "p025": round(price * math.exp(float(qv[0])), 4),
            "p10": round(price * math.exp(float(qv[1])), 4),
            "p25": round(price * math.exp(float(qv[2])), 4),
            "p50": round(price * math.exp(float(qv[3])), 4),
            "p75": round(price * math.exp(float(qv[4])), 4),
            "p90": round(price * math.exp(float(qv[5])), 4),
            "p975": round(price * math.exp(float(qv[6])), 4),
        })

    out: Dict[str, Any] = {
        "coin": coin, "price": price, "asof_ms": int(now_ms), "horizon_days": days,
        "range": {"bands": _band_px(paths, price), "p_up": float(np.mean(end > 0.0)), "typical_move": typical,
                  "usual_move": usual},
        "tape": tape,
        "fan": fan,
        "regime": regime,
        "evidence": evidence(coin, days, ledger),
        "market": dict(market) if market else None,
    }
    sides = [side] if side else ["long", "short"]
    out["leverage"] = [leverage_table(paths, price, s, max_leverage) for s in sides]
    out["noise_stop"] = {s: _adverse_quantile(paths, _side_sign(s), NOISE_TOUCH) for s in sides}

    trade: Optional[Dict[str, Any]] = None
    if side is not None and stop_px is not None:
        sign = _side_sign(side)
        stop = (price - stop_px) / price if sign == 1 else (stop_px - price) / price
        if not (0.0 < stop < 1.0):
            raise OddsError("The stop must be below the price for a long and above it for a short.")
        target: Optional[float] = None
        if target_px is not None:
            target = (target_px - price) / price if sign == 1 else (price - target_px) / price
            if not (0.0 < target < (10.0 if sign == 1 else 1.0)):
                raise OddsError("The target must be above the price for a long and below it for a short.")
        lev = float(leverage) if leverage is not None else 1.0
        if not (1.0 <= lev <= max_leverage):
            raise OddsError(f"Leverage must be 1 to {max_leverage}.")
        liq = _liq_frac(price, side, lev, max_leverage) if lev > 1.0 else None
        tp = trade_paths(paths, sign=sign, stop=stop, target=target, liq=liq, seed=seed + 1)
        fund_day = (funding_hourly or 0.0) * 24.0 * sign            # positive is paid by this side
        cost = fee_round_trip + fund_day * tp["days"]
        net = (tp["ret"] - cost) * lev
        net = np.maximum(net, -1.0)                                   # an isolated position loses its margin at most
        # "No edge" means no expected price change, so the average result is minus the costs by definition. It is not
        # read from the paths: their zero drift in log price lifts the average price in a wild week (a convention the
        # calibration check did not test), which would show a long a profit it has no evidence for.
        trade = {
            "side": side, "leverage": lev, "stop_px": float(stop_px), "stop_dist": stop,
            "target_px": float(target_px) if target_px is not None else None, "target_dist": target,
            "liq_dist": liq, "liq_px": (price * (1 - liq) if sign == 1 else price * (1 + liq)) if liq else None,
            "liq_before_stop": bool(liq is not None and liq < stop),
            "p_stop_touched": _touch_at(paths, sign, stop),
            "p_target_touched": (om.prob_touch(paths, math.log(1 + target) if sign == 1 else math.log(1 - target))
                                 if target is not None else None),
            "p_liq": _touch_at(paths, sign, liq) if liq is not None else 0.0,
            "p_win_first": float(np.mean(tp["win"])), "p_loss_first": float(np.mean(tp["lose"])),
            "p_neither": float(1.0 - np.mean(tp["win"]) - np.mean(tp["lose"])),
            "fair_win_rate": (stop / (stop + target)) if target is not None else None,
            "cost_on_margin": float(np.mean(cost) * lev),
            "ev_on_margin": -float(np.mean(cost) * lev),
            "worst_5pct_on_margin": float(np.quantile(net, 0.05)),
        }
    out["trade"] = trade
    # The options market's 4-in-5 range width against the model's, as in the calibration check's DVOL comparison
    out["market_vs_model"] = None
    if market and market.get("sd_frac") and days == TESTED_DAYS:
        lo80, hi80 = om.band(paths, 0.8)
        model_sd = (hi80 - lo80) / (2.0 * 1.2815515655446004)
        out["market_vs_model"] = float(market["sd_frac"]) / model_sd if model_sd > 0 else None
    out["lines"] = plain_lines(out)
    return out


def plain_lines(o: Mapping[str, Any]) -> List[str]:
    """What the numbers mean, in sentences. Built only from the payload."""
    coin, price, days = o["coin"], float(o["price"]), int(o["horizon_days"])
    span = "this week" if days == 7 else f"over {days} day{'s' if days != 1 else ''}"
    lo, hi = o["range"]["bands"]["80"]
    lines = [
        f"Direction: nobody can call it, and this model does not try. It gives {coin} a "
        f"{_pct(o['range']['p_up'])} chance of finishing {span} higher. The Coin call shows the one tested trend lean "
        "(supported on 2014 to 2019 data only).",
        f"Range: in 4 cases out of 5, {coin} ends {span} between {_money(lo)} and {_money(hi)} "
        f"({_pct(lo / price - 1)} to +{_pct(hi / price - 1)}).",
    ]
    r = o["regime"]
    calm = float(r["calmer_than"])
    if calm >= 0.99:
        mood = "calmer than any day in the last four years"
    elif calm >= 0.6:
        mood = f"calmer than {_pct(calm)} of days in the last four years"
    elif calm <= 0.01:
        mood = "wilder than any day in the last four years"
    elif calm <= 0.4:
        mood = f"wilder than {_pct(1 - calm)} of days in the last four years"
    else:
        mood = "about usual for the last four years"
    lines.append(f"Volatility: a typical day right now moves about {_pct(r['vol_daily'], 1)} either way, against "
                 f"a long-run average of {_pct(r['vol_daily_usual'], 1)}; {mood}. "
                 + ("Big moves cluster, then fade: the model expects this to calm over the coming days if nothing new "
                    "happens." if r["vol_daily"] > r["vol_daily_usual"] else
                    "Quiet spells end: the model expects swings to drift back up toward that average."))
    t = o.get("trade")
    stops = o["noise_stop"]
    tables = {tbl["side"]: tbl for tbl in o["leverage"]}
    if len(stops) == 1:
        one = next(iter(stops))
        lines.append(f"Stops: for a {one}, a stop {_pct(float(stops[one]), 1)} away gets hit by ordinary swings about "
                     f"1 time in 5 {span}. Closer than that, you are mostly paying to be shaken out.")
    else:
        lines.append(f"Stops: a stop {_pct(float(stops['long']), 1)} below the price (long) or "
                     f"{_pct(float(stops['short']), 1)} above it (short) gets hit by ordinary swings about 1 time in 5 "
                     f"{span}. Closer than that, you are mostly paying to be shaken out.")
    safe = []
    for s_name, tbl in tables.items():
        best = tbl["max_safe_leverage"]
        amount = "no leverage at all" if best is None else f"{best:g}x"
        safe.append(f"{amount} for a {s_name}" if len(tables) > 1 else amount)
    lines.append(f"Leverage: up to {' or '.join(safe)} keeps the chance of liquidation {span} under 1 in 20.")
    if t:
        lines.append(f"Your stop at {_money(t['stop_px'])} ({_pct(t['stop_dist'], 1)} away) is touched {span} "
                     f"{_often(t['p_stop_touched'])}."
                     + (" That is inside normal noise." if t["p_stop_touched"] >= NOISY_STOP else ""))
        if t["liq_before_stop"]:
            lines.append(f"Warning: at {t['leverage']:g}x you are liquidated at {_money(t['liq_px'])}, before your stop. "
                         "Lower the leverage or move the stop closer.")
        elif t["leverage"] > 1:
            lines.append(f"At {t['leverage']:g}x, liquidation {span} has a {_pct(t['p_liq'], 1)} chance.")
        if t["target_px"] is not None:
            lines.append(f"Target {_money(t['target_px'])} is reached before the stop {_pct(t['p_win_first'])} of the time "
                         f"and the stop comes first {_pct(t['p_loss_first'])}. With no edge, about {_pct(t['fair_win_rate'])} "
                         "is what the distances alone imply, so this is a fair bet before costs, not a good one.")
        lines.append(f"Costs: fees and funding take about {_pct(t['cost_on_margin'], 1)} of your margin. With no edge "
                     "that is the average result: a loss. To make money you need to be right about direction more often "
                     "than the odds above, and no tested signal on this desk shows that yet.")
    m = o.get("market")
    ratio = o.get("market_vs_model")
    if m and ratio is not None:
        if ratio >= 1.25:
            word = (f"prices a bigger week than this model (about {ratio:.1f}x as wide, against about 1.1x in a typical "
                    "week of the check): it is more nervous than recent swings alone suggest")
        elif ratio >= 0.95:
            word = "prices about the same size of week as this model, or a little bigger, as it usually does"
        else:
            word = f"prices a quieter week than this model ({ratio:.1f}x as wide): unusual; options look cheap against recent swings"
        lines.append(f"Options market: {word}.")
        if t and m.get("p_touch_stop") is not None:
            lines.append(f"The options market puts your stop's chance of being touched at {_pct(float(m['p_touch_stop']))}, "
                         f"against {_pct(t['p_stop_touched'])} here.")
    lines.append(o["evidence"]["text"])
    return lines


def market_from_call_odds(odds: Any) -> Optional[Dict[str, Any]]:
    """The 7-day option-implied odds the coin call already computes, as plain fields."""
    if odds is None:
        return None
    return {"p_below": float(odds.p_below), "sd_frac": float(odds.sd_frac),
            "p_touch_stop": None if odds.p_touch_stop is None else float(odds.p_touch_stop)}


__all__ = [
    "HORIZONS", "LEVERAGE_LADDER", "LIQ_LIMIT", "NOISE_TOUCH", "OddsError", "TESTED_DAYS", "build_odds", "evidence",
    "leverage_table", "market_from_call_odds", "plain_lines", "trade_paths",
]
