"""Stock and ETF Odds: how far and how fast, and what that means for shares, a credit spread or a position size.

Every probability comes from the registered model (`equity_model`, checked in
docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md). The paths have no drift, so nothing here says which way a stock
goes. Levels (stops, strikes) are turned into percentage distances from the live price; a stored adjusted close is
never compared with a strike. Pure: the caller supplies the history, the price, dates and filings.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import odds_model as core
from src.crypto_desk.odds import mood
from src.odds import equity_model as em
from src.odds.earnings import reaction_indices
from src.paths import repo_path

LEDGER_ID = "equity-odds-calibration"
LEDGER_PATH = "configs/research_ledger.json"
RESULT_DOC = "docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md"
ETFS = frozenset((
    "SPY", "QQQ", "IWM", "DIA", "MDY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "GLD", "SLV",
    "TLT", "IEF", "HYG", "LQD", "EFA", "EEM", "VNQ", "SMH", "XBI", "KRE", "XOP", "USO", "UNG", "XLRE", "XLC", "VOO",
    "IVV", "VTI", "SGOV", "BIL", "SHY", "AGG", "BND", "GDX", "ARKK", "EWJ", "EWZ", "FXI", "IYR", "XHB", "ITB", "IBB",
))
# The registered check's verdict per universe, filled from its one run (A: ETFs, B: single stocks)
VERDICTS: Dict[str, Optional[str]] = {"A": "PASS", "B": "FAIL"}
CHECKED_HORIZONS = (5, 21)
SHORT_HORIZONS = (1, 2, 3)            # checked on ETFs only, and failed: docs/RESULT_ODDS_SHORT_HORIZON_20261221.md
SHORT_RESULT_DOC = "docs/RESULT_ODDS_SHORT_HORIZON_20261221.md"
SHORT_FAILED = ("At 1 to 3 sessions these odds failed their check on 16 ETFs: the ranges held, but chances of reaching a "
                "level of about 45% and up came true 7 to 19 points less often than stated.")
NOISE_TOUCH = 0.20
BAD_WEEK_Q = 0.05
NOISY_STOP = 0.40


class EquityOddsError(ValueError):
    """The inputs cannot give odds."""


def _pct(x: float, d: int = 0) -> str:
    return f"{x * 100:.{d}f}%"


def _money(x: float) -> str:
    return f"${x:,.2f}" if x < 1000 else f"${x:,.0f}"


def _often(p: float) -> str:
    if p < 0.005:
        return "almost never (under 0.5%)"
    for n in (2, 3, 4, 5, 10, 20, 50, 100):
        if abs(p - 1.0 / n) <= 0.12 / n:
            return f"about 1 time in {n} ({_pct(p)})"
    return f"{_pct(p)} of the time"


def evidence(ticker: str, sessions: int, ledger: Optional[Mapping[str, Any]] = None,
             verdicts: Optional[Mapping[str, Optional[str]]] = None) -> Dict[str, Any]:
    """What the registered check says about these numbers: the ledger's status, then this universe's verdict."""
    led: Mapping[str, Any]
    if ledger is None:
        try:
            led = json.loads(Path(repo_path(LEDGER_PATH)).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            led = {}
    else:
        led = ledger
    status = next((s.get("status") for s in led.get("studies", []) if s.get("id") == LEDGER_ID), None)
    universe = "A" if ticker.upper() in ETFS else "B"
    kind = "ETFs" if universe == "A" else "single stocks"
    v = (verdicts or VERDICTS).get(universe)
    if status in ("VALIDATED", "LEAD") and v == "PASS":
        label = "checked"
        text = (f"These odds passed a registered check for {kind} on weekly and monthly windows "
                f"({'2016' if universe == 'A' else '2018'} to 2026): the ranges held the share of windows they "
                "claimed and the touch odds beat counting history, by a small margin.")
    elif status in ("VALIDATED", "LEAD", "CLOSED") and v == "FAIL":
        label = "failed"
        text = (f"These odds failed their registered check for {kind}: at one week the ranges were a little too narrow "
                "(they held 47%, 77% and 94% of weeks against 50%, 80% and 95%), so rare moves come a bit more often "
                "than shown. Treat them as rough. They still beat the 20-day volatility the Decision Hub used before, "
                "and passed at one month.") if universe == "B" else (
                f"These odds failed their registered check for {kind}. Treat them as rough.")
    else:
        label = "unchecked"
        text = "These odds have not been through their registered check yet. Treat them as rough."
    if sessions in SHORT_HORIZONS:
        note = SHORT_FAILED + ("" if universe == "A" else " Single stocks were not checked at 1 to 3 sessions.")
        return {"label": "failed" if universe == "A" else label, "ledger_status": status or "UNTESTED", "universe": universe,
                "text": note if universe == "A" else f"{text} {note}", "result_doc": SHORT_RESULT_DOC}
    if sessions not in CHECKED_HORIZONS and label == "checked":
        text += f" Only 5 and 21 sessions were checked; {sessions} sessions uses the same model, unchecked."
    return {"label": label, "ledger_status": status or "UNTESTED", "universe": universe, "text": text,
            "result_doc": RESULT_DOC}


def _q_move(paths: core.Paths, p: float, days: Optional[int] = None) -> float:
    end = paths.close[:, (days or paths.close.shape[1]) - 1]
    return float(math.exp(np.quantile(end, p)) - 1.0)


def _adverse(paths: core.Paths, sign: int, p: float) -> float:
    """The adverse distance touched with probability `p` over the horizon."""
    if sign == 1:
        return float(1.0 - math.exp(np.quantile(paths.low.min(axis=1), p)))
    return float(math.exp(np.quantile(paths.high.max(axis=1), 1.0 - p)) - 1.0)


def _touch(paths: core.Paths, frac_move: float, days: Optional[int] = None) -> float:
    """Chance of touching price x (1 + frac_move) within `days` sessions."""
    if frac_move <= -1.0:
        return 0.0
    return core.prob_touch(paths, math.log1p(frac_move), days)


def _finish_below(paths: core.Paths, frac_move: float, days: Optional[int] = None) -> float:
    end = paths.close[:, (days or paths.close.shape[1]) - 1]
    return float(np.mean(end < math.log1p(frac_move))) if frac_move > -1.0 else 0.0


def build_equity_odds(
    ticker: str, history: pd.DataFrame, *, price: float, asof: dt.date, horizon_days: int = 7,
    expiry: Optional[dt.date] = None, direction: Optional[str] = None, stop_px: Optional[float] = None,
    target_px: Optional[float] = None, spread: Optional[Mapping[str, Any]] = None,
    earnings_accepted: Sequence[str] = (), next_earnings: Optional[dt.date] = None,
    risk_budget_usd: Optional[float] = None, market: Optional[Mapping[str, Any]] = None,
    ledger: Optional[Mapping[str, Any]] = None, verdicts: Optional[Mapping[str, Optional[str]]] = None,
    n_paths: int = em.N_PATHS,
) -> Dict[str, Any]:
    """The stock-side Odds for one symbol. `spread`: {"kind": "bull_put"|"bear_call", "short": K, "long": K,
    "credit": per-share credit or None, "contracts": n}."""
    t = ticker.upper()
    if not (math.isfinite(price) and price > 0):
        raise EquityOddsError("No usable price.")
    end_date = expiry or (asof + dt.timedelta(days=int(horizon_days)))
    sessions = em.sessions_between(asof, end_date)
    h = len(sessions)
    if h < 1:
        raise EquityOddsError("The horizon has no trading session.")
    if h > 260:
        raise EquityOddsError("Horizons longer than about a year are not offered.")
    df = history.reset_index(drop=True)
    origin = len(df) - 1
    dates = df["date"].tolist()
    reacts = reaction_indices(dates, list(earnings_accepted)) if t not in ETFS else []
    fut: Optional[int] = None
    if next_earnings is not None and t not in ETFS:
        later = [i for i, s in enumerate(sessions) if s >= next_earnings]
        if later and next_earnings <= end_date:
            fut = later[0]
    seed = em.seed_for(t, asof.isoformat()) + h
    fc = em.forecast(df, origin, h, seed=seed, n_paths=n_paths, reaction_idx=reacts, future_reaction=fut)
    if fc is None:
        raise EquityOddsError(f"{t} needs {em.MIN_RETURNS} sessions of stored history.")
    paths = fc.paths
    week = paths
    if h != 5:
        wk = em.forecast(df, origin, 5, seed=seed + 1000, n_paths=n_paths, reaction_idx=reacts,
                         future_reaction=fut if (fut is not None and fut < 5) else None)
        week = wk.paths if wk is not None else paths
    hist_var = core.conditional_variance(fc.fit_returns, fc.fit)
    end = paths.close[:, -1]

    # Compact 45-session historical tape (rescaled to live/chain spot) + per-step GARCH fan cone for SVG visuals.
    tape_df = df.iloc[max(0, origin - 44): origin + 1]
    last_stored = float(df["close"].iloc[origin])
    scale = (price / last_stored) if last_stored > 0 else 1.0
    tape = [
        {"date": str(d), "close": round(float(c) * scale, 4)}
        for d, c in zip(tape_df["date"].tolist(), tape_df["close"].tolist())
        if math.isfinite(float(c)) and float(c) > 0
    ]
    step_idx = list(range(h)) if h <= 20 else sorted({int(round(k * (h - 1) / 19.0)) for k in range(20)})
    qs = (0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975)
    fan: List[Dict[str, Any]] = [{
        "date": asof.isoformat(), "step": 0,
        "p025": round(price, 4), "p10": round(price, 4), "p25": round(price, 4), "p50": round(price, 4),
        "p75": round(price, 4), "p90": round(price, 4), "p975": round(price, 4),
    }]
    for s_i in step_idx:
        qv = np.quantile(paths.close[:, s_i], qs)
        fan.append({
            "date": sessions[s_i].isoformat(),
            "step": s_i + 1,
            "p025": round(price * math.exp(float(qv[0])), 4),
            "p10": round(price * math.exp(float(qv[1])), 4),
            "p25": round(price * math.exp(float(qv[2])), 4),
            "p50": round(price * math.exp(float(qv[3])), 4),
            "p75": round(price * math.exp(float(qv[4])), 4),
            "p90": round(price * math.exp(float(qv[5])), 4),
            "p975": round(price * math.exp(float(qv[6])), 4),
        })

    out: Dict[str, Any] = {
        "ticker": t, "price": price, "asof": asof.isoformat(), "end_date": end_date.isoformat(), "sessions": h,
        "range": {k: (price * math.exp(lo), price * math.exp(hi)) for k, (lo, hi) in
                  (("50", core.band(paths, 0.5)), ("80", core.band(paths, 0.8)), ("95", core.band(paths, 0.95)))},
        "tape": tape,
        "fan": fan,
        "p_up": float(np.mean(end > 0)),
        "regime": {"vol_daily": fc.fit.daily_vol_next, "vol_daily_usual": fc.fit.daily_vol_long_run,
                   "calmer_than": float(np.mean(hist_var > fc.fit.s2_next)), "fit_fallback": fc.fit.fallback},
        "noise_stop": {"long": _adverse(paths, 1, NOISE_TOUCH), "short": _adverse(paths, -1, NOISE_TOUCH)},
        "bad_week": {"long": -_q_move(week, BAD_WEEK_Q), "short": _q_move(week, 1 - BAD_WEEK_Q)},
        "evidence": evidence(t, h, ledger, verdicts),
    }
    if risk_budget_usd and risk_budget_usd > 0:
        loss = out["bad_week"]["long"]
        out["sizing"] = {"budget_usd": float(risk_budget_usd), "bad_week_loss": loss,
                         "max_position_usd": float(risk_budget_usd) / loss if loss > 0 else None,
                         "shares": int(float(risk_budget_usd) / loss / price) if loss > 0 else None}
    if fut is not None and next_earnings is not None:
        pool = em.reaction_returns(df, origin, reacts)
        moves = np.abs(np.expm1(pool)) if len(pool) else np.array([])
        out["earnings"] = {
            "date": next_earnings.isoformat(), "session": fut + 1, "past_reactions": int(len(pool)),
            "jump_used": fc.jump_day is not None,
            "median_move": float(np.median(moves)) if len(moves) else None,
            "largest_move": float(np.max(moves)) if len(moves) else None,
            "share_over_5": float(np.mean(moves >= 0.05)) if len(moves) else None,
        }
    if direction is not None and stop_px is not None:
        sign = 1 if direction in ("bull", "long") else -1
        stop = (price - stop_px) / price if sign == 1 else (stop_px - price) / price
        if not (0.0 < stop < 1.0):
            raise EquityOddsError("The stop must be below the price for a long and above it for a short.")
        target: Optional[float] = None
        if target_px is not None:
            target = (target_px - price) / price if sign == 1 else (price - target_px) / price
            if not (0.0 < target < 10.0):
                raise EquityOddsError("The target must be on the profitable side of the price.")
        up_first = dn_first = None
        if target is not None:
            up, dn = (math.log1p(target), math.log1p(-stop)) if sign == 1 else (math.log1p(stop), math.log1p(-target))
            a, b, _ = core.first_touch(paths, up, dn, seed=seed + 7)
            up_first, dn_first = (a, b) if sign == 1 else (b, a)
        out["trade"] = {
            "direction": "long" if sign == 1 else "short", "stop_px": float(stop_px), "stop_dist": stop,
            "target_px": None if target_px is None else float(target_px), "target_dist": target,
            "p_stop_touched": _touch(paths, -stop if sign == 1 else stop),
            "p_finish_past_stop": (_finish_below(paths, -stop) if sign == 1 else 1.0 - _finish_below(paths, stop)),
            "p_target_first": up_first, "p_stop_first": dn_first,
            "fair_win_rate": stop / (stop + target) if target else None,
            "gap_past_stop": (0.5 * float(np.mean(np.abs(np.expm1(em.reaction_returns(df, origin, reacts))) >= stop))
                              if "earnings" in out and out["earnings"]["past_reactions"] else None),
        }
    if spread is not None:
        out["spread"] = _spread(paths, price, spread)
    out["market"] = dict(market) if market else None
    out["lines"] = plain_lines(out)
    return out


def _spread(paths: core.Paths, price: float, sp: Mapping[str, Any]) -> Dict[str, Any]:
    kind = str(sp.get("kind") or "").lower()
    ks, kl = float(sp["short"]), float(sp["long"])
    credit = sp.get("credit")
    credit = float(credit) if credit is not None else None
    n = int(sp.get("contracts") or 1)
    if kind == "bull_put":
        if not (kl < ks):
            raise EquityOddsError("A bull put spread buys the lower strike and sells the higher one.")
        be = ks - credit if credit is not None else None
        finish = lambda k: _finish_below(paths, k / price - 1.0)          # noqa: E731
        touch_short = _touch(paths, ks / price - 1.0) if ks < price else 1.0
    elif kind == "bear_call":
        if not (kl > ks):
            raise EquityOddsError("A bear call spread sells the lower strike and buys the higher one.")
        be = ks + credit if credit is not None else None
        finish = lambda k: 1.0 - _finish_below(paths, k / price - 1.0)    # noqa: E731
        touch_short = _touch(paths, ks / price - 1.0) if ks > price else 1.0
    else:
        raise EquityOddsError("Spread kind must be bull_put or bear_call.")
    width = abs(ks - kl)
    if credit is not None and not (0 < credit < width):
        raise EquityOddsError("The credit must be between zero and the strike width.")
    return {
        "kind": kind, "short": ks, "long": kl, "credit": credit, "contracts": n, "breakeven": be,
        "p_touch_short": touch_short, "p_finish_past_short": finish(ks), "p_max_loss": finish(kl),
        "p_loss": finish(be) if be is not None else None,
        "max_loss_usd": (width - credit) * 100 * n if credit is not None else width * 100 * n,
        "max_gain_usd": credit * 100 * n if credit is not None else None,
    }


def plain_lines(o: Mapping[str, Any]) -> List[str]:
    """What the numbers mean, in sentences, built only from the payload."""
    t, price, h = o["ticker"], float(o["price"]), int(o["sessions"])
    span = "over the next week" if h == 5 else f"by {o['end_date']}"
    lo, hi = o["range"]["80"]
    lines = [
        f"Direction: this model does not call it. It gives {t} a {_pct(o['p_up'])} chance of being higher {span}.",
        f"Range: in 4 cases out of 5, {t} ends {span}{'' if h == 5 else f' ({h} trading sessions)'} between "
        f"{_money(lo)} and {_money(hi)} ({_pct(lo / price - 1, 1)} to +{_pct(hi / price - 1, 1)}).",
    ]
    r = o["regime"]
    lines.append(f"Volatility: a typical day now moves about {_pct(r['vol_daily'], 1)} either way, against "
                 f"a long-run average of {_pct(r['vol_daily_usual'], 1)}; {mood(r['calmer_than'])}.")
    ns = o["noise_stop"]
    lines.append(f"Stops: a stop {_pct(ns['long'], 1)} below (long) or {_pct(ns['short'], 1)} above (short) gets hit by "
                 f"ordinary swings about 1 time in 5 {span}. Closer than that, you are mostly paying to be shaken out.")
    bw = o["bad_week"]
    sz = o.get("sizing")
    size_txt = ""
    if sz and sz.get("max_position_usd"):
        size_txt = (f" With your {_money(sz['budget_usd'])} risk budget, a position up to about "
                    f"{_money(sz['max_position_usd'])} ({sz['shares']} shares) loses no more than that in such a week.")
    lines.append(f"Bad week: 1 week in 20, {t} falls {_pct(bw['long'], 1)} or more.{size_txt}")
    e = o.get("earnings")
    if e:
        if e["past_reactions"]:
            lines.append(f"Earnings on {e['date']} fall inside this window. In its last {e['past_reactions']} reports {t} "
                         f"moved a median {_pct(e['median_move'], 1)} on the reaction day, at most {_pct(e['largest_move'], 1)}"
                         f", and 5% or more {_often(e['share_over_5'])}. A stop does not protect you overnight: it fills "
                         "at the opening price, which can be well past it.")
        else:
            lines.append(f"Earnings on {e['date']} fall inside this window, and there are too few past reports to size "
                         "the jump. Expect a bigger move than these odds show.")
    tr = o.get("trade")
    if tr:
        lines.append(f"Your stop at {_money(tr['stop_px'])} ({_pct(tr['stop_dist'], 1)} away) is touched {span} "
                     f"{_often(tr['p_stop_touched'])}." + (" That is inside normal noise." if tr["p_stop_touched"] >= NOISY_STOP else ""))
        if tr.get("gap_past_stop") is not None:
            lines.append(f"On earnings night alone, about {_pct(tr['gap_past_stop'])} of past reactions would have moved "
                         "past your stop distance against you.")
        if tr["p_target_first"] is not None:
            lines.append(f"Target {_money(tr['target_px'])} comes before the stop {_pct(tr['p_target_first'])} of the "
                         f"time and the stop first {_pct(tr['p_stop_first'])}. With no edge, about {_pct(tr['fair_win_rate'])} "
                         "is what the distances alone imply; after costs the average result is a small loss.")
    sp = o.get("spread")
    if sp:
        name = "bull put" if sp["kind"] == "bull_put" else "bear call"
        side = "below" if sp["kind"] == "bull_put" else "above"
        lines.append(f"Spread ({name} {sp['short']:g}/{sp['long']:g}): the short strike is touched {span} "
                     f"{_often(sp['p_touch_short'])}; it finishes {side} the short strike {_pct(sp['p_finish_past_short'])} "
                     f"of the time and at maximum loss {_pct(sp['p_max_loss'])}.")
        if sp["p_loss"] is not None:
            lines.append(f"Past the breakeven ({_money(sp['breakeven'])}) it loses money {_pct(sp['p_loss'])} of the time. "
                         f"Win {_money(sp['max_gain_usd'])} or lose up to {_money(sp['max_loss_usd'])}.")
    m = o.get("market")
    if m and m.get("p_stop") is not None and tr:
        same = m.get("expiry") == o["end_date"]
        lines.append(f"Options market: it prices a {_pct(float(m['p_stop']))} chance of finishing past your stop by "
                     f"{m.get('expiry') or 'its expiry'}" + (f"; this model says {_pct(tr['p_finish_past_stop'])} by the same "
                     "date. A lower number here is what option sellers are paid for; whether that survives costs and "
                     "fills is what the O1 test measures." if same else ". The dates differ from this window, so compare "
                     "with care."))
    lines.append(o["evidence"]["text"])
    return lines


__all__ = ["CHECKED_HORIZONS", "ETFS", "EquityOddsError", "VERDICTS", "build_equity_odds", "evidence", "mood", "plain_lines"]
