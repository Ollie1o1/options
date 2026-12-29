"""Decision context stamped onto each pick — display only, never scoring.

Adds to the per-pick detail the things a careful trader looks up by hand:

- **History**: base rates from *your own* closed paper trades that match this
  setup (same strategy, similar DTE and |delta|) — an honest, self-calibrated
  complement to model PoP.
- **Events**: verified FOMC/CPI/NFP dates that fall inside the holding window.
- **Cohort**: whether this pick is gate-eligible (Long Call ≥ cohort DTE floor).
- **Book**: open positions you already hold on the same ticker.
- **Flow**: yesterday's OI delta for the ticker from the chain archive.
- **Insider**: 90d Form 4 read from a daily on-disk cache (filled lazily, one
  EDGAR fetch per ticker per day; failure-safe).

Every reader is failure-safe and cached per process so the per-pick cost is
one dict lookup. Nothing here touches quality_score or any weights.
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional

PAPER_DB = "paper_trades.db"
INSIDER_CACHE = os.path.join("data", "insider_cache.json")

_closed_trades_cache: Optional[List[Dict[str, Any]]] = None
_open_book_cache: Optional[Dict[str, List[str]]] = None


# ── History: setup analogs from your own closed trades ──────────────────────

def strategy_for_row(row: Dict[str, Any], mode: str = "") -> str:
    """The strategy whose history is relevant, preserving short-premium sides."""
    raw = str(row.get("strategy_name", "")).replace("_", " ").strip().title()
    known = {"Long Call", "Long Put", "Short Call", "Short Put", "Bull Put", "Bear Call",
             "Bull Call", "Bear Put", "Iron Condor"}
    if raw in known:
        return raw
    opt = str(row.get("type", "")).lower()
    if opt not in ("call", "put"):
        return "Unknown"
    from .trade_analysis import strategy_label_for_mode
    return strategy_label_for_mode(mode, opt)


def _load_closed_trades(db_path: str = PAPER_DB) -> List[Dict[str, Any]]:
    global _closed_trades_cache
    if _closed_trades_cache is not None:
        return _closed_trades_cache
    rows: List[Dict[str, Any]] = []
    try:
        with sqlite3.connect(db_path) as conn:
            for (strategy, date, expiration, entry_delta, pnl_pct) in conn.execute(
                    "SELECT strategy_name, date, expiration, entry_delta, pnl_pct "
                    "FROM trades WHERE status='CLOSED' AND pnl_pct IS NOT NULL"):
                try:
                    dte = (datetime.strptime(str(expiration)[:10], "%Y-%m-%d")
                           - datetime.strptime(str(date)[:10], "%Y-%m-%d")).days
                except (TypeError, ValueError):
                    continue
                rows.append({"strategy": strategy, "dte": dte,
                             "delta": entry_delta, "pnl_pct": float(pnl_pct)})
    except sqlite3.Error:
        pass
    _closed_trades_cache = rows
    return rows


def analog_stats(strategy: str, dte: int, delta: Optional[float],
                 db_path: str = PAPER_DB,
                 dte_band: int = 10, delta_band: float = 0.10,
                 min_n: int = 5) -> Optional[Dict[str, Any]]:
    """Win rate / avg P&L of your closed trades matching this setup.
    Tries (strategy + DTE±band + |delta|±band); widens to (strategy + DTE±band)
    if too few; returns None when even that has < min_n trades."""
    trades = [t for t in _load_closed_trades(db_path)
              if t["strategy"] == strategy and abs(t["dte"] - dte) <= dte_band]
    matched = trades
    widened = True
    if delta is not None:
        tight = [t for t in trades if t["delta"] is not None
                 and abs(abs(float(t["delta"])) - abs(float(delta))) <= delta_band]
        if len(tight) >= min_n:
            matched, widened = tight, False
    if len(matched) < min_n:
        return None
    pnls = [t["pnl_pct"] for t in matched]
    wins = sum(1 for p in pnls if p > 0)
    return {
        "n": len(matched),
        "win_rate": wins / len(matched),
        "avg_pnl_pct": sum(pnls) / len(pnls),
        "widened": widened,
    }


# ── Events inside the holding window ─────────────────────────────────────────

def events_in_window(expiration: str, today: Optional[str] = None) -> List[Dict[str, str]]:
    """Verified macro events (FOMC/CPI/NFP) dated inside [today, expiration]."""
    from src.macro_analyzer import _load_events_from_config
    today = today or datetime.now().strftime("%Y-%m-%d")
    exp = str(expiration)[:10]
    try:
        return sorted((e for e in _load_events_from_config({})
                       if today <= e["date"] <= exp), key=lambda e: e["date"])
    except Exception:
        return []


# ── Cohort eligibility ───────────────────────────────────────────────────────

def cohort_eligible(strategy: str, dte: int, min_dte: int = 30) -> bool:
    return strategy == "Long Call" and dte >= min_dte


# ── Open-book overlap ────────────────────────────────────────────────────────

def open_book(ticker: str, db_path: str = PAPER_DB) -> List[str]:
    """Strategy names of OPEN paper positions on this ticker."""
    global _open_book_cache
    if _open_book_cache is None:
        book: Dict[str, List[str]] = {}
        try:
            with sqlite3.connect(db_path) as conn:
                for t, s in conn.execute(
                        "SELECT ticker, strategy_name FROM trades WHERE status='OPEN'"):
                    book.setdefault(str(t).upper(), []).append(s)
        except sqlite3.Error:
            pass
        _open_book_cache = book
    return _open_book_cache.get((ticker or "").upper(), [])


# ── Flow: yesterday's OI delta from the chain archive ────────────────────────

def flow_summary(symbol: str) -> Optional[Dict[str, Any]]:
    try:
        from src import uoa
        from src.chain_archive import DEFAULT_DB
        with sqlite3.connect(DEFAULT_DB) as conn:
            days = [r[0] for r in conn.execute(
                "SELECT DISTINCT snap_date FROM chain_snapshots WHERE symbol=? "
                "ORDER BY snap_date", ((symbol or "").upper(),))]
            if len(days) < 2:
                return None
            deltas = uoa.oi_deltas(conn, (symbol or "").upper(), days[-1])
        if not deltas:
            return None
        flow = uoa.symbol_flow(deltas)
        return {"date": days[-1], "call_oi_added": flow["call_oi_added"],
                "put_oi_added": flow["put_oi_added"],
                "net_call_share": flow["net_call_share"],
                "n_unusual": len(flow["unusual"])}
    except Exception:
        return None


# ── Insider: daily-cached Form 4 read ────────────────────────────────────────

def insider_summary(ticker: str, cache_path: str = INSIDER_CACHE,
                    fetch: bool = True) -> Optional[Dict[str, Any]]:
    """Cluster-score summary, checked in `insider_store.db` first, then daily JSON cache.
    One EDGAR round-trip per ticker per day at most; None on any failure."""
    ticker = (ticker or "").upper()
    today = datetime.now().strftime("%Y-%m-%d")
    if cache_path == INSIDER_CACHE:
        try:
            from src.insider.store import load_ticker_insider

            stored = load_ticker_insider(ticker, max_age_days=7)
            if stored is not None:
                return stored
        except Exception:
            pass
    cache: Dict[str, Any] = {}
    try:
        with open(cache_path) as f:
            cache = json.load(f)
    except (OSError, ValueError):
        pass
    hit = cache.get(ticker)
    if hit and hit.get("as_of") == today:
        return hit.get("summary")
    if not fetch:
        return None
    try:
        from src.insider import edgar
        from src.insider.parse import parse_form4
        from src.insider.signal import cluster_score
        cik = edgar.cik_for(ticker)
        summary = None
        txs: List[Dict[str, Any]] = []
        if cik:
            for filing in edgar.recent_form4(cik, max_filings=10, since_days=120):
                xml = edgar.fetch_form4_xml(cik, filing["accession"], filing["document"])
                if xml:
                    parsed = parse_form4(xml, filed_date=str(filing.get("filed") or ""))
                    for idx, p in enumerate(parsed):
                        p["accession"] = str(filing.get("accession") or "")
                        p["tx_idx"] = idx
                        txs.append(p)
            summary = cluster_score(txs)
            if cache_path == INSIDER_CACHE:
                try:
                    from src.insider.store import save_ticker_form4

                    save_ticker_form4(ticker, txs, summary, as_of=today, cik=cik, filings_checked=10)
                except Exception:
                    pass
        cache[ticker] = {"as_of": today, "summary": summary}
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "w") as f:
            json.dump(cache, f)
        return summary
    except Exception:
        return None


# ── Renderer ─────────────────────────────────────────────────────────────────

def cost_line(row: Dict[str, Any],
              win_rates: Optional[Dict[str, float]] = None) -> str:
    """What this pick costs to trade, and the win rate it has to beat.

    The scan path prices every candidate at the bid/ask mid and displays no
    friction, which is how a crossing cost worth 27% of the credit stayed
    invisible across 907 logged trades. Measured per structure: one crossing is
    0.7-1.7% of a single leg's premium and 33% of a two-leg spread's credit.

    Display only — nothing here touches scoring. Returns "" rather than a guess
    when the pick has no two-sided quote, and never raises."""
    try:
        from . import candidate_verdict as _cv
        strategy = row.get("strategy_name")
        wr = (win_rates or {}).get(strategy) if strategy else None
        v = _cv.verdict_for(row, historical_win_rate=wr)
        if not v.priced or v.round_trip_pct is None:
            return ""

        parts = [f"Cost: {v.round_trip_pct:.0%} of reward round-trip"]
        if v.breakeven is not None:
            parts.append(f"breakeven {v.breakeven:.0%}")
            if wr is not None:
                parts.append(f"your history {wr:.0%}")
        line = " · ".join(parts)
        if not v.passed:
            line += f"  [REFUSED: {v.reason}]"
        return line
    except Exception:
        return ""


def context_lines(row: Dict[str, Any], today: Optional[str] = None,
                  db_path: str = PAPER_DB,
                  with_insider: bool = True, mode: str = "") -> List[str]:
    """Up to three plain-text lines for the per-pick detail. Never raises."""
    out: List[str] = []
    try:
        strategy = strategy_for_row(row, mode)
        dte = int(float(row.get("T_years") or 0) * 365)
        delta = row.get("delta")
        delta = float(delta) if delta is not None else None
        symbol = str(row.get("symbol") or "")
        expiration = str(row.get("expiration") or "")[:10]

        # History
        a = analog_stats(strategy, dte, delta, db_path=db_path)
        if a:
            scope = f"{strategy}, DTE±10" + ("" if a["widened"] else ", |Δ|±0.10")
            out.append(f"History:   your book, similar setups ({scope}): "
                       f"n={a['n']} | win {a['win_rate']:.0%} | "
                       f"avg {a['avg_pnl_pct']:+.1%}")
        else:
            out.append(f"History:   no comparable closed trades yet "
                       f"({strategy}, ~{dte} DTE)")

        # Events + cohort + book + flow + insider on one signals line
        sig: List[str] = []
        evs = events_in_window(expiration, today=today) if expiration else []
        if evs:
            sig.append("⚠ " + ", ".join(f"{e['name']} {e['date'][5:]}" for e in evs[:3])
                       + " inside window")
        if cohort_eligible(strategy, dte):
            sig.append(f"COHORT ✓ ({dte} DTE)")
        held = open_book(symbol, db_path=db_path)
        if held:
            kinds = {}
            for s in held:
                kinds[s] = kinds.get(s, 0) + 1
            sig.append("Book: already holding "
                       + ", ".join(f"{v}× {k}" for k, v in kinds.items()))
        f = flow_summary(symbol)
        if f:
            sig.append(f"Flow Δ({f['date'][5:]}): calls +{f['call_oi_added']:,.0f} / "
                       f"puts +{f['put_oi_added']:,.0f} OI"
                       + (f", {f['n_unusual']} unusual" if f["n_unusual"] else ""))
        ins = insider_summary(symbol, fetch=with_insider) if symbol else None
        if ins and ins.get("label") not in (None, "NONE"):
            role_tag = " CEO/CFO" if ins.get("has_c_suite") else ""
            stake_tag = (
                f", +{float(ins['median_stake_increase_pct']):.0f}% stake"
                if ins.get("median_stake_increase_pct") is not None else ""
            )
            bearish_strat = strategy in ("Long Put", "Bear Call")
            conflict = " ⚠ opposes bearish bet" if bearish_strat and ins.get("label") == "CLUSTER BUY" else ""
            sig.append(f"Insider: {ins['label']}{role_tag} (${ins['buy_value']:,.0f}, 90d{stake_tag}){conflict}")
        # Zero-network SEC EDGAR structural landmine warning (424B5 dilution, 8-K 4.02/4.01/5.02, merger cap)
        if symbol:
            try:
                from src.alpha.edgar_events import load_ticker_edgar_landmines

                lms = load_ticker_edgar_landmines(symbol, max_age_days=45)
                if lms:
                    top_lm = lms[0]
                    sig.append(f"⚠ EDGAR {top_lm.event_type} ({top_lm.filed_date})")
            except Exception:
                pass
            try:
                from src.alpha.options_for_shares import scan_option_signals_for_shares

                osigs = scan_option_signals_for_shares(symbols=(symbol,))
                if osigs:
                    osig = osigs[0]
                    if osig.htb_flag and osig.implied_borrow_pct is not None:
                        sig.append(f"⚠ HTB ~{osig.implied_borrow_pct:.1f}%/yr")
                    if osig.skew_velocity_label != "NONE":
                        sig.append(f"Skew Δ: {osig.skew_velocity_label}")
            except Exception:
                pass
            try:
                from src.alpha.inst_13f import scan_13f_signals

                i_sigs = scan_13f_signals(symbols=(symbol,), limit=1)
                if i_sigs and i_sigs[0].signal_label == "CROWDED_HF_RISK":
                    sig.append(f"⚠ 13F HF crowded ({i_sigs[0].crowding_count} funds)")
            except Exception:
                pass
            try:
                from src.alpha.gov_contracts import load_ticker_gov_contracts

                gc = load_ticker_gov_contracts(symbol, max_age_days=30)
                if gc:
                    tot_m = sum(a.award_amount_usd for a in gc) / 1e6
                    sig.append(f"Fed award: ${tot_m:,.0f}M ({gc[0].action_date[5:]})")
            except Exception:
                pass
        if sig:
            out.append("Signals:   " + "  |  ".join(sig))

        # Dolt verdict: per-segment LONG/SHORT/STAND-DOWN from the real-marks
        # recommender (display-only; only shown for symbols in a known segment).
        try:
            from src.dolt_verdict import verdict_line
            vl = verdict_line(symbol)
            if vl:
                out.append(vl)
        except Exception:
            pass

        # Quant read: net-of-cost EV + cheap/rich vs surface + VRP regime.
        ql = quant_read_line(row)
        if ql:
            out.append(ql)

        # Leverage read: risk-matched option-vs-leverage vehicle selector
        # (display-only; single-leg directional picks only).
        try:
            from src.leverage_selector import leverage_vehicle_line
            ll = leverage_vehicle_line(row)
            if ll:
                out.append(ll)
        except Exception:
            pass

        # Lottery lens: reuse the lottery engine's play/edge/crush read on ANY pick,
        # so the crash/bounce/catalyst + IV-crush insight travels to normal picks too.
        try:
            lens = lottery_lens_line(row)
            if lens:
                out.append(lens)
        except Exception:
            pass
    except Exception:
        pass
    return out


def lottery_lens_line(row: Dict[str, Any]) -> Optional[str]:
    """A one-line lottery-engine read for any pick (display-only). Stays silent on
    ordinary contracts — it only speaks when there's something actionable: a crush
    trap (rich IV into an event), a cheap-IV edge setup, or a rich-IV warning on a
    recognisable play. Never raises."""
    try:
        from src.lottery.metrics import contract_read
        from src.lottery.plays import classify_play, LONGSHOT
        play = classify_play(row)
        read = contract_read(row, play_type=play)
        crush = read.get("crush_trap")
        if crush:
            return f"Lottery lens: ⚠ CRUSH TRAP — {crush}; a long here overpays for the event."
        hp = read.get("hit_prob")
        hp_str = f"; hit≥3x ~{hp*100:.0f}%" if isinstance(hp, (int, float)) else ""
        if read.get("edge") and play != LONGSHOT:
            return f"Lottery lens: ✦ {play} setup on cheap IV — long-gamma favorable{hp_str}."
        if play != LONGSHOT and read.get("iv_state") == "rich":
            return f"Lottery lens: {play} setup but IV rich — favors selling premium / defined-risk over a long."
        return None
    except Exception:
        return None


def quant_read_line(row: Dict[str, Any]) -> Optional[str]:
    """A one-line, decision-time 'quant read' for a pick (display-only): does the
    edge survive REAL round-trip costs, is it cheap/rich vs the fitted vol surface,
    and what does the vol-risk-premium regime favor. Synthesizes the session's
    findings (cost is the wall; relative value + VRP are the real levers) at the
    point of decision. Never raises; returns None if EV isn't available."""
    try:
        net = row.get("ev_per_contract")
        if net is None or (isinstance(net, float) and math.isnan(net)):
            return None
        gross = row.get("ev_gross_per_contract")
        cost = row.get("ev_cost_per_contract")
        bits: List[str] = []
        # Honest banding: net<=0 negative; 0<net<cost means costs ate most of the
        # edge (marginal); net>=cost means the surviving edge beats the toll paid.
        _cost = cost if (cost is not None and not (isinstance(cost, float) and math.isnan(cost))) else 0.0
        if net <= 0:
            verdict = "NEGATIVE EV after cost — pass or restructure"
        elif net < _cost:
            verdict = "MARGINAL EV — costs eat most of the edge"
        else:
            verdict = "POSITIVE EV after cost"
        head = f"net EV {net:+,.0f}/contract"
        if gross is not None and cost is not None and not (isinstance(gross, float) and math.isnan(gross)):
            head += f" (gross {gross:+,.0f} − cost {cost:,.0f})"
        bits.append(f"{verdict}: {head}")
        # cheap/rich vs the SVI surface (negative residual = cheap)
        resid = row.get("iv_surface_residual")
        try:
            resid = float(resid)
            if resid <= -0.01:
                bits.append("CHEAP vs surface")
            elif resid >= 0.01:
                bits.append("RICH vs surface")
        except (TypeError, ValueError):
            pass
        # VRP regime stance
        vrp = row.get("vrp_regime")
        if vrp and str(vrp).upper() not in ("UNKNOWN", "NONE", ""):
            bits.append(f"VRP: {vrp}")
        return "Quant read: " + "  |  ".join(bits)
    except Exception:
        return None


# ── Exit-aware read: what YOUR exit rules do to this pick ────────────────────

_exit_stats_cache: Dict[str, Optional[Dict[str, Any]]] = {}
_exit_config_cache: Optional[Dict[str, Any]] = None


def _exit_config() -> Dict[str, Any]:
    """config.json, loaded once — the same exit_rules enforcement reads."""
    global _exit_config_cache
    if _exit_config_cache is None:
        try:
            with open("config.json") as f:
                _exit_config_cache = json.load(f)
        except Exception:
            _exit_config_cache = {}
    return _exit_config_cache


def exit_stats(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Monte-Carlo exit read for one pick, cached per contract. Never raises."""
    key = "|".join(str(row.get(k)) for k in
                   ("symbol", "strike", "expiration", "type", "strategy_name"))
    if key in _exit_stats_cache:
        return _exit_stats_cache[key]
    try:
        from src.exit_model import simulate_for_row
        cfg = _exit_config()
        out = simulate_for_row(dict(row), config=cfg,
                               rfr=float(cfg.get("risk_free_rate", 0.04)))
    except Exception:
        out = None
    if len(_exit_stats_cache) > 512:
        _exit_stats_cache.clear()
    _exit_stats_cache[key] = out
    return out


def exit_lines(row: Dict[str, Any]) -> List[str]:
    """Two plain-text lines for the per-pick detail. Never raises.

    Line 1 — the P&L process you actually run: which exit rule fires first
    (probabilities partition to 1) and the expected P&L under those rules.
    Line 2 — how high the premium goes if never exited: the peak-multiple
    ladder, so a missed 3× is a number, not a feeling.
    """
    try:
        st = exit_stats(row)
        if not st:
            return []
        peak = st.get("peak") or {}
        pg = peak.get("p_ge") or {}
        rules = st.get("rules") or {}
        if rules.get("tiered_tp"):
            tps = rules["tiered_tp"]
            rule_txt = (f"TP {tps[0]:.0%}/{tps[1]:.0%}/{tps[2]:.0%} by DTE, "
                        f"{rules['time_exit_dte']}d time-exit")
        else:
            rule_txt = (f"TP +{rules.get('tp', 0):.0%} or Δ≥{rules.get('tp_delta', 0):.2f}, "
                        f"SL {rules.get('sl', 0):+.0%}, {rules.get('time_exit_dte')}d time-exit")
        l1 = (f"Exit plan: first hit — TP {st['p_tp']:.0%} · time-exit {st['p_time']:.0%}"
              f" · stop {st['p_sl']:.0%} | rule-EV {st['ev_exit_per_contract']:+,.0f}/ct"
              f" · ~{st['med_days_to_exit']:.0f}d held ({rule_txt})")
        l2 = (f"Peak odds: P(ever profitable pre-expiry) {st['p_profit_touch']:.0%}"
              f" | if never exited — median peak {peak.get('med_mult', 0):.2f}×"
              f" · P≥2× {float(pg.get('2', 0)):.0%} · P≥3× {float(pg.get('3', 0)):.0%}"
              f" · P≥5× {float(pg.get('5', 0)):.0%}"
              + ("  ⚠ HV missing, IV stood in" if st.get("hv_fallback") else ""))
        return [l1, l2]
    except Exception:
        return []


def reset_caches() -> None:
    """Test hook."""
    global _closed_trades_cache, _open_book_cache, _exit_config_cache
    _closed_trades_cache = None
    _open_book_cache = None
    _exit_config_cache = None
    _exit_stats_cache.clear()
