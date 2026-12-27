"""Crypto screener — interactive entry point for mode [2].

Strategy-aware ranking:
  1. Classify regime (bull / chop / bear) from BTC.
  2. Score the chain at chain-level (VRP, IV-rank, term, skew, funding, basis).
  3. For each recommended strategy under this regime, score every contract
     with strategy-specific moneyness/DTE/regime fit.
  4. Display top picks per strategy bucket — long premium gets single-leg picks,
     credit spreads get short/long pairs with net credit + max profit/loss.
  5. Log with correct strategy_name to paper_trades_crypto.db.
"""
from __future__ import annotations

import datetime as _dt
import os
from typing import List, Optional

import pandas as pd

from . import backtester as _backtester
from . import chain_snapshot as _snap
from . import data_fetching as _df
from . import regime as _regime
from . import scoring as _scoring
from . import strategy as _strategy
from src.core.sizing import capped_quantity
from src.utils import signed_usd

# Reuse the equity formatter for visual consistency. Falls back gracefully if
# the optional rich/colorama deps are missing.
try:
    from src import formatting as fmt
    HAS_FMT = True
except ImportError:
    fmt = None  # type: ignore
    HAS_FMT = False


# Fixed absolute path resolution to prevent "ghost" databases when running from different dirs
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_CRYPTO_DB_PATH = os.path.join(_PROJECT_ROOT, "paper_trades_crypto.db")


def _banner(text: str) -> None:
    bar = "═" * 80
    if HAS_FMT and fmt:
        print(fmt.colorize(bar, fmt.Colors.BRIGHT_CYAN))
        print(fmt.colorize(f"  {text}", fmt.Colors.BRIGHT_CYAN, bold=True))
        print(fmt.colorize(bar, fmt.Colors.BRIGHT_CYAN))
    else:
        print(bar)
        print(f"  {text}")
        print(bar)


def _color(text: str, color_attr: str, bold: bool = False) -> str:
    if HAS_FMT and fmt:
        return fmt.colorize(text, getattr(fmt.Colors, color_attr), bold=bold)
    return text


def _print_regime(regime: Optional[_regime.Regime]) -> None:
    if regime is None:
        print("  Regime: UNKNOWN — insufficient history")
        return
    color_map = {"bull": "BRIGHT_GREEN", "chop": "BRIGHT_YELLOW", "bear": "BRIGHT_RED"}
    label_str = _color(f"REGIME: {regime}", color_map.get(regime.label, "WHITE"), bold=True)
    print(f"  {label_str}")


def _chain_quality_score(scored_chain: pd.DataFrame) -> float:
    """Reduce the 7 chain-level scores into a single 0..1 quality number."""
    if scored_chain.empty:
        return 0.5
    cols = ["iv_rank_score", "vrp_score", "term_structure_score", "skew_score",
            "funding_z_score", "basis_score", "funding_divergence_score",
            "oi_surge_score", "stablecoin_flow_score"]
    vals = [float(scored_chain[c].iloc[0]) for c in cols if c in scored_chain.columns]
    return sum(vals) / len(vals) if vals else 0.5


def _print_chain_diagnostics(scored: pd.DataFrame) -> None:
    """One-line readout of the 7 chain-level scores so the user can see what's hot."""
    if scored.empty:
        return
    cols = [
        ("iv_rank_score",            "IV Rank"),
        ("vrp_score",                "VRP"),
        ("term_structure_score",     "Term"),
        ("skew_score",               "Skew"),
        ("funding_z_score",          "Funding"),
        ("basis_score",              "Basis"),
        ("funding_divergence_score", "FundDiv"),
        ("oi_surge_score",           "OI"),
        ("stablecoin_flow_score",    "StableFlow"),
    ]
    parts = []
    for col, label in cols:
        if col not in scored.columns:
            continue
        v = float(scored[col].iloc[0])
        col_color = "BRIGHT_GREEN" if v >= 0.65 else ("BRIGHT_YELLOW" if v >= 0.45 else "BRIGHT_RED")
        parts.append(f"{label} {_color(f'{v:.2f}', col_color, bold=True)}")
    print("  Chain signals:  " + "   ".join(parts))


def _scan_currency(currency: str) -> Optional[dict]:
    """Fetch + score chain for BTC or ETH. Returns a dict with picks per strategy."""
    print(f"\n  Fetching {currency} chain from Deribit...")
    chain = _df.get_options_chain(currency)
    if chain is None or chain.empty:
        print(f"  {_color('ERROR', 'BRIGHT_RED', bold=True)}: failed to fetch {currency} chain")
        return None
    print(f"  → {len(chain)} contracts loaded")

    print(f"  Fetching {currency} spot history (yfinance)...")
    history = _df.get_spot_history(currency, days=400)
    if history is None or history.empty:
        print(f"  {_color('WARN', 'BRIGHT_YELLOW')}: no spot history — VRP/IV-rank will fall back to neutral")

    print("  Fetching perp funding (Binance + Bybit + OKX + dYdX)...")
    fsym = f"{currency.upper()}USDT"
    funding = _df.get_funding_rate(fsym)               # legacy single-venue (kept for basis_pct)
    funding_hist = _df.get_funding_history(fsym, limit=120)
    aggregated = _df.get_aggregated_funding(currency)  # 4-venue aggregator

    print("  Fetching open interest history (Binance, 30d)...")
    oi_hist = _df.get_oi_history(fsym, days=30)
    oi_z = _df.oi_z_score(oi_hist) if oi_hist is not None and not oi_hist.empty else None

    print("  Fetching stablecoin supply flow (USDT + USDC)...")
    stable_flow = _df.get_aggregated_stablecoin_flow()
    stable_z = stable_flow.get("combined_z") if stable_flow else None

    btc_history = history if currency.upper() == "BTC" else _df.get_spot_history("BTC", days=400)
    regime = _regime.classify_btc(btc_history) if btc_history is not None and not btc_history.empty else None
    _print_regime(regime)

    regime_mults = _regime.REGIME_WEIGHT_MULTIPLIERS.get(regime.label if regime else "chop")
    print("  Scoring contracts...")
    scored = _scoring.score_chain(
        chain, history, funding, funding_hist,
        regime_multipliers=regime_mults,
        aggregated_funding=aggregated,
        oi_z=oi_z,
        stablecoin_z=stable_z,
    )
    _print_chain_diagnostics(scored)
    if oi_z is not None:
        oi_dir = "build-up" if oi_z > 0 else "unwind"
        oi_color = "BRIGHT_RED" if abs(oi_z) > 1.5 else ("BRIGHT_YELLOW" if abs(oi_z) > 1.0 else "DIM")
        print(f"  OI z-score:     {_color(f'{oi_z:+.2f}σ', oi_color, bold=True)}  ({oi_dir} vs 30d)")
    if stable_z is not None:
        stable_pct = stable_flow.get("combined_pct_7d", 0) or 0
        stable_dir = "expansion" if stable_z > 0 else "contraction"
        stable_color = "BRIGHT_GREEN" if stable_z > 1.5 else (
            "BRIGHT_RED" if stable_z < -1.5 else (
                "BRIGHT_YELLOW" if abs(stable_z) > 1.0 else "DIM"
            )
        )
        print(f"  Stablecoin flow: {_color(f'{stable_z:+.2f}σ', stable_color, bold=True)} "
              f" (7d {stable_pct:+.3%}, {stable_dir} vs 120d)")

    # Auto-snapshot today's chain for the backtester to replay later.
    try:
        snap_path = _snap.save_snapshot(chain, currency)
        if snap_path:
            print(f"  ↳ chain snapshot saved ({snap_path.name})")
    except Exception:
        pass

    chain_q = _chain_quality_score(scored)
    regime_label = regime.label if regime else "chop"

    # Filter to tradable contracts: DTE 5-60, OI > 0, non-zero spread/IV
    tradable = scored[
        (scored["dte"].between(5, 60))
        & (scored["open_interest"] > 0)
        & (scored["mark_iv"] > 0)
        & (scored["mid_price"] > 0)
    ].copy()
    if tradable.empty:
        tradable = scored.copy()

    # Per-strategy picks. Threshold raised to 0.55 — strategies below that
    # (like Iron Condor in a directional regime) shouldn't surface at all,
    # otherwise the user sees a bucket they shouldn't trade.
    picks_by_strategy: dict = {}
    for strat in _strategy.STRATEGIES:
        regime_fit = float(strat.regime_fit.get(regime_label, 0.0))
        if regime_fit < 0.55:
            continue
        if strat.direction == "spread_credit" and strat.leg_type == "both":
            # Iron Condor — pair a Bear Call and a Bull Put on the same expiry.
            df_picks = _strategy.build_iron_condor_candidates(
                tradable, regime_label, chain_q, top_n=5,
            )
        elif strat.direction == "spread_credit":
            df_picks = _strategy.build_credit_spread_candidates(
                tradable, strat, regime_label, chain_q, top_n=5,
            )
        elif strat.direction == "calendar_debit":
            df_picks = _strategy.build_calendar_candidates(
                tradable, strat, regime_label, chain_q, top_n=5,
            )
        else:
            df_picks = _strategy.score_for_strategy(
                tradable, strat, regime_label, chain_q,
            ).head(5)
        if df_picks is not None and not df_picks.empty:
            picks_by_strategy[strat.name] = df_picks

    return {
        "currency": currency,
        "regime": regime,
        "chain_quality": chain_q,
        "scored_chain": scored,
        "picks_by_strategy": picks_by_strategy,
    }


def _print_long_premium_table(df: pd.DataFrame, strategy_name: str, currency: str) -> None:
    print()
    title = f"  {_color(strategy_name, 'BRIGHT_CYAN', bold=True)}  ({currency} long premium)"
    print(title)
    header = (
        f"  {'#':<3} {'Instrument':<28} {'Strike':>10} {'DTE':>5} "
        f"{'IV':>7} {'Mid':>10} {'OI':>7} {'M.fit':>6} {'D.fit':>6} {'Score':>7}"
    )
    print(_color(header, "BOLD", bold=True))
    print("  " + "─" * (len(header) - 2))
    for i, (_, row) in enumerate(df.iterrows(), 1):
        sc = float(row["strategy_score"])
        sc_color = "BRIGHT_GREEN" if sc >= 0.55 else ("BRIGHT_YELLOW" if sc >= 0.35 else "WHITE")
        print(
            f"  {i:<3} {row['instrument_name']:<28} {row['strike']:>10,.0f} "
            f"{int(row['dte']):>5} {row['mark_iv']:>6.1%} "
            f"${row['mid_price']:>9,.0f} {int(row['open_interest']):>7} "
            f"{row['moneyness_fit']:>6.2f} {row['dte_fit']:>6.2f} "
            f"{_color(f'{sc:>6.3f}', sc_color, bold=True)}"
        )


def _print_credit_spread_table(df: pd.DataFrame, strategy_name: str, currency: str) -> None:
    print()
    title = f"  {_color(strategy_name, 'BRIGHT_CYAN', bold=True)}  ({currency} credit spread)"
    print(title)
    header = (
        f"  {'#':<3} {'Exp':>10} {'DTE':>4} {'Short':>9} {'Long':>9} "
        f"{'Width':>7} {'Credit':>9} {'MaxLoss':>9} {'R/R':>5} {'Score':>7}"
    )
    print(_color(header, "BOLD", bold=True))
    print("  " + "─" * (len(header) - 2))
    for i, (_, row) in enumerate(df.iterrows(), 1):
        sc = float(row["score"])
        sc_color = "BRIGHT_GREEN" if sc >= 0.55 else ("BRIGHT_YELLOW" if sc >= 0.35 else "WHITE")
        print(
            f"  {i:<3} {str(row['expiration']):>10} {int(row['dte']):>4} "
            f"${row['short_strike']:>8,.0f} ${row['long_strike']:>8,.0f} "
            f"${int(row['width']):>6,} ${row['net_credit']:>8,.0f} "
            f"${row['max_loss']:>8,.0f} {row['risk_reward']:>4.2f}x "
            f"{_color(f'{sc:>6.3f}', sc_color, bold=True)}"
        )


def _print_calendar_table(df: pd.DataFrame, strategy_name: str, currency: str) -> None:
    print()
    title = f"  {_color(strategy_name, 'BRIGHT_CYAN', bold=True)}  ({currency} time spread, theta differential)"
    print(title)
    header = (
        f"  {'#':<3} {'Strike':>10} {'Front':>11} {'Back':>11} {'F.DTE':>6} {'B.DTE':>6} "
        f"{'F.IV':>6} {'B.IV':>6} {'Net Deb':>9} {'Score':>7}"
    )
    print(_color(header, "BOLD", bold=True))
    print("  " + "─" * (len(header) - 2))
    for i, (_, row) in enumerate(df.iterrows(), 1):
        sc = float(row["score"])
        sc_color = "BRIGHT_GREEN" if sc >= 0.55 else ("BRIGHT_YELLOW" if sc >= 0.35 else "WHITE")
        print(
            f"  {i:<3} {row['strike']:>10,.0f} {str(row['front_expiration']):>11} "
            f"{str(row['back_expiration']):>11} {int(row['front_dte']):>6} "
            f"{int(row['back_dte']):>6} {row['front_iv']:>5.1%} "
            f"{row['back_iv']:>5.1%} ${row['net_debit']:>8,.0f} "
            f"{_color(f'{sc:>6.3f}', sc_color, bold=True)}"
        )


def _print_iron_condor_table(df: pd.DataFrame, currency: str) -> None:
    print()
    title = f"  {_color('Iron Condor', 'BRIGHT_CYAN', bold=True)}  ({currency} 4-leg credit, range-bound)"
    print(title)
    header = (
        f"  {'#':<3} {'Exp':>10} {'DTE':>4} {'Put long':>10} {'Put short':>10} "
        f"{'Call short':>11} {'Call long':>10} {'Credit':>9} {'MaxLoss':>9} {'R/R':>5} {'Score':>7}"
    )
    print(_color(header, "BOLD", bold=True))
    print("  " + "─" * (len(header) - 2))
    for i, (_, row) in enumerate(df.iterrows(), 1):
        sc = float(row["score"])
        sc_color = "BRIGHT_GREEN" if sc >= 0.55 else ("BRIGHT_YELLOW" if sc >= 0.35 else "WHITE")
        print(
            f"  {i:<3} {str(row['expiration']):>10} {int(row['dte']):>4} "
            f"${row['long_put_strike']:>9,.0f} ${row['short_put_strike']:>9,.0f} "
            f"${row['short_call_strike']:>10,.0f} ${row['long_call_strike']:>9,.0f} "
            f"${row['net_credit']:>8,.0f} ${row['max_loss']:>8,.0f} "
            f"{row['risk_reward']:>4.2f}x "
            f"{_color(f'{sc:>6.3f}', sc_color, bold=True)}"
        )


def _print_recommendations_banner(regime_label: str) -> None:
    recs = _strategy.recommended_strategies_for_regime(regime_label)
    if not recs:
        print()
        return
    rec_str = ", ".join(recs)
    print(f"  Recommended for {regime_label.upper()}:  {_color(rec_str, 'BRIGHT_GREEN', bold=True)}")


def _quantity_for(structure: str, entry_price: float,
                  spread_width, net_credit) -> float:
    """Per-trade fractional size honoring the $1,000 cap.

    debit  -> unit_risk = premium paid (entry_price)
    credit -> unit_risk = spread_width - net_credit  (max loss)
    """
    if structure == "credit":
        if spread_width is None or net_credit is None:
            return 1.0
        unit_risk = float(spread_width) - float(net_credit)
    else:
        unit_risk = float(entry_price)
    return capped_quantity(unit_risk=unit_risk, cap_usd=1000.0)


def _log_long_premium(row: pd.Series, currency: str,
                      weight_profile: str = "crypto_baseline") -> bool:
    """True only when a row was actually written.

    Returned rather than discarded: the auto-logger reported
    "[auto-log] ETH logged Long Put" on a run where the dedup guard had
    refused the write two lines earlier and the ledger row count did not
    move. A job that reports writes it did not make is not a log.
    """
    try:
        from src.paper_manager import PaperManager
        pm = PaperManager(db_path=_CRYPTO_DB_PATH)
    except Exception as e:
        print(f"  Could not initialize PaperManager: {e}")
        return False
    today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    entry_price = float(row.get("ask_price") or row.get("mark_price") or 0)
    if entry_price <= 0:
        print("  Skipped log — no valid entry price (illiquid contract).")
        return False
    trade = {
        "date": today,
        "ticker": currency.upper(),
        "expiration": str(row["expiration"]),
        "strike": float(row["strike"]),
        "type": str(row["type"]).lower(),
        "entry_price": entry_price,
        "quality_score": float(row.get("strategy_score") or 0),
        "strategy_name": str(row["strategy_name"]),
        "entry_iv": float(row.get("mark_iv") or 0),
        "iv_rank_score":        float(row.get("iv_rank_score") or 0),
        "vrp_score":            float(row.get("vrp_score") or 0),
        "term_structure_score": float(row.get("term_structure_score") or 0),
        "skew_align_score":     float(row.get("skew_score") or 0),
        "weight_profile":       weight_profile,
        "quantity":             _quantity_for("debit", entry_price, None, None),
    }
    try:
        if pm.log_trade_if_new(trade, auto_log=True):
            print(f"  ✓ Logged {trade['strategy_name']} on {currency} "
                  f"${trade['strike']:,.0f} @ ${entry_price:,.2f} "
                  f"(score {trade['quality_score']:.3f})")
            return True
        print("  Skipped — duplicate of an open paper trade today.")
        return False
    except Exception as e:
        print(f"  Log failed: {type(e).__name__}: {e}")
        return False


def _log_calendar(row: pd.Series, currency: str, weight_profile: str = "crypto_baseline") -> bool:
    """Log a calendar (time spread) to the crypto paper ledger.

    The current paper_trades schema doesn't have a back_expiration column,
    so we encode the back expiry into strategy_name (e.g. "Calendar Call
    [back 2026-06-26]"). spread_width is repurposed to hold the days
    between expirations so backtest analysis can reconstruct the structure.
    """
    try:
        from src.paper_manager import PaperManager
        pm = PaperManager(db_path=_CRYPTO_DB_PATH)
    except Exception as e:
        print(f"  Could not initialize PaperManager: {e}")
        return False
    today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    strat_name = str(row["strategy_name"])
    back_exp = str(row["back_expiration"])
    front_exp = str(row["front_expiration"])
    strike = float(row["strike"])
    leg_type = str(row["type"]).lower()
    net_debit = float(row["net_debit"])
    days_between = int(row["back_dte"]) - int(row["front_dte"])
    annotated_strategy = f"{strat_name} [back {back_exp}]"
    trade = {
        "date": today,
        "ticker": currency.upper(),
        "expiration": front_exp,                  # front expiry — the one that decays first
        "strike": strike,
        "type": leg_type,
        "entry_price": net_debit,
        "quality_score": float(row["score"]),
        "strategy_name": annotated_strategy,
        "entry_iv": float(row.get("front_iv") or 0),
        "long_strike": strike,                    # same strike (single-strike calendar)
        "spread_width": float(days_between),      # repurposed: days between expirations
        "weight_profile": weight_profile,
        "quantity":     _quantity_for("debit", net_debit, None, None),
    }
    try:
        if pm.log_trade_if_new(trade, auto_log=True):
            print(f"  ✓ Logged {strat_name} on {currency} ${strike:,.0f} "
                  f"front {front_exp} / back {back_exp} "
                  f"net debit ${net_debit:,.0f} (score {row['score']:.3f})")
            return True
        print("  Skipped — duplicate of an open paper trade today.")
        return False
    except Exception as e:
        print(f"  Log failed: {type(e).__name__}: {e}")
        return False


def _log_iron_condor(row: pd.Series, currency: str, weight_profile: str = "crypto_baseline") -> bool:
    try:
        from src.paper_manager import PaperManager
        pm = PaperManager(db_path=_CRYPTO_DB_PATH)
    except Exception as e:
        print(f"  Could not initialize PaperManager: {e}")
        return False
    today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    condor = {
        "date": today,
        "ticker": currency.upper(),
        "expiration": str(row["expiration"]),
        "short_put_strike":  float(row["short_put_strike"]),
        "long_put_strike":   float(row["long_put_strike"]),
        "short_call_strike": float(row["short_call_strike"]),
        "long_call_strike":  float(row["long_call_strike"]),
        "total_credit": float(row["net_credit"]),
        "max_profit": float(row["max_profit"]),
        "max_risk":   float(row["max_loss"]),
        "quality_score": float(row["score"]),
        "weight_profile": weight_profile,
        "quantity":   _quantity_for("credit", float(row["net_credit"]),
                                    float(row["net_credit"]) + float(row["max_loss"]),
                                    float(row["net_credit"])),
    }
    try:
        if pm.log_iron_condor_if_new(condor, auto_log=True):
            print(f"  ✓ Logged Iron Condor on {currency} "
                  f"{row['long_put_strike']:.0f}/{row['short_put_strike']:.0f}—"
                  f"{row['short_call_strike']:.0f}/{row['long_call_strike']:.0f} "
                  f"credit ${row['net_credit']:,.0f} "
                  f"(score {row['score']:.3f})")
            return True
        print("  Skipped — duplicate of an open paper trade today.")
        return False
    except Exception as e:
        print(f"  Log failed: {type(e).__name__}: {e}")
        return False


def _log_credit_spread(row: pd.Series, currency: str, weight_profile: str = "crypto_baseline") -> bool:
    try:
        from src.paper_manager import PaperManager
        pm = PaperManager(db_path=_CRYPTO_DB_PATH)
    except Exception as e:
        print(f"  Could not initialize PaperManager: {e}")
        return False
    today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    strat_name = str(row["strategy_name"])
    # log_spread() takes the spread name in `type` per the equity convention
    # ("Bull Put" / "Bear Call") — it derives the underlying option type from
    # the string and writes the spread name into strategy_name.
    spread = {
        "date": today,
        "ticker": currency.upper(),
        "expiration": str(row["expiration"]),
        "short_strike": float(row["short_strike"]),
        "long_strike": float(row["long_strike"]),
        "type": strat_name,
        "net_credit": float(row["net_credit"]),
        "max_profit": float(row["max_profit"]),
        "max_loss": float(row["max_loss"]),
        "quality_score": float(row["score"]),
        "weight_profile": weight_profile,
        "quantity":   _quantity_for("credit", float(row["net_credit"]),
                                    float(row["net_credit"]) + float(row["max_loss"]),
                                    float(row["net_credit"])),
    }
    try:
        if pm.log_spread_if_new(spread, auto_log=True):
            print(f"  ✓ Logged {strat_name} on {currency} "
                  f"${row['short_strike']:,.0f}/${row['long_strike']:,.0f} "
                  f"credit ${row['net_credit']:,.0f} "
                  f"(score {row['score']:.3f})")
            return True
        print("  Skipped — duplicate of an open paper trade today.")
        return False
    except Exception as e:
        print(f"  Log failed: {type(e).__name__}: {e}")
        return False


def _interactive_log_prompt(scan_result: dict) -> None:
    """After a scan, let the user pick a strategy bucket and log its top pick.

    Accepts: number (1, 2, ...), initials (lp, bc, ic), or full/partial name.
    Empty / Q skips.
    """
    if not scan_result or not scan_result.get("picks_by_strategy"):
        return
    picks = scan_result["picks_by_strategy"]
    currency = scan_result["currency"]
    print()
    print(_color("  Log a top pick?", "BOLD", bold=True))
    strategies = list(picks.keys())
    for i, name in enumerate(strategies, 1):
        df = picks[name]
        n = len(df)
        # Show the top-pick score so the user has a quick quality cue.
        if "score" in df.columns:
            top_score = float(df["score"].iloc[0])
        elif "strategy_score" in df.columns:
            top_score = float(df["strategy_score"].iloc[0])
        else:
            top_score = 0.0
        sc_color = "BRIGHT_GREEN" if top_score >= 0.55 else ("BRIGHT_YELLOW" if top_score >= 0.35 else "WHITE")
        print(f"    {_color(f'[{i}]', 'BRIGHT_YELLOW', bold=True)} {name:<14} "
              f"({n} pick{'s' if n != 1 else ''}, top score "
              f"{_color(f'{top_score:.3f}', sc_color, bold=True)})")
    print(f"    {_color('[Enter]', 'DIM')} skip")
    try:
        choice = input("  Choice: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return
    if not choice or choice in ("q", "quit", "skip", "n", "no"):
        return

    match = _resolve_strategy_choice(choice, strategies)
    if match is None:
        print(f"  Unknown choice: {choice!r}")
        return
    df = picks[match]
    if df.empty:
        print("  No picks for that strategy.")
        return
    top = df.iloc[0]
    if "short_call_strike" in df.columns:
        _log_iron_condor(top, currency)
    elif "short_strike" in df.columns:
        _log_credit_spread(top, currency)
    elif "back_expiration" in df.columns:
        _log_calendar(top, currency)
    else:
        _log_long_premium(top, currency)


def _resolve_strategy_choice(raw: str, strategies: list) -> Optional[str]:
    """Resolve a user input to one of the available strategy names.

    Accepts (case-insensitive):
      - Number index ("1", "2", ...)
      - Initials of multi-word strategies ("lp" → "Long Put", "bc" → "Bear Call")
      - Exact / prefix match on the strategy name ("long put", "bear", "ic")
    Returns the matched strategy name or None.
    """
    raw = raw.strip().lower()
    if not raw:
        return None
    # 1) Numeric index
    if raw.isdigit():
        idx = int(raw) - 1
        if 0 <= idx < len(strategies):
            return strategies[idx]
        return None
    # 2) Initials of each multi-word strategy
    initials_map = {
        "".join(w[0] for w in s.split()).lower(): s
        for s in strategies
    }
    if raw in initials_map:
        return initials_map[raw]
    # 3) Exact case-insensitive name
    for s in strategies:
        if s.lower() == raw:
            return s
    # 4) Unique prefix match
    prefix_hits = [s for s in strategies if s.lower().startswith(raw)]
    if len(prefix_hits) == 1:
        return prefix_hits[0]
    # 5) Unique substring match
    substr_hits = [s for s in strategies if raw in s.lower()]
    if len(substr_hits) == 1:
        return substr_hits[0]
    return None


def _present_scan(scan: dict) -> None:
    if not scan:
        return
    regime = scan.get("regime")
    if regime:
        _print_recommendations_banner(regime.label)
    chain_q = scan.get("chain_quality", 0.5)
    cq_color = "BRIGHT_GREEN" if chain_q >= 0.65 else ("BRIGHT_YELLOW" if chain_q >= 0.45 else "BRIGHT_RED")
    print(f"  Chain quality: {_color(f'{chain_q:.2f}', cq_color, bold=True)}  "
          f"(0=poor/avoid, 0.5=neutral, 1=high-EV setup)")

    picks = scan.get("picks_by_strategy", {})
    if not picks:
        print()
        print(f"  {_color('No coherent strategies match this regime + chain.', 'BRIGHT_YELLOW')}")
        return
    currency = scan["currency"]
    for strat_name, df in picks.items():
        if "short_call_strike" in df.columns:
            _print_iron_condor_table(df, currency)
        elif "short_strike" in df.columns:
            _print_credit_spread_table(df, strat_name, currency)
        elif "back_expiration" in df.columns:
            _print_calendar_table(df, strat_name, currency)
        else:
            _print_long_premium_table(df, strat_name, currency)


def _print_stablecoin_section() -> None:
    """Macro flow signal — supply expansion leads BTC by 1-3 days."""
    flow = _df.get_aggregated_stablecoin_flow()
    if not flow:
        return
    snap = flow.get("snapshot") or {}
    print()
    print(f"  {_color('STABLECOIN SUPPLY (DefiLlama)', 'BRIGHT_CYAN', bold=True)}")
    header = f"    {'Coin':<6} {'Supply':>14} {'24h':>9} {'7d':>9} {'30d':>9}"
    print(_color(header, "BOLD", bold=True))
    print("    " + "─" * (len(header) - 4))
    for sym in ("USDT", "USDC"):
        s = snap.get(sym)
        if not s:
            continue
        cur_b = s["circulating"] / 1e9
        d24 = s.get("pct_change_24h") or 0
        d7  = s.get("pct_change_7d")  or 0
        d30 = s.get("pct_change_30d") or 0
        d24_color = "BRIGHT_GREEN" if d24 > 0.001 else ("BRIGHT_RED" if d24 < -0.001 else "WHITE")
        d7_color  = "BRIGHT_GREEN" if d7  > 0.005 else ("BRIGHT_RED" if d7  < -0.005 else "WHITE")
        d30_color = "BRIGHT_GREEN" if d30 > 0.020 else ("BRIGHT_RED" if d30 < -0.020 else "WHITE")
        print(f"    {sym:<6} ${cur_b:>12.2f}B "
              f"{_color(f'{d24:>+8.3%}', d24_color)} "
              f"{_color(f'{d7:>+8.3%}', d7_color)} "
              f"{_color(f'{d30:>+8.3%}', d30_color)}")
    z = flow.get("combined_z")
    pct7 = flow.get("combined_pct_7d")
    if z is not None and pct7 is not None:
        z_color = "BRIGHT_GREEN" if z > 1.5 else (
            "BRIGHT_RED" if z < -1.5 else (
                "BRIGHT_YELLOW" if abs(z) > 1.0 else "DIM"
            )
        )
        direction = "expansion" if z > 0 else "contraction"
        z_str = f"{z:+.2f}σ ({direction} vs 120d)"
        print()
        print(f"    Combined 7d flow z-score: {_color(z_str, z_color, bold=True)}")
        print(f"    Supply-weighted 7d Δ: {pct7:+.3%}")


def _funding_basis_dashboard() -> None:
    _banner("FUNDING / BASIS / OI MONITOR  —  Binance · Bybit · OKX · dYdX")
    for currency in ("BTC", "ETH"):
        print()
        agg = _df.get_aggregated_funding(currency)
        exchanges = agg.get("exchanges", {})
        oi_agg = _df.get_aggregated_oi(currency)
        oi_per_venue = oi_agg.get("exchanges", {})
        if not exchanges:
            print(f"  {currency}: all venues failed to respond")
            continue
        # Cross-venue snapshot table
        print(f"  {_color(currency, 'BRIGHT_CYAN', bold=True)}")
        header = (f"    {'Venue':<10} {'Mark':>12} {'Basis':>9} "
                  f"{'Fund (8h)':>11} {'Annualized':>13} {'OI (native)':>14}")
        print(_color(header, "BOLD", bold=True))
        print("    " + "─" * (len(header) - 4))
        for venue, e in exchanges.items():
            mark = e.get("mark_price") or 0
            idx  = e.get("index_price") or mark
            basis_bps = ((mark - idx) / idx * 10000) if idx > 0 else 0.0
            rate_8h = float(e["rate_8h"])
            annualized = rate_8h * 3 * 365
            ann_color = "BRIGHT_GREEN" if abs(annualized) > 0.10 else (
                "BRIGHT_YELLOW" if abs(annualized) > 0.05 else "WHITE"
            )
            sign = "+" if annualized > 0 else ""
            oi_native = float(oi_per_venue.get(venue, {}).get("oi_native") or 0)
            oi_str = f"{oi_native:>12,.0f}" if oi_native > 0 else f"{'—':>12}"
            print(f"    {venue:<10} ${mark:>10,.2f} {basis_bps:>+7.1f}bps "
                  f"{rate_8h*100:>+9.4f}% "
                  f"{_color(f'{sign}{annualized:>10.1%}', ann_color, bold=True)} "
                  f"{oi_str}")

        # Divergence + OI surge summary
        div = agg.get("divergence", {})
        if div:
            max_ann = div["max_8h"] * 3 * 365
            min_ann = div["min_8h"] * 3 * 365
            spread_ann = (div["max_8h"] - div["min_8h"]) * 3 * 365
            spread_bps = float(div["spread_bps"])
            spread_color = "BRIGHT_GREEN" if abs(spread_ann) > 0.10 else (
                "BRIGHT_YELLOW" if abs(spread_ann) > 0.05 else "DIM"
            )
            spread_str = f"{spread_bps:.2f} bps/8h ({spread_ann:+.1%} ann)"
            print()
            print(f"    Cross-venue spread: {_color(spread_str, spread_color, bold=True)}")
            print(f"    Range: {min_ann:+.1%} (low) → {max_ann:+.1%} (high) annualized")

        # OI z-score
        sym_usdt = f"{currency.upper()}USDT"
        oi_hist = _df.get_oi_history(sym_usdt, days=30)
        oi_z = _df.oi_z_score(oi_hist) if oi_hist is not None and not oi_hist.empty else None
        total_oi = float(oi_agg.get("total_native") or 0)
        if total_oi > 0:
            print(f"    Total perp OI:       {total_oi:>14,.0f} {currency}")
        if oi_z is not None:
            oi_dir = "build-up" if oi_z > 0 else "unwind"
            oi_color = "BRIGHT_RED" if abs(oi_z) > 1.5 else (
                "BRIGHT_YELLOW" if abs(oi_z) > 1.0 else "DIM"
            )
            oi_str = f"{oi_z:+.2f}σ ({oi_dir} vs 30d)"
            print(f"    OI z-score (Binance): {_color(oi_str, oi_color, bold=True)}")
    _print_stablecoin_section()
    print()
    print(_color("  NOTES", "DIM"))
    print("  • |annualized funding| > 10% sustained → cash-and-carry (long spot, short perp)")
    print("  • Cross-venue spread > 5% annualized → potential perp-spot or perp-perp arb")
    print("  • OI |z| > 1.5 + extreme funding → crowded; fade-the-crowd setup")
    print("  • Negative funding + OI unwind → liquidations clearing; mean-revert setup")
    print("  • Stablecoin |z| > 1.5: expansion → bullish lead 1-3d, contraction → bearish")
    print()


def _portfolio_view() -> None:
    """Render the detailed crypto portfolio (entry $ / live $ / P&L) in the same
    layout as the equity `check_pnl`. Falls back to a one-line summary if the
    detailed viewer can't be imported (kept for resilience, not a different UX)."""
    try:
        from src.crypto.check_pnl import main as _detailed_view
        _detailed_view()
        return
    except Exception as e:
        print(f"\n  [warn] detailed viewer failed ({type(e).__name__}: {e}); showing summary.")

    _banner("CRYPTO PAPER PORTFOLIO")
    if not os.path.exists(_CRYPTO_DB_PATH):
        print(f"\n  No crypto trades logged yet — DB not created at {_CRYPTO_DB_PATH}")
        return
    try:
        from src.paper_manager import PaperManager
        pm = PaperManager(db_path=_CRYPTO_DB_PATH)
        df = pm.get_all_trades()
    except Exception as e:
        print(f"\n  Could not load portfolio: {type(e).__name__}: {e}")
        return
    if df is None or df.empty:
        print("\n  Crypto ledger is empty.")
        return
    open_n = int((df["status"] == "OPEN").sum())
    closed_n = int((df["status"] == "CLOSED").sum())
    print(f"\n  Open: {open_n}    Closed: {closed_n}")
    if closed_n > 0:
        closed = df[df["status"] == "CLOSED"]
        realized = float(closed["pnl_usd"].fillna(0).sum())
        win_rate = float((closed["pnl_usd"] > 0).mean()) if not closed["pnl_usd"].dropna().empty else 0.0
        print(f"  Realized P&L:  {signed_usd(realized, 2)}")
        print(f"  Win rate:      {win_rate:.0%}")
    if open_n > 0:
        opens = df[df["status"] == "OPEN"]
        print()
        print(_color("  Open positions:", "BOLD", bold=True))
        for _, r in opens.iterrows():
            print(f"    {r.get('strategy_name','?'):<14} {r['ticker']} "
                  f"${float(r['strike']):>8,.0f} {str(r['type']):<5} "
                  f"exp {r['expiration']}  entry ${float(r.get('entry_price') or 0):,.2f}")
    print()


def _calibration_status() -> None:
    _banner("CRYPTO CALIBRATION STATUS")
    if not os.path.exists(_CRYPTO_DB_PATH):
        print("\n  No closed trades yet. Build the ledger to ≥30 closes per structure.")
        return
    try:
        from src.paper_manager import PaperManager
        pm = PaperManager(db_path=_CRYPTO_DB_PATH)
        ic = pm.compute_ic()
    except Exception as e:
        print(f"\n  Calibration failed: {type(e).__name__}: {e}")
        return
    n = int(ic.get("n_closed", 0)) if isinstance(ic, dict) else 0
    print(f"\n  Closed trades: {n}")
    print(f"  Apply-gate: needs ≥100 closed crypto trades for IC analysis to be meaningful")
    if n > 0 and isinstance(ic, dict) and "components" in ic:
        print("\n  Per-component IC:")
        for comp, val in (ic["components"] or {}).items():
            print(f"    {comp:<20}  {val:+.3f}")
    print()


def _prompt(label: str, default: str = "") -> str:
    try:
        return input(f"  {label}: ").strip() or default
    except (EOFError, KeyboardInterrupt):
        print()
        return ""


def _backtest_dialog() -> None:
    _banner("CRYPTO BACKTESTER  —  walk-forward simulation")
    print()
    print("  Replays the screener over historical spot, synthesizing option chains")
    print("  via BS pricing where real snapshots are missing. Validates which")
    print("  scoring signals would have predicted realized P&L.")
    print()
    cur = _prompt("Currency [BTC/ETH] (default BTC)", "BTC").upper()
    if cur not in ("BTC", "ETH"):
        print(f"  Unknown currency: {cur!r}")
        return
    days_str = _prompt("Days of history (default 365)", "365")
    try:
        days = max(120, min(1095, int(days_str)))
    except ValueError:
        days = 365
    freq_str = _prompt("Cadence in days [3-14] (default 7)", "7")
    try:
        freq = max(2, min(30, int(freq_str)))
    except ValueError:
        freq = 7

    print()
    print(f"  Running {cur} backtest, last {days} days, every {freq} days...")
    n_snaps = _snap.snapshot_count(cur)
    print(f"  Real chain snapshots available: {n_snaps}  "
          f"(synthetic chain used for the rest)")
    print()

    def _progress(n, total):
        if n == 1 or n % max(1, total // 8) == 0 or n == total:
            print(f"    {n:3}/{total} test dates...", flush=True)

    try:
        result = _backtester.run_backtest(
            currency=cur, days_back=days, frequency_days=freq,
            progress_callback=_progress,
        )
    except Exception as e:
        print(f"  Backtest failed: {type(e).__name__}: {e}")
        return
    if result is None or result.trades.empty:
        print("  No trades simulated — insufficient history.")
        return

    print()
    print(_color(f"  Window: {result.start_date} → {result.end_date}", "BOLD", bold=True))
    print(f"  Trades simulated: {len(result.trades)}")
    print()

    # Per-strategy summary table
    print(_color("  Per-strategy performance", "BOLD", bold=True))
    header = f"  {'Strategy':<14} {'N':>4} {'Win%':>6} {'AvgPnL':>9} {'PF':>7} {'Total $':>10}"
    print(header)
    print("  " + "─" * (len(header) - 2))
    for strat in sorted(result.summary.keys()):
        if strat == "__ALL__":
            continue
        s = result.summary[strat]
        pf = s["profit_factor"]
        pf_str = f"{pf:.2f}x" if pf < 999 else "∞"
        pf_color = "BRIGHT_GREEN" if pf >= 1.20 else ("BRIGHT_YELLOW" if pf >= 0.95 else "BRIGHT_RED")
        print(f"  {strat:<14} {s['n']:>4} {s['win_rate']:>5.0%} "
              f"{s['avg_pnl_pct']:>+8.1%} "
              f"{_color(f'{pf_str:>7}', pf_color, bold=True)} "
              f"${s['total_pnl_usd']:>+9,.0f}")
    if "__ALL__" in result.summary:
        s = result.summary["__ALL__"]
        pf = s["profit_factor"]
        pf_str = f"{pf:.2f}x" if pf < 999 else "∞"
        pf_color = "BRIGHT_GREEN" if pf >= 1.20 else ("BRIGHT_YELLOW" if pf >= 0.95 else "BRIGHT_RED")
        print("  " + "─" * (len(header) - 2))
        print(f"  {'ALL':<14} {s['n']:>4} {s['win_rate']:>5.0%} "
              f"{s['avg_pnl_pct']:>+8.1%} "
              f"{_color(f'{pf_str:>7}', pf_color, bold=True)} "
              f"${s['total_pnl_usd']:>+9,.0f}")

    # Per-component IC (Spearman rank correlation with realized P&L)
    print()
    print(_color("  Per-component IC (rank correlation with pnl_pct)", "BOLD", bold=True))
    print("  " + _color("  > +0.10 = real signal,  ~0 = noise,  < -0.10 = inverse signal", "DIM"))
    sorted_ic = sorted(result.component_ic.items(), key=lambda x: -abs(x[1]))
    for comp, ic in sorted_ic:
        if abs(ic) >= 0.10:
            ic_color = "BRIGHT_GREEN" if ic > 0 else "BRIGHT_RED"
        else:
            ic_color = "DIM"
        print(f"    {comp:<22}  IC = {_color(f'{ic:+.3f}', ic_color, bold=True)}")

    # Regime breakdown — which regime each strategy was tested in
    print()
    print(_color("  Trades by regime", "BOLD", bold=True))
    by_regime = result.trades.groupby("regime").size().sort_values(ascending=False)
    for r, n in by_regime.items():
        wins = result.trades[(result.trades["regime"] == r) & (result.trades["pnl_pct"] > 0)]
        wr = len(wins) / n if n > 0 else 0.0
        print(f"    {r:<8}  n={n:3}   win {wr:.0%}")

    # Caveats — be honest about what this backtest does and doesn't validate
    print()
    print(_color("  Caveats", "DIM"))
    print(_color("  • Synthetic chains hold IV flat post-entry → biased AGAINST long premium", "DIM"))
    print(_color("    (real Long Calls in real bull moves often profit from IV expansion).", "DIM"))
    print(_color("  • Funding/basis components held neutral (no historical perp data).", "DIM"))
    print(_color("  • Bid/ask synthesized at 5% — real spreads are wider for low-OI strikes.", "DIM"))
    print(_color("  • As real chain snapshots accumulate (auto-saved each scan), backtest", "DIM"))
    print(_color("    accuracy improves for those dates.", "DIM"))
    print()


def main() -> None:
    while True:
        _banner("CRYPTO STRATEGIST  —  BTC / ETH options + perp basis")
        print()
        print("  [1] BTC OPTIONS DISCOVER")
        print("  [2] ETH OPTIONS DISCOVER")
        print("  [3] FUNDING / BASIS MONITOR")
        print("  [4] PORTFOLIO  (paper_trades_crypto.db)")
        print("  [5] CALIBRATION STATUS")
        print("  [6] BACKTEST  (walk-forward signal validation)")
        print("  [Q] BACK")
        print()
        choice = _prompt("Choice", "Q").upper()
        if choice in ("Q", "QUIT", "EXIT", ""):
            return
        if choice == "1":
            scan = _scan_currency("BTC")
            if scan:
                _present_scan(scan)
                _interactive_log_prompt(scan)
        elif choice == "2":
            scan = _scan_currency("ETH")
            if scan:
                _present_scan(scan)
                _interactive_log_prompt(scan)
        elif choice == "3":
            _funding_basis_dashboard()
        elif choice == "4":
            _portfolio_view()
        elif choice == "5":
            _calibration_status()
        elif choice == "6":
            _backtest_dialog()
        else:
            print(f"  Unknown choice: {choice!r}")


if __name__ == "__main__":
    main()
