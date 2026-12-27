"""CLI display functions extracted from options_screener.py."""

import math
import re
import sys
import shutil
from datetime import datetime
from typing import Any, Optional, Dict

import pandas as pd

from .utils import format_pct, format_money, determine_moneyness, generate_occ_symbol
from .data_fetching import get_vix_level
from .oi_snapshot import save_oi_snapshot
from src.utils import signed_usd

try:
    from . import formatting as fmt
    from . import ui
    from .trade_analysis import (
        generate_trade_thesis, calculate_entry_exit_levels, calculate_confidence_score,
        categorize_by_strategy, assess_risk_factors, format_trade_plan,
        explain_quality_score, format_risk_alerts, build_scenario_table,
        generate_execution_guidance,
    )
    from tqdm import tqdm
    HAS_ENHANCED_CLI = True
except ImportError:
    HAS_ENHANCED_CLI = False

try:
    from .simulation import monte_carlo_pop
    HAS_SIMULATION = True
except ImportError:
    HAS_SIMULATION = False

try:
    from .visualize_results import create_visualizations
    HAS_VISUALIZATION = True
except ImportError:
    HAS_VISUALIZATION = False

try:
    from .vol_analytics import print_vol_cone, print_iv_surface, classify_vol_regime, print_regime_summary
    from .backtester import print_paper_trade_ic
    HAS_VOL_ANALYTICS = True
except ImportError:
    HAS_VOL_ANALYTICS = False

try:
    from .visual_surface import print_risk_surface
    HAS_RISK_SURFACE = True
except ImportError:
    HAS_RISK_SURFACE = False


_ANSI_RE = re.compile(r'\033\[[0-9;]*m')

def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from text."""
    return _ANSI_RE.sub('', text)


def _anchor_line(label: str, body: str) -> str:
    """Actionable row: accent anchor + dim label, body aligned to the kv gutter."""
    return ("  " + fmt.style(fmt.GLYPHS['anchor'], 'accent') + " "
            + fmt.style(ui.pad(label, ui.LABEL_W - 2), 'label') + " " + body)


def _vol_color(vol: int) -> str:
    """Return color code for volume value."""
    return fmt.Colors.GREEN if vol > 200 else (fmt.Colors.YELLOW if vol > 50 else fmt.Colors.RED)


def _oi_color(oi: int) -> str:
    """Return color code for open interest value."""
    return fmt.Colors.GREEN if oi > 500 else (fmt.Colors.YELLOW if oi > 100 else fmt.Colors.RED)


def _get_config() -> dict:
    """Lazy import of load_config to avoid circular imports with options_screener."""
    try:
        from .options_screener import load_config
        return load_config()
    except Exception:
        return {}


def get_display_width() -> int:
    """Return terminal width clamped to a readable range (60–120)."""
    try:
        w = shutil.get_terminal_size(fallback=(100, 24)).columns
        return max(60, min(w, 120))
    except Exception:
        return 100


def format_dte_bucket(dte: float) -> str:
    """Return DTE bucket name for a given days-to-expiration value."""
    dte = float(dte)
    if dte <= 0:
        return "Expired"
    if dte <= 14:
        return "Short (1-14 DTE)"
    if dte <= 30:
        return "Standard (15-30 DTE)"
    if dte <= 45:
        return "Swing (31-45 DTE)"
    return "LEAPS (45+ DTE)"


def print_score_breakdown(score_drivers_str: str) -> str:
    """Format score drivers string into a readable multi-part display."""
    if not score_drivers_str:
        return ""
    parts = str(score_drivers_str).split()
    pos_parts = [p for p in parts if p.startswith("+") and p != "|"]
    neg_parts = [p for p in parts if p.startswith("-") and p != "|"]
    out = ""
    if pos_parts:
        out += "  Positives: " + "  ".join(pos_parts)
    if neg_parts:
        out += "\n  Negatives: " + "  ".join(neg_parts)
    return out or score_drivers_str


def worth_text(row) -> str:
    """The WORTH line for any candidate — single leg, spread or condor.

    One implementation for every card. `worth.assess` grades the weakest of
    three margins, so a structure with no EV basis still grades on friction and
    on p* against your own record; both are arithmetic and need no model.

    Returns "" when the row cannot be graded at all, so a caller can simply
    skip the line rather than print an empty one.
    """
    try:
        from .worth import assess
        from .candidate_verdict import win_rates_from_ledger
        r = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        w = assess(r, historical_win_rate=win_rates_from_ledger().get(
            r.get("strategy_name")))
        role = {"STRONG": "good", "CLEAR": "emph", "THIN": "warn"}.get(w.grade, "muted")
        return fmt.style(w.line(), role) if HAS_ENHANCED_CLI else w.line()
    except Exception:
        return ""


def _ev_noise_for_row(row) -> float:
    """Vega-sized error bar on this row's net EV.

    Delegates rather than mirrors. This function used to restate the sigma
    table and the cost fraction as literals, so two copies of the same
    constants could drift apart while the verdict, the EV gate in
    `pick_ranking`, the WORTH grade and the persisted `entry_ev_noise` all
    claim to be the same number.
    """
    from .tearsheet.collect import ev_noise
    return ev_noise(row)


from .tearsheet.render import decide_verdict  # the one verdict rule, shared


def _verdict_for_row(row):
    """(decision, net_ev) using the SAME rule the tearsheet renders on.

    The top-N table ranks by quality_score (IC ~0.04, no demonstrated edge). The
    verdict here is the cost-aware net-EV read, so a pick that ranks high on a
    signal with no edge but loses money after the spread is visibly flagged.
    """
    net = row.get("ev_per_contract")
    gross = row.get("ev_gross_per_contract")
    cost = row.get("ev_cost_per_contract")
    decision, _ = decide_verdict(net, gross, cost, None, noise=_ev_noise_for_row(row))
    try:
        net_f = float(net)
        net_f = net_f if math.isfinite(net_f) else None
    except (TypeError, ValueError):
        net_f = None
    return decision, net_f


_VERDICT_ABBR = {"TAKE": "TAKE", "SKIP": "SKIP", "MARGINAL": "MARG",
                 "INDETERMINATE": "INDET"}


def _style_verdict(decision: str) -> str:
    label = _VERDICT_ABBR.get(decision, decision[:5])
    if not HAS_ENHANCED_CLI:
        return f"{label:<5}"
    role = {"TAKE": "good", "SKIP": "bad", "MARGINAL": "warn",
            "INDETERMINATE": "muted"}.get(decision, "muted")
    return fmt.style(f"{label:<5}", role, bold=(decision in ("TAKE", "SKIP")))


def print_top_n_table(contracts: pd.DataFrame, n: int) -> None:
    """Print a cross-ticker table grouped by DTE bucket. Not a ranking.

    Rows arrive gated by `src.pick_ranking`: everything the ledger measures as
    a loser has already been removed, and what is left is ordered by carry cost
    because no ordering of the survivors beat `quality_score` at the top slot
    out of sample — 23 of 48 paired (day, board) cells, Wilcoxon p=0.89.

    So the leading row is not a recommendation and the column is numbered `#`
    rather than `Rank`. `Score` is still shown because it remains useful
    hygiene, but it decides nothing here: it measures -0.131 against return on
    capital on long calls and its top quintile lost $10,173 across the book.
    """
    if contracts.empty:
        print("No contracts to display.")
        return

    width = get_display_width()
    sep = "-" * width

    note = "ordered by carry cost — an ordering, not a ranking; no row is a recommendation"
    print("  " + (fmt.style(note, 'muted') if HAS_ENHANCED_CLI else note))

    header = (
        f"{'#':<5} {'Ticker':<7} {'Type':<5} {'Strike':>7} {'Expiry':<12} "
        f"{'DTE':>4} {'Delta':>6} {'IV%ile':>6} {'PoP%':>6} {'Prem':>7} "
        f"{'Net EV':>7} {'Cost':>5} {'P2x':>5} {'Call':<5}  Drivers"
    )

    # Must cover every bucket `format_dte_bucket` can return. It stopped at
    # "Swing (31-45 DTE)" while the classifier also returns "LEAPS (45+ DTE)",
    # so any pick past 45 DTE was silently dropped — including everything on
    # the horizon where a single leg's crossing cost falls to 0.7% of premium.
    dte_bucket_order = ["Short (1-14 DTE)", "Standard (15-30 DTE)",
                        "Swing (31-45 DTE)", "LEAPS (45+ DTE)"]
    contracts = contracts.copy()
    contracts["_dte"] = (contracts["T_years"] * 365.0).round(0) if "T_years" in contracts.columns else 0
    contracts["_bucket"] = contracts["_dte"].apply(format_dte_bucket)

    rank = 1
    printed_any = False
    rejected = 0
    for bucket in dte_bucket_order:
        bucket_df = contracts[contracts["_bucket"] == bucket]
        if bucket_df.empty:
            continue
        if HAS_ENHANCED_CLI:
            print("\n" + ui.rule(width, title=bucket))
            print(fmt.style(header, 'label', bold=True))
            print(ui.rule(width))
        else:
            print(f"\n{sep}")
            print(f"  {bucket}")
            print(header)
            print(sep)
        for _, row in bucket_df.iterrows():
            dte_val = int(row.get("_dte", 0))
            iv_pct_raw = row.get("iv_percentile_30", row.get("iv_percentile", 0))
            iv_pct = iv_pct_raw if iv_pct_raw is not None else 0.5
            pop = row.get("prob_profit", 0) or 0
            prem = row.get("premium", 0) or 0
            delta = row.get("delta", 0) or 0
            drivers = str(row.get("score_drivers", ""))[:24]
            decision, net_ev = _verdict_for_row(row)
            if decision in ("SKIP", "INDETERMINATE"):
                rejected += 1
            net_txt = "  n/a" if net_ev is None else f"{net_ev:+.0f}"
            net_cell = (fmt.style_sign(f"{net_txt:>7}", net_ev) if
                        (HAS_ENHANCED_CLI and net_ev is not None) else f"{net_txt:>7}")
            # P(premium ever ≥2× entry before expiry) — exit-aware, cached
            try:
                from src.pick_context import exit_stats as _exit_stats
                _xs = _exit_stats(row.to_dict())
                _p2 = float(((_xs or {}).get("peak") or {}).get("p_ge", {}).get("2"))
                p2x_cell = f"{_p2*100:>4.0f}%"
            except Exception:
                p2x_cell = "  n/a"
            # Round-trip crossing cost as a share of this pick's own reward —
            # the key this table is sorted by. Measured 0.7-1.7% for a single
            # leg against 33% for a two-leg credit spread.
            _fr = row.get("friction_pct")
            try:
                cost_cell = f"{float(_fr)*100:>4.0f}%" if _fr is not None else "  n/a"
            except (TypeError, ValueError):
                cost_cell = "  n/a"
            if HAS_ENHANCED_CLI and row.get("verdict_passed") is False:
                cost_cell = fmt.style(cost_cell, "warn")
            line = (
                f"{rank:<5} {str(row.get('symbol','')):<7} {str(row.get('type','')):<5} "
                f"{row.get('strike', 0):>7.1f} {str(row.get('expiration', '')):<12} "
                f"{dte_val:>4} {delta:>6.2f} {iv_pct*100:>5.0f}% {pop*100:>5.1f}% "
                f"${prem:>6.2f} {net_cell} {cost_cell:>5} {p2x_cell:>5} "
                f"{_style_verdict(decision)}  {drivers}"
            )
            print(line)
            rank += 1
            printed_any = True
        print(ui.rule(width) if HAS_ENHANCED_CLI else sep)

    if not printed_any:
        print("No contracts matched any DTE bucket.")
    total = rank - 1
    if rejected and total:
        msg = (f"{rejected} of {total} ranked pick{'s' if total != 1 else ''} "
               f"do not clear their round-trip cost by net EV (Call = SKIP/INDET). "
               f"Ranked by net-of-cost EV among picks that clear the "
               f"friction gate (Cost column), not by Score.")
        print("\n" + (fmt.style(msg, "warn") if HAS_ENHANCED_CLI else msg))
    print(f"\nTop {n} contracts shown. Run with --export csv to save full results.")


def _per_risk_structure_cell(row, label: str) -> str:
    """`label` plus the strikes that identify the position, e.g. "Bull Put 395/390".

    Reads whichever strike columns the row actually carries, so one renderer
    serves single legs, credit spreads and iron condors.
    """
    def num(key):
        try:
            v = row.get(key)
            return None if v is None or pd.isna(v) else float(v)
        except (TypeError, ValueError):
            return None

    short_s, long_s = num("short_strike"), num("long_strike")
    if short_s is not None and long_s is not None:
        return f"{label} {short_s:g}/{long_s:g}"
    sp, sc = num("short_put_strike"), num("short_call_strike")
    if sp is not None and sc is not None:
        return f"{label} {sp:g}/{sc:g}"
    k = num("strike")
    if k is not None:
        return f"{label} {k:g}"
    return label


def _per_risk_worth(row):
    """(cost fraction, breakeven margin, grade, sigma) for one candidate.

    Delegates to `worth.assess` — the same grader behind every card — so this
    table cannot report a different verdict than the card above it.

    `sigma` is net EV in error bars, and it is returned because the GRADE is
    too coarse to carry it. Once the error bar was measured, every
    short-premium row graded THIN — correctly, since no single trade's edge
    clears its own vol-forecast uncertainty — while the ratio behind it still
    ranged -0.71 to +0.95 across 65 live rows. Collapsing that into one label
    left the operator nothing to compare, which is lost information rather
    than honesty.
    """
    try:
        from .worth import assess
        from .candidate_verdict import win_rates_from_ledger
        r = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        w = assess(r, historical_win_rate=win_rates_from_ledger().get(
            r.get("strategy_name")))
        return w.friction, w.breakeven_margin, w.grade, w.sigma
    except Exception:
        return None, None, "", None


def print_per_risk_table(df, label_fn, budget: Optional[float] = None,
                         max_rows: Optional[int] = None,
                         match_board: bool = False) -> None:
    """Every candidate on ONE axis: reward per dollar of capital at risk.

    Raw premium and raw `ev_per_contract` are per contract, so a $34,680
    cash-secured put beats a $127 spread by construction and the two cannot be
    compared at all. Dividing by each candidate's own capital at risk — the
    same quantity the budget filter and the ledger gate on — is what makes a
    small budget and a large one answerable by the same board.

    Worth showing even with no budget set: the axis is what makes two
    differently sized candidates comparable, and size did not buy better
    outcomes in this book (877 closed trades, no monotonic relationship;
    credit structures +16.0% at $250-500 against -0.3% above $15,000).

    DISPLAY-ONLY, and deliberately a separate table rather than three more
    columns on the board:

    * the board keeps its cost-survival ordering and is not touched. This
      table reprints that same order and numbers it `#`, never re-sorting by
      `Net EV/$risk` — that would be a ranking claim, and ranking was
      disproven out of sample at Wilcoxon p=0.89;
    * the single-leg board header is already ~146 characters against a width
      clamp of 60-120, so widening it further was not viable.

    `label_fn` must be the SAME function `_budget_board` sized the rows with,
    so the Structure column can never name a different strategy than the one
    whose risk definition produced the Risk cell.

    `match_board=True` selects through `comparison_rows` — the SAME function
    the board itself renders from — so the two tables cannot disagree about
    which candidates they are numbering. Taking the frame's first N instead
    was wrong: the board sorts by `quality_score` before capping, so `#1` here
    named a different contract than `#1` there, and past 10 survivors the two
    tables listed different sets entirely.

    Single-leg boards pass `match_board`; the spread and condor reports
    iterate every row in frame order and pass nothing. `max_rows` remains for
    a caller that wants a plain cap. When rows are dropped the table says so —
    at a budget, a silent truncation reads as "only 10 fit".

    Prints nothing at all for a frame that was never annotated — a header over
    an empty table would imply the axis had been computed when it had not.
    """
    if df is None or len(df) == 0 or "capital_at_risk" not in getattr(df, "columns", []):
        return
    total = len(df)
    if match_board:
        df = comparison_rows(df)
    elif max_rows is not None and total > max_rows:
        df = df.head(max_rows)
    hidden = total - len(df)

    width = get_display_width()
    title = "PER DOLLAR OF CAPITAL AT RISK"
    if budget is not None and budget > 0:
        title += f"  —  budget ${budget:,.0f}"
    print()
    print(("  " + fmt.style(title, 'label', bold=True)) if HAS_ENHANCED_CLI
          else "  " + title)
    note = ("the board's own order, reprinted on a common axis — "
            "not a ranking, and no row is a recommendation")
    caveat = ("no single trade's edge clears its own vol-forecast uncertainty "
              "— compare Edge/err between rows, do not read it as a verdict")
    print("  " + (fmt.style(note, 'muted') if HAS_ENHANCED_CLI else note))
    print("  " + (fmt.style(caveat, 'muted') if HAS_ENHANCED_CLI else caveat))
    header = (f"  {'#':<4} {'Ticker':<7} {'Structure':<22} {'Risk':>9} "
              f"{'Rwd/$risk':>10} {'EV/$risk':>9} {'Edge/err':>9} "
              f"{'Cost%':>6} {'Breakeven':>10}  WORTH")
    print(fmt.style(header, 'label', bold=True) if HAS_ENHANCED_CLI else header)
    print("  " + (fmt.draw_separator(width - 2) if HAS_ENHANCED_CLI
                  else "-" * (width - 2)))

    def cell(value, fn):
        """Format, or "n/a". None means NOT ANSWERABLE and must never read as
        a zero — `budget_view.per_risk` returns None precisely so a blank cell
        stays distinguishable from an answer of zero."""
        try:
            if value is None:
                return "n/a"
            v = float(value)
            if v != v:  # NaN — a pandas upcast, not an answer
                return "n/a"
            return fn(v)
        except (TypeError, ValueError):
            return "n/a"

    for i in range(len(df)):
        row = df.iloc[i]
        try:
            label = str(label_fn(row))
        except Exception:
            label = ""
        struct = _per_risk_structure_cell(row, label)[:22]
        friction, be_margin, grade, sigma = _per_risk_worth(row)
        risk_txt = cell(row.get("capital_at_risk"), lambda v: f"${v:,.0f}")
        # Three decimals, not two. A credit spread returns ~0.60 on risk but a
        # cash-secured put returns ~0.006, and at two decimals every short put
        # on the board collapses to 0.01 — erasing the very difference the
        # axis exists to show. One format has to serve both regimes.
        rwd_txt = cell(row.get("reward_per_risk"), lambda v: f"{v:.3f}")
        ev_txt = cell(row.get("net_ev_per_risk"), lambda v: f"{v:+.3f}")
        # Net EV in error bars. Shown as a NUMBER because the grade beside it
        # is THIN on almost everything now; this is what still discriminates.
        sig_txt = cell(sigma, lambda v: f"{v:+.2f}")
        cost_txt = cell(friction, lambda v: f"{v*100:.0f}%")
        be_txt = cell(be_margin, lambda v: f"{v*100:+.0f}%")
        ev_cell = ev_txt
        if HAS_ENHANCED_CLI and ev_txt != "n/a":
            ev_cell = fmt.style_sign(f"{ev_txt:>9}", float(row.get("net_ev_per_risk")))
        line = (f"  {i + 1:<4} {str(row.get('symbol') or ''):<7} {struct:<22} "
                f"{risk_txt:>9} {rwd_txt:>10} "
                f"{ev_cell if HAS_ENHANCED_CLI and ev_txt != 'n/a' else f'{ev_txt:>9}'} "
                f"{sig_txt:>9} {cost_txt:>6} {be_txt:>10}  {grade}")
        print(line)

    if hidden:
        tail = (f"… {hidden} more candidate{'s' if hidden != 1 else ''} fit "
                f"but are not listed — the board shows {len(df)}.")
        print("  " + (fmt.style(tail, 'muted') if HAS_ENHANCED_CLI else tail))


def format_decision_zone(row: pd.Series, config: Optional[Dict] = None) -> list:
    """Bright three-line decision zone: VERDICT (EV sign), WORTH, DO (action).

    Consolidates the EV-after-cost read and the entry/target/stop plan into the
    lines the eye should land on first. Every figure here also appears in the
    supporting rows / order ticket, so nothing here is its sole source.

    VERDICT gives the sign of the edge; WORTH gives its size relative to its own
    uncertainty and its trading cost. The sign alone was never enough to answer
    "is this worth buying" — `+$9/ct` and `+$880/ct` both read POSITIVE.
    """
    config = config or {}

    # --- VERDICT: net EV (sign-colored) + cheap/rich vs surface + VRP ---
    # `ev_per_contract` is NaN by design when the EV was refused — HV missing,
    # or a realized/implied vol gap too wide for both to describe one market.
    # That is an absent basis, not a zero edge, and rendering it through the
    # sign test printed "FLAT EV +nan/ct": the same row `_verdict_for_row`
    # calls INDETERMINATE was reading on screen as a neutral verdict.
    ev_raw = row.get("ev_per_contract", None)
    try:
        ev = float(ev_raw)
    except (TypeError, ValueError):
        ev = float("nan")
    if math.isnan(ev):
        ev_text = "EV UNAVAILABLE (no trustworthy vol basis)"
        ev_cell = fmt.style(ev_text, "muted") if HAS_ENHANCED_CLI else ev_text
    else:
        sign_word = "POSITIVE" if ev > 0 else ("NEGATIVE" if ev < 0 else "FLAT")
        ev_text = f"{sign_word} EV {ev:+.0f}/ct"
        ev_cell = fmt.style_sign(ev_text, ev) if HAS_ENHANCED_CLI else ev_text

    extras = []
    surf = row.get("iv_surface_residual", None)
    if surf is not None and pd.notna(surf):
        # Same ±0.15 deadband the Thesis/Quant-read lines use, so VERDICT
        # never contradicts the detail below it.
        if float(surf) < -0.15:
            extras.append("CHEAP vs surface")
        elif float(surf) > 0.15:
            extras.append("RICH vs surface")
    vrp = row.get("vrp_regime", None)
    if vrp:
        extras.append(f"VRP {vrp}")

    # Exit-aware summary (compact mode's only sight of it; the full detail
    # rows carry the complete Exit plan / Peak odds breakdown). Cached, so
    # this costs one dict lookup when the detail rows already simmed it.
    try:
        from src.pick_context import exit_stats as _exit_stats
        _xs = _exit_stats(row.to_dict() if hasattr(row, "to_dict") else dict(row))
        if _xs:
            extras.append(f"P(profit) {_xs['p_profit_touch']:.0%}")
            _p2 = float((_xs.get("peak") or {}).get("p_ge", {}).get("2", 0))
            extras.append(f"P2× {_p2:.0%}")
    except Exception:
        pass

    if HAS_ENHANCED_CLI:
        verdict = ui.kv_line("VERDICT", [ev_cell] + extras)
    else:
        verdict = "  VERDICT    " + "  ".join([ev_text] + extras)

    # --- DO: real entry/target/stop levels (reuse the Plan-block math) ---
    #
    # Withheld unless the card can actually justify an order. This line used to
    # print unconditionally: a live scan on 2026-08-09 had seven of nine cards
    # reading NEGATIVE EV and all nine printing "DO BUY 1 @ $x", so the card
    # said "pass or restructure" on one row and handed over a limit price on
    # the next. An absent EV basis is not a green light either — there is
    # nothing to justify the order with.
    # --- WORTH: how far the edge clears its own bar, and what limits it ---
    _wt = worth_text(row)
    worth_line = None
    if _wt:
        worth_line = (ui.kv_line("WORTH", [_wt]) if HAS_ENHANCED_CLI
                      else "  WORTH      " + _wt)

    if math.isnan(ev):
        no_do = ("DO         no order — EV has no trustworthy vol basis on "
                 "this contract")
        do = ("  " + fmt.style(no_do, 'muted')
              if HAS_ENHANCED_CLI else "  " + no_do)
        return [x for x in (verdict, worth_line, do) if x]

    try:
        from .utils import is_short_position
    except ImportError:
        from utils import is_short_position
    is_short = is_short_position(str(row.get("strategy_name", "")))
    verb = "SELL" if is_short else "BUY"

    if HAS_ENHANCED_CLI:
        lvl = calculate_entry_exit_levels(row, config)
        entry = float(lvl["entry_price"])
        tgt = float(lvl["profit_target"])
        stop = float(lvl["stop_loss"])
    else:
        entry = float(row.get("premium", 0) or 0)
        tgt = entry * 2.0
        stop = entry * 0.5

    tgt_pct = (tgt / entry - 1) * 100 if entry else 0.0
    stop_pct = (stop / entry - 1) * 100 if entry else 0.0
    do_text = (f"{verb} 1 @ ${entry:.2f}  ·  tgt ${tgt:.2f} ({tgt_pct:+.0f}%)"
               f"  ·  stop ${stop:.2f} ({stop_pct:+.0f}%)")
    if HAS_ENHANCED_CLI:
        do_line = ui.kv_line("DO", fmt.style(do_text, 'accent'))
    else:
        do_line = "  DO         " + do_text

    # Optional Walk-Away Limit price when live bid/ask quotes are present
    limit_line = None
    try:
        bid_v = float(row.get("bid") or 0.0)
        ask_v = float(row.get("ask") or 0.0)
        if bid_v > 0 and ask_v >= bid_v:
            from .structure.execution_plan import build_walk_away_ladder

            mid_v = 0.5 * (bid_v + ask_v)
            p_cross = bid_v if is_short else ask_v
            half_sp = max(0.0, 0.5 * (ask_v - bid_v))
            ev_gross_ps = mid_v + (float(ev) / 100.0) + half_sp
            lad = build_walk_away_ladder(
                structure=str(row.get("strategy_name") or "Option"),
                is_credit=is_short,
                p_mid=mid_v,
                p_cross=p_cross,
                ev_view_gross_per_share=ev_gross_ps,
                exit_half_spread_per_share=half_sp,
            )
            lim_txt = f"mid ${lad.p_mid:.2f} → step ${lad.p_step25:.2f} → abort ${lad.p_walk:.2f}"
            limit_line = (
                ui.kv_line("LIMIT", fmt.style(lim_txt, "muted"))
                if HAS_ENHANCED_CLI
                else "  LIMIT      " + lim_txt
            )
    except Exception:
        limit_line = None

    return [x for x in (verdict, worth_line, do_line, limit_line) if x]


_CAL_CACHE: Dict[str, Any] = {}


def _load_calibration() -> None:
    """Load the shipped model once per process, or record that there is none."""
    if "model" in _CAL_CACHE:
        return
    try:
        from . import pop_calibration as _pcal
        model = _pcal.load_model()
        rel = pd.DataFrame()
        if model is not None:
            import json
            with open(_pcal.DEFAULT_MODEL_PATH) as fh:
                rel = pd.DataFrame(json.load(fh).get("reliability", []))
        # Pass the LIVE closed count so the stamp can say how far behind the
        # shipped model is. The training count is frozen at the last
        # `--calibrate` while the book keeps closing trades, and without this
        # the reader sees two different numbers with no way to reconcile them.
        _closed_now = None
        try:
            from .paths import repo_path
            from .pop_calibration import load_training_set
            # repo_path, not `candidate_record.DEFAULT_DB_PATH` — that one
            # points at data/candidates.db, a different database entirely.
            _closed_now = len(load_training_set(repo_path("paper_trades.db")))
        except Exception:
            _closed_now = None
        _CAL_CACHE.update(model=model, rel=rel, mod=_pcal,
                          stamp=_pcal.provenance(closed_now=_closed_now))
    except Exception:
        _CAL_CACHE.update(model=None, rel=None, mod=None, stamp=None)


def _calibrated_pop(row) -> Optional[float]:
    """The calibrated probability for one board row, or None."""
    _load_calibration()
    model, mod = _CAL_CACHE.get("model"), _CAL_CACHE.get("mod")
    if model is None or mod is None:
        return None
    try:
        data = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        return mod.probability_for(data, model)
    except Exception:
        return None


def _calibrated_pop_line(row) -> Optional[str]:
    """The calibrated probability line for one pick, or None to draw nothing.

    Loaded once per process. `load_model` returns None for an artifact that
    failed its reliability guard, so a refused model cannot reach a board —
    and there is deliberately NO fallback to `pop_score`, whose silent
    substitution is how `quality_score` ranked these boards unnoticed.
    """
    _load_calibration()
    model, rel, mod = _CAL_CACHE["model"], _CAL_CACHE["rel"], _CAL_CACHE["mod"]
    if model is None or mod is None:
        return None
    try:
        data = row.to_dict() if hasattr(row, "to_dict") else dict(row)
        return mod.describe_row(data, model, rel)
    except Exception:
        return None


def format_analysis_lines(row: pd.Series, chain_iv_median: float, mode: str) -> list:
    """Return themed sub-lines for analysis."""
    INDENT = "         "
    lines = []

    # --- Line 1: Valuation — IV bar, PoP, RR/RoR, EV, Quality ---
    val = []

    iv = row.get("impliedVolatility", pd.NA)
    if pd.notna(iv) and math.isfinite(iv):
        if HAS_ENHANCED_CLI:
            iv_pct = row.get("iv_percentile_30", row.get("iv_percentile", 0.5)) or 0.5
            hv = row.get("hv_30d", 0) or 0
            iv_conf = row.get("iv_confidence", "")
            val.append(fmt.format_iv_rank_bar(iv_pct, hv, float(iv), iv_confidence=iv_conf))
        else:
            rel = "\u2248" if abs(float(iv) - chain_iv_median) <= 0.02 else ("above" if iv > chain_iv_median else "below")
            val.append(f"IV: {format_pct(iv)} ({rel} median)")

    pop = row.get("prob_profit", pd.NA)
    if pd.notna(pop) and math.isfinite(pop):
        if HAS_ENHANCED_CLI:
            pop_str = fmt.format_pop(float(pop))
            prob_touch = row.get("prob_touch", None)
            if prob_touch is not None and pd.notna(prob_touch) and float(prob_touch) > 0:
                pot_str = fmt.format_pop(float(prob_touch))
                val.append(f"PoP(exp): {pop_str}  PoT(touch): {pot_str}")
            else:
                val.append(f"PoP: {pop_str}")
        else:
            val.append(f"PoP: {format_pct(pop)}")

    # The calibrated probability, beside the model one. Draws NOTHING unless a
    # model was fitted AND cleared its own out-of-sample reliability guard AND
    # this row lands in a bucket that guard actually checked. See
    # src/pop_calibration.py; refit with scripts.pop_calibration_report.
    cal = _calibrated_pop_line(row)
    if cal:
        val.append(fmt.style(cal, 'muted'))

    if mode == "Premium Selling":
        ror = row.get("return_on_risk", pd.NA)
        if pd.notna(ror):
            val.append(f"RoR: {format_pct(ror)}")
    else:
        rr = row.get("rr_ratio", pd.NA)
        if pd.notna(rr):
            rr_str = fmt.format_rr(float(rr)) if HAS_ENHANCED_CLI else f"{float(rr):.1f}x"
            val.append(f"RR: {rr_str}")

    ev = row.get("ev_per_contract", pd.NA)
    if pd.notna(ev) and math.isfinite(float(ev)):
        _ml = float(row.get("max_loss", 0) or 0)
        ev_str = fmt.format_ev(float(ev), max_loss=_ml) if HAS_ENHANCED_CLI else f"${float(ev):.0f}"
        val.append(f"EV: {ev_str}")

    quality = row.get('quality_score', 0.0)
    drivers = row.get("score_drivers", "")
    if HAS_ENHANCED_CLI:
        # Was `Quality: ★★★☆☆`, a second star rating on the same card. Stars
        # read as a verdict; this number is hygiene at best and anti-predictive
        # at worst (-0.131 on long calls). Printed plainly, and lower case, so
        # it stops competing with WORTH for the reader's eye. The drivers stay
        # — knowing WHICH components fired is the useful part.
        q_str = fmt.style(f"score {quality:.2f}", 'muted')
        if drivers:
            q_str += f"  {fmt.colorize(f'[{drivers}]', fmt.Colors.DIM)}"
        val.append(q_str)
    else:
        val.append(f"score {quality:.2f}" + (f"  [{drivers}]" if drivers else ""))

    if val:
        lines.append(ui.kv_line("Valuation", val) if HAS_ENHANCED_CLI
                     else f"    Valuation: {'  '.join(val)}")

    # --- Line 2: Flow & Momentum — PCR, Momentum, Sentiment, Seasonality ---
    flow = []

    pcr = row.get("pcr", pd.NA)
    if pd.notna(pcr):
        pcr_signal = row.get("pcr_signal", "")
        pcr_str = f"PCR: {float(pcr):.2f}"
        if pcr_signal:
            pcr_str += f" ({pcr_signal})"
        # PCR flow signal is informational, not a P&L sign — render neutral.
        flow.append(pcr_str)

    rsi = row.get("rsi_14", pd.NA)
    ret5 = row.get("ret_5d", pd.NA)
    if pd.notna(rsi) and pd.notna(ret5):
        flow.append(f"Momentum: RSI {float(rsi):.0f}, 5d {format_pct(ret5)}")

    sentiment = row.get("sentiment_tag", "Neutral")
    # Sentiment tag is context, not a directional sign — render neutral.
    flow.append(f"Sentiment: {sentiment}")

    if pd.notna(row.get("seasonal_win_rate")):
        win_rate = row["seasonal_win_rate"]
        current_month_name = datetime.now().strftime("%b")
        flow.append(f"{current_month_name} Hist: {win_rate:.0%}")

    if flow:
        lines.append(ui.kv_line("Flow", flow) if HAS_ENHANCED_CLI
                     else f"{INDENT}Flow:      {'  '.join(flow)}")

    # --- Line 3: Context — Stock price, DTE, BE move, Term structure ---
    ctx = []

    stock_price = row.get('underlying', 0.0)
    dte = int(row.get('T_years', 0) * 365)
    be_dist = row.get('be_dist_pct', pd.NA)
    stock_dte_str = f"Stock: {format_money(stock_price)} | DTE: {dte}d"
    if pd.notna(be_dist) and math.isfinite(float(be_dist)):
        stock_dte_str += f" | BE move: {float(be_dist):.1f}%"
    ctx.append(stock_dte_str)

    tss = row.get("term_structure_spread", None)
    if tss is not None and pd.notna(tss):
        ts_label = "CONTANGO" if tss > 0.02 else ("BACKWARDATION" if tss < -0.02 else "FLAT")
        # Term structure regime is informational, not a P&L sign — neutral.
        ctx.append(f"Term: {ts_label} ({tss:+.1%})")

    if ctx:
        lines.append(ui.kv_line("Context", ctx) if HAS_ENHANCED_CLI
                     else f"{INDENT}Context:   {'  '.join(ctx)}")

    # --- Line 4: Earnings (conditional) ---
    if row.get("Earnings Play") == "YES":
        earn = []
        underpriced_status = "Underpriced" if row.get("is_underpriced") else "Overpriced"
        earn.append(f"YES ({underpriced_status})")

        if pd.notna(row.get("implied_earnings_move")):
            try:
                imp = float(row["implied_earnings_move"])
                hist = row.get("hist_earnings_move")
                beat = row.get("earnings_beat_rate")
                cheap = row.get("earnings_iv_cheap")
                earn.append(f"Implied Move: \u00b1{imp:.1%}")
                if hist is not None and pd.notna(hist):
                    earn.append(f"Hist Avg: \u00b1{float(hist):.1%}")
                if beat is not None and pd.notna(beat):
                    earn.append(f"Beat Rate: {float(beat):.0%}")
                if cheap is not None and pd.notna(cheap):
                    lbl = "CHEAP" if cheap else "RICH"
                    if HAS_ENHANCED_CLI:
                        color = fmt.Colors.GREEN if cheap else fmt.Colors.RED
                        earn.append(f"IV {fmt.colorize(lbl, color)}")
                    else:
                        earn.append(f"IV {lbl}")
            except Exception:
                pass

        lines.append(ui.kv_line("Earnings", earn) if HAS_ENHANCED_CLI
                     else f"{INDENT}Earnings:  {'  '.join(earn)}")

    # --- Line 5: Warnings (conditional) ---
    warns = []
    if row.get("gamma_ramp"):
        w = fmt.colorize("GAMMA RAMP", fmt.Colors.BRIGHT_RED, bold=True) if HAS_ENHANCED_CLI else "GAMMA RAMP"
        warns.append(w)
    if row.get("decay_warning"):
        w = fmt.format_warning("HIGH DECAY RISK") if HAS_ENHANCED_CLI else "HIGH DECAY RISK"
        warns.append(w)
    if row.get("sr_warning"):
        w = fmt.colorize(row["sr_warning"], fmt.Colors.BRIGHT_RED) if HAS_ENHANCED_CLI else row["sr_warning"]
        warns.append(w)
    if row.get("oi_wall_warning"):
        w = fmt.colorize(row["oi_wall_warning"], fmt.Colors.BRIGHT_RED) if HAS_ENHANCED_CLI else row["oi_wall_warning"]
        warns.append(w)
    if row.get("squeeze_play"):
        warns.append(f"{fmt.GLYPHS['squeeze']} SQUEEZE PLAY")
    if row.get("macro_warning"):
        w = fmt.colorize(row["macro_warning"], fmt.Colors.BRIGHT_RED, bold=True) if HAS_ENHANCED_CLI else row["macro_warning"]
        warns.append(w)
    if row.get("max_pain_warning"):
        warns.append(row["max_pain_warning"])
    if row.get("yield_warning"):
        warns.append(row["yield_warning"])
    if row.get("high_premium_turnover"):
        warns.append(f"{fmt.GLYPHS['whale']} WHALE FLOW")

    if warns:
        lines.append(ui.kv_line("\u26a0 Warns", warns) if HAS_ENHANCED_CLI
                     else f"{INDENT}\u26a0 Warns:   {'  '.join(warns)}")

    # --- Decision context: own-history analogs, events-in-window, cohort tag,
    #     book overlap, flow/insider overlays (display only; failure-safe) ---
    try:
        from src.pick_context import context_lines as _ctx_lines
        from src.pick_context import cost_line as _cost_line
        from src.pick_context import exit_lines as _exit_lines
        from src.candidate_verdict import win_rates_from_ledger as _wr
        # What it costs to trade this, ahead of everything else in the block:
        # crossing cost was invisible across 907 logged trades and is the
        # largest measured term in whether a structure can win at all.
        _cost = _cost_line(dict(row), win_rates=_wr())
        for _cl in ([_cost] if _cost else []) + _ctx_lines(dict(row), mode=mode) + _exit_lines(dict(row)):
            if HAS_ENHANCED_CLI and ":" in _cl:
                _lab, _rest = _cl.split(":", 1)
                lines.append(ui.kv_line(_lab.strip(), _rest.strip()))
            else:
                lines.append(f"{INDENT}{_cl}")
    except Exception:
        pass

    return lines


def format_analysis_row(row: pd.Series, chain_iv_median: float, mode: str) -> str:
    """Backward-compat wrapper: returns single pipe-delimited string."""
    return " | ".join(format_analysis_lines(row, chain_iv_median, mode)) or ""


def format_mechanics_lines(row: pd.Series) -> list:
    """Return themed sub-lines for market mechanics."""
    INDENT = "         "
    lines = []

    # --- Line 1: Liquidity & Cost ---
    liq = []

    vol = int(row.get('volume', 0))
    oi = int(row.get('openInterest', 0))
    if HAS_ENHANCED_CLI:
        liq.append(f"Vol: {fmt.colorize(str(vol), _vol_color(vol))}  OI: {fmt.colorize(str(oi), _oi_color(oi))}")
    else:
        liq.append(f"Vol: {vol}  OI: {oi}")

    sp = row.get("spread_pct", pd.NA)
    bid = row.get("bid", pd.NA)
    ask = row.get("ask", pd.NA)
    sp_val = float(sp) if pd.notna(sp) else 0.0
    # Spread fill interpretation
    if sp_val <= 0.03:
        sp_fill = "tight, should fill at mid"
    elif sp_val <= 0.08:
        sp_fill = "moderate, may need patience"
    elif sp_val <= 0.15:
        sp_fill = "wide, use limit orders"
    else:
        sp_fill = "very wide, fill uncertain"
    sp_dollar = ""
    if pd.notna(bid) and pd.notna(ask):
        sp_dollar = f" (${float(ask) - float(bid):.2f})"
    if HAS_ENHANCED_CLI:
        spread_str = f"Spread: {fmt.format_spread(sp_val)}{sp_dollar} — {sp_fill}"
        liq.append(spread_str)
    else:
        liq.append(f"Spread: {format_pct(sp)}{sp_dollar} — {sp_fill}")

    oi_chg = int(row.get("oi_change", 0) or 0)
    if oi_chg != 0:
        sign = "+" if oi_chg > 0 else ""
        oi_chg_str = f"OI \u0394: {sign}{oi_chg}"
        if HAS_ENHANCED_CLI:
            chg_color = fmt.Colors.GREEN if oi_chg > 0 else fmt.Colors.RED
            liq.append(fmt.colorize(oi_chg_str, chg_color))
        else:
            liq.append(oi_chg_str)

    cost = row.get('premium', 0.0) * 100
    if HAS_ENHANCED_CLI:
        liq.append(f"Cost: {fmt.format_money(cost)}")
    else:
        liq.append(f"Cost: {format_money(cost)}")

    # Data-quality: surface quote freshness only when it is NOT fresh.
    freshness = row.get("quote_freshness", None)
    if freshness in ("delayed", "stale", "unknown"):
        age = row.get("quote_age_min", None)
        if freshness == "unknown" or age is None or pd.isna(age):
            fresh_txt = "⚠ quote age unknown"
        else:
            fresh_txt = f"⚠ quote {int(round(float(age)))}m old"
        if freshness == "stale":
            fresh_txt = "⚠ STALE — " + fresh_txt.replace("⚠ ", "")
        if HAS_ENHANCED_CLI:
            color = fmt.Colors.RED if freshness == "stale" else fmt.Colors.YELLOW
            liq.append(fmt.colorize(fresh_txt, color))
        else:
            liq.append(fresh_txt)

    if liq:
        lines.append(ui.kv_line("Liquidity", liq) if HAS_ENHANCED_CLI
                     else f"    Liquidity: {'  '.join(liq)}")

    # --- Line 2: Greeks ---
    grk = []

    d = row.get("delta", pd.NA)
    if pd.notna(d) and math.isfinite(d):
        opt_type = row.get("type", "call")
        if HAS_ENHANCED_CLI:
            grk.append(f"\u0394 {fmt.format_delta(d, is_call=(opt_type.lower() == 'call'))}")
        else:
            grk.append(f"\u0394 {d:+.2f}")

    gamma = row.get("gamma", pd.NA)
    vega = row.get("vega", pd.NA)
    theta = row.get("theta", pd.NA)
    vega_dollar = row.get("vega_dollar", pd.NA)
    if pd.notna(gamma) and pd.notna(vega) and pd.notna(theta):
        if HAS_ENHANCED_CLI:
            premium = float(row.get("premium", 0) or 0)
            daily_bleed_pct = abs(float(theta)) / premium * 100 if premium > 0 else 0
            if daily_bleed_pct > 5:
                theta_color = fmt.Colors.RED
            elif daily_bleed_pct > 2:
                theta_color = fmt.Colors.YELLOW
            else:
                theta_color = fmt.Colors.GREEN
            gamma_color = fmt.Colors.GREEN if gamma > 0.05 else (fmt.Colors.DIM if gamma < 0.01 else fmt.Colors.YELLOW)
            vega_color = fmt.Colors.CYAN if vega > 0.10 else fmt.Colors.DIM
            grk.append(fmt.colorize(f"\u0393 {gamma:.3f}", gamma_color))
            grk.append(fmt.colorize(f"V {vega:.2f}", vega_color))
            grk.append(fmt.colorize(f"\u0398 {theta:.2f}", theta_color))
        else:
            grk.append(f"\u0393 {gamma:.3f}")
            grk.append(f"V {vega:.2f}")
            grk.append(f"\u0398 {theta:.2f}")
        if pd.notna(vega_dollar):
            grk.append(f"V$: ${float(vega_dollar):.0f}")

    charm = row.get("charm", None)
    vanna = row.get("vanna", None)
    if charm is not None and pd.notna(charm) and abs(float(charm)) > 0.001:
        grk.append(f"Charm: {float(charm):.4f}/d")
    if vanna is not None and pd.notna(vanna) and abs(float(vanna)) > 0.01:
        grk.append(f"Vanna: {float(vanna):.3f}")

    # IV cross-check provenance: verified vs corrected vs unsolvable.
    if "iv_verified" in row.index:
        iv_ver = row.get("iv_verified", None)
        if bool(row.get("iv_corrected", False)):
            yh = row.get("iv_yahoo", None)
            sv = row.get("iv_solved", None)
            if pd.notna(yh) and pd.notna(sv):
                iv_txt = f"IV corrected (yahoo {float(yh)*100:.0f}% → solved {float(sv)*100:.0f}%)"
            else:
                iv_txt = "IV corrected"
            grk.append(fmt.colorize(iv_txt, fmt.Colors.YELLOW) if HAS_ENHANCED_CLI else iv_txt)
        elif iv_ver is True:
            grk.append(fmt.colorize("IV verified ✓", fmt.Colors.GREEN) if HAS_ENHANCED_CLI else "IV verified ✓")

    if grk:
        lines.append(ui.kv_line("Greeks", grk) if HAS_ENHANCED_CLI
                     else f"{INDENT}Greeks:    {'  '.join(grk)}")

    # --- Line 3: Yield & Decay (conditional) ---
    yld = []

    ann_ret = row.get("annualized_return", pd.NA)
    if pd.notna(ann_ret) and math.isfinite(float(ann_ret)) and float(ann_ret) > 0:
        ann_str = f"Ann: {float(ann_ret):.1%}"
        yld.append(fmt.colorize(ann_str, fmt.Colors.DIM) if HAS_ENHANCED_CLI else ann_str)

    theta_val = row.get("theta", pd.NA)
    premium_val = row.get("premium", 0.0) or 0.0
    dte_val = float(row.get("T_years", 0) or 0) * 365
    if pd.notna(theta_val) and math.isfinite(float(theta_val)) and premium_val > 0:
        daily_bleed = abs(float(theta_val))
        daily_bleed_pct = daily_bleed / premium_val * 100
        bleed_str = f"\u0398 bleed: -${daily_bleed:.2f}/day ({daily_bleed_pct:.1f}%/day)"
        if HAS_ENHANCED_CLI:
            if dte_val < 14 and daily_bleed_pct > 5:
                bleed_str += " " + fmt.colorize("\u26a0 ACCELERATING", fmt.Colors.BRIGHT_RED)
            elif daily_bleed_pct > 2:
                bleed_str += " " + fmt.colorize("HIGH DECAY", fmt.Colors.YELLOW)
        else:
            if dte_val < 14 and daily_bleed_pct > 5:
                bleed_str += " \u26a0 ACCELERATING"
            elif daily_bleed_pct > 2:
                bleed_str += " HIGH DECAY"
        yld.append(bleed_str)

    if yld:
        lines.append(ui.kv_line("Yield", yld) if HAS_ENHANCED_CLI
                     else f"{INDENT}Yield:     {'  '.join(yld)}")

    return lines


def format_mechanics_row(row: pd.Series) -> str:
    """Backward-compat wrapper: returns single pipe-delimited string."""
    return " | ".join(format_mechanics_lines(row)) or ""


def print_order_ticket(row: pd.Series, config: Optional[Dict] = None, account_size: Optional[float] = None) -> None:
    """Print a broker-ready order ticket block for a single option pick."""
    if not HAS_ENHANCED_CLI:
        return

    symbol = str(row.get("symbol", "???"))
    opt_type = str(row.get("type", "call")).lower()
    strike = float(row.get("strike", 0))
    expiry = str(row.get("expiration", ""))[:10]
    bid = float(row.get("bid", 0) or 0)
    ask = float(row.get("ask", 0) or 0)
    premium = float(row.get("premium", 0) or 0)

    occ = generate_occ_symbol(symbol, expiry, strike, opt_type)

    # Human-readable contract description
    try:
        exp_dt = datetime.strptime(expiry, "%Y-%m-%d")
        exp_human = exp_dt.strftime("%b %d %Y")
    except Exception:
        exp_human = expiry
    type_label = "Call" if opt_type.startswith("c") else "Put"
    desc = f"{symbol} {exp_human} ${strike:.2f} {type_label}"

    # Mid price and spread
    mid = (bid + ask) / 2 if (bid > 0 and ask > 0) else premium
    spread_abs = ask - bid if (bid > 0 and ask > 0) else 0
    spread_pct = spread_abs / mid * 100 if mid > 0 else 0

    if spread_pct <= 3:
        fill_note = "tight, should fill at mid"
    elif spread_pct <= 8:
        fill_note = "moderate, may need patience"
    elif spread_pct <= 15:
        fill_note = "wide, use limit orders"
    else:
        fill_note = "very wide, fill uncertain"

    # Position sizing
    max_loss_per = mid * 100
    risk_pct = 0.02
    if config:
        risk_pct = config.get("entry_exit_rules", {}).get("position_risk_pct", 0.02)
    if account_size and account_size > 0 and max_loss_per > 0:
        contracts = max(1, int(account_size * risk_pct / max_loss_per))
        total_cost = mid * 100 * contracts
        sizing_line = f"Contracts: {contracts}  |  Total cost: ${total_cost:,.0f}  |  Max loss: ${total_cost:,.0f}"
    else:
        contracts = 1
        total_cost = mid * 100
        sizing_line = f"Cost (1 contract): ${total_cost:,.0f}  |  Max loss: ${total_cost:,.0f}"

    # Detect if this is a short/selling strategy (lazy import to avoid startup overhead)
    try:
        from .utils import is_short_position
    except ImportError:
        from utils import is_short_position
    _is_short_ticket = is_short_position(row.get('strategy_name', ''))

    # Entry/exit levels — pull from exit_rules (what's actually enforced by
    # update_positions), not legacy entry_exit_rules. Fall back to the old
    # keys if the new structure isn't present.
    _exit = (config or {}).get("exit_rules", {})
    _legacy = (config or {}).get("entry_exit_rules", {})
    if _is_short_ticket:
        # Context-aware short stops: premium × 2.0 (or strike breach, shown
        # as a note). Take-profit uses the long-DTE tier since the ticket is
        # at entry; it tightens on the way to expiry.
        _sp = _exit.get("short_premium", {})
        tp_pct = float(_sp.get("take_profit_ge_21_dte",
                               _legacy.get("profit_target_pct", 0.50)))
        prem_mult = float(_sp.get("stop_loss_premium_multiple", 2.0))
        sl_pct = prem_mult - 1.0
        target = mid * (1 - tp_pct)
        stop = mid * prem_mult
    else:
        _lo = _exit.get("long_option", {})
        tp_pct = float(_lo.get("take_profit",
                               _legacy.get("profit_target_pct", 0.50)))
        sl_pct = abs(float(_lo.get("stop_loss",
                                   -abs(_legacy.get("stop_loss_pct", 0.25)))))
        target = mid * (1 + tp_pct)
        stop = mid * (1 - sl_pct)

    # Build box
    width = get_display_width()

    lines = [
        fmt.style(f'BUY TO OPEN   {occ}', 'emph'),
        fmt.style(desc, 'muted'),
        f'Limit: ${mid:.2f} (mid)  |  Bid: ${bid:.2f}  Ask: ${ask:.2f}',
        f'Spread: ${spread_abs:.2f} ({spread_pct:.1f}%) \u2014 {fill_note}',
        sizing_line,
        f"Target: {fmt.style(f'${target:.2f} (+{tp_pct:.0%})', 'good')}  |  Stop: {fmt.style(f'${stop:.2f} (-{sl_pct:.0%})', 'bad')}",
    ]
    if _is_short_ticket:
        try:
            _strike = float(row.get('strike', 0))
        except (TypeError, ValueError):
            _strike = 0.0
        _opt_type = str(row.get('type', '')).lower()
        if _strike > 0 and _opt_type in ('call', 'put'):
            _dir = "above" if _opt_type == 'call' else "below"
            lines.append(fmt.style(f'Also closes on: strike breach (spot {_dir} ${_strike:.2f}) or 21 DTE', 'muted'))
        lines.append(fmt.style('TP tightens near expiry: 35% @ 7\u201321 DTE, 25% @ <7 DTE', 'muted'))

    print(ui.card("ORDER TICKET", lines, width, boxed=True, accent=True))


def _format_breakeven_line(row: pd.Series, arrow: str) -> str:
    """Format a breakeven vs expected-move ratio line for a single pick."""
    try:
        breakeven = row.get('breakeven', None)
        spot = float(row.get('underlying', 0) or 0)
        required_move = row.get('required_move', None)
        expected_move = row.get('expected_move', None)

        if breakeven is None or required_move is None or expected_move is None:
            return ""

        breakeven = float(breakeven)
        required_move = float(required_move)
        expected_move = float(expected_move)

        if spot <= 0 or expected_move <= 0:
            return ""

        req_pct = required_move / spot * 100
        em_pct = expected_move / spot * 100
        em_ratio = required_move / expected_move

        opt_type = str(row.get('type', 'call')).lower()
        sign = "+" if opt_type == 'call' else "-"

        if em_ratio < 0.75:
            label, color = "ACHIEVABLE", fmt.Colors.GREEN if HAS_ENHANCED_CLI else None
        elif em_ratio < 1.0:
            label, color = "FAIR", fmt.Colors.YELLOW if HAS_ENHANCED_CLI else None
        elif em_ratio < 1.5:
            label, color = "STRETCHED", fmt.Colors.YELLOW if HAS_ENHANCED_CLI else None
        else:
            label, color = "UNLIKELY", fmt.Colors.RED if HAS_ENHANCED_CLI else None

        prefix_sym = "\u26a0 " if em_ratio >= 1.0 else ""
        if HAS_ENHANCED_CLI and color:
            label_str = fmt.colorize(f"{prefix_sym}{label}", color)
        else:
            label_str = f"{prefix_sym}{label}"

        body = f"${breakeven:.2f} | Needs {sign}${required_move:.2f} ({sign}{req_pct:.1f}%)  1\u03c3 EM: ${expected_move:.2f} ({em_pct:.1f}%)  \u2192  {em_ratio:.1f}\u00d7 EM  {label_str}"
        if HAS_ENHANCED_CLI:
            return ui.kv_line("Breakeven", body)
        return f"    {arrow} Breakeven: {body}"
    except Exception:
        return ""


def _print_strategy_panel(df_picks: pd.DataFrame, width: int) -> None:
    """Print strategy classification mix panel before the bucket breakdown."""
    if not HAS_ENHANCED_CLI or df_picks.empty:
        return
    try:
        df_cat = categorize_by_strategy(df_picks)
    except Exception:
        return

    counts = df_cat['strategy_category'].value_counts()
    con_count = counts.get('CONSERVATIVE', 0)
    bal_count = counts.get('BALANCED', 0)
    agg_count = counts.get('AGGRESSIVE', 0)

    con_str = fmt.style(f"{con_count} Conservative", 'good' if con_count else 'muted')
    bal_str = fmt.style(f"{bal_count} Balanced", 'warn' if bal_count else 'muted')
    agg_str = fmt.style(f"{agg_count} Aggressive", 'bad' if agg_count else 'muted')

    print(ui.kv_line("Mix", [con_str, bal_str, agg_str]))

    # Best pick per category
    for cat, cat_style in [('CONSERVATIVE', 'good'), ('AGGRESSIVE', 'bad')]:
        sub = df_cat[df_cat['strategy_category'] == cat]
        if sub.empty:
            continue
        best = sub.loc[sub['quality_score'].idxmax()]
        sym = best.get('symbol', 'N/A')
        strike = best.get('strike', 0)
        opt_type = str(best.get('type', 'call')).upper()
        quality = best.get('quality_score', 0)
        pop = best.get('prob_profit', 0)
        rr = best.get('rr_ratio', 0)
        # WORTH pips, not stars: this callout names a "best" per bucket and
        # the composite has no standing to pick one.
        try:
            from .worth import assess as _wa
            stars = _wa(dict(best)).pips
        except Exception:
            stars = fmt.style(f"score {quality:.2f}", 'muted')
        thesis = generate_trade_thesis(best) if HAS_ENHANCED_CLI else ""
        thesis_short = thesis.split('|')[0].strip() if thesis else ""
        thesis_short = ui.clip(thesis_short, 40)
        label = "Best Cons" if cat == 'CONSERVATIVE' else "Best Aggr"
        pop_str = fmt.format_pop(float(pop))
        rr_str = fmt.format_rr(float(rr))
        print(ui.kv_line(label, [fmt.style(f"{sym} {opt_type} ${strike:.0f}", cat_style),
                                 stars, f"PoP {pop_str}", f"RR {rr_str}",
                                 fmt.style(f'"{thesis_short}"', 'muted')]))

    print()


def print_executive_summary(df_picks: pd.DataFrame, config: Dict, mode: str = "Discovery",
                            market_trend: str = "Unknown", volatility_regime: str = "Unknown",
                            macro_risk: bool = False, num_tickers: int = 0):
    """
    Print an executive summary with top picks and key warnings.

    Args:
        df_picks: DataFrame with all options
        config: Configuration dictionary
        mode: Scan mode
        market_trend: Market trend (Bullish/Bearish/Sideways)
        volatility_regime: VIX regime (Low/Normal/High)
        macro_risk: Whether macro risk is active
        num_tickers: Number of tickers scanned
    """
    if df_picks.empty:
        return

    # Gate BEFORE anything is shown. This block used to trust its caller, on a
    # comment asserting the rows had been gated upstream — a claim about
    # `run_scan`, and a false one. Every `gate_and_report` call there assigns
    # to a NEW name (`final_df`, `final_spreads`, `_gated`), so `picks` was
    # never itself replaced and the raw frame arrived here.
    #
    # A live 111-ticker scan on 2026-08-18 printed three XOM calls at -$78,
    # -$83 and -$67 EV under a heading saying CLEARED THE GATES, on a run whose
    # own board reported "219 refused — negative expected value after cost".
    # The heading makes the claim, so this function has to enforce it, for
    # every caller rather than one.
    _refused_n = 0
    try:
        from . import pick_ranking as _pr
        _res = _pr.gate_board(df_picks)
        _refused_n = len(_res.refused) if _res.refused is not None else 0
        df_picks = _res.kept
    except Exception:
        # Failure-safe like the rest of the scan path, but never silently: a
        # summary that could not gate must not keep asserting that it did.
        import logging as _lg
        _lg.getLogger(__name__).warning(
            "executive summary could not gate its rows; showing them ungated")

    if df_picks.empty:
        # An empty block under a positive heading reads as "nothing found"
        # when the truth is "everything was rejected". Different answers, and
        # an operator acts differently on each.
        width = get_display_width()
        print("\n" + ui.rule(width, title="CLEARED THE GATES"))
        _msg = (f"Nothing cleared — all {_refused_n} candidate"
                f"{'s were' if _refused_n != 1 else ' was'} refused."
                if _refused_n else "Nothing cleared the gates.")
        print("  " + (fmt.style(_msg, 'warn') if HAS_ENHANCED_CLI else _msg))
        return

    if not HAS_ENHANCED_CLI:
        # Fallback to simple summary
        print(f"\n{'='*80}")
        print(f"  SUMMARY: Found {len(df_picks)} opportunities")
        print(f"{'='*80}\n")
        return

    # Use new formatting
    width = get_display_width()

    # Honest evidence label for the predictive layer (read from artifacts).
    _banner_ctx = []
    try:
        from .evidence import format_evidence_banner
        _banner_ctx.append(fmt.style(format_evidence_banner(), 'muted'))
    except Exception:
        pass
    print("\n" + ui.banner("EXECUTIVE SUMMARY", _banner_ctx, width))

    # Market Context
    vix = get_vix_level()
    vix_str = f"{vix:.1f}" if vix else "N/A"

    context_parts = []
    if mode in ["Discovery", "Budget"]:
        context_parts.append(f"{mode} Scan ({num_tickers} tickers)")
    else:
        context_parts.append(mode)

    print("\n" + ui.rule(width, title="MARKET CONTEXT"))
    trend_color = fmt.Colors.GREEN if market_trend == "Bullish" else (
        fmt.Colors.RED if market_trend == "Bearish" else fmt.Colors.YELLOW
    )
    vol_color = fmt.Colors.GREEN if volatility_regime == "Low" else (
        fmt.Colors.RED if volatility_regime == "High" else fmt.Colors.YELLOW
    )

    # Data freshness
    _age_str = ""
    try:
        from .data_fetching import get_data_age_seconds
        _age_s = get_data_age_seconds()
        if _age_s is not None:
            _age_m = int(_age_s // 60)
            _age_color = fmt.Colors.GREEN if _age_m < 5 else (fmt.Colors.YELLOW if _age_m < 15 else fmt.Colors.RED)
            _age_str = f" | Data: {fmt.colorize(f'{_age_m}m old', _age_color)}"
    except Exception:
        pass

    print(f"   Trend: {fmt.colorize(market_trend, trend_color, bold=True)} | "
          f"VIX: {fmt.colorize(vix_str, vol_color)} ({volatility_regime}) | "
          f"Risk: {fmt.colorize('HIGH', fmt.Colors.RED, bold=True) if macro_risk else fmt.colorize('LOW', fmt.Colors.GREEN)}"
          f"{_age_str}")

    # Portfolio VaR
    try:
        from .portfolio_risk import RiskAggregator
        _agg = RiskAggregator(config=config)
        _var_data = _agg.calculate_portfolio_var(
            confidence=config.get("var_confidence", 0.95),
            n_simulations=config.get("var_n_simulations", 10_000),
        )
        if _var_data["n_positions"] > 0:
            print("\n" + ui.rule(width, title="PORTFOLIO RISK (OPEN POSITIONS)"))
            print(f"   {_var_data['n_positions']} open position(s)  |  "
                  f"{int(config.get('var_confidence', 0.95) * 100)}% 1-day VaR: ${_var_data['var_95']:,.0f}  |  "
                  f"CVaR: ${_var_data['cvar_95']:,.0f}  |  "
                  f"Expected P&L: {signed_usd(_var_data['mean_pnl'])}")
            _n_fb = int(_var_data.get("n_iv_fallback", 0) or 0)
            _n_pos = int(_var_data.get("n_positions", 0) or 0)
            if _n_fb > 0:
                _warn = (
                    f"{_n_fb} of {_n_pos} positions priced with fallback IV "
                    f"(σ={0.30:.2f}) — yfinance unavailable; Greeks & VaR may be stale. "
                    f"Re-run in a few minutes."
                )
                print("   " + fmt.format_warning(_warn))
    except Exception:
        pass

    # Three of what cleared the gates. Deliberately NOT "top 3": this block
    # ranked by `quality_score`, which measures -0.131 against return on
    # capital on long calls and whose top quintile lost $10,173 across the
    # book. No ordering beat it out of sample either (23 of 48 paired cells,
    # p=0.89), so the board no longer claims one; these are simply the first
    # three of what survived the gate applied at the top of this function.
    #
    # That gate is applied HERE rather than assumed of the caller — see the
    # note above the `gate_board` call at the top of this function for why
    # assuming it was wrong.
    print("\n" + ui.rule(width, title="CLEARED THE GATES"))

    top3 = df_picks.head(3)

    for i, (_, row) in enumerate(top3.iterrows(), 1):
        symbol = row.get('symbol', 'N/A')
        strike = row.get('strike', 0)
        opt_type = row.get('type', 'call').upper()
        premium = row.get('premium', 0)
        pop = row.get('prob_profit', 0)
        rr = row.get('rr_ratio', 0)
        ev = row.get('ev_per_contract', 0)
        quality = row.get('quality_score', 0)

        # The CLEARED THE GATES rows carry WORTH pips. Stars here ranked
        # the block by a metric that no longer orders it.
        try:
            from .worth import assess as _wa
            stars = _wa(row.to_dict() if hasattr(row, 'to_dict') else dict(row)).pips
        except Exception:
            stars = fmt.style(f'score {quality:.2f}', 'muted')

        # Row per pick
        _ml = float(row.get("max_loss", 0) or 0)
        _cells = [fmt.style(f"{symbol} ${strike} {opt_type} @ ${premium:.2f}", 'emph'),
                  f"{fmt.format_pop(pop)} PoP", f"{fmt.format_rr(rr)} RR",
                  f"{fmt.format_ev(ev, max_loss=_ml)} EV"]
        try:
            from src.pick_context import exit_stats as _exit_stats
            _xs = _exit_stats(row.to_dict())
            if _xs:
                _p2 = float((_xs.get("peak") or {}).get("p_ge", {}).get("2", 0))
                _cells.append(f"P2× {_p2:.0%}")
        except Exception:
            pass
        _cells.append(stars)
        print(ui.kv_line(f"{i}.", _cells))

        # Thesis
        thesis = generate_trade_thesis(row) if HAS_ENHANCED_CLI else "Standard setup"
        print(_anchor_line("Thesis", thesis))

        # Entry/Exit
        if config.get('display', {}).get('show_entry_exit_levels', True):
            levels = calculate_entry_exit_levels(row, config)
            # Context-aware TP/SL labels — match what update_positions enforces
            try:
                from .utils import is_short_position as _is_sh
            except ImportError:
                from utils import is_short_position as _is_sh
            _short_pick = _is_sh(row.get('strategy_name', ''))
            _exit_cfg = config.get("exit_rules", {})
            if _short_pick:
                _sp = _exit_cfg.get("short_premium", {})
                _tp = float(_sp.get("take_profit_ge_21_dte", _exit_cfg.get("take_profit", 0.50)))
                _sl = float(_sp.get("stop_loss_premium_multiple", 2.0)) - 1.0
            else:
                _lo = _exit_cfg.get("long_option", {})
                _tp = float(_lo.get("take_profit", _exit_cfg.get("take_profit", 0.50)))
                _sl = abs(float(_lo.get("stop_loss", _exit_cfg.get("stop_loss", -0.50))))
            _entry_s = fmt.style(f"≤${levels['entry_price']:.2f}", 'emph')
            _tgt_s = fmt.style(f"${levels['profit_target']:.2f} (+{_tp:.0%})", 'good')
            _stop_s = fmt.style(f"${levels['stop_loss']:.2f} (-{_sl:.0%})", 'bad')
            print(_anchor_line("Plan", f"Entry {_entry_s}  →  Target {_tgt_s}  /  Stop {_stop_s}"))

    # Warnings
    print("\n" + ui.rule(width, title="⚠ WATCH OUT"))

    high_spread = df_picks[df_picks['spread_pct'] > 0.20]
    if not high_spread.empty:
        print(fmt.format_warning(f"{len(high_spread)} options with spreads >20% - use limit orders!"))

    neg_ev = df_picks[df_picks['ev_per_contract'] < 0]
    if not neg_ev.empty:
        print(fmt.format_warning(f"{len(neg_ev)} trades have negative expected value"))

    if 'Earnings Play' in df_picks.columns:
        earnings = df_picks[df_picks['Earnings Play'] == 'YES']
        if not earnings.empty:
            print(fmt.format_warning(f"{len(earnings)} earnings plays - IV crush risk post-announcement"))

    low_liquid = df_picks[(df_picks['volume'] < 100) | (df_picks['openInterest'] < 100)]
    if not low_liquid.empty:
        print(fmt.format_warning(f"{len(low_liquid)} low-liquidity options - execution risk"))

    print("\n" + ui.rule(width))
    print()


def print_best_setup_callout(df_picks: pd.DataFrame, width: int) -> None:
    """Retired. This box highlighted the worst cell in the ledger.

    It fired only when `quality_score >= 0.75` and showed that pick in a
    prominent frame as the best setup on the board. That threshold is almost
    exactly the top quintile of the composite, which ran a 27% win rate,
    -15.7% mean return on capital and -$10,173 across 68 closed trades, while
    the three quintiles below it made +$17,739. The callout was therefore a
    reliable pointer at the losing bucket, rendered more prominently than
    anything else on the screen.

    `src/pick_ranking.py` now refuses those candidates outright, so the frame
    would be empty in the cases it used to fire. Kept as a no-op rather than
    deleted so existing call sites and their tests stay valid.

    See scripts/validate_gates.py and docs/PICK_RANKING_20260809.md.
    """
    return




_sort_map = {
    "c": "quality_score", "q": "quality_score", "quality_score": "quality_score",
    "i": "iv_percentile_30", "iv": "iv_percentile_30",
    "s": "spread_pct", "spread": "spread_pct",
    "d": "T_years", "dte": "T_years",
    "e": "ev_per_contract", "ev": "ev_per_contract",
}

# How many rows the comparison board renders. Named because a second table now
# has to agree with it, and a bare `10` in two files is a divergence waiting to
# happen.
COMPARISON_ROWS = 10


def comparison_rows(df_top: pd.DataFrame, sort_by: str = ""):
    """The exact rows `print_comparison_table` will render, in render order.

    Extracted so the per-dollar-of-risk table can reprint the same candidates
    in the same order instead of re-deriving them. It previously took the
    frame's first 10, which is NOT what the board shows: `sort_by` defaults to
    "quality_score" and `_sort_map` resolves that key, so the board sorts by
    score. The two tables numbered different contracts `#1`, and past 10
    survivors they listed different SETS.

    NOTE for whoever revisits the ranking question: the comment below this
    function's caller says "with no choice made, board order stands", but the
    DEFAULT argument is "quality_score" and it resolves, so no-choice does not
    in fact stand pat. That contradiction predates the budget work and is left
    alone here deliberately — changing it changes what every scan displays.
    """
    if df_top is None or df_top.empty:
        return df_top
    sort_col = _sort_map.get((sort_by or "").lower())
    ascending = sort_col == "spread_pct"  # lower spread is better
    out = df_top.copy()
    out["_dte"] = (out["T_years"] * 365.0).round(0) if "T_years" in out.columns else 0
    if sort_col and sort_col in out.columns:
        return out.sort_values(sort_col, ascending=ascending).head(COMPARISON_ROWS)
    return out.head(COMPARISON_ROWS)


def print_comparison_table(df_top: pd.DataFrame, mode: str = "Discovery", sort_by: str = "", account_size: float = 0.0) -> None:
    """Print a compact side-by-side comparison table of top picks per DTE bucket."""
    if df_top.empty or not HAS_ENHANCED_CLI:
        return

    width = get_display_width()

    # An explicit sort the reader asked for is honoured, including by score —
    # "show me this sorted by score" is a legitimate request, and the header
    # names the sort even though the column itself is gone. The DEFAULT is
    # board order.
    #
    # It did not used to be, despite this comment and the ranking guard's
    # allowlist both asserting it for months: `sort_by` defaulted to
    # "quality_score" and `_sort_map` resolves that key, so every board nobody
    # had chosen a sort for opened ranked by the metric whose top quintile
    # lost $10,173 — the exact ordering PR #19 removed (Wilcoxon p=0.89).
    # Found 2026-08-17 when a second table tried to reprint "the board's
    # order" and disagreed with it.
    rows = comparison_rows(df_top, sort_by)
    sort_col = _sort_map.get((sort_by or "").lower())
    if rows.empty:
        return

    # Says "board order" when no sort was chosen, rather than claiming a sort
    # that is not being applied.
    _sort_label = {"quality_score": "Score", "iv_percentile_30": "IV%",
                   "spread_pct": "Spread", "T_years": "DTE",
                   "ev_per_contract": "EV"}.get(sort_col, "board order")
    print()
    print(ui.rule(width, title=f"QUICK COMPARISON — sorted: {_sort_label}"))
    sep_line = "  " + "\u2500" * (width - 4)

    # Position sizing import
    _has_sizing = False
    if account_size > 0:
        try:
            from .trade_analysis import get_position_sizing_recommendation
            from .trade_analysis import strategy_label_for_mode as _strategy_label_for_mode
            _has_sizing = True
        except ImportError:
            pass

    # Confidence badge import
    _has_conf = False
    try:
        from .trade_analysis import calculate_confidence_score
        _has_conf = True
    except ImportError:
        pass

    # Table header
    # No Score column: `quality_score` measures OOS IC -0.12, "not
    # distinguishable from zero", and a column called Score reads as a verdict.
    col_hdr = (
        f"  {'#':>3}  {'Ticker':<6} {'Strike':<8} {'Exp':>8}"
    )
    if _has_conf:
        col_hdr += f" {'':>4}"
    _delta_hdr = "\u0394"
    _vega_hdr = "\u03BD"
    col_hdr += f" {'PoP':>5}"
    # `PoP` is the model's probability; `Cal` is the one fitted to what these
    # exit rules actually did and checked out-of-sample. Both, or neither —
    # printing only the model number is what this repo has always done, and
    # printing only the calibrated one hides the disagreement between them.
    _load_calibration()
    _show_cal = _CAL_CACHE.get("model") is not None
    if _show_cal:
        col_hdr += f" {'Cal':>5}"
    col_hdr += (
        f" {'R/R':>5} {'IV%':>5} {_delta_hdr:>5} {_vega_hdr:>5} {'EV':>7} {'Sprd':>5}"
        f" {'P2x':>5}"
    )
    if "iv_surface_residual" in rows.columns:
        col_hdr += f" {'SVI':>6}"
    if _has_sizing:
        col_hdr += f" {'Qty':>4}"
    print(fmt.style(col_hdr, 'label', bold=True))
    print(fmt.style(sep_line, 'muted'))

    for rank_i, (_, r) in enumerate(rows.iterrows(), 1):
        strike = r.get("strike", 0)
        opt_type = str(r.get("type", "C"))[0].upper()
        exp_raw = str(r.get("expiration", ""))[:10]
        try:
            exp_str = pd.to_datetime(exp_raw).strftime("%m/%d")
        except Exception:
            exp_str = exp_raw[-5:]
        pop = r.get("prob_profit", 0) or 0
        rr = r.get("rr_ratio", 0) or 0
        iv_pct = (r.get("iv_percentile_30", r.get("iv_percentile", 0)) or 0) * 100
        ev = r.get("ev_per_contract", 0) or 0
        spread = (r.get("spread_pct", 0) or 0) * 100

        # Confidence badge
        conf_badge = ""
        if _has_conf:
            try:
                _, conf_label = calculate_confidence_score(r)
                badge_map = {"HIGH": "[HI]", "MEDIUM": "[MD]", "LOW": "[LO]", "VERY LOW": "[LO]"}
                badge_text = badge_map.get(conf_label, "")
                # Confidence is a grade, not a sign — render muted, not green/red.
                conf_badge = f" {fmt.style(f'{badge_text:>4}', 'muted')}"
            except Exception:
                conf_badge = f" {'':>4}"

        pop_str = f"{pop*100:>4.0f}%"
        rr_str = f"{rr:>4.1f}x" if rr > 0 else "  n/a"
        delta_val = r.get("delta", 0) or 0
        vega_val = r.get("vega", 0) or 0
        delta_str = f"{delta_val:>+5.2f}"
        vega_str = f"{vega_val:>5.2f}"
        ev_str = f"${ev:>+5.0f}" if abs(ev) < 10000 else f"{ev/1000:>+4.0f}k"
        ev_cell = fmt.style_sign(f"{ev_str:>7}", ev)  # pad first, then colour

        # Symbol prefix for multi-ticker
        sym = str(r.get("symbol", ""))[:6]
        strike_str = f"${strike:.0f}{opt_type}"

        # P(premium ever ≥ 2× entry before expiry) — the exit-aware read;
        # cached in pick_context so detail lines + this cell cost one sim.
        try:
            from src.pick_context import exit_stats as _exit_stats
            _xs = _exit_stats(r.to_dict() if hasattr(r, "to_dict") else dict(r))
            p2x = float(((_xs or {}).get("peak") or {}).get("p_ge", {}).get("2"))
            p2x_str = f"{p2x*100:>4.0f}%"
        except Exception:
            p2x_str = "  n/a"

        cal_cell = ""
        if _show_cal:
            _cal = _calibrated_pop(r)
            cal_cell = f" {'  n/a' if _cal is None else f'{_cal*100:>4.0f}%':>5}"

        line = (
            f"  {rank_i:>3}  {sym:<6} {strike_str:<8} {exp_str:>8}"
            f"{conf_badge}"
            f" {pop_str:>5}"
            f"{cal_cell}"
            f" {rr_str:>5} {iv_pct:>4.0f}% {delta_str} {vega_str} {ev_cell} {spread:>4.1f}%"
            f" {p2x_str:>5}"
        )
        if "iv_surface_residual" in rows.columns:
            resid = r.get("iv_surface_residual", 0) or 0
            if abs(resid) > 0.15:
                tag = "CHEAP" if resid < 0 else "RICH"
                # CHEAP/RICH is a valuation sign — good when cheap, bad when rich.
                line += f" {fmt.style(f'{tag:>6}', 'good' if resid < 0 else 'bad')}"
            else:
                line += f" {'':>6}"
        if _has_sizing:
            # Pass the strategy: a Premium-Selling row ties up collateral, not
            # the premium, and this column is read right before placing a trade.
            sizing = get_position_sizing_recommendation(
                r, account_size,
                strategy_name=_strategy_label_for_mode(mode, r.get("type")))
            qty = sizing.get("contracts", 0)
            line += f" {qty:>4}"

        print(line)

    print(fmt.style(sep_line, 'muted'))
    # The stamp travels with the column. A probability whose provenance the
    # reader cannot see is indistinguishable from a decorative one.
    _stamp = _CAL_CACHE.get("stamp")
    if _show_cal and _stamp:
        print(fmt.style(f"  Cal: {_stamp}", 'muted'))

    # Say what the order IS, because a numbered column implies a ranking and
    # this one is not a ranking by expected outcome. Raced 2026-08-24 over 612
    # out-of-sample closed trades, rank IC against return on capital at risk
    # with days as bootstrap clusters: cal_pop +0.1431 [-0.0420, +0.3277],
    # exp_return +0.0087, quality_score -0.0194, abs_delta -0.0821 — every
    # interval contains zero, so nothing available earned the top slot. The
    # key the board DOES sort by, net-of-cost EV, could not be raced at all:
    # it exists only in candidates.db, which is the frozen pre-registration's
    # cohort, and reading it early is the one thing that test forbids.
    print(fmt.style(
        "  #1 = highest EV after its own trading costs, among gate survivors. "
        "That is not a claim", 'muted'))
    print(fmt.style(
        "       that it wins most often — whether EV orders outcome reads out "
        "2026-11-19 (pre-registered).", 'muted'))
    sort_hint = "  Sort: [C]omposite  [I]V Rank  [S]pread  [D]TE  [E]V"
    print(fmt.style(sort_hint, 'muted'))
    print()


def format_data_quality_summary(df_picks: pd.DataFrame) -> Optional[str]:
    """Aggregate quote-freshness counts into one line, e.g.
    'Data quality: 41 fresh, 6 delayed, 2 stale, 1 unknown'. Pure; returns None
    when there is no freshness column to report."""
    if df_picks is None or df_picks.empty or "quote_freshness" not in df_picks.columns:
        return None
    counts = df_picks["quote_freshness"].value_counts()
    parts = []
    for label in ("fresh", "delayed", "stale", "unknown"):
        n = int(counts.get(label, 0))
        if n:
            parts.append(f"{n} {label}")
    if not parts:
        return None
    line = "Data quality: " + ", ".join(parts)
    # A chain served by the CBOE failover is delayed AND mid-priced rather than
    # last-traded. That has to travel with the freshness counts, or the reader
    # sees "delayed" and assumes it is still Yahoo's book.
    if "quote_source" in df_picks.columns:
        n_cboe = int((df_picks["quote_source"] == "cboe").sum())
        if n_cboe:
            line += (f"  ·  {n_cboe} served from CBOE fallback "
                     "(Yahoo unavailable; bid/ask mid, not last trade)")
    return line


def format_iv_crosscheck_summary(df_picks: pd.DataFrame) -> Optional[str]:
    """Aggregate IV cross-validation outcomes into one line, e.g.
    'IV cross-check: 44 verified, 3 corrected, 2 unsolvable'. Pure; returns None
    when the cross-check did not run (no iv_solved column)."""
    if df_picks is None or df_picks.empty or "iv_solved" not in df_picks.columns:
        return None
    solved = df_picks["iv_solved"].notna()
    unsolvable = int((~solved).sum())
    verified = int((df_picks.get("iv_verified") == True).sum())  # noqa: E712
    # "corrected" == a real correction of a present-but-wrong Yahoo IV, matching
    # the per-pick badge and options_screener's iv_corrected (== False). Rows
    # solved with no Yahoo IV to compare (iv_verified is None) are neither.
    corrected = int((solved & (df_picks.get("iv_verified") == False)).sum())  # noqa: E712
    parts = []
    if verified:
        parts.append(f"{verified} verified")
    if corrected:
        parts.append(f"{corrected} corrected")
    if unsolvable:
        parts.append(f"{unsolvable} unsolvable")
    if not parts:
        return None
    return "IV cross-check: " + ", ".join(parts)


def _iv_term_curve_from_picks(df_picks):
    """(dte, median_IV) per expiration, derived from the picks themselves.

    This is a *delta-controlled* term structure: the picks are already filtered
    to a delta band, so comparing their median IV across expiries is apples to
    apples without touching the data layer. [] if <2 usable expiries.
    """
    if df_picks is None or df_picks.empty:
        return []
    if "expiration" not in df_picks.columns or "impliedVolatility" not in df_picks.columns:
        return []
    curve = []
    for exp, grp in df_picks.groupby("expiration"):
        ivs = pd.to_numeric(grp["impliedVolatility"], errors="coerce").dropna()
        ivs = ivs[(ivs > 0.01) & (ivs < 5.0)]
        if ivs.empty:
            continue
        try:
            dte = int(round(float(grp["T_years"].iloc[0]) * 365))
        except Exception:
            continue
        curve.append((dte, float(ivs.median())))
    curve.sort(key=lambda x: x[0])
    return curve if len(curve) >= 2 else []


def _skew_read_from_picks(df_picks):
    """One-line 25Δ risk-reversal read for the top pick's expiry, or None.

    `iv_skew` (put_25Δ_IV − call_25Δ_IV) is computed upstream across the *full*
    chain and broadcast to every row of its expiry, so the picks carry a real
    skew rather than one inferred from a handful of delta-filtered contracts.
    Exactly 0.0 is the upstream "could not compute" sentinel (an expiry missing
    a call or a put), not a genuinely flat surface — so it renders nothing.
    """
    if df_picks is None or df_picks.empty or "iv_skew" not in df_picks.columns:
        return None
    row = df_picks.iloc[0]
    if "quality_score" in df_picks.columns:
        try:
            row = df_picks.loc[pd.to_numeric(df_picks["quality_score"],
                                             errors="coerce").idxmax()]
        except (ValueError, TypeError):
            pass
    try:
        skew = float(row["iv_skew"])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(skew) or skew == 0.0:
        return None

    vp = skew * 100.0  # vol points
    if skew > 0.01:
        label = "put-skewed (downside bid)"
    elif skew < -0.01:
        label = "call-skewed (upside bid)"
    else:
        label = "flat"
    out = f"{vp:+.1f}vp  {label}"

    rank = row.get("iv_skew_rank", None)
    try:
        if rank is not None and math.isfinite(float(rank)):
            out += f"   rank {float(rank):.0%}"
    except (TypeError, ValueError):
        pass
    return out


def print_report(df_picks: pd.DataFrame, underlying_price: float, rfr: float, num_expiries: int, min_dte: int, max_dte: int, mode: str = "Single-stock", budget: Optional[float] = None, market_trend: str = "Unknown", volatility_regime: str = "Unknown", config: Optional[Dict] = None, show_surface: bool = False, surface_mode: str = "braille", surface_type: str = "pnl", show_contours: bool = True, compact: bool = False, corr_pairs: Optional[list] = None, discovery_context: Optional[Dict] = None):
    """Enhanced report with context, formatting, top pick, and summary."""
    if df_picks.empty:
        print("No picks available after filtering.")
        return

    if config is None:
        config = _get_config()

    if budget is None:
        budget = 0

    WIDTH = get_display_width()
    chain_iv_median = df_picks["impliedVolatility"].median(skipna=True)
    if pd.isna(chain_iv_median):
        chain_iv_median = 0.30
    is_multi = mode in ["Budget scan", "Discovery scan", "Premium Selling"]

    # ── Header ──────────────────────────────────────────────────────────────
    if mode == "Budget scan":
        title = f"OPTIONS SCREENER  \u2014  MULTI-TICKER  (Budget: ${budget:.2f})"
    elif mode == "Discovery scan":
        unique_tickers = df_picks["symbol"].nunique() if "symbol" in df_picks.columns else 1
        title = f"OPTIONS SCREENER  \u2014  DISCOVERY  ({unique_tickers} Tickers)"
    elif mode == "Premium Selling":
        unique_tickers = df_picks["symbol"].nunique() if "symbol" in df_picks.columns else 1
        title = f"OPTIONS SCREENER  \u2014  PREMIUM SELLING  ({unique_tickers} Tickers)"
    else:
        symbol_name = df_picks.iloc[0]['symbol'] if ("symbol" in df_picks.columns and not df_picks.empty) else "UNKNOWN"
        title = f"OPTIONS SCREENER  \u2014  {symbol_name}"

    # Context lines
    ctx_lines = []
    trend_style = 'good' if market_trend == "Bullish" else ('bad' if market_trend == "Bearish" else 'warn')
    vol_style = 'good' if volatility_regime == "Low" else ('bad' if volatility_regime == "High" else 'warn')

    if mode == "Single-stock":
        sp_str = f"${underlying_price:.2f}"
        ctx_lines.append(f"Stock Price: {fmt.style(sp_str, 'emph') if HAS_ENHANCED_CLI else sp_str}")
    elif mode == "Budget scan":
        ctx_lines.append(f"Budget: ${budget:.2f}/contract  |  LOW <${budget*0.33:.0f}  |  MED ${budget*0.33:.0f}\u2013${budget*0.66:.0f}  |  HIGH >${budget*0.66:.0f}")
    else:
        ctx_lines.append("Top opportunities across all price ranges  |  LOW / MED / HIGH by premium")

    trend_str = fmt.style(market_trend, trend_style, bold=True) if HAS_ENHANCED_CLI else market_trend
    vol_str = fmt.style(volatility_regime, vol_style) if HAS_ENHANCED_CLI else volatility_regime
    ctx_lines.append(f"Trend: {trend_str}  |  Volatility: {vol_str}  |  RFR: {rfr*100:.2f}%")
    ctx_lines.append(f"Nearest Expiries: {num_expiries}  |  DTE: {min_dte}\u2013{max_dte}d  |  Chain IV: {format_pct(chain_iv_median)}")

    _dq_line = format_data_quality_summary(df_picks)
    if _dq_line:
        _n_stale = int((df_picks["quote_freshness"] == "stale").sum())
        ctx_lines.append(fmt.style(_dq_line, 'warn' if _n_stale else 'muted') if HAS_ENHANCED_CLI else _dq_line)

    _iv_line = format_iv_crosscheck_summary(df_picks)
    if _iv_line:
        _n_corr = int((df_picks["iv_solved"].notna() & (df_picks.get("iv_verified") == False)).sum())  # noqa: E712
        ctx_lines.append(fmt.style(_iv_line, 'warn' if _n_corr else 'muted') if HAS_ENHANCED_CLI else _iv_line)

    print()
    if HAS_ENHANCED_CLI:
        print(ui.banner(title, ctx_lines, WIDTH))
    else:
        print("=" * WIDTH)
        print(f"  {title}")
        print("=" * WIDTH)
        for _cl in ctx_lines:
            print(f"  {_cl}")
        print("=" * WIDTH)

    # ── Strategy Classification Panel ────────────────────────────────────────
    _print_strategy_panel(df_picks, WIDTH)

    # ── Best Setup Callout ────────────────────────────────────────────────────
    print_best_setup_callout(df_picks, WIDTH)

    # ── Number picks in actual board order (never silently re-sort by quality_score) ──
    df_picks = df_picks.copy()
    df_picks["_rank"] = range(1, len(df_picks) + 1)
    total_picks = len(df_picks)

    # ── Term-structure sparkline (display-only) ──────────────────────────────
    try:
        _curve = _iv_term_curve_from_picks(df_picks)
        if _curve and HAS_ENHANCED_CLI:
            _ivs = [v for _, v in _curve]
            _spark = ui.sparkline(_ivs)
            _front, _back = _ivs[0], _ivs[-1]
            if _back > _front * 1.02:
                _shape = "contango"
            elif _back < _front * 0.98:
                _shape = "backwardation"
            else:
                _shape = "flat"
            _seg = [f"{d}d {v:.0%}" for d, v in _curve]
            print(ui.kv_line("IV term", [f"{_spark}  {_shape}",
                                         fmt.style(" · ".join(_seg), 'muted')]))
    except Exception:
        pass

    # ── 25Δ skew read (display-only) ─────────────────────────────────────────
    try:
        _skew = _skew_read_from_picks(df_picks)
        if _skew and HAS_ENHANCED_CLI:
            print(ui.kv_line("Skew 25Δ", _skew))
    except Exception:
        pass

    # ── Comparison table FIRST for quick scanning ────────────────────────────
    _acct = config.get("_account_size", 0) if config else 0
    print_comparison_table(df_picks, mode, account_size=_acct)

    # ── Portfolio guard: are these picks one concentrated bet? (display-only) ──
    try:
        from src.portfolio_guard import format_guard_lines
        _gl = format_guard_lines(df_picks.to_dict("records"), mode=mode, corr_pairs=corr_pairs)
        for _i, _line in enumerate(_gl):
            if _i == 0 and HAS_ENHANCED_CLI and ":" in _line:
                _lab, _rest = _line.split(":", 1)
                print(ui.kv_line(_lab.strip(), _rest.strip()))
            else:
                print(f"         {_line}" if not _line.startswith("  ") else f"       {_line}")
    except Exception:
        pass

    # Re-sort prompt (interactive, skipped in non-TTY)
    if HAS_ENHANCED_CLI and len(df_picks) > 1 and sys.stdin.isatty():
        while True:
            try:
                _sort_choice = input(fmt.colorize(
                    "  Re-sort? Enter key (c/i/s/d/e) or q/Enter to skip > ",
                    fmt.Colors.DIM
                )).strip().lower()
                if _sort_choice in ("c", "i", "s", "d", "e"):
                    print_comparison_table(df_picks, mode, sort_by=_sort_choice, account_size=_acct)
                else:
                    break
            except (EOFError, KeyboardInterrupt):
                break

    # ── Order ticket for the first pick on the board ─────────────────────────
    # Was `sort_values("quality_score").iloc[0]` — the ticket was written for
    # whatever the composite liked most, which is the bucket that lost $10,173.
    # Rows arrive gated and carry-ordered; take the first without re-sorting.
    if HAS_ENHANCED_CLI and not df_picks.empty:
        top1 = df_picks.iloc[0]
        _acct_size = config.get("_account_size") if config else None
        print_order_ticket(top1, config, account_size=_acct_size)

    # ── Prompt before detailed per-pick output ───────────────────────────────
    _show_details = True
    if HAS_ENHANCED_CLI and len(df_picks) > 3 and sys.stdin.isatty():
        try:
            _detail_choice = input(fmt.colorize(
                "\n  Press Enter for detailed analysis, or 'q' to skip > ",
                fmt.Colors.DIM
            )).strip().lower()
            if _detail_choice == "q":
                _show_details = False
        except (EOFError, KeyboardInterrupt):
            _show_details = False

    if not _show_details:
        save_oi_snapshot(df_picks)
        return

    # ── Buckets ──────────────────────────────────────────────────────────────
    for bucket in ["LOW", "MEDIUM", "HIGH"]:
        sub = df_picks[df_picks["price_bucket"] == bucket]
        if sub.empty:
            continue

        # Bucket header
        if HAS_ENHANCED_CLI:
            print("\n" + fmt.style(f"  {bucket} PREMIUM", 'heading')
                  + fmt.style(f"  \u00b7  {len(sub)} pick{'s' if len(sub) != 1 else ''}", 'muted'))
        else:
            print(f"\n  {bucket} PREMIUM  \u00b7  Top {len(sub)} Picks")

        # Summary stats
        avg_iv = sub["impliedVolatility"].mean()
        avg_spread = sub["spread_pct"].mean(skipna=True)
        median_delta = sub["abs_delta"].median()
        if HAS_ENHANCED_CLI:
            iv_str = fmt.format_percentage(avg_iv, good=40, bad=80, higher_is_better=False)
            sp_str = fmt.format_spread(float(avg_spread) if pd.notna(avg_spread) else 0.0)
            print(ui.kv_line("Summary", [f"Avg IV {iv_str}", f"Avg Spread {sp_str}",
                                         f"Median |\u0394| {median_delta:.2f}"]))
        else:
            print(f"  Summary: Avg IV {format_pct(avg_iv)} | Avg Spread {format_pct(avg_spread)} | Median |\u0394| {median_delta:.2f}\n")
            # Column headers (plain-text fallback keeps the tabular layout).
            # No trailing `Quality`: the row stops at Tag and never filled it,
            # and `quality_score` is the metric taken off the boards in
            # 8e3c8ad for measuring OOS IC -0.12.
            if is_multi:
                hdr = f"  {'Rank':<8} {'Tkr':<6} {'W':<2} {'Type':<5} {'Strike':>8} {'Expiry':<12} {'Prem':<9} {'IV':<8} {'OI':>9} {'Vol':>9} {'Delta':>7}  {'Tag':<4}"
            else:
                hdr = f"  {'Rank':<8} {'W':<2} {'Type':<5} {'Strike':>8} {'Expiry':<12} {'Prem':<9} {'IV':<8} {'OI':>9} {'Vol':>9} {'Delta':>7}  {'Tag':<4}"
            print(hdr)
            print("  " + "-" * (WIDTH - 2))

        for _, r in sub.iterrows():
            try:
                exp = pd.to_datetime(r["expiration"]).date()
            except Exception:
                exp = str(r.get("expiration", "N/A"))[:10]
            moneyness = determine_moneyness(r)
            dte = int(float(r.get("T_years", 0) or 0) * 365)
            whale = fmt.GLYPHS['whale'] if r.get("high_premium_turnover", False) else " "
            opt_type = str(r.get("type", "CALL")).upper()
            strike = float(r.get("strike", 0) or 0)
            premium = float(r.get("premium", 0) or 0)
            iv = float(r.get("impliedVolatility", 0) or 0)
            oi = int(float(r.get("openInterest", 0) or 0))
            vol = int(float(r.get("volume", 0) or 0))
            _d = r.get("delta", 0.0)
            delta = float(_d) if pd.notna(_d) else 0.0
            _q = r.get("quality_score", 0.0)
            quality = float(_q) if pd.notna(_q) else 0.0
            rank = int(float(r.get("_rank", 0) or 0))

            if HAS_ENHANCED_CLI:
                # Card title rule: identity + expiry; data lives in the headline row.
                title = f"#{rank}/{total_picks}  {r['symbol']} {opt_type} ${strike:g}  exp {exp}  {dte}d"
                if dte < 14:
                    title += "  ⚠ <14d"
                if r.get("high_premium_turnover", False):
                    title += f"  {fmt.GLYPHS['whale']} WHALE"
                print()
                print(ui.heavy_rule(WIDTH, title=title))

                # The headline used to open with `quality_score` as a star
                # rating — the brightest element on the card, carrying the
                # metric whose top quintile lost $10,173 across the book. It
                # now opens with the WORTH pips, which grade the weakest of
                # three margins and claim only what they can support.
                # IV cheap/rich is conveyed by the Valuation meter; keep the
                # headline neutral so colour stays reserved for EV/warnings.
                try:
                    from .worth import assess as _wassess
                    _hw = _wassess(r.to_dict() if hasattr(r, "to_dict") else dict(r))
                    _head = f"{_hw.pips} {_hw.grade}"
                except Exception:
                    _head = ""
                headline = [
                    _head or fmt.style(f"score {quality:.2f}", 'muted'),
                    f"Prem {fmt.style(f'${premium:.2f}', 'emph')}",
                    f"IV {format_pct(iv)}",
                    f"OI {fmt.colorize(f'{oi:,}', _oi_color(oi))}",
                    f"Vol {fmt.colorize(f'{vol:,}', _vol_color(vol))}",
                    f"Δ {fmt.format_delta(delta, is_call=(opt_type == 'CALL'))}",
                    fmt.style(moneyness, 'good' if moneyness == 'ITM' else ('warn' if moneyness == 'ATM' else 'muted')),
                ]
                print("  " + "   ".join(headline))

                # Decision zone — the two lines the eye should land on first.
                for _dz in format_decision_zone(r, config):
                    print(_dz)
            else:
                rank_plain = f"#{rank}/{total_picks}"
                rank_plain = f"{rank_plain:<8}"
                if is_multi:
                    print(f"  {rank_plain} {r['symbol']:<6} {whale} {opt_type:<5} {strike:>8.2f} {exp} {format_money(premium):<9} {format_pct(iv):<8} {oi:>9,} {vol:>9,} {delta:>+7.2f}  {moneyness:<4}")
                else:
                    print(f"  {rank_plain} {whale} {opt_type:<5} {strike:>8.2f} {exp} {format_money(premium):<9} {format_pct(iv):<8} {oi:>9,} {vol:>9,} {delta:>+7.2f}  {moneyness:<4}")

            arrow = fmt.style(fmt.GLYPHS['anchor'], 'accent') if HAS_ENHANCED_CLI else fmt.GLYPHS['anchor']

            from .discovery import build as build_discovery, lines as discovery_lines
            import textwrap
            brief = build_discovery(r, discovery_context or {"mode": mode})
            for label, text in discovery_lines(brief, compact=compact):
                gutter = ui.LABEL_W + 3 if HAS_ENHANCED_CLI else 16
                wrapped = textwrap.wrap(text, width=max(24, WIDTH - gutter)) or [""]
                print(ui.kv_line(label, wrapped[0]) if HAS_ENHANCED_CLI else f"  {label:<12} {wrapped[0]}")
                for continuation in wrapped[1:]:
                    print(" " * gutter + continuation)

            if compact:
                # Compact mode keeps the research summary and a thesis.
                if HAS_ENHANCED_CLI:
                    thesis = generate_trade_thesis(r)
                    print(_anchor_line("Thesis", thesis))
                continue

            # Risk alerts — before detail rows
            if HAS_ENHANCED_CLI:
                alerts_line = format_risk_alerts(r)
                if alerts_line:
                    print(alerts_line)

            # Detail rows — themed sub-lines
            for line in format_mechanics_lines(r):
                print(line)
            for line in format_analysis_lines(r, chain_iv_median, mode):
                print(line)

            # Breakeven vs expected move
            if HAS_ENHANCED_CLI:
                be_line = _format_breakeven_line(r, arrow)
                if be_line:
                    print(be_line)

            # Trade plan (thesis + entry/exit)
            if HAS_ENHANCED_CLI:
                thesis = generate_trade_thesis(r)
                # Append IV surface mispricing and crush info to thesis
                _extra_thesis = []
                if "iv_surface_residual" in r.index:
                    resid = r.get("iv_surface_residual", 0) or 0
                    if resid < -0.15:
                        _extra_thesis.append(fmt.colorize("CHEAP vs surface", fmt.Colors.GREEN, bold=True))
                    elif resid > 0.15:
                        _extra_thesis.append(fmt.colorize("RICH vs surface", fmt.Colors.RED, bold=True))
                if "avg_iv_crush" in r.index and pd.notna(r.get("avg_iv_crush")):
                    _extra_thesis.append(f"Avg IV crush: -{r['avg_iv_crush']:.0%} post-earnings")
                if _extra_thesis:
                    thesis += " | " + " | ".join(_extra_thesis)
                print(_anchor_line("Thesis", thesis))
                levels = calculate_entry_exit_levels(r, config)
                # Context-aware labels mirroring update_positions enforcement
                try:
                    from .utils import is_short_position as _is_sh
                except ImportError:
                    from utils import is_short_position as _is_sh
                _short_pick = _is_sh(r.get('strategy_name', ''))
                _exit_cfg = config.get("exit_rules", {})
                if _short_pick:
                    _sp = _exit_cfg.get("short_premium", {})
                    tp_pct = float(_sp.get("take_profit_ge_21_dte", _exit_cfg.get("take_profit", 0.50)))
                    sl_pct = float(_sp.get("stop_loss_premium_multiple", 2.0)) - 1.0
                else:
                    _lo = _exit_cfg.get("long_option", {})
                    tp_pct = float(_lo.get("take_profit", _exit_cfg.get("take_profit", 0.50)))
                    sl_pct = abs(float(_lo.get("stop_loss", _exit_cfg.get("stop_loss", -0.50))))
                entry_str = fmt.style(f"\u2264${levels['entry_price']:.2f}", 'emph')
                target_str = fmt.style(f"${levels['profit_target']:.2f} (+{tp_pct:.0%})", 'good')
                stop_str = fmt.style(f"${levels['stop_loss']:.2f} (-{sl_pct:.0%})", 'bad')
                conf_score, conf_label = calculate_confidence_score(r)
                risks = assess_risk_factors(r)
                conf_style = 'good' if conf_label == "HIGH" else ('warn' if conf_label == "MEDIUM" else 'bad')
                conf_str = fmt.style(f"{conf_label} ({conf_score:.0%})", conf_style, bold=True)
                print(_anchor_line("Plan", f"Entry {entry_str}  \u2192  Target {target_str}  /  Stop {stop_str}"))
                print(ui.kv_line("", [f"Breakeven: ${levels['breakeven']:.2f}",
                                      f"Max Loss: ${levels['max_loss']:.0f}",
                                      f"Confidence: {conf_str}"]))

                # Execution guidance
                exec_guide = generate_execution_guidance(r)
                if exec_guide:
                    print(_anchor_line("Exec", fmt.style(exec_guide, 'warn')))

                # Quality score breakdown
                qscore_line = explain_quality_score(r)
                if qscore_line:
                    print(ui.kv_line("Score", qscore_line))

                if risks and risks != ["Standard risks apply"]:
                    risk_parts = [fmt.style(ri, 'bad') for ri in risks[:2]]
                    print(ui.kv_line("Risks", " | ".join(risk_parts)))

                # Scenario P/L matrix
                scenario = build_scenario_table(r, rfr, WIDTH)
                if scenario:
                    print(scenario)

            # Institutional metrics
            inst = []
            if "short_interest" in r and pd.notna(r["short_interest"]):
                si_val = r['short_interest'] * 100
                # Append days-to-cover + MoM trend when available (quant detail).
                extra = ""
                dtc = r.get("short_interest_dtc") if hasattr(r, "get") else None
                if dtc is not None and pd.notna(dtc):
                    extra += f", {float(dtc):.1f}d cover"
                trend = r.get("short_interest_trend") if hasattr(r, "get") else None
                if trend is not None and pd.notna(trend):
                    arrow = {"rising": "↑", "falling": "↓", "flat": "→"}.get(str(trend), "")
                    extra += f" {arrow}{trend}"
                if HAS_ENHANCED_CLI:
                    si_style = 'bad' if si_val > 20 else ('warn' if si_val > 10 else 'good')
                    inst.append(f"Short Int: {fmt.style(f'{si_val:.2f}%', si_style)}{extra}")
                else:
                    inst.append(f"Short Interest: {si_val:.2f}%{extra}")
            if "rvol" in r and pd.notna(r["rvol"]):
                rvol_val = r['rvol']
                if HAS_ENHANCED_CLI:
                    rvol_style = 'good' if rvol_val > 2 else ('warn' if rvol_val > 1.5 else 'muted')
                    inst.append(f"RVOL: {fmt.style(f'{rvol_val:.2f}x', rvol_style)}")
                else:
                    inst.append(f"RVOL: {rvol_val:.2f}x")
            if "gex_flip_price" in r and pd.notna(r["gex_flip_price"]):
                gex_val = r['gex_flip_price']
                if HAS_ENHANCED_CLI:
                    spot = float(r.get('underlying', 0) or 0)
                    inst.append(f"GEX Flip: {fmt.style(f'${gex_val:.2f}', 'good' if spot > gex_val else 'bad')}")
                else:
                    inst.append(f"GEX Flip: ${gex_val:.2f}")
            if "vwap" in r and pd.notna(r["vwap"]):
                vwap_val = r['vwap']
                if HAS_ENHANCED_CLI:
                    spot = float(r.get('underlying', 0) or 0)
                    inst.append(f"VWAP: {fmt.style(f'${vwap_val:.2f}', 'good' if spot > vwap_val else 'bad')}")
                else:
                    inst.append(f"VWAP: ${vwap_val:.2f}")
            if inst:
                if HAS_ENHANCED_CLI:
                    print(ui.kv_line("Institut.", inst))
                else:
                    for seg in inst:
                        print(f"      \u2022 {seg}")

            if HAS_ENHANCED_CLI:
                print(ui.rule(WIDTH))
            else:
                print("")  # Newline

    # Whether the PoP/PoT and score modifiers shown were ever checked against outcomes (configs/probability_labels.json)
    try:
        from src.odds.labels import footnote

        print(f"  {footnote('screener_pop')}")
        print(
            "  [UNCHECKED] Screener score inputs (short-interest bonus, 48h macro penalty, "
            "VIX multipliers, GEX score): locked until selector study reads 2027-03-01 (`opt odds labels`)."
        )
    except Exception:
        pass

    # 3D risk surface for single-stock top pick
    if show_surface and HAS_RISK_SURFACE and not is_multi and not df_picks.empty:
        top_row = df_picks.iloc[0]
        print_risk_surface(top_row, underlying_price, rfr, WIDTH,
                           mode=surface_mode, surface_type=surface_type,
                           show_contours=show_contours)

    # Save OI snapshot for next run
    save_oi_snapshot(df_picks)


def print_news_panel(news_map: dict, picks_df: pd.DataFrame, width: int = 100) -> None:
    """Print a consolidated news & events panel for all tickers in picks_df."""
    if not news_map:
        return
    # Only show news for tickers that actually have picks
    symbols = picks_df["symbol"].unique().tolist() if "symbol" in picks_df.columns else []
    shown = [sym for sym in symbols if sym in news_map and news_map[sym] is not None]
    if not shown:
        return

    try:
        from .news_fetcher import format_news_panel
    except Exception:
        return

    use_color = HAS_ENHANCED_CLI
    print()
    if HAS_ENHANCED_CLI:
        print(ui.rule(width, title="NEWS & EVENTS DIGEST"))
    else:
        print("=" * width)
        print("  NEWS & EVENTS DIGEST")

    for sym in shown[:6]:  # cap at 6 tickers for output length
        nd = news_map[sym]
        if nd is None:
            continue
        panel = format_news_panel(nd, width=width, use_color=use_color)
        print(panel)


def print_spreads_report(df_spreads: pd.DataFrame):
    """Prints a report of the vertical spreads found."""
    if df_spreads.empty:
        return

    WIDTH = get_display_width()

    if HAS_ENHANCED_CLI:
        print()
        print(ui.banner("VERTICAL SPREADS REPORT", [], WIDTH))

        hdr = f"  {'Symbol':<7} {'Type':<12} {'Long Strike':<12} {'Short Strike':<13} {'Expiration':<12} {'Cost':<10} {'Max Profit':<12} {'Risk':<10}"
        print(fmt.style(hdr, 'label', bold=True))
        print("  " + ui.rule(WIDTH - 2))

        for _, row in df_spreads.iterrows():
            exp = pd.to_datetime(row["expiration"]).date()
            cost_str = fmt.format_money(row['spread_cost'])
            profit_str = fmt.format_money(row['max_profit'])
            risk_str = fmt.format_money(-abs(row['risk']))
            print(
                f"  {row['symbol']:<7} "
                f"{row['type']:<12} "
                f"{row['long_strike']:>11.2f} "
                f"{row['short_strike']:>12.2f} "
                f"{exp} "
                f"{cost_str:<10} "
                f"{profit_str:<12} "
                f"{risk_str:<10}"
            )
    else:
        print("\n" + "=" * WIDTH)
        print("  VERTICAL SPREADS REPORT")
        print("=" * WIDTH)

        print(f"  {'Symbol':<7} {'Type':<12} {'Long Strike':<12} {'Short Strike':<13} {'Expiration':<12} {'Cost':<8} {'Max Profit':<12} {'Risk':<8}")
        print("  " + "-" * (WIDTH - 2))

        for _, row in df_spreads.iterrows():
            exp = pd.to_datetime(row["expiration"]).date()
            print(
                f"  {row['symbol']:<7} "
                f"{row['type']:<12} "
                f"{row['long_strike']:>11.2f} "
                f"{row['short_strike']:>12.2f} "
                f"{exp} "
                f"{format_money(row['spread_cost']):<8} "
                f"{format_money(row['max_profit']):<12} "
                f"{format_money(row['risk']):<8}"
            )


_SPREAD_FEATURE_LABELS = {
    "pop_score":             "POP",
    "credit_to_width_score": "Credit/W",
    "iv_rank_score":         "IV-Rank",
    "return_on_risk_score":  "RoR",
    "liquidity_score":       "Liquid",
    "theta_score":           "Theta",
    "spread_score":          "Spread",
    "momentum_score":        "Momentum",
    "catalyst_score":        "Catalyst",
    "delta_neutral_score":   "DeltaN",
}


def _top_contributing_components(row, score_cols, n: int = 3):
    pairs = []
    for col in score_cols:
        try:
            val = row.get(col)
            if val is None:
                continue
            v = float(val)
            if math.isnan(v):
                continue
        except Exception:
            continue
        pairs.append((_SPREAD_FEATURE_LABELS.get(col, col), v))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:n]


def _fmt_strike(k: float) -> str:
    """Format a strike: integer if whole, else trim trailing zeros (e.g. 83, 83.5, 84.25)."""
    try:
        kf = float(k)
    except (TypeError, ValueError):
        return str(k)
    if abs(kf - round(kf)) < 1e-6:
        return f"{int(round(kf))}"
    s = f"{kf:.2f}".rstrip("0").rstrip(".")
    return s


def _spread_thesis(row) -> str:
    parts = []
    pop = row.get("pop_score")
    c2w = row.get("credit_to_width_score")
    ivr = row.get("iv_rank_score")
    if pop is not None and float(pop) >= 0.65:
        parts.append(f"high PoP ({float(pop)*100:.0f}%)")
    if c2w is not None and float(c2w) >= 0.50:
        cw_ratio = row.get("credit_to_width_ratio")
        if cw_ratio is not None:
            parts.append(f"strong credit/width ({float(cw_ratio):.2f})")
    if ivr is not None and float(ivr) >= 0.60:
        parts.append("rich IV-rank")
    ror = row.get("return_on_risk_ratio")
    if ror is not None and float(ror) >= 0.30:
        parts.append(f"RoR {float(ror)*100:.0f}%")
    if not parts:
        parts.append("balanced setup")
    return " · ".join(parts)


def _spread_breakevens(row):
    typ = str(row.get("type", "")).lower()
    short_k = float(row.get("short_strike", 0) or 0)
    credit = float(row.get("net_credit", 0) or 0)
    if "put" in typ:
        return short_k - credit, None
    return None, short_k + credit


def _spread_execution_guidance(row) -> str:
    credit = float(row.get("net_credit", 0) or 0)
    if credit <= 0:
        return ""
    sp_score = row.get("spread_score")
    try:
        s = float(sp_score) if sp_score is not None else None
    except Exception:
        s = None
    if s is not None and s >= 0.65:
        return f"LIMIT credit ≥ ${credit:.2f} (mid; tight chain)"
    if s is not None and s <= 0.30:
        return f"LIMIT credit ≥ ${max(credit - 0.10, 0.05):.2f} (work order; wide chain)"
    return f"LIMIT credit ≥ ${max(credit - 0.05, 0.05):.2f} (mid -$0.05)"


def _print_spread_detail_card(row, idx: int, total: int, width: int):
    sym = row.get("symbol", "?")
    typ = row.get("type", "?")
    exp = pd.to_datetime(row["expiration"]).date()
    short_k = float(row.get("short_strike", 0))
    long_k = float(row.get("long_strike", 0))
    credit = float(row.get("net_credit", 0) or 0)
    max_p = float(row.get("max_profit", 0) or 0)
    max_l = float(row.get("max_loss", 0) or 0)
    quality = float(row.get("quality_score", 0) or 0)
    width_strikes = abs(short_k - long_k)

    title = f"  [{idx}/{total}]  {sym}  {typ}  ${short_k:.0f}/${long_k:.0f}  exp {exp}"
    if HAS_ENHANCED_CLI:
        print()
        print(ui.rule(width, title=title.strip()))
    else:
        print(f"\n{title}\n  {'-'*(width-2)}")

    ror = (max_p / max_l) if max_l > 0 else 0.0
    c2w = (credit / width_strikes) if width_strikes > 0 else 0.0
    be_low, be_high = _spread_breakevens(row)
    be_str = f"BE ${be_low:.2f}" if be_low is not None else f"BE ${be_high:.2f}"
    line1 = (
        f"    Credit ${credit:.2f}  width ${width_strikes:.0f}  "
        f"max profit ${max_p:.0f}  max loss ${max_l:.0f}  "
        f"RoR {ror*100:.0f}%  C/W {c2w:.2f}  {be_str}"
    )
    print(line1)

    # WORTH replaces the star rating here. Stars rendered `quality_score`, whose
    # top quintile lost $10,173 across the book, as the most eye-catching thing
    # on the card. The score stays as a muted hygiene figure; it decides nothing.
    # On a credit structure the breakeven margin is the meaningful one and it is
    # pure arithmetic: p* = 1 - credit/width against your own record.
    _worth_txt = worth_text(row)
    if _worth_txt:
        print(f"    WORTH  {_worth_txt}")
    _score_txt = (fmt.style(f"score {quality:.2f}", 'muted')
                  if HAS_ENHANCED_CLI else f"score {quality:.2f}")
    print(f"    {_score_txt}  ·  Thesis: {_spread_thesis(row)}")

    top_components = _top_contributing_components(
        row,
        ["pop_score", "credit_to_width_score", "iv_rank_score", "return_on_risk_score",
         "liquidity_score", "theta_score", "spread_score", "momentum_score", "catalyst_score"],
    )
    if top_components:
        comp_str = "  ".join(f"{lbl} {val:.2f}" for lbl, val in top_components)
        print(f"    Top components:  {comp_str}")

    exec_g = _spread_execution_guidance(row)
    if exec_g:
        print(f"    Execution:  {exec_g}")


def print_credit_spreads_report(df_spreads: pd.DataFrame):
    """Prints a dedicated report for credit spreads."""
    if df_spreads.empty:
        print("\nNo credit spreads meeting the criteria were found.")
        return

    WIDTH = get_display_width()
    print()
    if HAS_ENHANCED_CLI:
        print(ui.banner("CREDIT SPREADS REPORT \u2014 INCOME ENGINE", [], WIDTH))
    else:
        print("=" * WIDTH)
        print("  CREDIT SPREADS REPORT (INCOME ENGINE)")
        print("=" * WIDTH)

    detail_n = min(5, len(df_spreads))
    for i in range(detail_n):
        _print_spread_detail_card(df_spreads.iloc[i], i + 1, detail_n, WIDTH)

    print()
    if HAS_ENHANCED_CLI:
        print(fmt.colorize("  COMPARISON TABLE", fmt.Colors.BOLD))
        print("  " + fmt.draw_separator(WIDTH - 2))
    else:
        print("  COMPARISON TABLE")
        print("  " + "-" * (WIDTH - 2))

    hdr = f"  {'Symbol':<7} {'Type':<10} {'Short':>8} {'Long':>8} {'Expiration':<12} {'Credit':<10} {'Max Profit':<12} {'Max Loss':<10} Score"
    print(fmt.colorize(hdr, fmt.Colors.BOLD) if HAS_ENHANCED_CLI else hdr)
    print(("  " + fmt.draw_separator(WIDTH - 2)) if HAS_ENHANCED_CLI else ("  " + "-" * (WIDTH - 2)))

    for _, row in df_spreads.iterrows():
        exp = pd.to_datetime(row["expiration"]).date()
        quality = row["quality_score"]
        credit_str = fmt.format_money(row['net_credit']) if HAS_ENHANCED_CLI else format_money(row['net_credit'])
        profit_str = fmt.format_money(row['max_profit']) if HAS_ENHANCED_CLI else format_money(row['max_profit'])
        loss_str = fmt.colorize(f"${row['max_loss']:.2f}", fmt.Colors.RED) if HAS_ENHANCED_CLI else format_money(row['max_loss'])
        # Plain number, no stars. A star rating reads as a verdict and this
        # metric has not earned one on either spread table.
        score_str = (fmt.style(f"{quality:.2f}", 'muted')
                     if HAS_ENHANCED_CLI else f"{quality:.2f}")
        print(
            f"  {row['symbol']:<7} "
            f"{row['type']:<10} "
            f"{row['short_strike']:>8.2f} "
            f"{row['long_strike']:>8.2f} "
            f"{exp} "
            f"{credit_str:<10} "
            f"{profit_str:<12} "
            f"{loss_str:<10} "
            f"{score_str}"
        )


def _ic_thesis(row) -> str:
    parts = []
    pop = row.get("pop_score")
    dn = row.get("delta_neutral_score")
    c2w = row.get("credit_to_width_score")
    ivr = row.get("iv_rank_score")
    if pop is not None and float(pop) >= 0.65:
        parts.append(f"high PoP ({float(pop)*100:.0f}%)")
    if dn is not None and float(dn) >= 0.80:
        parts.append("delta-neutral")
    if c2w is not None and float(c2w) >= 0.50:
        parts.append("strong credit/width")
    if ivr is not None and float(ivr) >= 0.60:
        parts.append("rich IV-rank")
    if not parts:
        parts.append("balanced range-bound setup")
    return " · ".join(parts)


def _ic_execution_guidance(row) -> str:
    credit = float(row.get("total_credit", 0) or 0)
    if credit <= 0:
        return ""
    sp_score = row.get("spread_score")
    try:
        s = float(sp_score) if sp_score is not None else None
    except Exception:
        s = None
    if s is not None and s >= 0.65:
        return f"LIMIT credit ≥ ${credit:.2f} (mid; tight chains)"
    if s is not None and s <= 0.30:
        return f"LIMIT credit ≥ ${max(credit - 0.20, 0.10):.2f} (work order; wide chains)"
    return f"LIMIT credit ≥ ${max(credit - 0.10, 0.10):.2f} (mid -$0.10)"


def _print_ic_detail_card(row, idx: int, total: int, width: int):
    sym = row.get("symbol", "?")
    exp = pd.to_datetime(row["expiration"]).date()
    sp = float(row.get("short_put_strike", 0))
    lp = float(row.get("long_put_strike", 0))
    sc = float(row.get("short_call_strike", 0))
    lc = float(row.get("long_call_strike", 0))
    credit = float(row.get("total_credit", 0) or 0)
    max_p = float(row.get("max_profit", 0) or 0)
    max_r = float(row.get("max_risk", 0) or 0)
    net_delta = float(row.get("net_delta", 0) or 0)
    quality = float(row.get("quality_score", 0) or 0)

    title = f"  [{idx}/{total}]  {sym}  IC  ${_fmt_strike(lp)}/${_fmt_strike(sp)} - ${_fmt_strike(sc)}/${_fmt_strike(lc)}  exp {exp}"
    if HAS_ENHANCED_CLI:
        print()
        print(ui.rule(width, title=title.strip()))
    else:
        print(f"\n{title}\n  {'-'*(width-2)}")

    ror = (max_p / max_r) if max_r > 0 else 0.0
    be_low = sp - credit
    be_high = sc + credit
    line1 = (
        f"    Credit ${credit:.2f}  max profit ${max_p:.0f}  max risk ${max_r:.0f}  "
        f"RoR {ror*100:.0f}%  net Δ {net_delta:+.3f}  "
        f"BE ${be_low:.2f}–${be_high:.2f}"
    )
    print(line1)

    # Stars retired here too: on condors the composite measures -0.078 and the
    # board's old sort key `return_on_risk` -0.216. Neither belongs in the
    # brightest position on the card.
    _worth_txt = worth_text(row)
    if _worth_txt:
        print(f"    WORTH  {_worth_txt}")
    _score_txt = (fmt.style(f"score {quality:.2f}", 'muted')
                  if HAS_ENHANCED_CLI else f"score {quality:.2f}")
    print(f"    {_score_txt}  ·  Thesis: {_ic_thesis(row)}")

    top_components = _top_contributing_components(
        row,
        ["pop_score", "credit_to_width_score", "delta_neutral_score", "iv_rank_score",
         "liquidity_score", "theta_score", "spread_score"],
    )
    if top_components:
        comp_str = "  ".join(f"{lbl} {val:.2f}" for lbl, val in top_components)
        print(f"    Top components:  {comp_str}")

    exec_g = _ic_execution_guidance(row)
    if exec_g:
        print(f"    Execution:  {exec_g}")


def print_iron_condor_report(df_condors: pd.DataFrame):
    """Prints a dedicated report for iron condors."""
    if df_condors.empty:
        print("\nNo iron condors meeting the criteria were found.")
        return

    WIDTH = get_display_width()
    print()
    if HAS_ENHANCED_CLI:
        print(ui.banner("IRON CONDOR REPORT \u2014 RANGE-BOUND STRATEGIES", [], WIDTH))
    else:
        print("=" * WIDTH)
        print("  IRON CONDOR REPORT (RANGE-BOUND STRATEGIES)")
        print("=" * WIDTH)

    detail_n = min(5, len(df_condors))
    for i in range(detail_n):
        _print_ic_detail_card(df_condors.iloc[i], i + 1, detail_n, WIDTH)

    print()
    if HAS_ENHANCED_CLI:
        print(fmt.colorize("  COMPARISON TABLE", fmt.Colors.BOLD))
        print("  " + fmt.draw_separator(WIDTH - 2))
    else:
        print("  COMPARISON TABLE")
        print("  " + "-" * (WIDTH - 2))

    _delta_hdr = "Net \u0394"
    col_widths = [7, 12, 18, 18, 10, 12, 8, 8]
    hdr_cells = ["Symbol", "Exp", "Put Wing", "Call Wing", "Credit", "Max Risk", "RoR", _delta_hdr]
    hdr_body = fmt.align_columns(hdr_cells, col_widths) + " Score"
    hdr = "  " + hdr_body
    print(fmt.colorize(hdr, fmt.Colors.BOLD) if HAS_ENHANCED_CLI else hdr)
    print(("  " + fmt.draw_separator(WIDTH - 2)) if HAS_ENHANCED_CLI else ("  " + "-" * (WIDTH - 2)))

    for _, row in df_condors.iterrows():
        exp = pd.to_datetime(row["expiration"]).date()
        put_wing = f"{_fmt_strike(row['long_put_strike'])}/{_fmt_strike(row['short_put_strike'])}"
        call_wing = f"{_fmt_strike(row['short_call_strike'])}/{_fmt_strike(row['long_call_strike'])}"
        net_delta = row['net_delta']
        quality = row['quality_score']

        credit_str = fmt.format_money(row['total_credit']) if HAS_ENHANCED_CLI else format_money(row['total_credit'])
        risk_str = fmt.colorize(f"${row['max_risk']:.2f}", fmt.Colors.RED) if HAS_ENHANCED_CLI else format_money(row['max_risk'])
        ror_str = fmt.colorize(f"{row['return_on_risk']:.2f}x", fmt.Colors.GREEN if row['return_on_risk'] > 0.25 else fmt.Colors.YELLOW) if HAS_ENHANCED_CLI else f"{row['return_on_risk']:.2f}x"
        delta_color = fmt.Colors.GREEN if abs(net_delta) < 0.05 else fmt.Colors.RED
        delta_str = fmt.colorize(f"{net_delta:+.3f}", delta_color) if HAS_ENHANCED_CLI else f"{net_delta:+.3f}"
        # Plain number, no stars. A star rating reads as a verdict and this
        # metric has not earned one on either spread table.
        score_str = (fmt.style(f"{quality:.2f}", 'muted')
                     if HAS_ENHANCED_CLI else f"{quality:.2f}")

        cells = [row['symbol'], str(exp), put_wing, call_wing,
                 credit_str, risk_str, ror_str, delta_str]
        print("  " + fmt.align_columns(cells, col_widths) + " " + score_str)

    if HAS_ENHANCED_CLI:
        print("\n" + fmt.draw_separator(WIDTH))
        print(fmt.colorize("  Iron Condors profit from range-bound movement with defined risk on both sides.", fmt.Colors.DIM))
        print(fmt.colorize("  Net Delta closer to 0 = more neutral position.", fmt.Colors.DIM))
    else:
        print("\n  Iron Condors profit from range-bound movement with defined risk on both sides.")
        print("  Net Delta shows directional bias (closer to 0 = more neutral)")


def print_lottery_ticket_report(df: "pd.DataFrame", underlying_price: float, market_trend: str, volatility_regime: str):
    """Dedicated report for Lottery Ticket mode.

    Shows far-OTM cheap options ranked by lottery_ticket_score. Each card highlights
    the catalyst (earnings, squeeze, unusual flow) that could drive a massive move,
    plus the estimated multiplier if the stock moves one expected move.
    """
    if df.empty:
        print("\nNo lottery ticket candidates found.")
        return

    import pandas as _pd

    WIDTH = get_display_width()
    top = df.head(10)

    def _optf(v):
        """float(v) or None, tolerating NaN/None/strings."""
        try:
            if v is None or (isinstance(v, float) and v != v) or _pd.isna(v):
                return None
            return float(v)
        except (TypeError, ValueError):
            return None

    def _pct(v, nd=0):
        f = _optf(v)
        return f"{f*100:.{nd}f}%" if f is not None else "  ?"

    def _mult(v):
        f = _optf(v)
        return f"{f:.1f}x" if f is not None else "  ?"

    def _play_badge(play):
        colors = {"BOUNCE": fmt.Colors.GREEN, "BREAKOUT": fmt.Colors.BRIGHT_GREEN,
                  "CRASH": fmt.Colors.RED, "SQUEEZE": fmt.Colors.MAGENTA,
                  "CATALYST": fmt.Colors.BRIGHT_CYAN, "LONGSHOT": fmt.Colors.DIM}
        play = play or "LONGSHOT"
        return fmt.colorize(f"{play:<8}", colors.get(play, fmt.Colors.DIM)) if HAS_ENHANCED_CLI else f"{play:<8}"

    # ── Catalyst radar: what kinds of plays are live, and how many clear the bar ──
    from collections import Counter
    plays_present = [str(r.get("lottery_play", "LONGSHOT") or "LONGSHOT") for _, r in top.iterrows()]
    play_counts = Counter(plays_present)
    n_edge = sum(1 for _, r in top.iterrows() if bool(r.get("lottery_edge", False)))
    n_trap = sum(1 for _, r in top.iterrows() if str(r.get("lottery_crush", "") or ""))
    radar = "  ".join(f"{v}x {k}" for k, v in play_counts.most_common())

    print()
    if HAS_ENHANCED_CLI:
        print(ui.banner("LOTTERY BOARD — HIGH-LEVERAGE FAR-OTM LONG-SHOTS", [], WIDTH))
        print(fmt.colorize(f"  Market: {market_trend}  |  Vol Regime: {volatility_regime}", fmt.Colors.DIM))
        print(f"  Catalyst radar: {fmt.colorize(radar, fmt.Colors.BRIGHT_CYAN)}")
        print(f"  {fmt.colorize(f'✦ {n_edge} clear the edge bar', fmt.Colors.BRIGHT_GREEN)}"
              f"   {fmt.colorize(f'⚠ {n_trap} crush-trap (shown, not picked)', fmt.Colors.YELLOW)}")
    else:
        print("=" * WIDTH)
        print("  LOTTERY BOARD (HIGH-LEVERAGE FAR-OTM LONG-SHOTS)")
        print(f"  Market: {market_trend}  |  Vol Regime: {volatility_regime}")
        print(f"  Catalyst radar: {radar}")
        print(f"  * {n_edge} clear the edge bar   ! {n_trap} crush-trap (shown, not picked)")
        print("=" * WIDTH)

    print()

    # ── Detail cards ───────────────────────────────────────────────────────────
    for rank, (_, row) in enumerate(top.iterrows(), 1):
        sym    = str(row.get("symbol", "?"))
        opt_type = str(row.get("type", "?")).upper()
        strike = float(row.get("strike", 0))
        exp    = str(row.get("expiration", "?"))
        prem   = float(row.get("premium", 0))
        score  = float(row.get("lottery_ticket_score", 0) or 0)
        delta  = float(row.get("abs_delta", 0) or 0)
        iv     = float(row.get("impliedVolatility", 0) or 0)
        vol    = int(row.get("volume", 0) or 0)
        oi     = int(row.get("openInterest", 0) or 0)
        play   = str(row.get("lottery_play", "LONGSHOT") or "LONGSHOT")
        edge   = bool(row.get("lottery_edge", False))
        crush  = str(row.get("lottery_crush", "") or "")
        hit_p  = row.get("lottery_hit_prob")
        tail1  = row.get("lottery_tail1")
        tail2  = row.get("lottery_tail2")
        be_mv  = row.get("lottery_be_move")
        em_mv  = row.get("lottery_em_move")
        be_vs  = row.get("lottery_be_vs_em")

        # Verdict badge: crush trap wins (never picked), else edge / speculative.
        if crush:
            badge = fmt.colorize("⚠ CRUSH TRAP", fmt.Colors.YELLOW, bold=True) if HAS_ENHANCED_CLI else "! CRUSH TRAP"
            badge_note = crush
        elif edge:
            badge = fmt.colorize("✦ EDGE", fmt.Colors.BRIGHT_GREEN, bold=True) if HAS_ENHANCED_CLI else "* EDGE"
            badge_note = "cheap IV + reachable strike + catalyst/momentum"
        else:
            badge = fmt.colorize("· speculative", fmt.Colors.DIM) if HAS_ENHANCED_CLI else "speculative"
            badge_note = ""

        reach = ""
        if _optf(be_mv) is not None and _optf(em_mv) is not None:
            reach = f"needs {_pct(be_mv,0)} vs EM {_pct(em_mv,0)}"
            if _optf(be_vs) is not None:
                reach += f" ({_optf(be_vs):.1f}× EM)"

        if HAS_ENHANCED_CLI:
            type_color = fmt.Colors.GREEN if opt_type == "CALL" else fmt.Colors.RED
            print(fmt.draw_separator(WIDTH))
            sym_str   = fmt.colorize(f"#{rank} {sym}", fmt.Colors.BRIGHT_WHITE, bold=True)
            type_str  = fmt.colorize(f"{opt_type}", type_color, bold=True)
            score_str = fmt.colorize(f"{score:.2f}", fmt.Colors.BRIGHT_YELLOW, bold=True)
            print(f"  {sym_str}  {_play_badge(play)}  {type_str}  ${strike:.0f}  exp {exp}  |  {badge}  Score {score_str}")
            print(fmt.colorize(f"  Premium ${prem:.2f} (${prem*100:.0f})  |  Δ {delta:.3f}  IV {iv:.0%}  Vol {vol:,}  OI {oi:,}", fmt.Colors.DIM))
            metrics_line = (f"  Hit≥3x ~ {fmt.colorize(_pct(hit_p,0), fmt.Colors.BRIGHT_WHITE)}"
                            f"  |  Tail @1EM {_mult(tail1)}  @2EM {_mult(tail2)}")
            if reach:
                metrics_line += f"  |  {reach}"
            print(metrics_line)
            if badge_note:
                print(fmt.colorize(f"    {badge_note}", fmt.Colors.DIM))
        else:
            print("-" * WIDTH)
            print(f"  #{rank} {sym}  {play}  {opt_type}  ${strike:.0f}  exp {exp}  |  {badge}  Score {score:.2f}")
            print(f"     Premium ${prem:.2f} (${prem*100:.0f})  |  delta {delta:.3f}  IV {iv:.0%}  Vol {vol:,}  OI {oi:,}")
            line = f"     Hit>=3x ~ {_pct(hit_p,0)}  |  Tail @1EM {_mult(tail1)}  @2EM {_mult(tail2)}"
            if reach:
                line += f"  |  {reach}"
            print(line)
            if badge_note:
                print(f"       {badge_note}")

    # ── Board table ──────────────────────────────────────────────────────────────
    print()
    if HAS_ENHANCED_CLI:
        print(fmt.draw_separator(WIDTH))
        print(fmt.colorize("  BOARD", fmt.Colors.BOLD))
        print("  " + fmt.draw_separator(WIDTH - 2))
    else:
        print("  BOARD")
        print("  " + "-" * (WIDTH - 2))

    hdr = (f"  {'Sym':<6} {'Play':<9} {'T':<2} {'Strike':>7} {'Prem':>6} "
           f"{'IV':>5} {'Hit':>5} {'T@1':>5} {'T@2':>5} {'Score':>6}  Flag")
    print(fmt.colorize(hdr, fmt.Colors.BOLD) if HAS_ENHANCED_CLI else hdr)
    print(("  " + fmt.draw_separator(WIDTH - 2)) if HAS_ENHANCED_CLI else ("  " + "-" * (WIDTH - 2)))

    for _, row in top.iterrows():
        sym    = str(row.get("symbol", "?"))[:6]
        opt_type = str(row.get("type", "?"))[:1].upper()
        strike = float(row.get("strike", 0))
        prem   = float(row.get("premium", 0))
        score  = float(row.get("lottery_ticket_score", 0) or 0)
        iv     = float(row.get("impliedVolatility", 0) or 0)
        play   = str(row.get("lottery_play", "LONGSHOT") or "LONGSHOT")
        flag = "⚠trap" if str(row.get("lottery_crush", "") or "") else ("✦edge" if bool(row.get("lottery_edge", False)) else "-")
        if not HAS_ENHANCED_CLI:
            flag = flag.replace("⚠", "!").replace("✦", "*")
        hit_s  = _pct(row.get("lottery_hit_prob"), 0)
        t1_s   = _mult(row.get("lottery_tail1"))
        t2_s   = _mult(row.get("lottery_tail2"))

        if HAS_ENHANCED_CLI:
            type_color = fmt.Colors.GREEN if opt_type == "C" else fmt.Colors.RED
            t_str = fmt.colorize(opt_type, type_color)
            score_str = fmt.colorize(f"{score:.2f}", fmt.Colors.BRIGHT_YELLOW)
        else:
            t_str = opt_type
            score_str = f"{score:.2f}"

        print(f"  {sym:<6} {play:<9} {t_str:<2} {strike:>7.2f} ${prem:>4.2f} "
              f"{iv:>5.0%} {hit_s:>5} {t1_s:>5} {t2_s:>5} {score_str:>6}  {flag}")

    # ── Honest footer ────────────────────────────────────────────────────────────
    print()
    key_lines = [
        "Hit≥3x = modeled P[ticket returns ≥3× debit] held to expiry (realized vol when available).",
        "Tail @NEM = BS-repriced multiple if the stock travels N expected-moves mid-life.",
        "✦ edge = cheap IV + reachable strike (≤2.5σ) + a real catalyst/aligned momentum + exitable.",
        "⚠ crush-trap = rich IV into an event: overpaying, IV-crush eats the move. Shown, never picked.",
        "Base reality: naked far-OTM is negative-EV on average. Tiny size; the sleeve exists to",
        "measure whether the ✦-edge subset actually beats that. Most tickets expire worthless.",
    ]
    for ln in key_lines:
        print(fmt.colorize("  " + ln, fmt.Colors.DIM) if HAS_ENHANCED_CLI else "  " + ln.replace("≥", ">=").replace("✦", "*").replace("⚠", "!").replace("×", "x").replace("≤", "<=").replace("σ", "sd"))
