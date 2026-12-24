"""3-Tier Cross-Asset Opportunity Finder ("Find Something For Me").

Aggregates live Option A (stocks/options) and Option B (crypto) snapshots into three honest tiers:
  - Tier 1 (Tested): only sources whose registered test is VALIDATED or LEAD in `configs/research_ledger.json`
    (read through `src.decision_hub.evidence`), computed on fresh data. A source the ledger does not back is moved
    to Tier 2 with its ledger label in the badge, whatever the code that produced it believed.
  - Tier 2 (Multi-Lens Confluence): names where multiple independent live engines agree with clean
    friction and zero AVOID/landmine flags — explicitly labelled unproven / discretionary size.
  - Tier 3 (On Deck): setups one concrete condition away (liquidity window, SMA flip, cooling funding,
    post-earnings reset, stale data) so the user can wait instead of forcing a buy.

Every item names its `signal_id`, carries the evidence for it, and records the reference price it was shown at
(`ref_px`, or None when no price was available; never filled). The crypto trend lean is the registered coin-call
rule itself (`coin_call.rule_lean`): the last 100 completed daily bars and a 2 x ATR stop.

Never reads or exposes locked forward-study returns.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.crypto_desk.coin_call import COINS as CALL_COINS
from src.crypto_desk.coin_call import HOLD_DAYS, rule_lean
from src.crypto_desk.decision import btc_correlation
from src.crypto_desk.live import DeskSnapshot
from src.crypto_desk.trade_lab import build_evidence_compass
from src.decision_hub.evidence import load_ledger, signal_status
from src.topdown.best_action import BestActionBundle
from src.topdown.hub import DiscoveryHub

# Which registered rule each source is
SLOT_SIGNAL: Dict[str, str] = {
    "TFSA_CORE": "core_sleeve",
    "TFSA_STOCK": "equity_pullback",
    "TAXABLE_OPTIONS": "spy_o1_bull_put",
}
TREND_SIGNAL: Dict[str, str] = {"BTC": "btc_trend_long", "ETH": "eth_trend_long"}
BEARISH_PLAYBOOKS = frozenset({"etf_bear_call"})
BEARISH_EVENTS = ("GUIDANCE_CUT_8K",)
FRESHNESS_KEY: Dict[str, str] = {"equity": "equity_ohlcv", "crypto": "crypto_snapshot"}

Ref = Tuple[Optional[float], Optional[str], str]
_NO_REF: Ref = (None, None, "unavailable")


def _item(
    *,
    asset_class: str,
    symbol: str,
    direction: str,
    tier: int,
    badge: str,
    headline: str,
    why: str,
    friction_note: str,
    signal_id: str,
    ref: Ref = _NO_REF,
    trigger_note: str = "",
    horizon_days: float = 7.0,
    stop_pct: float = 0.05,
    source_tag: str = "tier2_confluence",
    score_key: float = 0.0,
    account_type: Optional[str] = None,
    vehicle_id: Optional[str] = None,
) -> Dict[str, Any]:
    ep: Dict[str, Any] = {
        "asset_class": asset_class,
        "symbol": symbol,
        "direction": direction,
        "horizon_days": horizon_days,
        "stop_pct": stop_pct,
        "source": source_tag,
        "signal_id": signal_id,
    }
    if account_type:
        ep["account_type"] = account_type
    if vehicle_id:
        ep["vehicle_id"] = vehicle_id
    return {
        "asset_class": asset_class,
        "symbol": symbol,
        "direction": direction,
        "tier": tier,
        "badge": badge,
        "headline": headline,
        "why": why,
        "friction_note": friction_note,
        "trigger_note": trigger_note,
        "signal_id": signal_id,
        "ref_px": ref[0],
        "ref_asof": ref[1],
        "ref_source": ref[2],
        "evaluate_params": ep,
        "_sort": score_key,
    }


def _equity_ref(hub: Optional[DiscoveryHub], symbol: str) -> Ref:
    """Last cached daily close and its date; nothing when the last close is missing (never an earlier one)."""
    if hub is None or symbol not in (hub.ohlcv or {}):
        return _NO_REF
    try:
        dates, closes, _vols = hub.ohlcv[symbol]
        px = float(closes[-1])
        day = str(dates[-1])
    except (IndexError, TypeError, ValueError):
        return _NO_REF
    return (px, day, "equity_ohlcv") if math.isfinite(px) and px > 0.0 else _NO_REF


def _crypto_ref(snap: DeskSnapshot, coin: str) -> Ref:
    asset = snap.assets.get(coin)
    px = float(getattr(asset, "mark_px", float("nan")) or float("nan")) if asset is not None else float("nan")
    if not (math.isfinite(px) and px > 0.0):
        return _NO_REF
    when = dt.datetime.fromtimestamp(int(snap.asof_ms) / 1000.0, tz=dt.timezone.utc).isoformat(timespec="seconds")
    return px, when, "hyperliquid_mark"


def _collect_equity_tiers(
    hub: Optional[DiscoveryHub],
    best: Optional[BestActionBundle],
) -> TupleListDict:
    t1: List[Dict[str, Any]] = []
    t2: List[Dict[str, Any]] = []
    t3: List[Dict[str, Any]] = []

    exec_win = best.execution_window if best is not None else ""
    exec_note = best.execution_note if best is not None else ""
    wide_open = "WIDE" in exec_win.upper()

    # ── Tier 1: Validated Core & O1 Lead ──────────────────────────────────
    if best is not None:
        for act in best.actions:
            if act.evidence_label in ("PROVEN", "PROMISING"):
                if not act.tickers:
                    continue
                primary_sym = act.tickers[0]
                sig = SLOT_SIGNAL.get(act.slot, "my_idea")
                slot_horizon = 30.0 if act.slot == "TFSA_CORE" else (14.0 if act.slot == "TFSA_STOCK" else 60.0)
                slot_stop = 0.07 if act.slot == "TFSA_STOCK" else 0.05
                slot_acct = "taxable" if act.slot == "TAXABLE_OPTIONS" else None
                slot_veh = "bull_put_spread" if act.slot == "TAXABLE_OPTIONS" else None
                if wide_open and act.slot == "TAXABLE_OPTIONS":
                    t3.append(_item(
                        asset_class="equity",
                        symbol=primary_sym,
                        direction="bull",
                        tier=3,
                        badge="WAIT FOR WINDOW",
                        headline=f"{primary_sym} — {act.headline}",
                        why=act.why,
                        friction_note=exec_note or "09:45 ET spreads are historically wide; wait for 12:00 or 15:45 ET.",
                        trigger_note="Re-check at 12:00 ET or 15:45 ET for tighter limit fills.",
                        signal_id=sig,
                        ref=_equity_ref(hub, primary_sym),
                        horizon_days=60.0,
                        stop_pct=0.05,
                        source_tag="tier1_proven",
                        score_key=90.0,
                        account_type=slot_acct,
                        vehicle_id=slot_veh,
                    ))
                else:
                    t1.append(_item(
                        asset_class="equity",
                        symbol=primary_sym,
                        direction="bull",
                        tier=1,
                        badge=act.evidence_label,
                        headline=act.headline,
                        why=f"{act.why} {act.prob_text}".strip(),
                        friction_note=act.sizing_text or exec_note or "Follow scheduled rebalance / limit fill rule.",
                        signal_id=sig,
                        ref=_equity_ref(hub, primary_sym),
                        horizon_days=slot_horizon,
                        stop_pct=slot_stop,
                        source_tag="tier1_proven",
                        score_key=100.0 if act.evidence_label == "PROVEN" else 80.0,
                        account_type=slot_acct,
                        vehicle_id=slot_veh,
                    ))

    # ── Tier 2 & 3: Multi-Lens Convergence across DiscoveryHub ────────────
    if hub is not None and hub.lenses:
        pos_hits: Dict[str, List[Dict[str, Any]]] = {}
        bear_hits: Dict[str, List[str]] = {}
        seen_lenses: Dict[str, set[str]] = {}
        avoid_hits: Dict[str, List[str]] = {}

        for res in hub.lenses:
            lbl = str(res.lens.label or "").upper()
            lens_key = str(getattr(res.lens, "id", "") or res.lens.title)
            for row in res.rows:
                tk = str(row.ticker).strip().upper()
                if not tk:
                    continue
                row_avoids = [str(f) for f in (row.flags or ()) if "AVOID" in str(f).upper()]
                if lbl == "AVOID" or row_avoids:
                    avoid_hits.setdefault(tk, []).append(f"{res.lens.title}: {row.why}")
                elif _is_bearish_row(row):
                    # A Bear Call is a bet against the ticker: it is never a vote for going long.
                    bear_hits.setdefault(tk, []).append(f"{res.lens.title}: {row.why}")
                else:
                    # One lens emitting multiple filings/rows for the same ticker is still one lens.
                    seen_tk = seen_lenses.setdefault(tk, set())
                    if lens_key in seen_tk:
                        continue
                    seen_tk.add(lens_key)
                    pos_hits.setdefault(tk, []).append({
                        "lens": res.lens.title,
                        "label": lbl,
                        "why": row.why,
                        "flags": list(row.flags),
                    })

        for tk, hits in pos_hits.items():
            avoids = avoid_hits.get(tk) or []
            if avoids:
                # Interesting on positive lenses, but blocked by an AVOID flag (e.g., earnings) -> On Deck!
                if len(hits) >= 2:
                    t3.append(_item(
                        asset_class="equity",
                        symbol=tk,
                        direction="bull",
                        tier=3,
                        badge="EVENT HOLD",
                        headline=f"{tk} — {len(hits)} lenses active, blocked by event/risk flag",
                        why=" · ".join(h["lens"] for h in hits[:3]),
                        friction_note=avoids[0],
                        trigger_note="Re-evaluate after the flagged event clears.",
                        signal_id="equity_lens_confluence",
                        ref=_equity_ref(hub, tk),
                        horizon_days=21.0,
                        stop_pct=0.05,
                        source_tag="tier2_confluence",
                        score_key=float(len(hits) * 10),
                    ))
                continue

            if len(hits) >= 2:
                lens_names = ", ".join(dict.fromkeys(h["lens"] for h in hits[:4]))
                has_lead = any(h["label"] in ("PROVEN", "PROMISING") for h in hits)
                all_flags = {str(f).upper() for h in hits for f in (h.get("flags") or ())}
                if "BEAR_REGIME" in all_flags:
                    t3.append(_item(
                        asset_class="equity",
                        symbol=tk,
                        direction="bull",
                        tier=3,
                        badge="REGIME HOLD",
                        headline=f"{tk} — {len(hits)} lenses active, paused by BEAR_REGIME",
                        why=f"{lens_names}. {hits[0]['why']}",
                        friction_note=(
                            "Blocked by BEAR_REGIME (SPY <200d or high vol) — watchlist only; do not force longs."
                            + (f" ({exec_win})" if exec_win else "")
                        ),
                        trigger_note="Re-evaluate once market regime clears BEAR_REGIME.",
                        signal_id="equity_lens_confluence",
                        ref=_equity_ref(hub, tk),
                        horizon_days=21.0,
                        stop_pct=0.05,
                        source_tag="tier2_confluence",
                        score_key=float(len(hits) * 10),
                    ))
                    continue
                t2.append(_item(
                    asset_class="equity",
                    symbol=tk,
                    direction="bull",
                    tier=2,
                    badge=f"{len(hits)}-LENS CONFLUENCE",
                    headline=f"{tk} — aligned across {len(hits)} independent lenses",
                    why=f"{lens_names}. {hits[0]['why']}",
                    friction_note=(
                        "Unproven combination — size small and check Cost Wall in Evaluate."
                        + (f" One lens points the other way: {bear_hits[tk][0]}." if tk in bear_hits else "")
                        + (f" ({exec_win})" if exec_win else "")
                    ),
                    signal_id="equity_lens_confluence",
                    ref=_equity_ref(hub, tk),
                    horizon_days=21.0,
                    stop_pct=0.05,
                    source_tag="tier2_confluence",
                    score_key=float(len(hits) * 20 + (15 if has_lead else 0)),
                ))

    return t1, t2, t3


def _is_bearish_row(row: Any) -> bool:
    """True when a lens row is itself a bearish idea (its playbook or filing type says so)."""
    why = str(getattr(row, "why", "") or "")
    return (str(getattr(row, "playbook_id", "") or "") in BEARISH_PLAYBOOKS or why.startswith("Bear Call")
            or any(why.startswith(f"[{ev}]") for ev in BEARISH_EVENTS))


def _collect_crypto_tiers(snap: Optional[DeskSnapshot]) -> TupleListDict:
    t1: List[Dict[str, Any]] = []
    t2: List[Dict[str, Any]] = []
    t3: List[Dict[str, Any]] = []
    if snap is None:
        return t1, t2, t3

    btc_df = snap.high_risk_daily.get("BTC")
    btc_gate = snap.bundle.btc_gate
    macro_block = snap.macro.posture == "HEDGED_ONLY"

    # ── Tier 1: BTC / ETH long coin-call lean, exactly the registered rule ──
    for sym in ("BTC", "ETH"):
        asset = snap.assets.get(sym)
        df = snap.high_risk_daily.get(sym)
        if asset is None or df is None or df.empty:
            continue
        ref = _crypto_ref(snap, sym)
        if ref[0] is None:
            continue
        got, stop_frac = rule_lean(df, int(snap.asof_ms), float(ref[0]))
        if got.side == "long" and stop_frac is not None:
            t1.append(_item(
                asset_class="crypto",
                symbol=sym,
                direction="bull",
                tier=1,
                badge="LEAD (PRE-2020)",
                headline=f"{sym} long trend lean active (28d & 100d aligned)",
                why=(
                    f"28d {(got.ret28 or 0.0) * 100:+.1f}%, vs 100d SMA {(got.vs_sma100 or 0.0) * 100:+.1f}%. "
                    "Supported on 2014–2019 history only; modern survival tracked forward."
                ),
                friction_note=f"Funding {asset.funding_apr_simple * 100:+.0f}% APR; macro {snap.macro.posture.lower()}.",
                signal_id=TREND_SIGNAL[sym],
                ref=ref,
                horizon_days=float(HOLD_DAYS),
                stop_pct=float(stop_frac),
                source_tag="tier1_proven",
                score_key=85.0 if sym == "BTC" else 80.0,
            ))
        elif got.vs_sma100 is not None and abs(got.vs_sma100) <= 0.03:
            # Close to flipping 100d SMA -> On Deck!
            t3.append(_item(
                asset_class="crypto",
                symbol=sym,
                direction="bull" if (got.ret28 or 0.0) >= 0.0 else "bear",
                tier=3,
                badge="NEAR SMA FLIP",
                headline=f"{sym} sits {got.vs_sma100 * 100:+.1f}% from its 100-day average",
                why=f"28d return is {(got.ret28 or 0.0) * 100:+.1f}%; waiting for daily close confirmation.",
                friction_note=f"Funding {asset.funding_apr_simple * 100:+.0f}% APR.",
                trigger_note="Watch for a completed daily close back across the 100d SMA.",
                signal_id=TREND_SIGNAL[sym],
                ref=ref,
                horizon_days=float(HOLD_DAYS),
                stop_pct=0.06,
                source_tag="tier1_proven",
                score_key=60.0,
            ))

    for opp in snap.bundle.funding_carry:
        if opp.auto_exit_triggered:
            continue
        if opp.capital_adjusted_apr >= 0.12 and opp.spot_venue_tag == "HL_NATIVE_SPOT":
            t1.append(_item(
                asset_class="crypto",
                symbol=opp.coin,
                direction="bull",
                tier=1,
                badge="SPECULATIVE CARRY",
                headline=f"{opp.coin} spot-perp carry ({opp.capital_adjusted_apr * 100:+.1f}% net APR)",
                why=f"Delta-neutral long {opp.spot_pair} + short perp; breakeven {opp.breakeven_hours:.0f}h.",
                friction_note="Speculative tier: positive in walk-forward ONLY when filled passively (maker ALO).",
                signal_id="crypto_funding_carry",
                ref=_crypto_ref(snap, opp.coin),
                horizon_days=14.0,
                stop_pct=0.10,
                source_tag="tier1_proven",
                score_key=70.0 + min(20.0, opp.capital_adjusted_apr * 100.0),
            ))

    # ── Tier 2 & 3: Structural Compass Confluence across Universe ─────────
    for coin in snap.universe[:30]:
        asset = snap.assets.get(coin)
        if asset is None or asset.day_ntl_vlm < 10_000_000.0:
            continue
        df = snap.high_risk_daily.get(coin)
        micro = snap.bundle.features.get(coin)
        corr = 1.0 if coin == "BTC" else btc_correlation(df, btc_df, asof_ms=snap.asof_ms)
        comp = build_evidence_compass(
            asset,
            daily=df,
            asof_ms=snap.asof_ms,
            btc_gate=btc_gate,
            btc_corr=corr,
            micro=micro,
            deribit_info={"available": False},
            rv20=None,
            divergence=snap.divergence,
        )
        cnt = comp["counts"]
        best_side = "long" if cnt["long"] >= cnt["short"] else "short"
        n_aligned = cnt[best_side]
        n_opp = cnt["short" if best_side == "long" else "long"]

        if n_aligned >= 3 and n_opp == 0:
            aligned_names = [p["label"] for p in comp["pillars"] if p["lean"] == best_side]
            direction = "bull" if best_side == "long" else "bear"
            if macro_block:
                t3.append(_item(
                    asset_class="crypto",
                    symbol=coin,
                    direction=direction,
                    tier=3,
                    badge="MACRO HOLD",
                    headline=f"{coin} {best_side} ({n_aligned} aligned pillars) — held for macro event",
                    why=", ".join(aligned_names),
                    friction_note=f"Macro throttle is HEDGED_ONLY ({' '.join(snap.macro.reasons[:1])}).",
                    trigger_note="Re-evaluate once contested macro event passes.",
                    signal_id="crypto_compass_confluence",
                    ref=_crypto_ref(snap, coin),
                    horizon_days=3.0,
                    stop_pct=0.05,
                    source_tag="tier2_confluence",
                    score_key=float(n_aligned * 15),
                ))
            else:
                f_apr = asset.funding_apr_simple
                f_tail = (best_side == "long" and f_apr < 0.0) or (best_side == "short" and f_apr > 0.0)
                t2.append(_item(
                    asset_class="crypto",
                    symbol=coin,
                    direction=direction,
                    tier=2,
                    badge=f"{n_aligned}-PILLAR ALIGN",
                    headline=f"{coin} {best_side} — {n_aligned} structural pillars aligned, 0 opposing",
                    why=", ".join(aligned_names) + ".",
                    friction_note=(
                        f"Funding {'tailwind' if f_tail else 'headwind'} ({f_apr * 100:+.0f}% APR). "
                        "Unproven discretionary confluence — check Trade Lab odds & safe leverage."
                    ),
                    signal_id="crypto_compass_confluence",
                    ref=_crypto_ref(snap, coin),
                    horizon_days=3.0,
                    stop_pct=0.05,
                    source_tag="tier2_confluence",
                    score_key=float(n_aligned * 20 + (10 if f_tail else 0) + math.log10(max(asset.day_ntl_vlm, 1.0))),
                ))
        elif n_aligned >= 2 and n_opp == 1 and coin in CALL_COINS:
            # Major coin with 1 opposing pillar (e.g. high funding headwind) -> On Deck
            blocker = next((p for p in comp["pillars"] if p["lean"] != best_side and p["lean"] in ("long", "short")), None)
            if blocker is not None:
                t3.append(_item(
                    asset_class="crypto",
                    symbol=coin,
                    direction="bull" if best_side == "long" else "bear",
                    tier=3,
                    badge="1 FACTOR AWAY",
                    headline=f"{coin} {best_side} — {n_aligned} pillars aligned, waiting on {blocker['label'].lower()}",
                    why=f"Opposing factor: {blocker['label']} ({blocker['value']}).",
                    friction_note=blocker["detail"],
                    trigger_note=f"Wait for {blocker['label'].lower()} to normalize before entering.",
                    signal_id="crypto_compass_confluence",
                    ref=_crypto_ref(snap, coin),
                    horizon_days=5.0,
                    stop_pct=0.05,
                    source_tag="tier2_confluence",
                    score_key=50.0,
                ))

    return t1, t2, t3


TupleListDict = tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]


def _fresh(freshness: Optional[Mapping[str, Any]], asset_class: str, *, signal_id: Optional[str] = None) -> bool:
    """True when no freshness report was given, or the data backing this pick has status `ok`."""
    if freshness is None:
        return True
    entry = freshness.get(FRESHNESS_KEY.get(asset_class, "")) or {}
    if str(entry.get("status") or "") != "ok":
        return False
    if signal_id == "spy_o1_bull_put" and "chain_archive" in freshness:
        ch = freshness.get("chain_archive") or {}
        if str(ch.get("status") or "") != "ok":
            return False
    return True


def _behind_market(row: Mapping[str, Any], freshness: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Why a stock pick's own close is not current, or None when it is (or there is no market date to compare).

    The equity status above is SPY's age alone. On 2026-12-03 SPY had its 12-02 close while XLE stopped at 11-30,
    and the core pick still showed as Tier 1 on a three-day-old price.
    """
    if freshness is None or row.get("asset_class") != "equity":
        return None
    market = str((freshness.get(FRESHNESS_KEY["equity"]) or {}).get("last_date") or "")[:10]
    if not market:
        return None
    own = str(row.get("ref_asof") or "")[:10]
    if not own:
        return f"{row['symbol']} has no saved close; the market's last close is {market}."
    if own < market:
        return f"{row['symbol']}'s last saved close is {own}, older than the market's {market}."
    return None


def _place_by_evidence(
    t1: List[Dict[str, Any]],
    t2: List[Dict[str, Any]],
    t3: List[Dict[str, Any]],
    *,
    ledger: Mapping[str, Any],
    freshness: Optional[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Attach ledger evidence to every item; keep in Tier 1 only proven sources on fresh data."""
    for row in (*t1, *t2, *t3):
        row["evidence"] = signal_status(row["signal_id"], ledger=ledger)
    kept: List[Dict[str, Any]] = []
    for row in t1:
        ev = row["evidence"]
        if not ev["proven"]:
            row["tier"] = 2
            row["badge"] = f"{row['badge']} · {ev['label']}"
            row["evaluate_params"]["source"] = "tier2_confluence"
            row["friction_note"] = f"{row['friction_note']} Research ledger: {ev['status']} — {ev['finding']}".strip()
            t2.append(row)
        elif not _fresh(freshness, row["asset_class"], signal_id=row["signal_id"]) or _behind_market(row, freshness):
            behind = _behind_market(row, freshness)
            row["tier"] = 3
            row["badge"] = "REFRESH DATA"
            row["trigger_note"] = (f"{behind} " if behind else "The data behind this pick is stale. ") + \
                "Refresh, then re-check before acting."
            row["evaluate_params"]["signal_id"] = None
            row["evaluate_params"]["source"] = "my_idea"
            t3.append(row)
        else:
            kept.append(row)
    return kept


def build_opportunity_finder(
    *,
    equity_hub: Optional[DiscoveryHub] = None,
    equity_best: Optional[BestActionBundle] = None,
    crypto_snap: Optional[DeskSnapshot] = None,
    asset_filter: str = "all",
    freshness: Optional[Mapping[str, Any]] = None,
    ledger: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the unified 3-Tier Opportunity Finder across Stocks/Options and Crypto."""
    filt = str(asset_filter or "all").strip().lower()
    if filt not in ("all", "equity", "crypto"):
        filt = "all"

    t1: List[Dict[str, Any]] = []
    t2: List[Dict[str, Any]] = []
    t3: List[Dict[str, Any]] = []

    if filt in ("all", "equity"):
        e1, e2, e3 = _collect_equity_tiers(equity_hub, equity_best)
        t1.extend(e1)
        t2.extend(e2)
        t3.extend(e3)

    if filt in ("all", "crypto"):
        c1, c2, c3 = _collect_crypto_tiers(crypto_snap)
        t1.extend(c1)
        t2.extend(c2)
        t3.extend(c3)

    led = load_ledger() if ledger is None else ledger
    t1 = _place_by_evidence(t1, t2, t3, ledger=led, freshness=freshness)

    def _spark_for(row: Mapping[str, Any]) -> Tuple[List[float], Optional[float]]:
        sym = str(row.get("symbol") or "").upper()
        ac = str(row.get("asset_class") or "").lower()
        pts: List[float] = []
        if ac == "equity" and equity_hub is not None and sym in (equity_hub.ohlcv or {}):
            try:
                _ds, cs, _vs = equity_hub.ohlcv[sym]
                pts = [round(float(x), 4) for x in cs[-21:] if math.isfinite(float(x)) and float(x) > 0.0]
            except Exception:
                pts = []
        elif ac == "crypto" and crypto_snap is not None:
            df = (crypto_snap.high_risk_daily or {}).get(sym)
            if df is not None and not df.empty and "close" in df.columns:
                try:
                    raw_c = df["close"].dropna().tail(21).tolist()
                    pts = [round(float(x), 6) for x in raw_c if math.isfinite(float(x)) and float(x) > 0.0]
                except Exception:
                    pts = []
        ret20: Optional[float] = None
        if len(pts) >= 2 and pts[0] > 0.0:
            base = pts[-21] if len(pts) >= 21 else pts[0]
            if base > 0.0:
                ret20 = round((pts[-1] / base - 1.0) * 100.0, 2)
        return pts, ret20

    def _finish(rows: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        rows.sort(key=lambda r: (-float(r.get("_sort") or 0.0), r["asset_class"], r["symbol"]))
        out: List[Dict[str, Any]] = []
        seen = set()
        for r in rows:
            key = (r["asset_class"], r["symbol"], r["direction"], r["badge"])
            if key in seen:
                continue
            seen.add(key)
            clean_row = {k: v for k, v in r.items() if k != "_sort"}
            sp, r20 = _spark_for(clean_row)
            if sp:
                clean_row["spark"] = sp
            if r20 is not None:
                clean_row["ret_20d_pct"] = r20
            out.append(clean_row)
            if len(out) >= limit:
                break
        return out

    tier1 = _finish(t1, 10)
    tier2 = _finish(t2, 12)
    tier3 = _finish(t3, 10)

    profit_loop: Dict[str, Any] = {}
    try:
        from src.profit_loop import build_profit_loop

        profit_loop = build_profit_loop()
    except Exception:
        pass

    return {
        "asset_filter": filt,
        "profit_loop": profit_loop,
        "sources": {
            "equity_available": equity_hub is not None or equity_best is not None,
            "crypto_available": crypto_snap is not None,
        },
        "tier1_proven": tier1,
        "tier2_confluence": tier2,
        "tier3_on_deck": tier3,
        "counts": {"tier1": len(tier1), "tier2": len(tier2), "tier3": len(tier3)},
        "ledger_loaded": bool(led),
        "honest_note": (
            "Tier 1 shows only sources whose registered test is VALIDATED or LEAD in the research ledger, on fresh "
            "data. Tier 2 is unproven (confluence, or a source whose test failed) — the Pre-Buy Gate keeps it on paper. "
            "Tier 3 waits for better timing or fresher data."
            + ("" if led else " The research ledger could not be read, so nothing is shown as tested.")
        ),
    }


__all__ = ["FRESHNESS_KEY", "SLOT_SIGNAL", "TREND_SIGNAL", "build_opportunity_finder"]
