"""Rich renderables for the crypto CLI and TUI, built from the JSON payload the web cockpit uses."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

AMBER, CRIMSON, GOOD, WARN, MUTED = "#ffb03b", "#ff5a5f", "#6ccf98", "#e0b04f", "#b08f7b"
TIER_STYLE: Dict[str, str] = {"VALIDATED": f"bold {GOOD}", "LEAD": GOOD, "SPECULATIVE": WARN, "DEAD": f"strike {MUTED}"}
NA = "n/a"


def _ok(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def usd(x: Any, d: int = 0) -> str:
    return f"{'-' if x < 0 else ''}${abs(x):,.{d}f}" if _ok(x) else NA


def susd(x: Any, d: int = 2) -> str:
    return f"{'+' if x >= 0 else '-'}${abs(x):,.{d}f}" if _ok(x) else NA


def px(x: Any) -> str:
    if not _ok(x):
        return NA
    return f"${x:,.2f}" if x >= 1000 else f"${x:,.5g}"


def pct(x: Any, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%" if _ok(x) else NA


def spct(x: Any, d: int = 1) -> str:
    return f"{x * 100:+.{d}f}%" if _ok(x) else NA


def num(x: Any, d: int = 2) -> str:
    return f"{x:.{d}f}" if _ok(x) else NA


def hours(h: Any) -> str:
    if not _ok(h):
        return NA
    return f"{h / 24:.1f}d" if h >= 72 else f"{h:.0f}h"


def signed_style(x: Any) -> str:
    return MUTED if not _ok(x) else GOOD if x > 0 else WARN if x < 0 else ""


def tier_text(tier: Optional[str]) -> Text:
    return Text((tier or "untested").lower(), style=TIER_STYLE.get(tier or "", MUTED))


def rail_text(rail: Optional[Mapping[str, Any]], width: int = 28) -> Text:
    """The liquidation rail in one line: crimson past liquidation, amber between stop and entry, dot at the mark."""
    out = Text()
    if not rail or not _ok(rail.get("entry")) or float(rail["entry"]) <= 0:
        return out
    entry = float(rail["entry"])
    stop = float(rail["stop"]) if _ok(rail.get("stop")) else None
    long = rail.get("side") != "short"
    dist = abs(entry - stop) if stop is not None else entry * 0.05
    cap = entry - 5 * dist if long else entry + 5 * dist
    raw_liq = float(rail["liq"]) if _ok(rail.get("liq")) else None
    liq = None if raw_liq is None else (max(raw_liq, cap) if long else min(raw_liq, cap))
    pts = [entry, liq if liq is not None else cap] + [
        float(rail[k]) for k in ("stop", "target", "mark") if _ok(rail.get(k))
    ]
    lo, hi = min(pts), max(pts)
    pad = (hi - lo) * 0.05 or entry * 0.01
    lo, hi = lo - pad, hi + pad

    def col(v: float) -> int:
        return max(0, min(width - 1, int((v - lo) / (hi - lo) * width)))

    cells: List[List[str]] = [["─", MUTED] for _ in range(width)]
    if liq is not None:
        rng = range(0, col(liq) + 1) if long else range(col(liq), width)
        for i in rng:
            cells[i] = ["█", CRIMSON]
    if stop is not None:
        a, b = sorted((col(stop), col(entry)))
        for i in range(a, b + 1):
            cells[i] = ["━", AMBER]
        cells[col(stop)] = ["┃", "bold white"]
    if _ok(rail.get("target")):
        cells[col(float(rail["target"]))] = ["┃", GOOD]
    cells[col(entry)] = ["┃", AMBER]
    if _ok(rail.get("mark")):
        cells[col(float(rail["mark"]))] = ["●", "bold white"]
    for ch, style in cells:
        out.append(ch, style=style)
    return out


_BARE = frozenset({"", "Coin", "Position", "Trade", "Contract", "Playbook", "View", "Rail", "#", "Side"})


class AdaptiveTable:
    """A table when the terminal is wide enough for every column, otherwise one labelled block per row.

    A truncated column hides a number, so nothing is ever cut to fit.
    """

    def __init__(self, title: str, columns: Sequence[Tuple[str, str]], min_width: int) -> None:
        self.title, self.columns, self.min_width = title, list(columns), min_width
        self.rows: List[List[Union[str, Text]]] = []

    def add_row(self, *cells: Union[str, Text]) -> None:
        self.rows.append(list(cells))

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        if options.max_width >= self.min_width:
            t = Table(
                title=self.title, title_justify="left", title_style=f"bold {AMBER}", box=None, pad_edge=False,
                header_style=MUTED,
            )
            for name, justify in self.columns:
                t.add_column(name, justify="right" if justify == "r" else "left", no_wrap=justify != "w")
            for row in self.rows:
                t.add_row(*row)
            yield t
            return
        yield Text(self.title, style=f"bold {AMBER}")
        for row in self.rows:
            block = Text()
            for (name, _), cell in zip(self.columns, row):
                value = cell if isinstance(cell, Text) else Text(cell)
                if not value.plain.strip():
                    continue
                if block.plain:
                    block.append("  ")
                if name not in _BARE:
                    block.append(f"{name.lower()} ", style=MUTED)
                block.append_text(value)
            yield block


def _table(title: str, columns: Sequence[Tuple[str, str]], min_width: int = 118) -> AdaptiveTable:
    return AdaptiveTable(title, columns, min_width)


def gates_text(gates: Sequence[Mapping[str, Any]]) -> Text:
    if not gates:
        return Text("clear", style=GOOD)
    out = Text()
    for i, g in enumerate(gates):
        out.append(("; " if i else "") + str(g["text"]), style=CRIMSON if g["hard"] else MUTED)
    return out


# ── Sections ──────────────────────────────────────────────────────────────

def header_text(s: Mapping[str, Any]) -> Text:
    m, b, macro = s["market"], s["book"], s["macro"]
    t = Text()
    btc = m.get("btc")
    if btc:
        t.append(f"BTC {px(btc['px'])} ", style="bold")
        t.append(f"{spct(btc['ret'])} ", style=signed_style(btc["ret"]))
    t.append(f"{m['regime']} regime   ", style=MUTED)
    style = {"DEPLOY": GOOD, "HALF_SIZE": WARN}.get(macro["posture"], CRIMSON)
    t.append("macro ", style=MUTED)
    t.append(macro["posture"].replace("_", " ").lower(), style=f"bold {style}")
    t.append("   open risk ", style=MUTED)
    t.append(f"{usd(b['open_risk_usd'])} of {usd(b['heat_limit_usd'])}", style="bold")
    t.append("   today ", style=MUTED)
    t.append(susd(b["daily_pnl_usd"]), style=signed_style(b["daily_pnl_usd"]))
    if s["status"] != "LIVE":
        bad = [p["name"] for p in s["pipes"] if p["status"] == "error"]
        t.append(f"   without: {', '.join(bad)}", style=CRIMSON)
    return t


def signals_table(s: Mapping[str, Any], playbook_id: Optional[str] = None) -> RenderableType:
    rows = [r for r in s["signals"] if playbook_id in (None, r["playbook_id"])]
    if not rows:
        return Text("No playbook has a signal in this scan. That is a normal result.", style=MUTED)
    t = _table("Signals", [("Coin", "l"), ("Playbook", "l"), ("Tier", "l"), ("Rail", "l"), ("Entry", "r"), ("Stop", "r"),
                           ("Lev", "r"), ("Liq", "r"), ("Risk", "r"), ("EV rest/cross", "r"), ("Funding", "r"), ("Blocked by", "w")], 168)
    for r in rows:
        ev = Text(f"{susd(r['maker_ev_usd'])}/{susd(r['taker_ev_usd'])}", style=signed_style(r["maker_ev_usd"]))
        t.add_row(
            Text(f"{r['coin']} {r['side']}", style="bold"), r["playbook"], tier_text(r["tier"]), rail_text(r["rail"], 22),
            px(r["entry_px"]), f"{pct(r['stop_dist_frac'])}", f"{num(r['leverage'])}x",
            Text(f"{px(r['liq_px'])} {pct(r['liq_dist_frac'], 0)}", style=CRIMSON), usd(r["risk_usd"]), ev,
            spct(r["funding_apr"], 0), gates_text(r["gates"]),
        )
    return t


def ideas_table(s: Mapping[str, Any], limit: int = 5) -> RenderableType:
    """The plain answer first: longs, shorts and no trade, each with its evidence label."""
    view = s["ideas"]
    parts: List[RenderableType] = [Text(view["headline"], style=f"bold {GOOD if view['longs'] or view['shorts'] else WARN}")]
    note = "ranked by test tier, then expected value per $1 risked"
    for title, rows in (("LONGS", view["longs"]), ("SHORTS", view["shorts"])):
        if not rows:
            parts.append(Text.assemble((f"{title}  ", f"bold {AMBER}"), ("none clear", MUTED)))
            continue
        t = _table(f"{title}  {note}", [("Coin", "l"), ("Playbook", "l"), ("Evidence", "l"), ("Entry", "r"), ("Stop", "r"),
                                        ("Lev", "r"), ("Risk", "r"), ("EV per $1", "r")], 100)
        for x in rows[:limit]:
            t.add_row(Text(x["coin"], style="bold"), x["playbook"], x["evidence"], px(x.get("entry_px")),
                      pct(x.get("stop_dist_frac")), f"{num(x.get('leverage'))}x", usd(x["risk_usd"]),
                      susd(x["ev_per_risk"]))
        parts.append(t)
    if view["no_trade"]:
        t = _table("NO TRADE", [("Coin", "l"), ("Side", "l"), ("Evidence", "l"), ("Why", "w")], 70)
        for x in view["no_trade"]:
            t.add_row(Text(x["coin"], style="bold"), x["side"], x["evidence"], x["why"])
        parts.append(t)
    else:
        parts.append(Text.assemble(("NO TRADE  ", f"bold {AMBER}"), ("nothing blocked", MUTED)))
    return Group(*parts)


_VERDICT_STYLE: Dict[str, str] = {"ACTIONABLE": f"bold {GOOD}", "WATCH": f"bold {WARN}", "PASS": MUTED}


def decision_board(s: Mapping[str, Any], *, show_all: bool = False) -> RenderableType:
    """The default view: what is worth acting on, what is worth watching, and the exact reason for every downgrade."""
    d = s["decisions"]
    n = d["counts"]
    parts: List[RenderableType] = [
        Text.assemble(("DECISION BOARD  ", f"bold {AMBER}"), (d["headline"], f"bold {GOOD if n['ACTIONABLE'] else WARN}")),
        Text(s["market"]["gate"]["text"], style=MUTED),
    ]
    for x in d["rows"]:
        if x["verdict"] == "PASS" and not show_all:
            continue
        name = x["coin"] if x["side"] == "carry" else f"{x['coin']} {x['side']}"
        evidence = x["tier"].lower() if x["tested"] else "untested"
        head = Text.assemble(
            (f"{x['verdict']:<10} ", _VERDICT_STYLE[x["verdict"]]), (f"{name}  ", "bold"), (f"{x['playbook']}, {evidence}", MUTED),
        )
        if x["regime_priority"]:
            head.append("  fits the Bitcoin regime", style=GOOD)
        body: List[Tuple[str, str, str]] = [
            ("Why now", x["thesis"], ""), ("Edge", x["edge"], ""), ("Out if", x["invalidation"], ""),
        ]
        lines: List[RenderableType] = [head]
        lines += [Padding(Text.assemble((f"{k:<8} ", MUTED), (v, st)), (0, 0, 0, 2)) for k, v, st in body]
        for f in x["flags"]:
            mark, style = ("✗", CRIMSON) if f["level"] == "fail" else ("!", WARN)
            lines.append(Padding(Text.assemble((f"{mark} ", style), (f["text"], style)), (0, 0, 0, 2)))
        parts.append(Padding(Group(*lines), (1, 0, 0, 0)))
    hidden = 0 if show_all else n["PASS"]
    if hidden:
        parts.append(Padding(Text(f"{hidden} passed on. Add --all to see them and why.", style=MUTED), (1, 0, 0, 0)))
    return Group(*parts)


def high_risk_table(s: Mapping[str, Any]) -> RenderableType:
    """Small fixed stakes: what each bet can win, what it can lose, and how likely it is to be liquidated."""
    h = s["high_risk"]
    parts: List[RenderableType] = [
        Text(f"HIGH RISK  {usd(h['stake_usd'])} per bet, {len(h['open'])} of {h['max_open']} open, paper only", style=f"bold {CRIMSON}"),
        Text(h["note"], style=WARN),
    ]
    for title, rows in (("High-risk longs", h["longs"]), ("High-risk shorts", h["shorts"])):
        if not rows:
            parts.append(Text.assemble((f"{title}  ", f"bold {AMBER}"), ("none right now", MUTED)))
            continue
        t = _table(title, [("Coin", "l"), ("Lev", "r"), ("Win", "r"), ("Lose", "r"), ("Liq chance 72h", "r"), ("Target chance 72h", "r"),
                           ("Cost", "r"), ("Why", "w")], 110)
        for b in rows:
            t.add_row(Text(b["coin"], style="bold"), f"{num(b['leverage'], 0)}x", Text(susd(b["win_usd"], 0), style=GOOD),
                      Text(susd(-b["loss_usd"], 0), style=CRIMSON), pct(b["p_liq_72h"], 0), pct(b["p_target_72h"], 0),
                      usd(b["cost_usd"], 2), b["why"])
        parts.append(t)
    if h["open"]:
        t = _table("Open high-risk bets", [("#", "r"), ("Coin", "l"), ("Side", "l"), ("Now", "r"), ("Liq away", "r"), ("", "w")], 60)
        for x in h["open"]:
            t.add_row(str(x["id"]), x["coin"], x["side"], susd(x["net_pnl_usd"]), pct(x["liq_dist_frac"], 1),
                      Text("no live price" if x["mark_stale"] else "", style=WARN))
        parts.append(t)
    c = h["summary"]
    if c.get("closed_trades"):
        parts.append(Text(f"{c['closed_trades']} closed, {susd(c['realized_pnl_usd'])} on {usd(c['staked_usd'])} staked.", style=MUTED))
    return Group(*parts)


def call_panel(c: Mapping[str, Any]) -> RenderableType:
    """One coin: lean, evidence, size, exit, and the case each way."""
    style = {"supported": GOOD, "weak": WARN}.get(str(c["evidence"]), MUTED)
    no_trade = c["side"] == "short"           # shorts did not pass a test, so there is no size to show
    head = f"{c['coin']}: no tested trade, stay in cash" if no_trade else str(c["headline"])
    parts: List[RenderableType] = [Text.assemble((head, f"bold {style}"), (f"   {px(c['price'])}", MUTED)),
                                   Text(("The trend is down. " if no_trade else "") + str(c["evidence_text"]), style=MUTED)]
    rows: List[Tuple[str, str]] = []
    if no_trade:
        rows.append(("Ends if", f"a daily close above {px(c['flip_px'])}"))
    elif c["side"]:
        rows += [
            ("Size", f"{c['side']} {num(c['qty'], 4)} {c['coin']}, about {usd(c['notional_usd'])}"),
            ("Risk", f"{usd(c['risk_usd'], 2)} at the stop ({num(c['risk_pct'], 2)}% of bankroll)"),
            ("Exit", f"stop {px(c['stop_px'])} ({pct(c['stop_frac'], 1)} away), or after {c['hold_days']} days"),
            ("Ends if", f"a daily close {'below' if c['side'] == 'long' else 'above'} {px(c['flip_px'])}"),
        ]
    o = c["odds"]
    rows.append(("Options", "unavailable" if o is None else
                 f"{pct(o['p_below'], 0)} chance of finishing lower in a week, normal move {pct(o['sd_frac'], 1)} either way"
                 + (f", {pct(o['p_touch_stop'], 0)} chance of touching the stop" if o["p_touch_stop"] is not None else "")
                 + " (a price, not a checked forecast; see opt crypto odds)"))
    if not no_trade:
        rows += [("For", x) for x in c["reasons_for"]] + [("Against", x) for x in c["reasons_against"]]
    t = Table(show_header=False, box=None, padding=(0, 1), expand=False)
    t.add_column(style=MUTED, no_wrap=True)
    t.add_column()
    for a, b in rows:
        t.add_row(a, b)
    parts += [t, Text(f"{c['logged']} weekly calls logged. Their results stay unread until {c['read_date']}.", style=MUTED)]
    return Group(*parts)


def odds_panel(o: Mapping[str, Any]) -> RenderableType:
    """The Odds screen: what the numbers mean first, then the numbers."""
    ev = o["evidence"]
    style = {"checked": GOOD, "descriptive": WARN}.get(str(ev["label"]), CRIMSON)
    days = int(o["horizon_days"])
    parts: List[RenderableType] = [
        Text.assemble((f"{o['coin']} odds, next {days} day{'s' if days != 1 else ''}", "bold"), (f"   {px(o['price'])}", MUTED),
                      (f"   {ev['label']}", f"bold {style}")),
    ]
    for line in o["lines"]:
        warn = line.startswith("Warning")
        parts.append(Text(f"• {line}", style=CRIMSON if warn else ""))
    t = Table(title="Where the price ends", show_header=True, box=None, padding=(0, 1), expand=False, title_justify="left")
    t.add_column("Range", style=MUTED)
    t.add_column("Low", justify="right")
    t.add_column("High", justify="right")
    for k, label in (("50", "1 in 2"), ("80", "4 in 5"), ("95", "19 in 20")):
        lo, hi = o["range"]["bands"][k]
        t.add_row(label, px(lo), px(hi))
    parts.append(t)
    for tbl in o["leverage"]:
        lt = Table(title=f"Liquidation chance, {tbl['side']}", show_header=True, box=None, padding=(0, 1), expand=False,
                   title_justify="left")
        lt.add_column("Leverage", style=MUTED)
        lt.add_column("Liquidated if it moves", justify="right")
        lt.add_column("Chance", justify="right")
        for r in tbl["rows"]:
            lt.add_row(f"{r['leverage']:g}x", "never" if r["liq_dist"] is None else pct(r["liq_dist"], 1),
                       Text(pct(r["p_liq"], 1), style=CRIMSON if r["p_liq"] > tbl["limit"] else GOOD))
        parts.append(lt)
    tr = o.get("trade")
    if tr:
        rows = [("Stop touched", pct(tr["p_stop_touched"], 0)), ("Liquidated", pct(tr["p_liq"], 1))]
        if tr["target_px"] is not None:
            rows += [("Target first", pct(tr["p_win_first"], 0)), ("Stop first", pct(tr["p_loss_first"], 0)),
                     ("Neither", pct(tr["p_neither"], 0))]
        rows += [("Costs", f"{pct(tr['cost_on_margin'], 1)} of margin"),
                 ("Average result, no edge", f"{pct(tr['ev_on_margin'], 1)} of margin"),
                 ("Worst 1 in 20", f"{pct(tr['worst_5pct_on_margin'], 0)} of margin")]
        tt = Table(title="Your trade", show_header=False, box=None, padding=(0, 1), expand=False, title_justify="left")
        tt.add_column(style=MUTED)
        tt.add_column(justify="right")
        for a, b in rows:
            tt.add_row(a, b)
        parts.append(tt)
    if ev["reliability"]:
        rt = Table(title="When it said X, how often it happened (2020-2026)", show_header=True, box=None, padding=(0, 1),
                   expand=False, title_justify="left")
        rt.add_column("Said", style=MUTED)
        rt.add_column("Happened", justify="right")
        for r in ev["reliability"]:
            rt.add_row(r["said"], pct(r["happened"], 0))
        parts.append(rt)
    parts.append(Text(f"Paper only. Result: {ev['result_doc']}", style=MUTED))
    return Group(*parts)


def _compact(x: Any) -> str:
    v = float(x or 0.0)
    return f"${v / 1e9:.2f}B" if v >= 1e9 else f"${v / 1e6:.1f}M" if v >= 1e6 else f"${v / 1e3:.0f}k" if v >= 1e3 else usd(v)


def levels_panel(o: Mapping[str, Any]) -> RenderableType:
    """The Levels screen: glance bar, sentences, unified ladder (levels, liqs, GEX, walls, plan) and context cards."""
    odds = o.get("odds") or {}
    label = str(odds.get("label") or "unavailable")
    parts: List[RenderableType] = [Text.assemble(
        (f"{o['coin']} levels", "bold"), (f"   {px(o['price'])}", MUTED), (f"   ATR {px(o['atr'])}", MUTED),
        (f"   touch chances: {label}", f"bold {GOOD if label == 'checked' else WARN}"))]
    glance: List[str] = []
    io_o = o.get("intraday_odds")
    if isinstance(io_o, Mapping) and io_o.get("current_session"):
        sess = str(io_o["current_session"]).split(" (")[0]
        h24 = next((h for h in (io_o.get("horizons") or []) if h.get("hours") == 24), None)
        s_txt = f"24h stop -{pct(h24['stop_20pct_dn'], 1)}/+{pct(h24['stop_20pct_up'], 1)}" if h24 else ""
        glance.append(f"Session: {sess} ({num(io_o.get('next_4h_mult'), 2)}x next 4h{', ' + s_txt if s_txt else ''})")
    gex = o.get("gex")
    if isinstance(gex, Mapping):
        reg_lbl = {"pinning": "+GEX pinning", "accelerating": "-GEX accel"}.get(str(gex.get("regime") or ""), "neutral GEX")
        net_g = float(gex.get("net_gex_1pct_usd") or 0.0)
        glance.append(f"Deribit: {reg_lbl} ({'+' if net_g >= 0 else '-'}{_compact(abs(net_g))}/1%)")
    mf = o.get("micro_flow")
    if isinstance(mf, Mapping):
        n_warn = sum(1 for f in (mf.get("flags") or []) if f.get("severity") == "warning")
        glance.append(f"Flow: {'▲ ' + str(n_warn) + ' trap flag(s)' if n_warn else 'calm'} ({spct(mf.get('funding_apr'), 0)} APR)")
    if glance:
        parts.append(Text(" | ".join(glance), style=MUTED))
    for line in o["lines"]:
        parts.append(Text(f"• {line}"))
    price = float(o["price"])
    atr_v = float(o.get("atr") or price * 0.02)
    rows: List[Tuple[float, str, str, Optional[float]]] = []
    for x in o["levels"]:
        shown = x.get("finding") if x.get("finding") in ("DRAW", "BREAKS") else x.get("grade")
        grade = f" [{shown}]" if shown else ""
        rows.append((x["price"], x["label"] + ("" if x["draw"] else " (very close)") + grade, "", x["p_touch"]))
    for x in o.get("intraday_levels") or []:
        shown = x.get("finding") if x.get("finding") in ("DRAW", "BREAKS") else x.get("grade")
        grade = f" [{shown}]" if shown else ""
        rows.append((x["price"], x["label"] + grade, GOOD if shown == "DRAW" else "", x.get("p_touch")))
    m = (o.get("liq") or {}).get("map")
    if isinstance(m, Mapping):
        wi = m.get("within_usd") or {}
        if wi.get("long") or wi.get("short"):
            parts.append(Text(
                f"Hyperliquid within 6 ATR: {_compact(wi.get('long', 0))} longs below · "
                f"{_compact(wi.get('short', 0))} shorts above.",
                style=MUTED,
            ))
        for c in m.get("clusters") or []:
            who = "longs" if c["side"] == "long" else "shorts"
            rows.append((c["px"], f"Hyperliquid {who} liquidated ({_compact(c['value_usd'])})", "liq", c.get("p_touch")))
    if isinstance(gex, Mapping):
        g_reach = max(atr_v * 7.0, price * 0.22)
        cw = gex.get("call_wall")
        if isinstance(cw, Mapping) and _ok(cw.get("px")) and abs(float(cw["px"]) - price) <= g_reach:
            rows.append((float(cw["px"]), f"Deribit call wall ({_compact(cw.get('call_gex_1pct_usd'))}/1%)", "gex_pos", None))
        pw = gex.get("put_wall")
        if isinstance(pw, Mapping) and _ok(pw.get("px")) and abs(float(pw["px"]) - price) <= g_reach:
            rows.append((float(pw["px"]), f"Deribit put wall ({_compact(pw.get('put_gex_1pct_usd'))}/1%)", "gex_neg", None))
        if _ok(gex.get("gamma_flip")) and abs(float(gex["gamma_flip"]) - price) <= g_reach:
            rows.append((float(gex["gamma_flip"]), "Deribit est. gamma flip", "plan", None))
    for w in o.get("walls") or []:
        rows.append((w["px"], f"book {'bid' if w['side'] == 'bid' else 'ask'} wall {_compact(w['usd'])}", "wall", w["p_touch"]))
    plan = o.get("plan")
    if plan and plan["state"] in ("waiting", "in_zone"):
        rows += [(plan["limit"], f"pullback entry ({plan['side']})", "plan", None),
                 (plan["stop"], "plan stop", "plan", None), (plan["target"], "plan target", "plan", None)]
    rows.append((price, "price now", "now", None))
    t = Table(title="Price ladder (touch = within 7 days, volatility only)", show_header=True, box=None,
              padding=(0, 1), expand=False, title_justify="left")
    t.add_column("Price", justify="right")
    t.add_column("Move", justify="right", style=MUTED)
    t.add_column("What")
    t.add_column("Touch", justify="right")
    for p_, what, kind, pt in sorted(rows, key=lambda r: -r[0]):
        style = {"now": "bold", "liq": CRIMSON, "plan": WARN, "gex_pos": GOOD, "gex_neg": WARN}.get(kind, "")
        t.add_row(Text(px(p_), style=style), spct(p_ / price - 1.0), Text(what, style=style),
                  pct(pt, 0) if pt is not None else "")
    parts.append(t)
    pos = o.get("positioning")
    if isinstance(pos, Mapping):
        cohorts = pos.get("cohorts") or {}
        w, a = cohorts.get("whale") or {}, cohorts.get("active") or {}
        if float(w.get("gross_usd") or 0) > 0 or float(a.get("gross_usd") or 0) > 0:
            ptbl = Table(title="Hyperliquid positioning (unchecked)", show_header=True, box=None,
                         padding=(0, 1), expand=False, title_justify="left")
            for col in ("Cohort", "Longs", "Shorts", "Net", "Avg Lev", "Underwater"):
                ptbl.add_column(col, justify="left" if col == "Cohort" else "right")
            for label_c, row_c in (("Whales (top 300)", w), ("Active (top 900)", a)):
                if float(row_c.get("gross_usd") or 0) <= 0:
                    continue
                net = float(row_c.get("net_usd") or 0.0)
                lev_l, lev_s = row_c.get("avg_leverage_long"), row_c.get("avg_leverage_short")
                lev_str = f"{lev_l:.1f}x / {lev_s:.1f}x" if (lev_l and lev_s) else (f"{(lev_l or lev_s):.1f}x" if (lev_l or lev_s) else "n/a")
                uw = float(row_c.get("long_underwater_usd") or 0.0) + float(row_c.get("short_underwater_usd") or 0.0)
                ptbl.add_row(
                    label_c, _compact(row_c.get("long_usd")), _compact(row_c.get("short_usd")),
                    Text(f"{'L ' if net >= 0 else 'S '}{_compact(abs(net))}", style=GOOD if net >= 0 else WARN),
                    lev_str, _compact(uw),
                )
            hlp = pos.get("hlp")
            if isinstance(hlp, Mapping) and (hlp.get("long_usd") or hlp.get("short_usd")):
                h_net = float(hlp.get("net_usd") or 0.0)
                ptbl.add_row(
                    "HLP vault", _compact(hlp.get("long_usd")), _compact(hlp.get("short_usd")),
                    Text(f"{'L ' if h_net >= 0 else 'S '}{_compact(abs(h_net))}", style=GOOD if h_net >= 0 else WARN),
                    "vault", "—",
                )
            parts.append(ptbl)
        pzs = pos.get("pain_zones") or []
        if pzs:
            parts.append(Text(
                "Trapped underwater entries: " + "; ".join(
                    f"{_compact(z['value_usd'])} {'longs' if z['side'] == 'long' else 'shorts'} near {px(z['px'])} "
                    f"({spct(z['dist_frac'])})" for z in pzs[:4]
                ),
                style=MUTED,
            ))
    sws = o.get("sweeps") or []
    if sws:
        tier_ = str(sws[0].get("tier") or "UNTESTED")
        stbl = Table(title=f"Intraday Sweep & Reclaim ({tier_} · 0.5% risk cap)", show_header=True, box=None,
                     padding=(0, 1), expand=False, title_justify="left")
        for col in ("TF", "Side", "Level swept", "Stop", "Target", "Safe Lev", "Checks"):
            stbl.add_column(col, justify="right" if col in ("Stop", "Target", "Safe Lev") else "left")
        for s_ in sws:
            p24 = f" (24h {pct(s_['p_stop_24h'], 0)})" if s_.get("p_stop_24h") is not None else ""
            stbl.add_row(
                s_["interval"], Text(s_["side"], style=GOOD if s_["side"] == "long" else WARN),
                f"{s_['level_label']} {px(s_['level_px'])}",
                f"{px(s_['stop'])} ({pct(s_['stop_frac'], 1)}){p24}",
                f"{px(s_['target'])} ({s_['r_multiple']:.1f}R)",
                f"{s_['max_safe_leverage']:.1f}x" if s_.get("max_safe_leverage") else "n/a",
                ", ".join(s_.get("confirmations") or [])[:56],
            )
        parts.append(stbl)
    gex = o.get("gex")
    if isinstance(gex, Mapping):
        gtbl = Table(title="Deribit GEX & expiry pin (estimated dealer sign · unchecked)", show_header=True, box=None,
                     padding=(0, 1), expand=False, title_justify="left")
        for col in ("Strike", "Move", "Gross /1%", "Est Net /1%", "Call OI", "Put OI"):
            gtbl.add_column(col, justify="right")
        for r_ in gex.get("top_strikes") or []:
            net = float(r_.get("net_gex_1pct_usd") or 0.0)
            gtbl.add_row(
                px(r_["px"]), spct(r_["dist_frac"]), _compact(r_["gross_gex_1pct_usd"]),
                Text(("+" if net >= 0 else "-") + _compact(abs(net)), style=GOOD if net >= 0 else WARN),
                f"{r_['call_oi']:,.0f}", f"{r_['put_oi']:,.0f}",
            )
        parts.append(gtbl)
    io_o = o.get("intraday_odds")
    if isinstance(io_o, Mapping) and io_o.get("horizons"):
        itbl = Table(title=f"Short-horizon session Odds (unchecked · {io_o.get('current_session', '')})",
                     show_header=True, box=None, padding=(0, 1), expand=False, title_justify="left")
        for col in ("Horizon", "Session", "50% range", "80% range", "20%-hit stop (dn / up)"):
            itbl.add_column(col, justify="right")
        for h_ in io_o["horizons"]:
            b50, b80 = h_["band_50"], h_["band_80"]
            itbl.add_row(
                f"{h_['hours']}h", f"{h_['session_mult']:.2f}x",
                f"{spct(b50[0], 1)}..{spct(b50[1], 1)}", f"{spct(b80[0], 1)}..{spct(b80[1], 1)}",
                f"{pct(h_['stop_20pct_dn'], 1)} / {pct(h_['stop_20pct_up'], 1)}",
            )
        parts.append(itbl)
    mf = o.get("micro_flow")
    if isinstance(mf, Mapping) and mf.get("lines"):
        parts.append(Text("Intraday flow: " + " ".join(mf["lines"]),
                          style=WARN if mf.get("status") == "warning" else MUTED))
    fwd = o.get("forward")
    if isinstance(fwd, Mapping):
        parts.append(Text(f"Forward liquidation-map study: {fwd.get('snapshots', 0)} snapshots on {fwd.get('weeks', 0)} "
                          "weeks so far; results stay unread until 2027-06-01.", style=MUTED))
    parts.append(Text(f"Paper only. Results: {o['evidence']['result_doc']}", style=MUTED))
    return Group(*parts)


def sweeps_panel(o: Mapping[str, Any]) -> RenderableType:
    """Multi-coin intraday Sweep & Reclaim radar table (`opt crypto sweeps`)."""
    scanned = ", ".join(o.get("coins_scanned") or []) or "none"
    parts: List[RenderableType] = [Text.assemble(("Intraday Sweep & Reclaim radar", "bold"), (f"   scanned: {scanned}", MUTED))]
    setups = o.get("setups") or []
    if not setups:
        parts.append(Text("No fresh 15m/1h sweep & reclaim setups right now.", style=MUTED))
    else:
        t = Table(show_header=True, box=None, padding=(0, 1), expand=False)
        for col in ("Coin", "TF", "Side", "Swept level", "Entry", "Stop", "Target", "Safe Lev", "Confirmations"):
            t.add_column(col, justify="right" if col in ("Entry", "Stop", "Target", "Safe Lev") else "left")
        for s_ in setups:
            t.add_row(
                Text(str(s_["coin"]), style="bold"), s_["interval"],
                Text(s_["side"], style=GOOD if s_["side"] == "long" else WARN),
                f"{s_['level_label']} {px(s_['level_px'])}",
                px(s_["entry"]),
                f"{px(s_['stop'])} ({pct(s_['stop_frac'], 1)})",
                f"{px(s_['target'])} ({s_['r_multiple']:.1f}R)",
                f"{s_['max_safe_leverage']:.1f}x" if s_.get("max_safe_leverage") else "n/a",
                ", ".join(s_.get("confirmations") or []),
            )
        parts.append(t)
    if o.get("errors"):
        parts.append(Text("Skipped: " + "; ".join(o["errors"]), style=MUTED))
    parts.append(Text(str(o.get("note") or "UNTESTED; paper only."), style=MUTED))
    return Group(*parts)


def intraday_odds_panel(o: Mapping[str, Any]) -> RenderableType:
    """Short-horizon (4h/12h/24h/48h) UTC session-volatility Odds panel (`opt crypto intraday-odds`)."""
    parts: List[RenderableType] = [Text.assemble(
        (f"{o['coin']} intraday odds", "bold"), (f"   {px(o['price'])}", MUTED),
        (f"   {str((o.get('evidence') or {}).get('label') or 'unchecked')} (move size only)", f"bold {WARN}"),
    )]
    for line in o.get("lines") or []:
        parts.append(Text(f"• {line}"))
    ht = Table(title="Horizons (UTC session-adjusted)", show_header=True, box=None, padding=(0, 1), expand=False,
               title_justify="left")
    for col in ("Horizon", "Session", "50% range", "80% range", "95% range", "20%-hit stop (dn / up)"):
        ht.add_column(col, justify="right")
    for h_ in o.get("horizons") or []:
        b50, b80, b95 = h_["band_50"], h_["band_80"], h_["band_95"]
        ht.add_row(
            f"{h_['hours']}h", f"{h_['session_mult']:.2f}x",
            f"{spct(b50[0], 1)}..{spct(b50[1], 1)}", f"{spct(b80[0], 1)}..{spct(b80[1], 1)}",
            f"{spct(b95[0], 1)}..{spct(b95[1], 1)}",
            f"{pct(h_['stop_20pct_dn'], 1)} / {pct(h_['stop_20pct_up'], 1)}",
        )
    parts.append(ht)
    lt = Table(title="Hyperliquid liquidation touch chance (24h / 48h)", show_header=True, box=None,
               padding=(0, 1), expand=False, title_justify="left")
    for col in ("Lev", "Long liq", "Long 24h / 48h", "Short liq", "Short 24h / 48h"):
        lt.add_column(col, justify="right")
    for r_ in o.get("leverage_table") or []:
        lg, sh = r_.get("long"), r_.get("short")
        lt.add_row(
            f"{r_['leverage']}x",
            px(lg["liq_px"]) if lg else "n/a",
            f"{pct(lg['p_24h'], 0)} / {pct(lg['p_48h'], 0)}" if lg else "n/a",
            px(sh["liq_px"]) if sh else "n/a",
            f"{pct(sh['p_24h'], 0)} / {pct(sh['p_48h'], 0)}" if sh else "n/a",
        )
    parts.append(lt)
    tc = o.get("trade_check")
    if isinstance(tc, Mapping) and tc.get("p_stop"):
        ps = tc["p_stop"]
        parts.append(Text(
            f"Stop {px(tc['stop_px'])} ({tc['side']}) touch odds: "
            f"4h {pct(ps.get('4'), 0)} · 12h {pct(ps.get('12'), 0)} · 24h {pct(ps.get('24'), 0)} · 48h {pct(ps.get('48'), 0)}",
            style="bold",
        ))
    ev = o.get("evidence") or {}
    parts.append(Text(f"{ev.get('text') or 'Unchecked model.'} Never forecasts direction. Paper only.", style=MUTED))
    return Group(*parts)


def plan_card_panel(o: Mapping[str, Any]) -> RenderableType:
    """Target-before-stop plan card (`opt crypto plan`)."""
    i, g, nl, be, m, s = o["inputs"], o["geometry"], o["no_lean"], o["break_even"], o["measured"], o["size"]
    parts: List[RenderableType] = [Text.assemble(
        (f"{i['coin']} {i['side']}", "bold"),
        (f"   entry {px(i['entry'])} · stop {px(i['stop'])} ({pct(g['stop_dist'], 2)}) · target {px(i['target'])} "
         f"({pct(g['target_dist'], 2)}) · {num(g['reward_r'], 1)}R · {num(i['hold_hours'], 0)}h", MUTED),
    )]
    t = Table(show_header=False, box=None, padding=(0, 1), expand=False)
    t.add_column(justify="left", style="bold")
    t.add_column(justify="left")
    t.add_row("Geometry (no lean)", f"target first in {pct(g['p_target_no_lean'], 0)} of decided trades")
    if nl.get("available"):
        t.add_row(f"No-lean odds ({nl['hours']}h)",
                  f"target {pct(nl['p_target'], 0)} · stop {pct(nl['p_stop'], 0)} · neither {pct(nl['p_neither'], 0)}"
                  f"  [{nl.get('grade')}]")
        t.add_row("Expected R, no edge", Text(f"{nl['expected_r']:+.2f}R", style=signed_style(nl["expected_r"])))
    else:
        t.add_row("No-lean odds", Text(str(nl.get("reason") or "unavailable"), style=MUTED))
    t.add_row("Break-even after fees", f"{pct(be['win_share'], 0)} of decided trades (fees = {num(be['cost_r'], 2)}R)")
    t.add_row("Measured", f"{m.get('grade')} — {m.get('sentence')}")
    cap = " (capped: untested)" if s.get("risk_capped") else ""
    t.add_row("Size", f"risk {usd(s['risk_usd'])} ({num(s['risk_pct'], 2)}%){cap} · position {usd(s['notional_usd'])} "
                      f"= {num(s['account_multiple'], 2)}x account")
    liq = (f"up to {num(s['safe_leverage'], 1)}x isolated keeps liquidation 3 stops away"
           + (f" (at {num(s['leverage_used_for_liq'], 0)}x: {px(s['liq_px_at_safe'])})" if s.get("liq_px_at_safe") else ""))
    t.add_row("Leverage", liq if s["safe_leverage"] >= 1 else "stop too wide for a 3-stop liquidation buffer at 1x")
    parts.append(t)
    parts.append(Text(o["verdict"], style="bold"))
    p = o["provenance"]
    parts.append(Text(f"{p['fees']}; excludes {p['excluded']}. Seed {p['seed']}, {p['n_paths']} paths. Paper only.",
                      style=MUTED))
    return Group(*parts)


def suggest_panel(o: Mapping[str, Any]) -> RenderableType:
    """Suggested long and short plans (`opt crypto suggest`)."""
    parts: List[RenderableType] = [Text.assemble(
        (f"{o['coin']} suggested plans", "bold"), (f"   {px(o['price'])} · ATR {px(o['atr'])} · hold {num(o['hold_hours'], 0)}h", MUTED))]
    for side in ("long", "short"):
        got = o.get(side) or {}
        if "card" not in got:
            parts.append(Text(f"{side.title()}: {got.get('reason') or 'no plan'}", style=MUTED))
            continue
        s, c = got["suggestion"], got["card"]
        moved = f" (moved past yesterday's {'low' if side == 'long' else 'high'} {px(s['stop_moved_past'])})" \
            if s.get("stop_moved_past") else ""
        parts.append(Text(f"{side.title()}: entry {px(s['entry'])} · stop {px(s['stop'])}{moved} · target {px(s['target'])} "
                          f"at {s['target_label']} · {num(s['reward_r'], 1)}R", style="bold"))
        nl = c.get("no_lean") or {}
        be = c.get("break_even") or {}
        parts.append(Text(f"   target first: geometry {pct(c['geometry']['p_target_no_lean'], 0)}"
                          + (f", model {pct(nl.get('win_share_decided'), 0)} of decided" if nl.get("available") else "")
                          + f" · break-even after fees {pct(be.get('win_share'), 0)}", style=MUTED))
    for rule in o.get("rules") or []:
        parts.append(Text(f"• {rule}", style=MUTED))
    return Group(*parts)


def plans_panel(o: Mapping[str, Any]) -> RenderableType:
    """Logged paper plans (`opt crypto plans`)."""
    rows = o.get("plans") or []
    if not rows:
        return Text("No plans logged yet. Log one from the trade card on the Levels screen (opt web).", style=MUTED)
    t = _table(
        "Paper plans",
        [("#", "r"), ("Coin", "l"), ("Side", "l"), ("Entry", "r"), ("Stop", "r"), ("Target", "r"),
         ("No-lean", "r"), ("Status", "l"), ("R", "r"), ("MAE/MFE", "r"), ("Eff", "r"), ("Tag", "l")],
        132,
    )
    for p in rows:
        mae = p.get("mae_r")
        mfe = p.get("mfe_r")
        mm = f"{num(mae, 2)}/{num(mfe, 2)}" if mae is not None or mfe is not None else "n/a"
        t.add_row(
            str(p["id"]), p["coin"], p["side"], px(p["entry"]), px(p["stop"]), px(p["target"]),
            pct(p.get("p_target_no_lean"), 0), str(p["status"]), num(p.get("r_multiple"), 2),
            mm, pct(p.get("edge_efficiency"), 0), str(p.get("setup_tag") or ""),
        )
    cal = o.get("calibration") or {}
    note = (f"{cal.get('resolved', 0)} resolved; calibration shows after {cal.get('min', 20)}." if not cal.get("ready")
            else "Predicted vs happened (decided plans): " + "; ".join(
                f"{b['bucket']}: {pct(b['predicted'], 0)} vs {pct(b['happened'], 0)} (n {b['n']})"
                for b in cal.get("buckets") or []))
    return Group(t, Text(note, style=MUTED))


def carry_table(s: Mapping[str, Any]) -> RenderableType:
    if not s["carry"]:
        return Text("No coin pays at least 25% a year in funding right now.", style=MUTED)
    t = _table("Funding carry", [("Coin", "l"), ("Hedge", "l"), ("Now", "r"), ("Predicted", "r"), ("7d avg", "r"),
                                 ("Net on capital", "r"), ("Breakeven", "r"), ("Cost", "r"), ("Blocked by", "w")], 132)
    for o in s["carry"]:
        t.add_row(
            Text(o["coin"], style="bold"), o["spot_pair"] if o["native_spot"] else "DEX swap", spct(o["current_apr"], 0),
            spct(o["predicted_apr"], 0), spct(o["avg_7d_apr"], 0),
            Text(spct(o["net_capital_apr"]), style=signed_style(o["net_capital_apr"])), hours(o["breakeven_hours"]),
            f"{num(o['cost_bps'], 0)} bps", gates_text(o["gates"]),
        )
    return t


def vehicles_table(s: Mapping[str, Any]) -> RenderableType:
    if not s["vehicles"]:
        return Text("Deribit data is unavailable.", style=MUTED)
    t = _table("Perp or option, same dollars at risk for five days", [
        ("View", "l"), ("Verdict", "l"), ("Option", "l"), ("IV / RV", "r"), ("Option breakeven", "r"),
        ("Perp breakeven", "r"), ("Perp", "r"), ("Safe lev", "r")], 132)
    for v in s["vehicles"]:
        t.add_row(
            f"{v['coin']} {v['direction']}", v["verdict"].replace("_", " ").lower(), f"{px(v['strike'])} {num(v['dte'], 0)}d",
            f"{pct(v['iv'], 0)} / {pct(v['rv'], 0)}", spct(v["option_be_frac"]), spct(v["perp_be_frac"], 2),
            f"{usd(v['perp_notional_usd'])} at {num(v['perp_leverage'], 1)}x",
            f"{num(v['safe_leverage'], 1)}x" if _ok(v["safe_leverage"]) else "none",
        )
    return t


def odds_table(s: Mapping[str, Any], limit: int = 10) -> RenderableType:
    d = s.get("divergence")
    if not d:
        return Text("Prediction-market comparison is unavailable.", style=MUTED)
    t = _table(
        f"Prediction markets against Deribit: {d['compared']} compared, {d['actionable']} outside their threshold, "
        f"average gap {num(d['mean_abs_pts'], 1)} points",
        [("Contract", "w"), ("Expires", "r"), ("Market", "r"), ("Deribit", "r"), ("Gap", "r"), ("Needed", "r")], 78,
    )
    for r in d["top"][:limit]:
        t.add_row(
            r["title"], hours(r["dte_days"] * 24), pct(r["pred"]), pct(r["deribit"]),
            Text(f"{r['gap_pts']:+.1f}", style=GOOD if r["actionable"] else ""), num(r["threshold_pts"], 0),
        )
    return t


def book_table(s: Mapping[str, Any]) -> RenderableType:
    rows = s["paper"]["open"]
    u = s["paper"]["summary"]
    parts: List[RenderableType] = []
    if rows:
        t = _table("Paper positions", [("#", "r"), ("Position", "l"), ("Playbook", "l"), ("Rail", "l"), ("Size", "r"),
                                       ("Mark", "r"), ("Result", "r"), ("R", "r"), ("Funding", "r"), ("", "w")], 132)
        for r in rows:
            note = "resting, not filled" if r["status"] == "working" else "no live price" if r["mark_stale"] else ""
            if r.get("needs_rebalance"):
                note = "add perp margin"
            t.add_row(
                str(r["id"]), Text(f"{r['coin']} {r['side']}", style="bold"), r["playbook"], rail_text(r.get("rail"), 22),
                f"{usd(r['notional_usd'])} {num(r['leverage'], 1)}x", px(r["mark_px"]),
                Text(susd(r["net_pnl_usd"]), style=signed_style(r["net_pnl_usd"])), num(r["r_now"]),
                susd(r["funding_usd"]), Text(note, style=WARN),
            )
        parts.append(t)
    else:
        parts.append(Text("No open paper positions.", style=MUTED))
    parts.append(Padding(Text(
        f"Equity {usd(s['book']['equity_usd'], 2)}   closed {u['closed_trades']}   realized {susd(u['realized_pnl_usd'])}   "
        f"win rate {pct(u['win_rate'], 0)}   average {num(u['avg_r']) + 'R' if _ok(u['avg_r']) else NA}   resting orders filled {pct(u['fill_rate'], 0)}   "
        f"fees {usd(u['fees_usd'], 2)}   funding {susd(u['funding_usd'])}", style=MUTED), (1, 0, 0, 0)))
    closed = s["paper"]["closed"][:12]
    if closed:
        t2 = _table("Closed trades", [("#", "r"), ("Trade", "l"), ("How it ended", "l"), ("Entry", "r"), ("Exit", "r"),
                                      ("Result", "r"), ("R", "r"), ("Why", "l")], 100)
        for r in closed:
            t2.add_row(
                str(r["id"]), f"{r['coin']} {r['side']}",
                Text(str(r["exit_reason"]).replace("_", " "), style=CRIMSON if r["exit_reason"] == "liquidation" else ""),
                px(r["entry_px"]), px(r["exit_px"]),
                Text(susd(r["realized_pnl_usd"]), style=signed_style(r["realized_pnl_usd"])), num(r["r_multiple"]),
                str(r["close_tag"] or "").replace("_", " "),
            )
        parts.append(Padding(t2, (1, 0, 0, 0)))
    return Group(*parts)


def wallet_table(s: Mapping[str, Any]) -> RenderableType:
    w = s["wallet"]
    if w["status"] != "LIVE":
        return Text(w["note"], style=CRIMSON if w["status"] == "ERROR" else MUTED)
    head = Text(
        f"Account {usd(w['account_value_usd'], 2)}   leverage {num(w['account_leverage'])}x   "
        f"cross margin {pct(w['cross_margin_ratio'], 0)} of liquidation   risk to stops {usd(w['open_risk_usd'], 2)}   "
        f"without a stop {usd(w['unprotected_notional_usd'], 2)}"
    )
    if not w["positions"]:
        return Group(head, Text("No open positions.", style=MUTED))
    t = _table("Live positions (read only)", [("Position", "l"), ("Rail", "l"), ("Size", "r"), ("Result", "r"),
                                              ("Liquidation", "r"), ("Stop", "r"), ("Funding/day", "r"), ("", "w")], 132)
    for p in w["positions"]:
        t.add_row(
            Text(f"{p['coin']} {p['side']}", style="bold"), rail_text(p["rail"], 22),
            f"{usd(p['value_usd'])} {num(p['leverage'], 1)}x",
            Text(susd(p["unrealized_pnl_usd"]), style=signed_style(p["unrealized_pnl_usd"])),
            Text(f"{px(p['liq_px'])} {pct(p['liq_dist_frac'], 0)}", style=CRIMSON), px(p["stop_px"]),
            susd(p["hourly_carry_usd"] * 24) if _ok(p["hourly_carry_usd"]) else NA,
            Text(", ".join(f.replace("_", " ").lower() for f in p["flags"]), style=WARN),
        )
    return Group(head, t)


def _spark(values: Sequence[float]) -> Text:
    out = Text()
    peak = max((abs(v) for v in values), default=0.0)
    for v in values:
        level = 0 if peak <= 0 else min(7, int(abs(v) / peak * 7.999))
        out.append("▁▂▃▄▅▆▇█"[level], style=AMBER if v >= 0 else "#3987e5")
    return out


def board_table(s: Mapping[str, Any]) -> RenderableType:
    t = _table("Walk-forward results (amber blocks positive, blue negative)", [
        ("Playbook", "l"), ("Tier", "l"), ("Blocks", "r"), ("Sharpe", "r"), ("t", "r"), ("Rest bps", "r"), ("Cross bps", "r"),
        ("2x cost", "r"), ("Max DD", "r"), ("Trades", "r"), ("20-day blocks", "l")], 140)
    for r in s["scoreboard"]:
        if not r["tested"]:
            t.add_row(r["label"], tier_text(None), *[""] * 9)
            continue
        t.add_row(
            r["label"], tier_text(r["status"]), f"{r['passing']}/{r['windows']}", num(r["sharpe"]), num(r["tstat"]),
            num(r["maker_bps"], 0), num(r["taker_bps"], 0), num(r["stress2x_bps"], 0), f"{num(r['max_drawdown_pct'], 0)}%",
            str(r["trades"]), _spark([float(b[1]) for b in r["blocks"]]),
        )
    sh = s["shadow"]
    foot = Text(
        f"Forward sample: {sh['total']} signals logged, {sh['open']} open, {sh['closed']} closed, {sh['unfilled']} never filled. "
        f"Results stay unread until {sh['read_date']}.", style=MUTED)
    return Group(t, Padding(foot, (1, 0, 0, 0)))


def alerts_text(s: Mapping[str, Any]) -> RenderableType:
    if not s["alerts"]:
        return Text("Nothing needs you right now.", style=MUTED)
    out = Text()
    for a in s["alerts"]:
        out.append(f"{a['title']}\n", style={"CRITICAL": f"bold {CRIMSON}", "WARN": f"bold {WARN}"}.get(a["severity"], GOOD))
        out.append(f"  {a['body']}\n")
    return out


def pipes_text(s: Mapping[str, Any]) -> Text:
    mark = {"ok": ("●", GOOD), "stale": ("▲", WARN), "error": ("■", CRIMSON), "off": ("○", MUTED)}
    out = Text()
    for p in s["pipes"]:
        sym, style = mark.get(p["status"], ("?", MUTED))
        out.append(f"{sym} ", style=style)
        out.append(f"{p['name']}   ")
    return out


def ticket_panel(t: Mapping[str, Any]) -> RenderableType:
    parts: List[RenderableType] = [Text(t["summary_text"], style="bold")]
    if t["kind"] == "perp":
        parts.append(rail_text(t["rail"], 64))
        ladder = _table("Orders", [("Side", "l"), ("Size", "r"), ("Price", "r"), ("Value", "r")], 40)
        for r in t["rungs"]:
            ladder.add_row("buy" if t["side"] == "long" else "sell", f"{r['qty']:g}", px(r["px"]), usd(r["notional_usd"]))
        parts.append(ladder)
        for c in t["checklist"]:
            line = Text("✓ " if c["ok"] else "✗ ", style=GOOD if c["ok"] else CRIMSON)
            line.append(f"{c['label']}  ", style="")
            line.append(c["detail"], style=MUTED)
            parts.append(line)
    else:
        parts.extend(Text(x) for x in t["exit_rules"])
    parts.extend(Text(w, style=WARN) for w in t["warnings"])
    if t["gates"]:
        line = Text("Blocked by: ", style=MUTED)
        line.append_text(gates_text(t["gates"]))
        parts.append(line)
    return Group(*parts)


__all__ = [
    "AdaptiveTable", "alerts_text", "board_table", "book_table", "call_panel", "carry_table", "decision_board", "gates_text", "header_text", "odds_table", "pipes_text",
    "high_risk_table", "ideas_table", "rail_text", "signals_table", "ticket_panel", "tier_text", "vehicles_table", "wallet_table",
]
