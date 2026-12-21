"""Sequential reads of the forward studies, under docs/AMENDMENT_SEQUENTIAL_READS_20261216.md.

The owner does not want studies to wait months for one fixed read date (2026-12-16). Every two weeks each forward study
is run through its own registered estimator and compared with a bar fixed in advance. A decisive result ends the study
early, and so does one with no realistic chance of passing. Over all looks the chance of a false pass stays at the
registered one-sided 2.5% (the 95% interval each study registered).

While a study continues, only its decision and counts are shown or written down, never its estimate, interval or
statistic: seeing them would invite changing the study and void the bar. When it stops, its registered read is shown.

`opt lab interim` shows the latest decisions; the nightly research job makes the looks (`look`).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import norm

from src.paths import repo_path

AMENDMENT = "docs/AMENDMENT_SEQUENTIAL_READS_20261216.md"
ALPHA = 0.025                       # one-sided; the registered 95% interval's level
GAMMA = -1.0                        # Hwang-Shih-DeCani spending, between Pocock and O'Brien-Fleming
FIRST_LOOK = dt.date(2026, 12, 16)
LOOK_EVERY_DAYS = 14
FUTILITY_FROM = 1 / 3               # no futility stop in the first third of a study
FUTILITY_POWER = 0.10               # stop when conditional power under the current trend is below this
Z95 = float(norm.ppf(1 - ALPHA))
N_PATHS = 1_000_000
SEED = 20261216
MAX_READ = dt.date(2027, 6, 1)      # no study waits past this for its final read
EXTENSION_DAYS = 92                 # a study short of its minimum sample this long after its date is closed
LOG_PATH = "data/interim_looks.jsonl"
STOPPED = frozenset({"STOP_PASS", "STOP_FUTILITY", "FINAL_PASS", "FINAL_FAIL", "INCONCLUSIVE"})


@dataclass
class Reading:
    """What one study's registered estimator says today. `full` is shown only once the study stops."""
    ready: bool                                     # the study's registered minimum sample holds
    z: Optional[float] = None                       # registered estimate over its standard error
    conditions: bool = True                         # the study's other registered pass conditions
    counts: Dict[str, Any] = field(default_factory=dict)
    two_sided: bool = False
    full: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Study:
    id: str
    start: dt.date                                  # registration date
    read_date: dt.date                              # final read, at most MAX_READ
    prereg: str
    reader: Callable[[dt.date], Reading]


# ---- the bar ----------------------------------------------------------------------------------------------------

def spent(t: float) -> float:
    """Share of the one-sided level used up by information fraction t (Hwang-Shih-DeCani, gamma = -1)."""
    t = min(max(t, 0.0), 1.0)
    return ALPHA * (1 - math.exp(-GAMMA * t)) / (1 - math.exp(-GAMMA))


def boundaries(ts: Sequence[float]) -> List[float]:
    """Pass bars for tested looks at information fractions `ts` (increasing).

    Under no effect, the chance of first crossing at look k is spent(t_k) - spent(t_k-1). Computed on simulated
    Brownian paths with a fixed seed, so every later look reproduces the earlier bars exactly.
    """
    rng = np.random.default_rng(SEED)
    walk: np.ndarray = np.zeros(N_PATHS)
    alive: np.ndarray = np.ones(N_PATHS, dtype=bool)
    out: List[float] = []
    prev_t = 0.0
    for t in ts:
        if t <= prev_t:
            raise ValueError("information fractions must increase")
        walk += rng.standard_normal(N_PATHS) * math.sqrt(t - prev_t)
        z = walk / math.sqrt(t)
        k = int(round((spent(t) - spent(prev_t)) * N_PATHS))
        live = z[alive]
        bar = float(np.partition(live, live.size - k)[live.size - k]) if 0 < k <= live.size else math.inf
        out.append(bar)
        alive &= z < bar
        prev_t = t
    return out


def conditional_power(z: float, t: float, bar: float = Z95) -> float:
    """Chance of ending above `bar` at the read date if the trend so far continues."""
    if t >= 1:
        return float(z >= bar)
    b, drift = z * math.sqrt(t), z / math.sqrt(t)
    return float(1 - norm.cdf((bar - b - drift * (1 - t)) / math.sqrt(1 - t)))


def z_from_ci(estimate: Optional[float], lo: Optional[float], hi: Optional[float]) -> Optional[float]:
    """Estimate over the standard error implied by its registered 95% interval."""
    if estimate is None or lo is None or hi is None or not hi > lo:
        return None
    return float(estimate) / ((float(hi) - float(lo)) / (2 * Z95))


# ---- one look ---------------------------------------------------------------------------------------------------

def info_fraction(study: Study, today: dt.date) -> float:
    span = (study.read_date - study.start).days
    return min(max((today - study.start).days / span, 0.0), 1.0)


def slot_of(today: dt.date) -> int:
    return (today - FIRST_LOOK).days // LOOK_EVERY_DAYS


def decide(study: Study, today: dt.date, history: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """One look at one study. `history` holds its earlier logged looks."""
    t = 1.0 if today >= study.read_date else info_fraction(study, today)
    entry: Dict[str, Any] = {"study": study.id, "date": today.isoformat(), "slot": slot_of(today), "t": round(t, 4),
                             "tested": False, "bar": None, "decision": "WAITING_SAMPLE", "counts": {},
                             "prereg": study.prereg}
    try:
        reading = study.reader(today)
    except Exception as exc:  # network, provider or disk: reported, never counted as a look
        entry.update(decision="ERROR", counts={"error": f"{type(exc).__name__}: {exc}"[:300]})
        return entry
    entry["counts"] = dict(reading.counts)
    if not reading.ready or reading.z is None:
        if today >= study.read_date + dt.timedelta(days=EXTENSION_DAYS):
            entry.update(decision="INCONCLUSIVE", result=reading.full)
        return entry
    earlier = [float(h["t"]) for h in history if h.get("study") == study.id and h.get("tested")]
    bar = boundaries([*earlier, t])[-1]
    size = abs(reading.z) if reading.two_sided else reading.z
    power = (max(conditional_power(reading.z, t), conditional_power(-reading.z, t)) if reading.two_sided
             else conditional_power(reading.z, t))
    if size >= bar and reading.conditions:
        decision = "FINAL_PASS" if t >= 1 else "STOP_PASS"
    elif t >= 1:
        decision = "FINAL_FAIL"
    elif t >= FUTILITY_FROM and power < FUTILITY_POWER:
        decision = "STOP_FUTILITY"
    else:
        decision = "CONTINUE"
    entry.update(tested=True, bar=round(bar, 3), decision=decision)
    if decision in STOPPED:
        entry["result"] = reading.full
    return entry


# ---- the schedule -----------------------------------------------------------------------------------------------

def load_log(log_path: Optional[os.PathLike[str] | str] = None) -> List[Dict[str, Any]]:
    path = Path(log_path or repo_path(LOG_PATH))
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def look(today: Optional[dt.date] = None, *, studies: Optional[Sequence[Study]] = None,
         log_path: Optional[os.PathLike[str] | str] = None) -> List[Dict[str, Any]]:
    """Make the looks that are due: one per study per two-week slot, and one on or after its read date."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if today < FIRST_LOOK or (studies is None and os.environ.get("OPTIONS_INTERIM_LOOKS") == "off"):
        return []      # tests/conftest.py keeps the real studies' looks off
    path = Path(log_path or repo_path(LOG_PATH))
    history = load_log(path)
    slot = slot_of(today)
    made: List[Dict[str, Any]] = []
    for study in studies if studies is not None else STUDIES:
        mine = [h for h in history if h.get("study") == study.id]
        if any(h.get("decision") in STOPPED for h in mine):
            continue
        final_due = today >= study.read_date and not any(h.get("date", "") >= study.read_date.isoformat() for h in mine)
        if not final_due and any(h.get("slot") == slot for h in mine):
            continue
        entry = decide(study, today, mine)
        made.append(entry)
        if entry["decision"] != "ERROR":          # an error is retried by the next run in the slot
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
    return made


def latest(log_path: Optional[os.PathLike[str] | str] = None) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for row in load_log(log_path):
        out[str(row.get("study"))] = row
    return out


def next_look(today: dt.date) -> dt.date:
    return FIRST_LOOK + dt.timedelta(days=LOOK_EVERY_DAYS * (max(slot_of(today), -1) + 1))


def describe(entry: Dict[str, Any]) -> str:
    """One line, decision and counts only."""
    counts = ", ".join(f"{k} {v}" for k, v in (entry.get("counts") or {}).items())
    words = {"WAITING_SAMPLE": "waiting for its minimum sample", "CONTINUE": "not decisive yet, keeps running",
             "STOP_PASS": "STOPPED EARLY: PASSED", "STOP_FUTILITY": "STOPPED EARLY: no realistic chance to pass",
             "FINAL_PASS": "READ: PASSED", "FINAL_FAIL": "READ: FAILED",
             "INCONCLUSIVE": "CLOSED: never reached its minimum sample", "ERROR": "look failed, retried next run"}
    return f"{entry['study']}: {words.get(entry['decision'], entry['decision'])} ({counts}; {entry['date']})"


# ---- the studies ------------------------------------------------------------------------------------------------

def _crowding(today: dt.date) -> Reading:
    from src.crypto_desk import crowding_forward as m
    r = m.read(today, interim=True)
    crowded, plain, ci = int(r.get("crowded_n") or 0), int(r.get("uncrowded_n") or 0), r.get("breach80_ci_95")
    ready = crowded >= 20 and plain > 0 and bool(ci)
    return Reading(ready, z_from_ci(r.get("breach80_diff"), *ci) if ready and ci else None, True,
                   {"resolved": r.get("resolved", 0), "crowded": crowded, "crowded_needed": 20}, full=r)


def _earnings(today: dt.date) -> Reading:
    from src.odds import earnings_move_forward as m
    r = m.read(today, interim=True)
    under, priced, ci = int(r.get("underpriced_n") or 0), int(r.get("priced_n") or 0), r.get("diff_ci_95")
    ready = under >= 25 and priced >= 25 and bool(ci)
    return Reading(ready, z_from_ci(r.get("exceed_rate_diff"), *ci) if ready and ci else None, True,
                   {"resolved": r.get("resolved", 0), "underpriced": under, "priced": priced, "needed_each": 25}, full=r)


def _news_volume(today: dt.date) -> Reading:
    from src.odds import news_volume_forward as m
    r = m.read(today, interim=True)
    flagged, plain, ci = int(r.get("flagged_n") or 0), int(r.get("unflagged_n") or 0), r.get("breach80_ci_95")
    ready = flagged >= 30 and plain > 0 and bool(ci)
    return Reading(ready, z_from_ci(r.get("breach80_diff"), *ci) if ready and ci else None, True,
                   {"resolved": r.get("resolved", 0), "flagged": flagged, "flagged_needed": 30}, full=r)


def _pullback(today: dt.date) -> Reading:
    from src.crypto_desk import pullback_forward as m
    r = m.read(today, interim=True)
    counts = {"signals": r.get("signals", 0), "filled_trades": r.get("filled_trades", 0), "trades_needed": m.MIN_TRADES,
              "fill_weeks": r.get("fill_weeks_active", 0), "weeks_needed": m.MIN_FILL_WEEKS}
    primary = r.get("primary")
    if r.get("verdict") == "WAITING_SAMPLE" or not primary:
        return Reading(False, counts=counts, full=r)
    ok = float(primary["weekly_mean_r"]) > 0 and float(primary["weekly_mean_r_2x"]) > 0
    return Reading(True, float(primary["t"]), ok, counts, full=r)


def _selector(today: dt.date) -> Reading:
    from src.selector_study import db, readout
    path = os.environ.get("OPTIONS_SELECTOR_STUDY_DB") or db.DEFAULT_DB
    if not os.path.isfile(path):
        return Reading(False, counts={"error": "no study database on this computer"})
    conn = db.connect(path)
    try:
        r = readout.build(conn, today=today.isoformat(), interim=True)
    finally:
        conn.close()
    p, need = r["paired"]["cross"], r["threshold"]
    counts = {"resolved_pairs": p["resolved_pairs"], "pairs_needed": need["min_pairs"], "weeks": p["weeks"],
              "weeks_needed": need["min_weeks"]}
    ci = p.get("ci95")
    ready = p["weeks"] >= int(need["min_weeks"]) and p["resolved_pairs"] >= int(need["min_pairs"]) and bool(ci)
    z = z_from_ci(p.get("mean_diff_weekly"), *ci) if ready and ci else None
    return Reading(ready, z, True, counts, two_sided=True, full=r)


def _sector(today: dt.date) -> Reading:
    from src.breakout import sector_forward as m
    r = m.progress(today=today.isoformat(), interim=True)
    counts = {"weeks_resolved": r["weeks_resolved"], "weeks_needed": m.MIN_WEEKS, "pairs": r["resolved"],
              "pairs_needed": m.MIN_PAIRS}
    if not r.get("ready") or not r.get("interval"):
        return Reading(False, counts=counts, full=r)
    lo, hi = r["interval"]
    return Reading(True, z_from_ci(r["skill"], lo, hi), float(r["skill"]) >= 0.01, counts, full=r)


def _o1_paper(today: dt.date) -> Reading:
    from src import o1_paper as m
    r = m.read(today, interim=True)
    c = r["counts"]
    counts = {"closed_weeks": r["closed_weeks"], "weeks_needed": m.MIN_WEEKS, "entered": c["entered"],
              "refused": c["refused"], "missed": c["missed"], "open": c["open"]}
    ci = r.get("excess_ci_95")
    if r.get("verdict") == "WAITING_SAMPLE" or not ci:
        return Reading(False, counts=counts, full=r)
    ok = float(r["pf_ci_95"][0]) > 1.0 and float(r["mean_excess_dyn"]) > 0.0
    return Reading(True, z_from_ci(r["mean_excess"], *ci), ok, counts, full=r)


def _trend_paper(today: dt.date) -> Reading:
    from src.crypto_desk import trend_paper as m
    r = m.read(today, interim=True)
    c = r["counts"]
    counts = {"completed_weeks": c["completed_weeks"], "weeks_needed": m.MIN_WEEKS, "long_weeks": c["long_weeks"],
              "long_weeks_needed": m.MIN_ACTIVE_WEEKS, "missing": c["missing"]}
    if r.get("verdict") == "WAITING_SAMPLE":
        return Reading(False, counts=counts, full=r)
    return Reading(True, float(r["t"]), float(r["mean_weekly_2x"]) > 0.0, counts, full=r)


def _trend_etf(today: dt.date) -> Reading:
    from src.crypto_desk import trend_etf_paper as m
    r = m.read(today, interim=True)
    c = r["counts"]
    counts = {"completed_weeks": c["completed_weeks"], "weeks_needed": m.MIN_WEEKS, "long_weeks": c["long_weeks"],
              "long_weeks_needed": m.MIN_ACTIVE_WEEKS, "missing": c["missing"]}
    if r.get("verdict") == "WAITING_SAMPLE":
        return Reading(False, counts=counts, full=r)
    return Reading(True, float(r["t"]), float(r["mean_weekly_2x"]) > 0.0, counts, full=r)


def _liq_map(today: dt.date) -> Reading:
    from src.crypto_desk import liq_map_forward as m
    r = m.read(today, interim=True)
    c = r["counts"]
    counts = {"cluster_weeks": c["cluster_weeks"], "weeks_needed": m.MIN_WEEKS, "clusters": c["clusters"],
              "clusters_needed": m.MIN_CLUSTERS}
    main = r.get("clusters") or {}
    if r.get("verdict") == "WAITING_SAMPLE" or main.get("weeks", 0) < 2 or not main.get("sd"):
        return Reading(False, counts=counts, full=r)
    t = float(main["t"])
    # DRAW or REPEL: the registered reading is two-sided at |t| >= 2.24 with |mean| >= 0.03. Both stay pass
    # conditions, so the spending bar can make the read stricter than registered, never looser.
    ok = abs(float(main["mean"])) >= m.MIN_EFFECT and abs(t) >= m.T_BAR
    return Reading(True, t, ok, counts, two_sided=True, full=r)


def _predmarket_gap(today: dt.date) -> Reading:
    from src.odds import predmarket_gap_forward as m
    r = m.read(today, interim=True)
    c = r.get("counts") or {}
    counts = {
        "resolved": c.get("resolved", 0),
        "weeks": c.get("weeks", 0),
        "weeks_needed": m.MIN_WEEKS,
        "flagged": c.get("flagged", 0),
        "unflagged": c.get("unflagged", 0),
    }
    ci = r.get("ci_95")
    if r.get("verdict") == "WAITING_SAMPLE" or not ci:
        return Reading(False, counts=counts, full=r)
    diff = float(r["delta_breach80"])
    return Reading(True, z_from_ci(diff, float(ci[0]), float(ci[1])), diff >= m.PASS_EFFECT, counts, full=r)


# The four registered playbooks (src/crypto_desk/playbooks_forward.py::PLAYBOOKS), each read on its own once it has
# 30 closed trades over 12 entry weeks (docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md, amendment of 2026-12-16).
PLAYBOOKS = ("xsect_momentum", "funding_carry", "oi_washout_reversal", "neg_funding_squeeze")


def _playbook(playbook: str) -> Callable[[dt.date], Reading]:
    def reader(today: dt.date) -> Reading:
        from src.crypto_desk import playbooks_forward as m
        r = m.read_playbook(playbook)
        c = r["counts"]
        counts = {"closed": c["closed"], "trades_needed": m.MIN_TRADES, "entry_weeks": c["entry_weeks"],
                  "weeks_needed": m.MIN_WEEKS}
        if r.get("verdict") == "WAITING_SAMPLE" or r.get("t") is None:
            return Reading(False, counts=counts, full=r)
        return Reading(True, float(r["t"]), float(r["mean"]) > 0.0, counts, full=r)
    return reader


STUDIES: List[Study] = [
    Study("crypto-crowding-odds-forward", dt.date(2026, 12, 5), dt.date(2027, 6, 1),
          "PREREG_CRYPTO_CROWDING_ODDS_FORWARD_20261205.md", _crowding),
    Study("earnings-implied-move-forward", dt.date(2026, 12, 5), dt.date(2027, 6, 1),
          "PREREG_EARNINGS_IMPLIED_MOVE_FORWARD_20261205.md", _earnings),
    Study("news-volume-odds-forward", dt.date(2026, 12, 5), dt.date(2027, 6, 1),
          "PREREG_NEWS_VOLUME_ODDS_FORWARD_20261205.md", _news_volume),
    Study("crypto-pullback-forward", dt.date(2026, 12, 9), dt.date(2027, 6, 1),
          "PREREG_CRYPTO_PULLBACK_FORWARD_20261209.md", _pullback),
    Study("selector-liquidity-forward", dt.date(2026, 11, 26), dt.date(2027, 3, 1),
          "PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md", _selector),
    Study("sector-relative-forward", dt.date(2026, 11, 30), dt.date(2027, 6, 1),
          "SECTOR_RELATIVE_FORWARD_STUDY.md", _sector),
    Study("o1-paper-forward", dt.date(2026, 12, 18), dt.date(2027, 6, 1),
          "PREREG_O1_PAPER_FORWARD_20261218.md", _o1_paper),
    Study("crypto-trend-paper-forward", dt.date(2026, 12, 18), dt.date(2027, 6, 1),
          "PREREG_CRYPTO_TREND_PAPER_FORWARD_20261218.md", _trend_paper),
    Study("crypto-trend-etf-paper-forward", dt.date(2026, 12, 21), dt.date(2027, 6, 1),
          "PREREG_CRYPTO_TREND_ETF_PAPER_20261221.md", _trend_etf),
    Study("crypto-liq-map-forward", dt.date(2026, 12, 8), dt.date(2027, 6, 1),
          "PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md", _liq_map),
    Study("predmarket-options-gap-forward", dt.date(2026, 12, 20), dt.date(2027, 5, 15),
          "PREREG_PREDMARKET_OPTIONS_GAP_20261220.md", _predmarket_gap),
    *[Study(f"crypto-playbooks-forward:{pb}", dt.date(2026, 11, 29), dt.date(2027, 6, 1),
            "PREREG_CRYPTO_PLAYBOOKS_20261129.md", _playbook(pb)) for pb in PLAYBOOKS],
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    entries = look() if args[:1] == ["look"] else list(latest().values())
    for entry in entries:
        print(describe(entry))
    print(f"Next look: {next_look(dt.date.today()).isoformat()} ({AMENDMENT})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
