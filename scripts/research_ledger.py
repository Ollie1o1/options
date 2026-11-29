"""Render docs/RESEARCH_LEDGER.md from configs/research_ledger.json.

Run `python -m scripts.research_ledger` after registering or reading out a study. The minimum detectable effect
(MDE) column turns each reported 95% interval into the smallest true effect the same design would detect with
80% power, so a null result can be read as "too small to see" rather than "no effect".
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from src.paths import repo_path

LEDGER = "configs/research_ledger.json"
OUTPUT = "docs/RESEARCH_LEDGER.md"
Z_95, Z_80 = 1.959964, 0.841621
ORDER = ("VALIDATED", "LEAD", "LOCKED", "INCONCLUSIVE", "NULL", "CLOSED", "RECORDED")


def min_detectable_effect(low: float, high: float, *, power_z: float = Z_80) -> float:
    """Smallest true effect a design with this 95% interval detects at 5% two-sided with the given power."""
    if high < low:
        raise ValueError("Interval bounds are reversed")
    return (Z_95 + power_z) * (high - low) / (2 * Z_95)


def _links(names: list[str]) -> str:
    return " · ".join(f"[{Path(name).stem}]({name})" for name in names) or "—"


def render(ledger: dict) -> str:
    studies = sorted(ledger["studies"], key=lambda s: (ORDER.index(s["status"]), s["id"]))
    counts = {status: sum(s["status"] == status for s in studies) for status in ORDER}
    lines = [
        "# Research ledger",
        "",
        f"Generated from `{LEDGER}` by `python -m scripts.research_ledger`. Edit the JSON, not this page.",
        "",
        "**" + " · ".join(f"{counts[s]} {s.lower()}" for s in ORDER if counts[s]) + f"** across {len(studies)} questions.",
        "",
        "## Status meanings",
        "",
        *(f"- **{status}** — {ledger['statuses'][status]}" for status in ORDER),
        "",
        "## Studies",
        "",
        "| Status | Question | Finding | Interval (MDE at 80% power) | Registration | Results |",
        "|---|---|---|---|---|---|",
    ]
    for s in studies:
        status = s["status"] + (f" until {s['read_date']}" if s.get("read_date") else "")
        interval = "—"
        if s.get("interval"):
            i = s["interval"]
            interval = (f"{i['mean']:+.2f} [{i['low']:+.2f}, {i['high']:+.2f}] {i['unit']} "
                        f"(MDE ±{min_detectable_effect(i['low'], i['high']):.2f})")
        lines.append(f"| {status} | {s['question']} | {s['finding']} | {interval} | "
                     f"{_links([s['prereg']])} | {_links(s['results'])} |")
    lines += ["", "## Data already read", "",
              "A historical sample answers one registered question. Reusing it for the next idea "
              "raises the chance of a false lead, so these are treated as spent.", ""]
    for budget in ledger["data_budgets"]:
        lines.append(f"- **{budget['grid']}** — read by {', '.join(budget['read_by'])}. {budget['status']}")
    lines += ["", "## Before registering a new study", "",
              "1. Check this page for the same question or the same data.",
              "2. Estimate the interval width from a comparable study above and compute its MDE with "
              "`scripts.research_ledger.min_detectable_effect`. If a plausible effect is smaller than the MDE, "
              "collect more data or narrow the question first.",
              "3. Register the rule, then add the entry here before reading any outcome.", ""]
    return "\n".join(lines)


def main() -> int:
    ledger = json.loads(Path(repo_path(LEDGER)).read_text(encoding="utf-8"))
    text = render(ledger)
    target = Path(repo_path(OUTPUT))
    if "--check" in sys.argv[1:]:
        current = target.read_text(encoding="utf-8") if target.exists() else ""
        if current != text:
            print(f"{OUTPUT} is out of date. Run python -m scripts.research_ledger")
            return 1
        return 0
    target.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {OUTPUT} ({len(ledger['studies'])} studies)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
