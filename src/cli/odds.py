"""`opt odds` — how far and how fast a stock or ETF may move, never which way."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import click


def _fail(message: str) -> None:
    click.echo(f"✗ {message}", err=True)
    raise SystemExit(1)


@click.group("odds")
def odds_group() -> None:
    """Odds of how far and how fast stocks and ETFs move: ranges, stops, spreads, bad weeks. Never direction."""


def _vix_download() -> Dict[str, float]:
    import requests

    resp = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": "VIXCLS"}, timeout=60)
    resp.raise_for_status()
    out: Dict[str, float] = {}
    for line in resp.text.splitlines()[1:]:
        d, _, v = line.partition(",")
        try:
            out[d.strip()] = float(v)
        except ValueError:
            continue
    return out


@odds_group.command("validate")
@click.option("--run", "do_run", is_flag=True, help="Run the registered estimator. It runs once; a second run is refused.")
@click.option("--ohlcv-db", default=None, help="Path to equity_ohlcv.db (default: the repo's data folder).")
@click.option("--workers", type=int, default=4, show_default=True)
def validate_cmd(do_run: bool, ohlcv_db: Optional[str], workers: int) -> None:
    """Stock and ETF odds check: fetch SEC earnings dates and VIX, audit the dates, or with --run read it once."""
    from src.insider.edgar import cik_for
    from src.odds import earnings as er
    from src.odds import equity_model as em
    from src.odds import equity_study as study
    from src.paths import repo_path

    if do_run and list(Path(repo_path("reports")).glob("equity_odds_calibration_*.json")):
        _fail("The registered run has already been made. Its result is in docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md.")
    db = ohlcv_db or repo_path(em.DEFAULT_DB)
    folder = Path(repo_path("data/odds_study"))
    folder.mkdir(parents=True, exist_ok=True)
    uni_path = folder / "equity_universe_b.json"
    if uni_path.exists():
        uni_b = json.loads(uni_path.read_text(encoding="utf-8"))
    else:
        uni_b = study.select_universe_b(db, cik_for)
        uni_path.write_text(json.dumps(uni_b), encoding="utf-8")
    accepted = er.load_or_fetch(uni_b, str(folder / "edgar_202.json"))
    vix_path = folder / "vixcls.json"
    if vix_path.exists():
        vix = json.loads(vix_path.read_text(encoding="utf-8"))
    else:
        vix = _vix_download()
        vix_path.write_text(json.dumps(vix), encoding="utf-8")
    frames = {t: em.load_history(t, db) for t in (*study.ETFS, *uni_b)}
    click.echo(f"Universe B ({len(uni_b)}): {', '.join(uni_b)}")
    last = max(f["date"].iloc[-1] for f in frames.values() if len(f))
    click.echo(f"Stored sessions through {last}. VIX days: {len(vix)}.")
    for u, names in (("A", study.ETFS), ("B", uni_b)):
        n5 = sum(len(study.origins(frames[t]["date"].tolist(), study.STARTS[u], 5)) for t in names if t in frames)
        n21 = sum(len(study.origins(frames[t]["date"].tolist(), study.STARTS[u], 21)) for t in names if t in frames)
        click.echo(f"{u}: {len(names)} symbols, {n5} weekly and {n21} monthly origins before skips.")
    few = [t for t in uni_b if len(accepted.get(t, [])) < 8]
    click.echo(f"Earnings filings 2013+: median {sorted(len(accepted.get(t, [])) for t in uni_b)[len(uni_b) // 2]} "
               f"per stock; under 8 for: {', '.join(few) or 'none'}.")
    if not do_run:
        return
    t0 = time.time()
    out = study.evaluate(frames, uni_b, accepted, vix=vix, workers=workers)
    out["seconds"] = round(time.time() - t0)
    path = Path(repo_path(f"reports/equity_odds_calibration_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    click.echo(json.dumps(out["verdict"]))
    click.echo(f"Report: {path}")


__all__ = ["odds_group"]
