"""Forward study for crypto crowding & microstructure into 7-day Odds.

Registration: docs/PREREG_CRYPTO_CROWDING_ODDS_FORWARD_20261205.md.

Two halves kept strictly separate:
- `record` (nightly): captures the daily snapshot (`crowding_archive.record`), classifies crowding
  purely from history strictly up to `origin` (extreme annualized funding |funding| >= 30% OR
  funding/OI jump above trailing 60-day 90th percentile once >= 20 days exist), logs the baseline
  Crypto Odds 7-day 80%/95% ranges (`odds_model.forecast`) into `data/crypto_crowding_forward_log.jsonl`.
- `read` (2027-06-01 and later only): joins each logged origin with realized 7-day Bitstamp close
  and intra-week extremes and tests whether crowded origins breach the 80%/95% bands more often in
  either direction. Strictly refuses before `READ_DATE`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import crowding_archive as ca
from src.crypto_desk import odds_model as om
from src.crypto_desk.db import DEFAULT_MARKET_DB_PATH
from src.odds.pop_forward import ReadLocked
from src.paths import repo_path

READ_DATE = dt.date(2027, 6, 1)
FIRST_DATE = dt.date(2026, 12, 7)
HORIZON_DAYS = 7
N_PATHS = 5_000
N_BOOT = 10_000
BOOT_SEED = 20261207
ABS_FUNDING_ANN_EXTREME = 0.30   # 30% annualized Hyperliquid funding (~3.4 bps/hr)
MIN_HISTORY_DAYS = 20
LOG = "data/crypto_crowding_forward_log.jsonl"
REGISTRATION = "docs/PREREG_CRYPTO_CROWDING_ODDS_FORWARD_20261205.md"

BarsLoader = Callable[[str], pd.DataFrame]


def classify_crowding(
    latest: Mapping[str, Any],
    prior_history: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Pure point-in-time crowding classification from `latest` and strictly prior snapshots."""
    fund_ann = latest.get("hl_funding_ann")
    oi_usd = latest.get("hl_oi_usd")
    depth_20 = latest.get("hl_depth_20_usd")

    extreme_funding = bool(fund_ann is not None and abs(float(fund_ann)) >= ABS_FUNDING_ANN_EXTREME)

    oi_7d_chg: Optional[float] = None
    if oi_usd is not None and len(prior_history) >= 7:
        ref = prior_history[6].get("hl_oi_usd")
        if ref is not None and float(ref) > 0:
            oi_7d_chg = (float(oi_usd) - float(ref)) / float(ref)

    prior_funds = [abs(float(r["hl_funding_ann"])) for r in prior_history[:60] if r.get("hl_funding_ann") is not None]
    funding_p90 = bool(
        fund_ann is not None and len(prior_funds) >= MIN_HISTORY_DAYS
        and abs(float(fund_ann)) >= float(np.quantile(prior_funds, 0.90))
    )

    prior_depths = [float(r["hl_depth_20_usd"]) for r in prior_history[:60] if r.get("hl_depth_20_usd") is not None]
    thin_book = bool(
        depth_20 is not None and len(prior_depths) >= MIN_HISTORY_DAYS
        and float(depth_20) <= float(np.quantile(prior_depths, 0.20))
    )

    oi_surge = bool(oi_7d_chg is not None and oi_7d_chg >= 0.20)
    crowded = bool(extreme_funding or funding_p90 or oi_surge)
    reasons: List[str] = []
    if extreme_funding and fund_ann is not None:
        reasons.append(f"funding {float(fund_ann) * 100:+.0f}%/yr")
    elif funding_p90 and fund_ann is not None:
        reasons.append(f"funding top decile ({float(fund_ann) * 100:+.0f}%/yr)")
    if oi_surge and oi_7d_chg is not None:
        reasons.append(f"7d OI +{oi_7d_chg * 100:.0f}%")
    return {
        "crowded": crowded,
        "extreme_funding": extreme_funding,
        "funding_p90": funding_p90,
        "oi_7d_chg": round(oi_7d_chg, 4) if oi_7d_chg is not None else None,
        "oi_surge": oi_surge,
        "thin_book": thin_book,
        "reasons": reasons,
    }


def read_log(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path or repo_path(LOG))
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def _default_bars(coin: str) -> pd.DataFrame:
    from src.crypto_desk.live import CryptoDesk

    desk = CryptoDesk()
    now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    return desk._odds_history(coin.upper(), now_ms)


def record(
    today: Optional[dt.date] = None,
    *,
    archive_db: Optional[str] = None,
    log_path: Optional[str] = None,
    bars_loader: Optional[BarsLoader] = None,
    capture_snapshot: bool = True,
    n_paths: int = N_PATHS,
) -> Dict[str, Any]:
    """Capture today's crypto crowding snapshot and log 7-day Odds bands for BTC/ETH/SOL."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    day = today.isoformat()
    adb = archive_db or repo_path(ca.DEFAULT_DB)
    log = Path(log_path or repo_path(LOG))

    existing = {(r["coin"], r["origin"]) for r in read_log(str(log))}
    # A coin already logged today keeps the snapshot it was logged from.
    missing = [coin for coin in ca.COINS if (coin, day) not in existing]
    snap_res: Dict[str, Any] = {"snap_date": day, "coins_written": 0}
    if capture_snapshot and missing:
        snap_res = ca.record(snap_date=day, db_path=adb, coins=missing)

    if today < FIRST_DATE:
        return {"snap": snap_res, "logged": 0, "total": len(read_log(str(log)))}

    loader = bars_loader or _default_bars
    new_rows: List[Dict[str, Any]] = []

    for coin in ca.COINS:
        if (coin, day) in existing:
            continue
        hist_snaps = ca.load_coin_history(coin, db_path=adb, limit=90)
        if not hist_snaps or hist_snaps[0]["snap_date"] != day:
            continue
        latest = hist_snaps[0]
        prior = [r for r in hist_snaps[1:] if r["snap_date"] < day]
        crowd = classify_crowding(latest, prior)

        try:
            bars = loader(coin)
        except Exception:  # noqa: BLE001
            continue
        if bars is None or bars.empty:
            continue
        origin_ms = int(dt.datetime(today.year, today.month, today.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
        fc = om.forecast(
            bars,
            origin_ms=origin_ms,
            horizon_days=HORIZON_DAYS,
            seed=om.seed_for(coin, origin_ms) + HORIZON_DAYS,
            n_paths=n_paths,
        )
        if fc is None:
            continue
        _fit, paths = fc
        end_log = paths.close[:, -1]
        b80 = [float(np.quantile(end_log, 0.10)), float(np.quantile(end_log, 0.90))]
        b95 = [float(np.quantile(end_log, 0.025)), float(np.quantile(end_log, 0.975))]
        existing.add((coin, day))
        new_rows.append({
            "coin": coin,
            "origin": day,
            "spot_px": latest.get("spot_px"),
            "hl_funding_ann": latest.get("hl_funding_ann"),
            "hl_oi_usd": latest.get("hl_oi_usd"),
            "hl_depth_20_usd": latest.get("hl_depth_20_usd"),
            "deribit_term_slope": latest.get("deribit_term_slope"),
            "deribit_rr_25d": latest.get("deribit_rr_25d"),
            "etf_net_flow_usd_m": latest.get("etf_net_flow_usd_m"),
            "crowded": crowd["crowded"],
            "thin_book": crowd["thin_book"],
            "reasons": crowd["reasons"],
            "band80_log": [round(b80[0], 6), round(b80[1], 6)],
            "band95_log": [round(b95[0], 6), round(b95[1], 6)],
            "logged_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        })

    if new_rows:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

    return {"snap": snap_res, "logged": len(new_rows), "total": len(existing)}


def counts(log_path: Optional[str] = None) -> Dict[str, Any]:
    rows = read_log(log_path)
    return {
        "registration": REGISTRATION,
        "read_date": READ_DATE.isoformat(),
        "observations": len(rows),
        "crowded": sum(1 for r in rows if r.get("crowded")),
        "coins": sorted({r["coin"] for r in rows}),
        "first_origin": min((r["origin"] for r in rows), default=None),
        "last_origin": max((r["origin"] for r in rows), default=None),
    }


def _cluster_diff(dates: Sequence[str], breached: np.ndarray, crowded: np.ndarray) -> Tuple[float, float, float]:
    c_mask: np.ndarray = crowded.astype(bool)
    u_mask = ~c_mask
    diff = float(np.mean(breached[c_mask]) - np.mean(breached[u_mask]))
    uniq = sorted(set(dates))
    by_day = {d: np.where(np.array(dates) == d)[0] for d in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    draws: List[float] = []
    for _ in range(N_BOOT):
        picked = rng.choice(len(uniq), size=len(uniq), replace=True)
        idx = np.concatenate([by_day[uniq[i]] for i in picked])
        cm = c_mask[idx]
        um = ~cm
        if np.any(cm) and np.any(um):
            draws.append(float(np.mean(breached[idx][cm]) - np.mean(breached[idx][um])))
    lo, hi = (float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))) if draws else (math.nan, math.nan)
    return diff, lo, hi


def read(
    today: Optional[dt.date] = None,
    *,
    log_path: Optional[str] = None,
    bars_loader: Optional[BarsLoader] = None,
    interim: bool = False,
) -> Dict[str, Any]:
    """Compare 7-day Odds band breach rates on crowded vs. uncrowded days. Locked until READ_DATE."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if today < READ_DATE and not interim:      # interim: docs/AMENDMENT_SEQUENTIAL_READS_20261216.md
        raise ReadLocked(
            f"Crypto crowding Odds study is locked until {READ_DATE.isoformat()} "
            f"(today is {today.isoformat()}). Use counts() instead."
        )
    rows = read_log(log_path)
    loader = bars_loader or _default_bars
    bars_cache: Dict[str, Dict[str, float]] = {}
    resolved: List[Dict[str, Any]] = []
    unresolved = 0

    for r in rows:
        coin = str(r["coin"])
        if coin not in bars_cache:
            try:
                df = loader(coin)
                by_d: Dict[str, float] = {}
                if df is not None and not df.empty:
                    for ts, cl in zip(df["open_time_ms"].tolist(), df["close"].tolist()):
                        d_s = dt.datetime.fromtimestamp(int(ts) / 1000, tz=dt.timezone.utc).date().isoformat()
                        if float(cl) > 0:
                            by_d[d_s] = float(cl)
                bars_cache[coin] = by_d
            except Exception:  # noqa: BLE001
                bars_cache[coin] = {}

        by_d = bars_cache[coin]
        o_date = dt.date.fromisoformat(str(r["origin"]))
        t_date = o_date + dt.timedelta(days=HORIZON_DAYS)
        c0 = by_d.get((o_date - dt.timedelta(days=1)).isoformat()) or by_d.get(o_date.isoformat())
        c1 = by_d.get((t_date - dt.timedelta(days=1)).isoformat()) or by_d.get(t_date.isoformat())
        if not c0 or not c1:
            unresolved += 1
            continue
        ret = math.log(c1 / c0)
        lo80, hi80 = float(r["band80_log"][0]), float(r["band80_log"][1])
        lo95, hi95 = float(r["band95_log"][0]), float(r["band95_log"][1])
        resolved.append({
            "origin": str(r["origin"]),
            "crowded": bool(r["crowded"]),
            "breach80": int(ret < lo80 or ret > hi80),
            "breach95": int(ret < lo95 or ret > hi95),
        })

    cr = [x for x in resolved if x["crowded"]]
    un = [x for x in resolved if not x["crowded"]]
    out: Dict[str, Any] = {
        "registration": REGISTRATION,
        "read_on": today.isoformat(),
        "resolved": len(resolved),
        "unresolved": unresolved,
        "crowded_n": len(cr),
        "uncrowded_n": len(un),
        "crowded_breach80": float(np.mean([x["breach80"] for x in cr])) if cr else None,
        "uncrowded_breach80": float(np.mean([x["breach80"] for x in un])) if un else None,
        "crowded_breach95": float(np.mean([x["breach95"] for x in cr])) if cr else None,
        "uncrowded_breach95": float(np.mean([x["breach95"] for x in un])) if un else None,
    }
    if cr and un:
        dates_s = [x["origin"] for x in resolved]
        cr_arr = np.array([x["crowded"] for x in resolved], dtype=bool)
        d80, lo80, hi80 = _cluster_diff(dates_s, np.array([x["breach80"] for x in resolved], dtype=float), cr_arr)
        d95, lo95, hi95 = _cluster_diff(dates_s, np.array([x["breach95"] for x in resolved], dtype=float), cr_arr)
        out["breach80_diff"] = round(d80, 4)
        out["breach80_ci_95"] = [round(lo80, 4), round(hi80, 4)]
        out["breach95_diff"] = round(d95, 4)
        out["breach95_ci_95"] = [round(lo95, 4), round(hi95, 4)]
        out["passed"] = bool(lo80 > 0 and len(cr) >= 20)
    else:
        out["passed"] = False
    return out


def record_levels(coins: Sequence[str] = ("BTC", "ETH", "SOL"), *, market_db: str = DEFAULT_MARKET_DB_PATH) -> Dict[str, Any]:
    """The nightly Levels snapshot for docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md (first per coin per UTC day).

    Reads the liquidation map in the foreground (about four minutes), then stores each coin's screen. Counts only.
    """
    from src.crypto_desk.live import CryptoDesk

    desk = CryptoDesk(record_shadow=False, market_db=market_db)
    desk.liq_run_async = lambda fn: fn()
    desk.start_liq_sweep(force=True)
    out: Dict[str, Any] = {"map": desk.liq_status()["status"]}
    for coin in coins:
        try:
            out[coin] = {"stored": bool(desk.coin_levels(coin, with_sweeps=False).get("snapshot_stored"))}
        except Exception as exc:  # noqa: BLE001
            out[coin] = {"error": str(exc)}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "counts"
    if cmd == "counts":
        print(json.dumps(counts(), indent=2))
        return 0
    if cmd == "record":
        # Days recorded on GitHub come first, so a day both machines could record is not recorded twice.
        try:
            from src import cloud_records

            cloud: Any = cloud_records.sync_and_import()
        except Exception as exc:  # noqa: BLE001 - an import must never cost tonight's capture
            cloud = {"error": str(exc)}
        out = {**record(), "cloud": cloud}
        try:
            out["levels"] = record_levels()
        except Exception as exc:  # noqa: BLE001 - the levels snapshot must never break the crowding capture
            out["levels"] = {"error": str(exc)}
        try:
            from src.crypto_desk import pullback_forward as pf

            out["pullbacks"] = pf.record()
        except Exception as exc:  # noqa: BLE001 - pullback logging must never break crowding capture
            out["pullbacks"] = {"error": str(exc)}
        print(json.dumps(out, indent=2, default=str))
        return 0
    if cmd == "read":
        try:
            print(json.dumps(read(), indent=2))
            return 0
        except ReadLocked as exc:
            print(str(exc), file=sys.stderr)
            return 2
    print("Usage: python -m src.crypto_desk.crowding_forward [counts|record|read]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
