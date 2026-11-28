"""Refresh the frozen study universe and advance the two local research records."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

from src.breakout.refresh import completed_session, refresh_universe
from src.breakout import sector_forward
from src.daily_archive import receipt
from src.maintenance import _selector_study_enabled
from src.paths import repo_path


def run(now: Optional[dt.datetime] = None, *, check: bool = False) -> dict[str, Any]:
    now = now or dt.datetime.now(dt.timezone.utc)
    eastern = ZoneInfo("America/New_York")
    local = now.replace(tzinfo=eastern) if now.tzinfo is None else now.astimezone(eastern)
    day = local.date().isoformat()
    due = 20 <= local.hour < 23 and completed_session(local) == day
    if check:
        return {"status": "check", "session": day if due else None,
                "sector_symbols": len(sector_forward.load_protocol()["members"])}
    if not due:
        return {"status": "outside_window", "session": None}

    from src.selector_study.db import AGREED_SYMBOLS
    from src.selector_study.workflow import run as selector_run
    from src.topdown.expiry_replay import load_archived_earnings

    protocol = sector_forward.load_protocol()
    selector_enabled = _selector_study_enabled()
    symbols = sorted({"SPY", *protocol["members"], *protocol["members"].values(),
                      *(AGREED_SYMBOLS if selector_enabled else ())})
    price_path = Path(repo_path(sector_forward.PRICES))
    missing = symbols
    if price_path.is_file():
        try:
            with closing(sqlite3.connect(price_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                missing = [symbol for symbol in symbols if not conn.execute(
                    "SELECT 1 FROM ohlcv WHERE ticker=? AND date=?", (symbol, day),
                ).fetchone()]
        except sqlite3.OperationalError:
            pass
    refresh = refresh_universe(str(price_path), missing, through=day) if missing else {"symbols": {}}
    failures = sum(row["status"] in {"failed", "stale"} for row in refresh.get("symbols", {}).values())
    sector = sector_forward.record(day, protocol)
    result: dict[str, Any] = {"status": "partial" if failures else "recorded", "session": day,
                              "price_failures": failures, "sector": sector}
    if selector_enabled:
        capture = receipt(day)
        if not capture or capture[0] != "complete":
            result.update(status="partial", selector="waiting_for_archive")
            return result
        earnings = {}
        for symbol in AGREED_SYMBOLS:
            event = load_archived_earnings(symbol, day)
            if event:
                earnings[symbol] = (dt.date.fromisoformat(event.day) - local.date()).days
        study = selector_run(sessions=[day], today=day, earnings=earnings)
        result["selector"] = study["readout"]["paired"]["cross"]["resolved_pairs"]
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run(check=parser.parse_args().check)
    print(json.dumps(result))
    return int(result["status"] == "partial")


if __name__ == "__main__":
    raise SystemExit(main())
