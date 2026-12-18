"""Merge another machine's estimates archive into this server's (docs/SERVER.md, step 3).

    PYTHONPATH=. .venv/bin/python scripts/server/merge_estimates.py import/estimates_archive_<machine>.db

The push scripts call this: each machine archived estimate snapshots on days the other did not, and the revisions
read (2027-01-15) needs four snapshots at least 21 days apart, so the copies are merged instead of one replacing the
other. A (date, symbol) already here is kept, a missing one is copied, each analyst action keeps its earliest sighting.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.cloud_records import merge_estimates_file  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not os.path.isfile(argv[0]):
        print("usage: merge_estimates.py <estimates_archive.db from another machine>", file=sys.stderr)
        return 2
    counts = merge_estimates_file(argv[0])
    print(f"merged {argv[0]}: {counts['symbols']} (date, symbol) snapshots, {counts['rows']} rows, "
          f"{counts['actions']} analyst actions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
