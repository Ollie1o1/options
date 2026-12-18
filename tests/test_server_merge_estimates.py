"""Moving to the server: another machine's estimate snapshots are merged, never copied over."""
import sqlite3

from src import estimates_archive
from src.cloud_records import merge_estimates_file


def _db(path, snaps, actions=()):
    estimates_archive.connect(str(path)).close()
    with sqlite3.connect(str(path)) as conn:
        conn.executemany("INSERT INTO estimate_snapshots VALUES (?,?,?,?,?,?,?)",
                         [(d, s, "eps", "0q", "avg", v, d + "T00:00:00") for d, s, v in snaps])
        conn.executemany("INSERT INTO analyst_actions VALUES (?,?,?,?,?,?,?,?,?,?)",
                         [(s, g, "Firm", "up", None, None, None, None, None, seen) for s, g, seen in actions])
    return str(path)


def test_merge_keeps_both_machines_days_and_the_earliest_sighting(tmp_path):
    server = _db(tmp_path / "server.db", [("2026-12-16", "AAA", 1.0), ("2026-11-09", "AAA", 9.0)],
                 [("AAA", "2026-11-01", "2026-11-05")])
    mac = _db(tmp_path / "mac.db", [("2026-10-14", "AAA", 2.0), ("2026-11-09", "AAA", 3.0), ("2026-11-09", "BBB", 4.0)],
              [("AAA", "2026-11-01", "2026-11-02")])
    counts = merge_estimates_file(mac, server)
    assert counts["symbols"] == 2 and counts["rows"] == 2
    with sqlite3.connect(server) as conn:
        rows = conn.execute("SELECT snap_date, symbol, value FROM estimate_snapshots ORDER BY 1, 2").fetchall()
        seen = conn.execute("SELECT first_seen FROM analyst_actions").fetchall()
    assert rows == [("2026-10-14", "AAA", 2.0), ("2026-11-09", "AAA", 9.0), ("2026-11-09", "BBB", 4.0),
                    ("2026-12-16", "AAA", 1.0)]          # the server's own (2026-11-09, AAA) is kept
    assert seen == [("2026-11-02",)]
    assert merge_estimates_file(mac, server) == {"symbols": 0, "rows": 0, "actions": 0}


def test_merge_into_a_server_with_no_archive_yet(tmp_path):
    mac = _db(tmp_path / "mac.db", [("2026-10-14", "AAA", 2.0)])
    target = tmp_path / "data" / "estimates_archive.db"
    target.parent.mkdir()
    assert merge_estimates_file(mac, str(target))["rows"] == 1
