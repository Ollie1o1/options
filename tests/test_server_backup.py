"""Off-site backup: the irreplaceable records go to a branch of a private repository and come back whole."""
import json
import sqlite3
import subprocess

from src import server_backup as sb


def _root(tmp_path):
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    with sqlite3.connect(root / "paper_trades.db") as conn:
        conn.execute("CREATE TABLE trades (id INTEGER PRIMARY KEY, ticker TEXT, pnl REAL)")
        conn.executemany("INSERT INTO trades (ticker, pnl) VALUES (?, ?)", [("SPY", 1.5), ("QQQ", None)])
    (root / "data" / "interim_looks.jsonl").write_text(json.dumps({"study": "x"}) + "\n", encoding="utf-8")
    return root


def _remote(tmp_path):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    return remote.as_uri()


def test_backup_pushes_restores_and_skips_unchanged_nights(tmp_path):
    root, url = _root(tmp_path), _remote(tmp_path)
    store = str(tmp_path / "store")
    assert sb.run(store, root=str(root))["status"] == "not_set_up"
    assert sb.set_up(url, store) == "ok"
    first = sb.run(store, root=str(root))
    assert first["status"] == "pushed" and first["written"] == 2 and first["failed"] == []
    assert sb.last_backup(store) is not None
    assert sb.run(store, root=str(root))["status"] == "unchanged"

    with sqlite3.connect(root / "paper_trades.db") as conn:
        conn.execute("INSERT INTO trades (ticker, pnl) VALUES ('IWM', -2.0)")
    assert sb.run(store, root=str(root))["status"] == "pushed"

    other = str(tmp_path / "second_clone")                     # a new server picks up the same branch
    assert sb.set_up(url, other) == "ok"
    dest = tmp_path / "restored"
    made = sb.restore(str(dest), other)
    assert set(made) == {"paper_trades.db", "data/interim_looks.jsonl"}
    with sqlite3.connect(dest / "paper_trades.db") as conn:
        assert conn.execute("SELECT ticker, pnl FROM trades ORDER BY id").fetchall() == [
            ("SPY", 1.5), ("QQQ", None), ("IWM", -2.0)]


def test_restore_never_overwrites(tmp_path):
    root, url = _root(tmp_path), _remote(tmp_path)
    store = str(tmp_path / "store")
    sb.set_up(url, store)
    sb.run(store, root=str(root), push=False)
    try:
        sb.restore(str(root), store)
    except FileExistsError:
        pass
    else:
        raise AssertionError("restore wrote over an existing file")


def test_an_oversized_record_is_reported_not_sent(tmp_path, monkeypatch):
    root, url = _root(tmp_path), _remote(tmp_path)
    store = str(tmp_path / "store")
    sb.set_up(url, store)
    monkeypatch.setattr(sb, "MAX_BYTES", 10)
    out = sb.run(store, root=str(root), push=False)
    assert "paper_trades.db" in out["too_large"]
