"""The install must notice when its folder moved, its Python vanished, or it belongs to another checkout."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest

from src import doctor, install_check as ic
from src.paths import PROJECT_ROOT

TASK = """<?xml version="1.0"?><Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task"><Actions><Exec>
<Command>{cmd}</Command><Arguments>-m src.daily_archive</Arguments><WorkingDirectory>{cwd}</WorkingDirectory></Exec></Actions></Task>"""
BASE_NAME = "python.exe" if os.name == "nt" else "python3"


def _venv(root: Path, home: Path) -> Path:
    py = root / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    (root / ".venv" / "pyvenv.cfg").write_text(f"home = {home}\nversion = 3.12\n", encoding="utf-8")
    return py


def _record(path: Path) -> str:
    return json.dumps({"url": path.as_uri(), "dir_info": {"editable": True}})


def test_a_venv_whose_base_python_is_gone_is_reported(tmp_path: Path) -> None:
    assert "deleted" in (ic.venv_problem(_venv(tmp_path / "repo", tmp_path / "deleted")) or "")


def test_a_venv_with_its_base_python_present_is_healthy(tmp_path: Path) -> None:
    home = tmp_path / "base with spaces"
    home.mkdir()
    (home / BASE_NAME).write_text("", encoding="utf-8")
    assert ic.venv_problem(_venv(tmp_path / "repo", home)) is None


def test_an_interpreter_outside_any_venv_is_not_judged(tmp_path: Path) -> None:
    assert ic.venv_problem(tmp_path / "python.exe") is None


def test_the_running_interpreter_is_healthy() -> None:
    assert ic.venv_problem(Path(sys.executable)) is None


def test_editable_install_of_another_folder_is_reported(tmp_path: Path) -> None:
    assert "old" in (ic.editable_problem(_record(tmp_path / "old"), tmp_path / "new") or "")


def test_editable_install_of_this_folder_is_healthy_even_with_spaces(tmp_path: Path) -> None:
    here = tmp_path / "My Options"
    here.mkdir()
    assert ic.editable_problem(_record(here), here) is None


@pytest.mark.skipif(os.name != "nt", reason="Windows paths ignore case")
def test_editable_install_ignores_case_on_windows(tmp_path: Path) -> None:
    here = tmp_path / "Options"
    here.mkdir()
    assert ic.editable_problem(_record(Path(str(here).upper())), here) is None


@pytest.mark.parametrize("text", [None, "", "not json", '{"url":"https://x/y.whl"}', "[]"])
def test_no_editable_record_is_not_a_problem(text: Optional[str], tmp_path: Path) -> None:
    assert ic.editable_problem(text, tmp_path) is None


def test_task_pointing_at_a_missing_interpreter_is_reported(tmp_path: Path) -> None:
    xml = TASK.format(cmd=tmp_path / "gone" / "python.exe", cwd=tmp_path)
    assert "Python is missing" in (ic.task_problem(xml) or "")


def test_task_whose_folder_moved_is_reported(tmp_path: Path) -> None:
    assert "folder is missing" in (ic.task_problem(TASK.format(cmd=sys.executable, cwd=tmp_path / "old")) or "")


def test_a_working_task_of_another_copy_is_noticed_but_never_counted_as_broken(tmp_path: Path) -> None:
    """Repair re-registers broken tasks, so counting this one would take it away from a healthy install."""
    other = tmp_path / "other"
    other.mkdir()
    xml = TASK.format(cmd=sys.executable, cwd=other)
    assert ic.task_problem(xml) is None and ic.task_elsewhere(xml, tmp_path) == str(other)
    assert ic.task_elsewhere(TASK.format(cmd=sys.executable, cwd=tmp_path), tmp_path) is None
    assert ic.task_elsewhere(TASK.format(cmd=sys.executable, cwd=tmp_path / "gone"), tmp_path) is None


@pytest.mark.parametrize("quoted", [False, True])
def test_task_for_this_checkout_is_healthy(quoted: bool, tmp_path: Path) -> None:
    cmd = f'"{sys.executable}"' if quoted else sys.executable
    assert ic.task_problem(TASK.format(cmd=cmd, cwd=tmp_path)) is None


def test_a_windowless_task_is_judged_by_its_venv_like_any_other(tmp_path: Path) -> None:
    # The installer now runs jobs under pythonw.exe (no console window to close); same venv, same checks.
    home = tmp_path / "base"
    home.mkdir()
    (home / BASE_NAME).write_text("", encoding="utf-8")
    pyw = _venv(tmp_path, home).with_name("pythonw.exe")
    pyw.write_text("", encoding="utf-8")
    assert ic.task_problem(TASK.format(cmd=pyw, cwd=tmp_path)) is None
    (home / BASE_NAME).unlink()
    assert "no longer" in (ic.task_problem(TASK.format(cmd=pyw, cwd=tmp_path)) or "")


def test_task_run_by_a_venv_whose_base_is_gone_is_reported(tmp_path: Path) -> None:
    py = _venv(tmp_path, tmp_path / "deleted")
    assert "deleted" in (ic.task_problem(TASK.format(cmd=py, cwd=tmp_path)) or "")


def test_unreadable_task_is_a_problem_never_an_all_clear() -> None:
    assert ic.task_problem("<broken") and ic.task_problem("<Task/>")


def test_only_installed_tasks_are_judged(tmp_path: Path) -> None:
    found = {"OptionsDesk_ChainArchive": TASK.format(cmd=sys.executable, cwd=tmp_path / "elsewhere")}
    assert list(ic.task_problems(query=found.get)) == ["OptionsDesk_ChainArchive"]
    assert ic.task_problems(query=lambda name: None) == {}


def test_every_task_the_installers_create_is_checked() -> None:
    text = "".join(p.read_text(encoding="utf-8") for p in (PROJECT_ROOT / "scripts").glob("install_*.ps1"))
    assert set(re.findall(r"OptionsDesk_\w+", text)) == set(ic.TASK_NAMES)


def test_doctor_reports_install_and_tasks_with_a_fix() -> None:
    bad = doctor.check_install(problems=["moved from X"])
    assert bad.status == "FAIL" and bad.fix
    assert doctor.check_install(problems=[]).status == "PASS"
    task = doctor.check_scheduled_tasks(problems={"OptionsDesk_ChainArchive": "runs in X"})
    assert task.status == "FAIL" and "OptionsDesk_ChainArchive" in task.detail and task.fix
    assert doctor.check_scheduled_tasks(problems={}).status == "PASS"
    assert doctor.check_scheduled_tasks(problems={}, elsewhere={"OptionsDesk_ChainArchive": "X"}).status == "WARN"


def test_run_py_rejects_a_cached_ok_when_the_base_python_is_gone(tmp_path: Path) -> None:
    """Moving the folder keeps the cached "ok" stamp newer than pyvenv.cfg, so run.py launched a dead interpreter."""
    (tmp_path / "run.py").write_bytes((PROJECT_ROOT / "run.py").read_bytes())
    (tmp_path / "src").mkdir()
    for name in ("__init__.py", "install_check.py"):
        (tmp_path / "src" / name).write_bytes((PROJECT_ROOT / "src" / name).read_bytes())
    py = tmp_path / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    (tmp_path / "venv" / "lib").mkdir(exist_ok=True)
    (tmp_path / "venv" / "pyvenv.cfg").write_text(f"home = {tmp_path / 'deleted'}\n", encoding="utf-8")
    stamp = tmp_path / "venv" / ".provenance_probe_ok"
    stamp.write_text("", encoding="utf-8")
    os.utime(stamp, (4102444800, 4102444800))
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "PYTHONPATH": ""}
    base = getattr(sys, "_base_executable", sys.executable)
    out = subprocess.run([base, str(tmp_path / "run.py"), "--ticker", "X"], env=env, capture_output=True, cwd=tmp_path, timeout=120)
    text = (out.stdout + out.stderr).decode("utf-8", "replace")
    assert out.returncode != 0 and "deleted" in text, text[-600:]


def test_cli_help_survives_a_legacy_windows_code_page() -> None:
    """`opt --help | more` on a cp1252 console raised UnicodeEncodeError before any command ran."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    out = subprocess.run([sys.executable, "-m", "src.cli.main", "--help"], cwd=PROJECT_ROOT, env=env, capture_output=True)
    assert out.returncode == 0, out.stderr.decode("utf-8", "replace")[-400:]


def test_doctor_survives_a_legacy_windows_code_page() -> None:
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    out = subprocess.run([sys.executable, "-m", "src.doctor", "--no-network"], cwd=PROJECT_ROOT, env=env, capture_output=True)
    assert b"UnicodeEncodeError" not in out.stderr and b"install location" in out.stdout


def _dist(folder: Path, meta: str, **files: str) -> None:
    (folder / meta).mkdir(parents=True)
    body = "Metadata-Version: 2.1\nName: {}\nVersion: 2.0.0\n".format(files.pop("name", "options-desk"))
    (folder / meta / ("PKG-INFO" if meta.endswith("egg-info") else "METADATA")).write_text(body, encoding="utf-8")
    for name, text in files.items():
        (folder / meta / name.replace("__", ".")).write_text(text, encoding="utf-8")


def test_build_leftovers_in_the_repo_do_not_hide_the_real_install_record(tmp_path: Path) -> None:
    """setuptools leaves options_desk.egg-info in the repo, which is found before the record in site-packages."""
    repo, site = tmp_path / "repo", tmp_path / "site"
    _dist(repo, "options_desk.egg-info")
    _dist(site, "options_desk-2.0.0.dist-info", direct_url__json=_record(tmp_path / "old"))
    assert "old" in (ic.editable_problem(ic.editable_record([str(repo), str(site)]), repo) or "")
    assert ic.editable_record([str(repo)]) is None


def test_launchers_that_start_another_folder_are_listed_for_reinstall(tmp_path: Path) -> None:
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    entry = "[console_scripts]\n{0} = {0}:main\n"
    for name in ("good", "moved", "absent"):
        _dist(tmp_path / "site", f"{name}-2.0.0.dist-info", name=name, entry_points__txt=entry.format(name))
    (scripts / "good.exe").write_bytes(b"MZ\x00" + f'#!"{str(scripts).upper()}\\python.exe"'.encode())
    (scripts / "moved.exe").write_bytes(b"MZ\x00#!C:\\old\\.venv\\Scripts\\python.exe")
    assert ic.stale_launchers(scripts, [str(tmp_path / "site")]) == ["moved==2.0.0"]


@pytest.mark.skipif(os.name != "nt", reason="Windows command launchers")
def test_stale_launchers_are_rewritten_and_start_this_folder(tmp_path: Path) -> None:
    scripts = tmp_path / "my scripts"
    scripts.mkdir()
    entry = "[console_scripts]\njson_{0} = json.tool:main\n"
    for name in ("good", "moved"):
        _dist(tmp_path / "site", f"{name}-2.0.0.dist-info", name=name, entry_points__txt=entry.format(name))
    good = b"MZ" + str(scripts).encode()
    (scripts / "json_good.exe").write_bytes(good)
    (scripts / "json_moved.exe").write_bytes(b"MZ#!C:\\old\\.venv\\Scripts\\python.exe")
    assert ic.rewrite_launchers(scripts, Path(sys.executable), [str(tmp_path / "site")]) == ["json_moved"]
    out = subprocess.run([str(scripts / "json_moved.exe")], input=b'{"a": 1}', capture_output=True)
    assert out.returncode == 0 and b'"a": 1' in out.stdout, out.stderr
    assert (scripts / "json_good.exe").read_bytes() == good
    assert sorted(f.name for f in scripts.iterdir()) == ["json_good.exe", "json_moved.exe"]


def test_run_py_names_the_windows_repair_script() -> None:
    assert "setup_windows.ps1" in (PROJECT_ROOT / "run.py").read_text(encoding="utf-8").split("def _print_rebuild_instructions")[1][:900]


def test_scripts_hold_no_personal_paths() -> None:
    bad = [p.name for p in (PROJECT_ROOT / "scripts").iterdir() if p.suffix in {".sh", ".ps1", ".bat", ".py"}
           and re.search(r"/Users/\w+/|/home/\w+/|[A-Za-z]:\\Users\\\w+", p.read_text(encoding="utf-8"))]
    assert bad == []
