"""Does this install still belong to the folder it runs from?

A venv, an editable install and a scheduled task all store absolute paths. Moving or renaming the folder, removing the
Python a venv was built on, or copying the folder from another computer breaks them, and a scheduled task then fails
with nobody watching. Standard library only, so it can run before the project's dependencies are importable.

Every check returns a sentence describing the problem, or None.
"""
from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit
from urllib.request import url2pathname

TASK_NAMES = (
    "OptionsDesk_ChainArchive", "OptionsDesk_ResearchSnapshot", "OptionsDesk_LocalAlerts",
    "OptionsDesk_CryptoRecorder", "OptionsDesk_CryptoCrowdingDaily", "OptionsDesk_MorningDispatch",
    "OptionsDesk_PostCloseRefresh",
)
_BASE_NAMES = ("python.exe", "python3.exe") if os.name == "nt" else ("python3", "python")


def _same(a: Path, b: Path) -> bool:
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def venv_problem(python: Path) -> Optional[str]:
    """The base interpreter recorded in pyvenv.cfg must still exist. Not a venv: nothing to judge."""
    try:
        lines = (Path(python).parent.parent / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    pairs = (line.partition("=") for line in lines)
    home = next((value.strip() for key, _, value in pairs if key.strip().lower() == "home"), "")
    if home and not any((Path(home) / name).is_file() for name in _BASE_NAMES):
        return f"{python} was built on a Python that is no longer at {home}"
    return None


def editable_problem(direct_url: Optional[str], root: Path) -> Optional[str]:
    """The `opt` command must import this folder, not the one it was installed from."""
    try:
        record = json.loads(direct_url or "")
    except ValueError:
        return None
    url = str(record.get("url", "")) if isinstance(record, dict) else ""
    parts = urlsplit(url)
    if parts.scheme != "file":
        return None
    target = Path(url2pathname(f"//{parts.netloc}{parts.path}" if parts.netloc else parts.path))
    return None if _same(target, root) else f"the installed `opt` command belongs to {target}, not {root}"


def _task_action(xml: str) -> Optional[Tuple[str, str]]:
    """`(program, folder)` of a task definition, or None when it cannot be read."""
    try:
        tree = ET.fromstring(xml)
    except ET.ParseError:
        return None
    for node in tree.iter():
        node.tag = node.tag.rsplit("}", 1)[-1]
    command = (tree.findtext(".//Exec/Command") or "").strip().strip('"')
    folder = (tree.findtext(".//Exec/WorkingDirectory") or "").strip().strip('"')
    return (command, folder) if command and folder else None


def task_problem(xml: str) -> Optional[str]:
    """Why a scheduled task cannot run. An unreadable definition is a problem, never an all-clear."""
    action = _task_action(xml)
    if action is None:
        return "its definition could not be read"
    command, folder = action
    if os.path.isabs(command) and not Path(command).is_file():
        return f"its Python is missing: {command}"
    if not Path(folder).is_dir():
        return f"its folder is missing: {folder}"
    return venv_problem(Path(command))


def task_elsewhere(xml: str, root: Path) -> Optional[str]:
    """Folder of a working task that belongs to another copy of the project. It is reported and never taken over."""
    action = _task_action(xml)
    if action is None or task_problem(xml) is not None or _same(Path(action[1]), root):
        return None
    return action[1]


def _query_task(name: str) -> Optional[str]:
    """One task's XML from Windows, or None when it is not installed."""
    out = subprocess.run(["schtasks", "/query", "/tn", name, "/xml"], capture_output=True, timeout=15)
    if out.returncode != 0:
        return None
    text = out.stdout.decode("utf-16" if out.stdout[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8", "replace")
    # The header claims UTF-16, which an already decoded string cannot be parsed as.
    return text[text.find("<Task"):] if "<Task" in text else text


def task_problems(*, query: Callable[[str], Optional[str]] = _query_task) -> Dict[str, str]:
    """Problem by task name, for installed tasks only."""
    found = {name: query(name) for name in TASK_NAMES}
    problems = {name: task_problem(xml) for name, xml in found.items() if xml is not None}
    return {name: text for name, text in problems.items() if text}


def live_tasks_elsewhere(root: Path) -> Dict[str, str]:
    """Folder by task name, for working tasks that run another copy of the project."""
    if sys.platform != "win32":
        return {}
    try:
        found = {name: _query_task(name) for name in TASK_NAMES}
    except (OSError, subprocess.SubprocessError):
        return {}                                        # live_task_problems reports this one
    folders = {name: task_elsewhere(xml, root) for name, xml in found.items() if xml is not None}
    return {name: folder for name, folder in folders.items() if folder}


def live_task_problems() -> Dict[str, str]:
    """`task_problems` on Windows; empty on other systems, where these tasks do not exist."""
    if sys.platform != "win32":
        return {}
    try:
        return task_problems()
    except (OSError, subprocess.SubprocessError) as exc:
        return {"Task Scheduler": f"it could not be read ({type(exc).__name__})"}


def editable_record(path: Optional[Sequence[str]] = None) -> Optional[str]:
    """Where `opt` was installed from. Building leaves an egg-info in the repo without one, so all copies are read."""
    for dist in metadata.distributions(name="options-desk", path=list(sys.path if path is None else path)):
        record = dist.read_text("direct_url.json")
        if record:
            return record
    return None


def stale_launchers(scripts: Path, path: Optional[Sequence[str]] = None) -> List[str]:
    """`name==version` of packages whose Windows command (`streamlit.exe`) starts a Python in another folder.

    Each command stores the full path of its own interpreter, so every one of them dies when the folder moves.
    """
    own = os.path.normcase(str(scripts)).lower().encode("utf-8")
    out = set()
    for dist in metadata.distributions(path=list(sys.path if path is None else path)):
        for entry in dist.entry_points:
            exe = scripts / f"{entry.name}.exe"
            if entry.group == "console_scripts" and exe.is_file() and own not in exe.read_bytes().lower():
                out.add(f"{dist.metadata['Name']}=={dist.version}")
    return sorted(out)


def rewrite_launchers(scripts: Path, python: Path, path: Optional[Sequence[str]] = None) -> List[str]:
    """Rewrite only the stale commands, with the launcher writer in the pip that Python bundles.

    No package is reinstalled: on Windows a running desk locks numpy's files, and a reinstall that stops halfway
    leaves the environment broken. Each command is written beside the old one and then swapped in.
    """
    import ensurepip
    import tempfile

    wheel = next((Path(ensurepip.__file__).parent / "_bundled").glob("pip-*.whl"))
    sys.path.insert(0, str(wheel))
    try:
        from pip._vendor.distlib.scripts import ScriptMaker  # type: ignore[import-untyped, import-not-found]
    finally:
        sys.path.remove(str(wheel))
    stale = set(stale_launchers(scripts, path))
    done: List[str] = []
    with tempfile.TemporaryDirectory(dir=scripts) as folder:
        maker = ScriptMaker(None, folder)
        maker.executable, maker.variants = str(python), {""}
        for dist in metadata.distributions(path=list(sys.path if path is None else path)):
            if f"{dist.metadata['Name']}=={dist.version}" not in stale:
                continue
            for entry in dist.entry_points:
                if entry.group == "console_scripts" and (scripts / f"{entry.name}.exe").is_file():
                    for made in maker.make(f"{entry.name} = {entry.value}"):
                        os.replace(made, scripts / Path(made).name)
                        done.append(entry.name)
    return done


def install_problems(root: Path) -> List[str]:
    """Everything wrong with the running interpreter's link to `root`."""
    found = [venv_problem(Path(sys.executable)), editable_problem(editable_record(), root)]
    if sys.platform == "win32":
        dead = stale_launchers(Path(sys.prefix) / "Scripts")
        if dead:
            found.append(f"{len(dead)} commands in {sys.prefix} start another folder: {', '.join(dead[:4])}")
    return [problem for problem in found if problem]
