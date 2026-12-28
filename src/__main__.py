"""Entry point for `python -m src` and `python3 -m src`.

Auto-activates the project venv if running under system Python so that
all dependencies (pandas, openai, rich, etc.) are available.
"""
import os
import sys
import subprocess

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_candidates = [
    os.path.join(_project_root, folder, *tail)
    for folder in (".venv", "venv") for tail in (("Scripts", "python.exe"), ("bin", "python"))
]
_venv_python = next((p for p in _candidates if os.path.isfile(p)), "")

# With no CLI args, route through the [1]/[2] launcher menu. A command of
# `opt` (`python -m src web`) runs that command. Any other argument goes to
# options_screener as it always has, so cron and power-user shortcuts behave
# exactly as before. The old screener ignores words it does not know and opens
# its terminal, which runs upkeep and can log paper trades.
if os.path.isfile(_venv_python) and sys.prefix == sys.base_prefix:
    # Running under system Python — re-launch under the venv
    sys.exit(subprocess.call(
        [_venv_python, "-m", "src"] + sys.argv[1:],
        cwd=_project_root,
    ))

if len(sys.argv) <= 1:
    from src.launcher import main
    main()
else:
    from src.cli.main import cli

    if sys.argv[1] in cli.commands:
        cli(prog_name="opt")
    else:
        from src.options_screener import main
        main()
