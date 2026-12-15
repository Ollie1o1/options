"""The /desk Web Cockpit, split out of `src/web_terminal.py` (which re-exports everything for old imports).

- `builders.py`: the JSON builders and actions (`build_desk_*`, `run_desk_*`) behind every /desk endpoint.
- `server.py`: the stdlib `ThreadingHTTPServer` and its route dispatch (`serve_web_terminal`).
- `ui/`: the page, assembled from fragments into one `TERMINAL_HTML` with a single `<script>` tag.
"""
