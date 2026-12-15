"""The `/decide` Unified Decision Hub page: one self-contained document with zero external assets.

Three calm, focused tabs built over Option A (`/desk`) and Option B (`/crypto`):
  1. Find for Me        — 3-tier cross-asset Opportunity Finder (Proven / Confluence / On Deck)
  2. Evaluate My Idea   — 4-part Conviction Sheet (Pre-Buy Gate, Steelman vs Red-Team, 5x3 Payoff Matrix, Analogues)
  3. My Scorecard       — Personal Process Score (0-100%) & Brier Calibration Journal

Facade: the page lives in `src/decision_hub/ui/` as fragments joined by `build_decide_html()`. `DECIDE_HTML` is
re-exported here so existing imports keep working.
"""
from __future__ import annotations

from src.decision_hub.ui import DECIDE_HTML, build_decide_html

__all__ = ["DECIDE_HTML", "build_decide_html"]
