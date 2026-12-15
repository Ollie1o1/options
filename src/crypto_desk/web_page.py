"""The `/crypto` cockpit page: one self-contained document with no external assets.

Design rule: crimson means liquidation or an account limit and nothing else. Every signal, ticket and
position is drawn on the same price rail, so the distance to liquidation is always visible to scale.

Facade: the page lives in `src/crypto_desk/ui/` as fragments joined by `build_crypto_html()`. `CRYPTO_HTML` is
re-exported here so existing imports keep working.
"""
from __future__ import annotations

from src.crypto_desk.ui import CRYPTO_HTML, build_crypto_html

__all__ = ["CRYPTO_HTML", "build_crypto_html"]
