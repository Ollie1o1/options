"""Serve the vendored browser libraries (see `src/vendor/__init__.py`) at fixed, versioned URLs.

Only exact URLs are served: no directory listing, no path handling, so nothing beside the pinned files can be read. The
version is in the URL, so the browser may cache the file for a year and an upgrade still reaches it at once.
"""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Dict, NamedTuple, Optional

LWC_VERSION = "5.4.0"
LWC_SHA256 = "c46c8cf0ece6dbb2c827220ac3c4f530b839766b3f87ec604c6e4a4587f48cbd"
LWC_URL = f"/static/vendor/lightweight-charts-{LWC_VERSION}.js"

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor"
_FILES: Dict[str, str] = {LWC_URL: "lightweight-charts.standalone.production.js"}
_HEADERS: Dict[str, str] = {
    "Cache-Control": "public, max-age=31536000, immutable",
    "X-Content-Type-Options": "nosniff",
}


class VendorAsset(NamedTuple):
    body: bytes
    content_type: str
    headers: Dict[str, str]


@functools.lru_cache(maxsize=None)
def _read(name: str) -> bytes:
    return (_VENDOR_DIR / name).read_bytes()


def vendor_asset(path: str) -> Optional[VendorAsset]:
    """The pinned file for this exact URL path, or None (any other path, including one with a query string)."""
    name = _FILES.get(path)
    if name is None:
        return None
    return VendorAsset(_read(name), "application/javascript; charset=utf-8", dict(_HEADERS))


__all__ = ["LWC_SHA256", "LWC_URL", "LWC_VERSION", "VendorAsset", "vendor_asset"]
