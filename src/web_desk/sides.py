"""Both sides of a stock (`src/both_sides.py`) for the web cockpit: inside the Ticker card, and alone for Evaluate."""
from __future__ import annotations

from typing import Any, Dict, Optional


def card_sides(card: Any, account_type: str) -> Optional[Dict[str, Any]]:
    """Both sides for an evidence card; None when they cannot be built, so the card still shows (the page says so)."""
    from src.both_sides import stock_sides

    try:
        return stock_sides(card.to_dict(), account_type=account_type)
    except Exception:
        return None


def build_desk_sides(ticker: str, *, provider: Optional[Any] = None) -> Dict[str, Any]:
    """Both sides for one ticker without the chart and pre-mortem, for a page that is not the card."""
    from src.both_sides import stock_sides
    from src.profile import load_profile
    from src.tui.state import DeskDataProvider
    from src.web_desk.builders import _clean_json

    tk = ticker.upper().strip()
    prov = provider or DeskDataProvider()
    card = prov.get_hub().card(tk, dossier=prov.get_dossier(tk, fetch_chain=False), chain_db=prov.chain_db)
    if card.dossier.spot is None:
        raise ValueError(f"no stored prices for {tk}")
    out: Dict[str, Any] = _clean_json(stock_sides(card.to_dict(), account_type=load_profile().account_type))
    return out


__all__ = ["build_desk_sides", "card_sides"]
