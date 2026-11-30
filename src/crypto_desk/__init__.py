"""Option B — High-Risk Crypto & Leverage Desk (ring-fenced from Option A TFSA).

Phase 1 + Phase 2 core package providing:
  - `profile`: Dedicated `data/crypto_profile.json` + read-only public wallet validation
  - `db`: SQLite WAL market & validation store (`data/crypto_market.db`)
  - `pricing`: Pure Hyperliquid fee, L2 VWAP slippage, funding, tiered liquidation,
    vol-targeted ATR sizing, Net EV, and carry breakeven math
  - `hyperliquid`: Rate-limited (<= 900 wt/min) zero-key Hyperliquid Info client
  - `feeds`: Deribit DVOL/chain, Kraken Futures, DefiLlama stablecoins, Fear & Greed,
    and tiered historical OI (native HL -> optional Coinalyze -> zero-key Bybit proxy)
  - `pred_bridge`: Kalshi & Polymarket x Deribit Black-76 RND divergence scanner +
    Macro Catalyst Throttle (`DEPLOY` / `HALF_SIZE` / `HEDGED_ONLY`)
  - `vehicle`: Crypto-native Hyperliquid Perp vs Deribit Option risk-matched switcher
"""
from __future__ import annotations

from src.crypto_desk.db import DEFAULT_MARKET_DB_PATH, canonical_coin_key, init_db
from src.crypto_desk.hyperliquid import (
    HyperliquidClient,
    TokenBucketRateLimiter,
    is_k_prefixed_perp,
    perp_to_spot_multiplier,
    spot_px_for_perp,
)
from src.crypto_desk.pred_bridge import (
    DeribitSurface,
    DivergenceScanReport,
    DivergenceSignal,
    MacroCatalystAssessment,
    PredMarketContract,
    assess_macro_catalyst_throttle,
    build_deribit_surface,
    gbm_one_touch_lower,
    gbm_one_touch_upper,
    scan_pred_vs_deribit,
)
from src.crypto_desk.pricing import (
    FeeSchedule,
    HL_PERP_TIER0_MAKER,
    HL_PERP_TIER0_TAKER,
    HL_SPOT_TIER0_MAKER,
    HL_SPOT_TIER0_TAKER,
    MarginTable,
    MarginTier,
    assess_l2_liquidity,
    compute_carry_breakeven,
    compute_hl_hourly_funding,
    compute_net_ev,
    isolated_liquidation_price,
    max_safe_leverage,
    size_perp_position,
)
from src.crypto_desk.profile import (
    CryptoProfile,
    DEFAULT_CRYPTO_PROFILE_PATH,
    load_crypto_profile,
    save_crypto_profile,
    validate_evm_address,
    validate_solana_address,
)
from src.crypto_desk.vehicle import (
    CryptoVehicleComparison,
    black76_greeks,
    compare_perp_vs_option,
    select_deribit_option_for_view,
)

__all__ = [
    "CryptoProfile",
    "CryptoVehicleComparison",
    "DEFAULT_CRYPTO_PROFILE_PATH",
    "DEFAULT_MARKET_DB_PATH",
    "DeribitSurface",
    "DivergenceScanReport",
    "DivergenceSignal",
    "FeeSchedule",
    "HL_PERP_TIER0_MAKER",
    "HL_PERP_TIER0_TAKER",
    "HL_SPOT_TIER0_MAKER",
    "HL_SPOT_TIER0_TAKER",
    "HyperliquidClient",
    "MacroCatalystAssessment",
    "MarginTable",
    "MarginTier",
    "PredMarketContract",
    "TokenBucketRateLimiter",
    "assess_l2_liquidity",
    "assess_macro_catalyst_throttle",
    "black76_greeks",
    "build_deribit_surface",
    "canonical_coin_key",
    "compare_perp_vs_option",
    "compute_carry_breakeven",
    "compute_hl_hourly_funding",
    "compute_net_ev",
    "gbm_one_touch_lower",
    "gbm_one_touch_upper",
    "init_db",
    "is_k_prefixed_perp",
    "isolated_liquidation_price",
    "load_crypto_profile",
    "max_safe_leverage",
    "perp_to_spot_multiplier",
    "save_crypto_profile",
    "scan_pred_vs_deribit",
    "select_deribit_option_for_view",
    "size_perp_position",
    "spot_px_for_perp",
    "validate_evm_address",
    "validate_solana_address",
]
