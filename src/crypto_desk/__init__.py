"""Option B — High-Risk Crypto & Leverage Desk (ring-fenced from Option A TFSA).

Phase 1 + Phase 2 + Phase 3 core package providing:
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
  - `scanners`: 4-Playbook live scanners (Vol-Managed Cross-Sectional Momentum,
    Delta-Neutral Funding Carry, OI Washout Cascade Reversal, Negative-Funding Squeeze)
  - `validation`: Zero-lookahead walk-forward OOS backtester (Maker ALO & Taker + 2x stress)
    and honest `VALIDATED` / `LEAD` / `SPECULATIVE` / `DEAD` scoreboard persistence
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
from src.crypto_desk.scanners import (
    CarryOpportunity,
    DeskScanBundle,
    LeverageShout,
    PLAYBOOK_FUNDING_CARRY,
    PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_WASHOUT,
    PLAYBOOK_XSECT_MOMENTUM,
    is_weekend_momentum_window,
    load_validation_tiers,
    run_all_playbooks,
    scan_funding_carry,
    scan_neg_funding_squeeze,
    scan_oi_washout,
    scan_xsect_momentum,
    select_scanner_universe,
)
from src.crypto_desk.validation import (
    BacktestCostModel,
    SimulatedTrade,
    WalkForwardReport,
    WalkForwardWindowResult,
    assign_validation_tier,
    backtest_all_playbooks,
    backtest_playbook,
    load_scoreboard_summary,
    persist_validation_report,
)
from src.crypto_desk.vehicle import (
    CryptoVehicleComparison,
    black76_greeks,
    compare_perp_vs_option,
    select_deribit_option_for_view,
)

__all__ = [
    "BacktestCostModel",
    "CarryOpportunity",
    "CryptoProfile",
    "CryptoVehicleComparison",
    "DEFAULT_CRYPTO_PROFILE_PATH",
    "DEFAULT_MARKET_DB_PATH",
    "DeribitSurface",
    "DeskScanBundle",
    "DivergenceScanReport",
    "DivergenceSignal",
    "FeeSchedule",
    "HL_PERP_TIER0_MAKER",
    "HL_PERP_TIER0_TAKER",
    "HL_SPOT_TIER0_MAKER",
    "HL_SPOT_TIER0_TAKER",
    "HyperliquidClient",
    "LeverageShout",
    "MacroCatalystAssessment",
    "MarginTable",
    "MarginTier",
    "PLAYBOOK_FUNDING_CARRY",
    "PLAYBOOK_NEG_FUNDING_SQUEEZE",
    "PLAYBOOK_OI_WASHOUT",
    "PLAYBOOK_XSECT_MOMENTUM",
    "PredMarketContract",
    "SimulatedTrade",
    "TokenBucketRateLimiter",
    "WalkForwardReport",
    "WalkForwardWindowResult",
    "assess_l2_liquidity",
    "assess_macro_catalyst_throttle",
    "assign_validation_tier",
    "backtest_all_playbooks",
    "backtest_playbook",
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
    "is_weekend_momentum_window",
    "isolated_liquidation_price",
    "load_crypto_profile",
    "load_scoreboard_summary",
    "load_validation_tiers",
    "max_safe_leverage",
    "perp_to_spot_multiplier",
    "persist_validation_report",
    "run_all_playbooks",
    "save_crypto_profile",
    "scan_funding_carry",
    "scan_neg_funding_squeeze",
    "scan_oi_washout",
    "scan_pred_vs_deribit",
    "scan_xsect_momentum",
    "select_deribit_option_for_view",
    "select_scanner_universe",
    "size_perp_position",
    "spot_px_for_perp",
    "validate_evm_address",
    "validate_solana_address",
]
