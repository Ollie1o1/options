"""Zero-key Hyperliquid Info API client (`POST https://api.hyperliquid.xyz/info`).

Features:
  - Thread-safe token-bucket rate limiter capped at <= 900 weight/min (25% headroom
    below Hyperliquid's 1,200 wt/min per-IP limit), accounting for both base
    endpoint weights (`l2Book=2`, standard info=`20`) and response item surcharges
    (`fundingHistory` +1/20 items, `candleSnapshot` +1/60 items).
  - Injectable HTTP transport for 100% deterministic offline testing.
  - Full `metaAndAssetCtxs` parser with per-asset `maxLeverage` and tiered
    `marginTables` (`MarginTable`).
  - Full `spotMetaAndAssetCtxs` parser supporting `@index` pair identifiers and
    Unit token aliases (`UBTC->BTC`, `UETH->ETH`, `USOL->SOL`, etc.) without
    corrupting native U-prefixed tokens (`UNI`, `UMA`, `USUAL`, `USDC`).
  - Interval-normalized `predictedFundings` across `HlPerp`, `BinPerp`, `BybitPerp`.
  - 500-row paginated `fundingHistory` and 5,000-bar paginated `candleSnapshot`.
  - Live `l2Book` snapshots directly compatible with `pricing.assess_l2_liquidity`.
  - Strictly read-only wallet tracking (`clearinghouseState`,
    `spotClearinghouseState`, `userFunding`) guarded by public `0x` validation.
"""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import requests

from src.crypto_desk.db import (
    DEFAULT_MARKET_DB_PATH,
    canonical_coin_key,
    insert_oi_snapshots,
    insert_predicted_fundings,
)
from src.crypto_desk.pricing import (
    LiquidityAssessment,
    MarginTable,
    MarginTier,
    STANDARD_SLIPPAGE_NOTIONALS,
    annualize_hourly_funding,
    assess_l2_liquidity,
    normalize_funding_to_hourly,
)
from src.crypto_desk.profile import validate_evm_address

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
_USER_AGENT = "options-crypto-desk/1.0"

# Official Hyperliquid Info endpoint base weights
_ENDPOINT_WEIGHTS: Dict[str, int] = {
    "l2Book": 2,
    "allMids": 2,
    "clearinghouseState": 20,
    "spotClearinghouseState": 20,
    "metaAndAssetCtxs": 20,
    "spotMetaAndAssetCtxs": 20,
    "predictedFundings": 20,
    "fundingHistory": 20,
    "candleSnapshot": 20,
    "userFunding": 20,
}

HL_FUNDING_PAGE_LIMIT = 500
HL_CANDLE_PAGE_LIMIT = 5000

# A spot token further than this from the perp is a different asset that shares the ticker
MAX_PLAUSIBLE_SPOT_BASIS: float = 0.05

VALID_CANDLE_INTERVALS: Dict[str, int] = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
    "2h": 7_200_000,
    "4h": 14_400_000,
    "8h": 28_800_000,
    "12h": 43_200_000,
    "1d": 86_400_000,
    "3d": 259_200_000,
    "1w": 604_800_000,
    "1M": 2_592_000_000,
}

# Unit Protocol wrapped spot tokens on HyperCore -> canonical Hyperliquid perp coin
UNIT_TOKEN_ALIASES: Dict[str, str] = {
    "UBTC": "BTC",
    "UETH": "ETH",
    "USOL": "SOL",
    "UFART": "FARTCOIN",
    "UPUMP": "PUMP",
    "UXPL": "XPL",
    "UBONK": "kBONK",
}

Transport = Callable[[str, Dict[str, Any], float], Any]


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def resolve_unit_alias(token_name: str) -> str:
    """Resolve Unit-wrapped spot token names (`UBTC->BTC`, `UETH->ETH`, `USOL->SOL`).

    Uses an explicit allowlist so genuine U-prefixed assets (`UNI`, `UMA`, `USUAL`,
    `USDC`, `USDT`) are never mangled.
    """
    norm = str(token_name or "").strip().upper()
    return UNIT_TOKEN_ALIASES.get(norm, norm)


# ── Token-Bucket Rate Limiter (<= 900 wt/min) ─────────────────────────────

class TokenBucketRateLimiter:
    """Thread-safe weight-based token bucket keeping Hyperliquid requests <= 900 wt/min."""

    def __init__(
        self,
        *,
        rate_per_min: float = 900.0,
        capacity: float = 900.0,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_per_min <= 0.0 or rate_per_min > 1200.0:
            raise ValueError(f"rate_per_min must be in (0, 1200] (got {rate_per_min!r})")
        if capacity <= 0.0:
            raise ValueError(f"capacity must be > 0 (got {capacity!r})")
        self.rate_per_min = float(rate_per_min)
        self.rate_per_sec = self.rate_per_min / 60.0
        self.capacity = float(capacity)
        self._clock = clock
        self._sleeper = sleeper
        self._lock = threading.Lock()
        self._tokens = float(capacity)
        self._last_ts = float(self._clock())
        self.total_weight_charged: float = 0.0
        self.total_sleep_sec: float = 0.0

    def _refill_locked(self, now: float) -> None:
        elapsed = max(0.0, now - self._last_ts)
        self._tokens = min(self.capacity, self._tokens + elapsed * self.rate_per_sec)
        self._last_ts = now

    @property
    def available_tokens(self) -> float:
        with self._lock:
            self._refill_locked(float(self._clock()))
            return self._tokens

    def acquire(self, weight: float) -> float:
        """Reserve `weight` units, sleeping if bucket deficit requires refill.

        Returns seconds slept (0.0 if tokens were immediately available).
        """
        w = max(0.0, float(weight))
        if w == 0.0:
            return 0.0
        with self._lock:
            now = float(self._clock())
            self._refill_locked(now)
            self._tokens -= w
            self.total_weight_charged += w
            wait_sec = (-self._tokens / self.rate_per_sec) if self._tokens < 0.0 else 0.0
            if wait_sec > 0.0:
                self.total_sleep_sec += wait_sec
        if wait_sec > 0.0:
            self._sleeper(wait_sec)
        return wait_sec

    def charge_extra(self, weight: float) -> None:
        """Account for post-response item-based weight surcharges without sleeping immediately."""
        w = max(0.0, float(weight))
        if w == 0.0:
            return
        with self._lock:
            now = float(self._clock())
            self._refill_locked(now)
            self._tokens -= w
            self.total_weight_charged += w


# ── Parsed Market & Account Models ────────────────────────────────────────

@dataclass(frozen=True)
class PerpAssetContext:
    coin: str
    sz_decimals: int
    max_leverage: int
    margin_table_id: int
    margin_table: MarginTable
    only_isolated: bool
    is_delisted: bool
    funding_hourly: float
    open_interest_base: float
    open_interest_usd: float
    mark_px: float
    oracle_px: float
    mid_px: Optional[float]
    prev_day_px: float
    day_ntl_vlm: float
    day_base_vlm: float
    premium: Optional[float]
    impact_bid_px: Optional[float]
    impact_ask_px: Optional[float]

    @property
    def return_24h(self) -> Optional[float]:
        if self.prev_day_px <= 0.0 or self.mark_px <= 0.0:
            return None
        return (self.mark_px - self.prev_day_px) / self.prev_day_px

    @property
    def funding_apr_simple(self) -> float:
        apr, _ = annualize_hourly_funding(self.funding_hourly)
        return apr


@dataclass(frozen=True)
class SpotAssetContext:
    pair_name: str               # API coin identifier (e.g. "@142" or "PURR/USDC")
    display_pair: str            # Human pair (e.g. "UBTC/USDC")
    base_token: str              # Raw token name (e.g. "UBTC")
    canonical_coin: str          # Alias matching perp coin (e.g. "BTC")
    quote_token: str             # Quote token name (e.g. "USDC")
    spot_index: int
    asset_id: int                # 10000 + spot_index
    sz_decimals: int
    mark_px: float
    mid_px: Optional[float]
    prev_day_px: float
    day_ntl_vlm: float
    day_base_vlm: float
    circulating_supply: float
    is_canonical: bool


@dataclass(frozen=True)
class PredictedFundingQuote:
    coin: str
    venue: str                   # "HlPerp", "BinPerp", "BybitPerp", etc.
    funding_rate_raw: float
    interval_hours: float
    funding_rate_hourly: float
    funding_rate_8h: float
    apr_simple: float
    apy_compounded: float
    next_funding_time_ms: int


@dataclass(frozen=True)
class L2BookSnapshot:
    coin: str
    time_ms: int
    bids: Tuple[Tuple[float, float], ...]
    asks: Tuple[Tuple[float, float], ...]
    bid_counts: Tuple[int, ...] = ()
    ask_counts: Tuple[int, ...] = ()

    @property
    def best_bid(self) -> Optional[float]:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> Optional[float]:
        return self.asks[0][0] if self.asks else None

    @property
    def mid_px(self) -> Optional[float]:
        if not self.bids or not self.asks:
            return None
        return 0.5 * (self.bids[0][0] + self.asks[0][0])

    @property
    def has_order_counts(self) -> bool:
        return (
            (len(self.bid_counts) == len(self.bids) and any(n > 0 for n in self.bid_counts))
            or (len(self.ask_counts) == len(self.asks) and any(n > 0 for n in self.ask_counts))
        )

    def assess_liquidity(
        self,
        position_side: str,
        staged_notional_usd: float,
        *,
        notional_ladder: Sequence[float] = STANDARD_SLIPPAGE_NOTIONALS,
        stop_depth_multiple: float = 3.0,
        max_spread_bps: float = 30.0,
        max_one_way_slippage_bps: float = 50.0,
    ) -> LiquidityAssessment:
        return assess_l2_liquidity(
            self.bids,
            self.asks,
            position_side,
            staged_notional_usd,
            notional_ladder=notional_ladder,
            stop_depth_multiple=stop_depth_multiple,
            max_spread_bps=max_spread_bps,
            max_one_way_slippage_bps=max_one_way_slippage_bps,
        )


# ── Pure Parsers ──────────────────────────────────────────────────────────

def parse_margin_tables(raw_tables: Any) -> Dict[int, MarginTable]:
    """Parse Hyperliquid `meta.marginTables` (`[[id, {description, marginTiers}], ...]`)."""
    out: Dict[int, MarginTable] = {}
    if not isinstance(raw_tables, list):
        return out
    for entry in raw_tables:
        table_id: Optional[int] = None
        spec: Optional[Dict[str, Any]] = None
        if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], dict):
            try:
                table_id = int(entry[0])
                spec = entry[1]
            except (TypeError, ValueError):
                continue
        elif isinstance(entry, dict) and "id" in entry:
            try:
                table_id = int(entry["id"])
                spec = entry
            except (TypeError, ValueError):
                continue
        if table_id is None or spec is None:
            continue
        raw_tiers = spec.get("marginTiers") or []
        tiers_by_lb: Dict[float, MarginTier] = {}
        for t in raw_tiers:
            if not isinstance(t, dict):
                continue
            lb = _safe_float(t.get("lowerBound"), default=-1.0)
            ml = int(_safe_float(t.get("maxLeverage"), default=0.0))
            if lb >= 0.0 and ml >= 1:
                existing = tiers_by_lb.get(lb)
                # If API ever sends duplicate lowerBound, keep the stricter (lower max_leverage) tier
                if existing is None or ml < existing.max_leverage:
                    tiers_by_lb[lb] = MarginTier(lower_bound_usd=lb, max_leverage=ml)
        if tiers_by_lb:
            out[table_id] = MarginTable(
                table_id=table_id,
                description=str(spec.get("description") or f"table_{table_id}"),
                tiers=tuple(tiers_by_lb.values()),
            )
    return out


def parse_meta_and_asset_ctxs(
    payload: Any,
    *,
    include_delisted: bool = False,
) -> Tuple[Dict[str, PerpAssetContext], Dict[int, MarginTable]]:
    """Parse `metaAndAssetCtxs` JSON response into `(assets_by_coin, margin_tables)`."""
    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError("Invalid metaAndAssetCtxs payload: expected 2-element list")
    meta: Dict[str, Any] = payload[0] if isinstance(payload[0], dict) else {}
    ctxs: List[Any] = payload[1] if isinstance(payload[1], list) else []
    raw_universe = meta.get("universe")
    universe: List[Any] = raw_universe if isinstance(raw_universe, list) else []
    tables = parse_margin_tables(meta.get("marginTables"))

    assets: Dict[str, PerpAssetContext] = {}
    for idx, u in enumerate(universe):
        if not isinstance(u, dict) or idx >= len(ctxs):
            continue
        ctx = ctxs[idx] if isinstance(ctxs[idx], dict) else {}
        is_delisted = bool(u.get("isDelisted", False))
        if is_delisted and not include_delisted:
            continue
        coin = str(u.get("name") or "").strip()
        if not coin:
            continue
        max_lev = max(1, int(_safe_float(u.get("maxLeverage"), default=1.0)))
        mt_id = int(_safe_float(u.get("marginTableId"), default=0.0))
        table = tables.get(mt_id) or MarginTable.from_max_leverage(max_lev, table_id=mt_id)
        mark_px = _safe_float(ctx.get("markPx"))
        oracle_px = _safe_float(ctx.get("oraclePx"), default=mark_px)
        ref_px = oracle_px if oracle_px > 0.0 else mark_px
        oi_base = _safe_float(ctx.get("openInterest"))
        oi_usd = oi_base * ref_px if ref_px > 0.0 else 0.0

        impact = ctx.get("impactPxs")
        impact_bid = _opt_float(impact[0]) if isinstance(impact, list) and len(impact) >= 2 else None
        impact_ask = _opt_float(impact[1]) if isinstance(impact, list) and len(impact) >= 2 else None

        assets[coin] = PerpAssetContext(
            coin=coin,
            sz_decimals=int(_safe_float(u.get("szDecimals"), default=0.0)),
            max_leverage=max_lev,
            margin_table_id=mt_id,
            margin_table=table,
            only_isolated=bool(u.get("onlyIsolated", False) or u.get("marginMode") in ("strictIsolated", "noCross")),
            is_delisted=is_delisted,
            funding_hourly=_safe_float(ctx.get("funding")),
            open_interest_base=oi_base,
            open_interest_usd=oi_usd,
            mark_px=mark_px,
            oracle_px=oracle_px,
            mid_px=_opt_float(ctx.get("midPx")),
            prev_day_px=_safe_float(ctx.get("prevDayPx")),
            day_ntl_vlm=_safe_float(ctx.get("dayNtlVlm")),
            day_base_vlm=_safe_float(ctx.get("dayBaseVlm")),
            premium=_opt_float(ctx.get("premium")),
            impact_bid_px=impact_bid,
            impact_ask_px=impact_ask,
        )
    return assets, tables


def parse_spot_meta_and_asset_ctxs(payload: Any) -> List[SpotAssetContext]:
    """Parse `spotMetaAndAssetCtxs` supporting `@index` pair names & Unit token aliases."""
    if not isinstance(payload, list) or len(payload) < 2:
        raise ValueError("Invalid spotMetaAndAssetCtxs payload: expected 2-element list")
    meta: Dict[str, Any] = payload[0] if isinstance(payload[0], dict) else {}
    ctxs: List[Any] = payload[1] if isinstance(payload[1], list) else []
    raw_tok_val = meta.get("tokens")
    raw_tokens: List[Any] = raw_tok_val if isinstance(raw_tok_val, list) else []
    raw_uni_val = meta.get("universe")
    universe: List[Any] = raw_uni_val if isinstance(raw_uni_val, list) else []

    tokens_by_idx: Dict[int, Dict[str, Any]] = {}
    for pos, tok in enumerate(raw_tokens):
        if isinstance(tok, dict):
            tid = int(_safe_float(tok.get("index"), default=float(pos)))
            tokens_by_idx[tid] = tok

    ctx_by_coin: Dict[str, Dict[str, Any]] = {}
    for c in ctxs:
        if isinstance(c, dict) and c.get("coin"):
            ctx_by_coin[str(c["coin"])] = c

    results: List[SpotAssetContext] = []
    for pos, u in enumerate(universe):
        if not isinstance(u, dict):
            continue
        pair_name = str(u.get("name") or "").strip()
        spot_idx = int(_safe_float(u.get("index"), default=float(pos)))
        if not pair_name:
            pair_name = f"@{spot_idx}"
        raw_pair_tokens = u.get("tokens")
        pair_tokens: List[Any] = raw_pair_tokens if isinstance(raw_pair_tokens, list) else []
        if len(pair_tokens) >= 2:
            base_tok_obj = tokens_by_idx.get(int(pair_tokens[0]), {})
            quote_tok_obj = tokens_by_idx.get(int(pair_tokens[1]), {})
            base_name = str(base_tok_obj.get("name") or "").strip().upper()
            quote_name = str(quote_tok_obj.get("name") or "USDC").strip().upper()
            sz_dec = int(_safe_float(base_tok_obj.get("szDecimals"), default=0.0))
        elif "/" in pair_name:
            parts = pair_name.split("/", 1)
            base_name = parts[0].strip().upper()
            quote_name = parts[1].strip().upper()
            sz_dec = 0
        else:
            continue
        if not base_name:
            continue

        ctx = ctx_by_coin.get(pair_name)
        if ctx is None and pos < len(ctxs) and isinstance(ctxs[pos], dict):
            cand_coin = str(ctxs[pos].get("coin") or "").strip()
            if not cand_coin or cand_coin == pair_name:
                ctx = ctxs[pos]
        if ctx is None:
            ctx = {}

        results.append(
            SpotAssetContext(
                pair_name=pair_name,
                display_pair=f"{base_name}/{quote_name}",
                base_token=base_name,
                canonical_coin=resolve_unit_alias(base_name),
                quote_token=quote_name,
                spot_index=spot_idx,
                asset_id=10_000 + spot_idx,
                sz_decimals=sz_dec,
                mark_px=_safe_float(ctx.get("markPx")),
                mid_px=_opt_float(ctx.get("midPx")),
                prev_day_px=_safe_float(ctx.get("prevDayPx")),
                day_ntl_vlm=_safe_float(ctx.get("dayNtlVlm")),
                day_base_vlm=_safe_float(ctx.get("dayBaseVlm")),
                circulating_supply=_safe_float(ctx.get("circulatingSupply")),
                is_canonical=bool(u.get("isCanonical", False)),
            )
        )
    return results


def is_k_prefixed_perp(coin: str) -> bool:
    """Return True if `coin` is a Hyperliquid 1,000x `k`-prefixed perp (e.g. `kBONK`, `kPEPE`).

    Distinguishes 1,000x contracts (`kBONK`, `KBONK`, `kPEPE`, `kWIF`) from genuine
    K-prefixed 1x assets (`KAVA`, `KAS`, `KMNO`, `KSM`).
    """
    canon = canonical_coin_key(coin)
    return len(canon) >= 3 and canon[0] == "k" and canon[1:].isupper()


def perp_to_spot_multiplier(
    perp_coin: str,
    spot: Optional[Union[str, SpotAssetContext]] = None,
) -> float:
    """Return how many spot base-token units equal 1.0 perp contract unit.

    Hyperliquid `k`-prefixed perps (e.g. `kBONK` at $0.002065) quote 1,000 underlying
    tokens per perp unit, whereas matched spot tokens (`UBONK/USDC` at $2.06e-6 or
    `BONK/USDC`) quote 1 underlying token per spot unit. Multiply raw spot price by
    this factor to compare spot-vs-perp basis on identical units:
      `spot_px_per_perp_unit = spot.mark_px * perp_to_spot_multiplier(perp_coin, spot)`
    """
    if not is_k_prefixed_perp(perp_coin):
        return 1.0
    if spot is None:
        return 1000.0
    base_token = spot.base_token if isinstance(spot, SpotAssetContext) else str(spot)
    spot_up = str(base_token or "").strip().upper()
    if not spot_up:
        return 1000.0
    underlying_up = canonical_coin_key(perp_coin)[1:].upper()
    # Only return 1.0 if the spot base token ITSELF is already denominated in 1,000x units
    if spot_up in (f"K{underlying_up}", f"1000{underlying_up}"):
        return 1.0
    return 1000.0


def spot_px_for_perp(
    perp_coin: str,
    spot: SpotAssetContext,
    *,
    use_mid: bool = False,
) -> float:
    """Return the Hyperliquid spot price scaled to 1.0 unit of `perp_coin`.

    For `kBONK` matched against `UBONK/USDC`, returns `spot_px * 1000.0` so
    spot-vs-perp basis is computed in identical contract units.
    """
    if use_mid and spot.mid_px is not None and spot.mid_px > 0.0:
        raw_px = spot.mid_px
    elif spot.mark_px > 0.0:
        raw_px = spot.mark_px
    elif spot.mid_px is not None and spot.mid_px > 0.0:
        raw_px = spot.mid_px
    else:
        return 0.0
    return raw_px * perp_to_spot_multiplier(perp_coin, spot)


def match_spot_for_perp(
    coin: str,
    spot_contexts: Sequence[SpotAssetContext],
    *,
    quote: str = "USDC",
    perp_px: Optional[float] = None,
    max_basis_frac: float = MAX_PLAUSIBLE_SPOT_BASIS,
) -> Optional[SpotAssetContext]:
    """Find the best liquid Hyperliquid spot pair corresponding to perp `coin`.

    HyperCore spot tickers are permissionless, so a token named `TRUMP` or `PEPE` need not be the
    asset behind the perp. Pass `perp_px` to reject any pair whose unit-scaled price is further than
    `max_basis_frac` from the perp.
    """
    canon = canonical_coin_key(coin)
    target = canon.upper()
    alt_targets = {target}
    if is_k_prefixed_perp(canon):
        # Also match raw un-multiplied underlying spot (e.g. `BONK/USDC` for `kBONK`)
        alt_targets.add(canon[1:].upper())
    q_target = str(quote or "USDC").strip().upper()
    matches = [
        s
        for s in spot_contexts
        if s.quote_token.upper() == q_target
        and (s.canonical_coin.upper() in alt_targets or s.base_token.upper() in alt_targets)
        and (s.mark_px > 0.0 or (s.mid_px is not None and s.mid_px > 0.0))
    ]
    if perp_px is not None and perp_px > 0.0:
        matches = [
            s for s in matches if abs(spot_px_for_perp(coin, s) / perp_px - 1.0) <= float(max_basis_frac)
        ]
    if not matches:
        return None
    matches.sort(key=lambda s: (s.is_canonical, s.day_ntl_vlm), reverse=True)
    return matches[0]


def parse_predicted_fundings(payload: Any) -> Dict[str, Dict[str, PredictedFundingQuote]]:
    """Parse `predictedFundings` and normalize EVERY venue by its own `fundingIntervalHours`."""
    out: Dict[str, Dict[str, PredictedFundingQuote]] = {}
    if not isinstance(payload, list):
        return out
    for coin_entry in payload:
        if not isinstance(coin_entry, list) or len(coin_entry) < 2:
            continue
        coin = str(coin_entry[0] or "").strip()
        venues = coin_entry[1]
        if not coin or not isinstance(venues, list):
            continue
        venue_map: Dict[str, PredictedFundingQuote] = {}
        for v_entry in venues:
            if not isinstance(v_entry, list) or len(v_entry) < 2:
                continue
            venue_name = str(v_entry[0] or "").strip()
            v_data = v_entry[1]
            if not venue_name or not isinstance(v_data, dict):
                continue
            raw_rate = _opt_float(v_data.get("fundingRate"))
            if raw_rate is None:
                continue
            iv_hours = _safe_float(v_data.get("fundingIntervalHours"))
            if iv_hours <= 0.0:
                # Hyperliquid itself always settles hourly. A CEX rate without its interval cannot be
                # normalized (1h, 4h and 8h are all in use), so it is unavailable rather than guessed.
                if venue_name != "HlPerp":
                    continue
                iv_hours = 1.0
            hourly = normalize_funding_to_hourly(raw_rate, iv_hours)
            apr_s, apy_c = annualize_hourly_funding(hourly)
            venue_map[venue_name] = PredictedFundingQuote(
                coin=coin,
                venue=venue_name,
                funding_rate_raw=raw_rate,
                interval_hours=iv_hours,
                funding_rate_hourly=hourly,
                funding_rate_8h=hourly * 8.0,
                apr_simple=apr_s,
                apy_compounded=apy_c,
                next_funding_time_ms=int(_safe_float(v_data.get("nextFundingTime"), default=0.0)),
            )
        if venue_map:
            out[coin] = venue_map
    return out


def parse_l2_book(payload: Any, *, fallback_coin: str = "") -> L2BookSnapshot:
    """Parse `l2Book` response into sorted `(px, sz)` bids (desc) and asks (asc) plus order counts `n`."""
    if not isinstance(payload, dict):
        raise ValueError("Invalid l2Book payload: expected JSON object")
    coin = str(payload.get("coin") or fallback_coin)
    ts_ms = int(_safe_float(payload.get("time"), default=0.0))
    levels = payload.get("levels")
    raw_bids = levels[0] if isinstance(levels, list) and len(levels) >= 1 and isinstance(levels[0], list) else []
    raw_asks = levels[1] if isinstance(levels, list) and len(levels) >= 2 and isinstance(levels[1], list) else []

    def _parse_side(raw: List[Any], desc: bool) -> Tuple[Tuple[Tuple[float, float], ...], Tuple[int, ...]]:
        parsed: List[Tuple[float, float, int, bool]] = []
        any_n = False
        for item in raw:
            if not isinstance(item, dict):
                continue
            px = _safe_float(item.get("px"))
            sz = _safe_float(item.get("sz"))
            if px > 0.0 and sz > 0.0:
                has_n = item.get("n") is not None and item.get("n") != ""
                n_val = max(0, int(_safe_float(item.get("n"), default=0.0))) if has_n else 0
                if has_n and n_val > 0:
                    any_n = True
                parsed.append((px, sz, n_val, has_n))
        parsed.sort(key=lambda triple: triple[0], reverse=desc)
        pairs = tuple((px, sz) for px, sz, _, _ in parsed)
        counts = tuple(n_val for _, _, n_val, _ in parsed) if any_n else ()
        return pairs, counts

    bids, bid_counts = _parse_side(raw_bids, desc=True)
    asks, ask_counts = _parse_side(raw_asks, desc=False)
    return L2BookSnapshot(
        coin=coin,
        time_ms=ts_ms,
        bids=bids,
        asks=asks,
        bid_counts=bid_counts,
        ask_counts=ask_counts,
    )


def filter_liquid_universe(
    assets: Dict[str, PerpAssetContext],
    *,
    min_day_vlm_usd: float = 5_000_000.0,
    min_oi_usd: float = 1_000_000.0,
    limit: int = 150,
) -> List[PerpAssetContext]:
    """Select active liquid Hyperliquid perps sorted by 24h notional volume descending."""
    eligible = [
        a
        for a in assets.values()
        if not a.is_delisted
        and a.mark_px > 0.0
        and a.day_ntl_vlm >= min_day_vlm_usd
        and a.open_interest_usd >= min_oi_usd
    ]
    eligible.sort(key=lambda a: a.day_ntl_vlm, reverse=True)
    return eligible[: max(1, int(limit))]


def sync_oi_snapshots_from_ctxs(
    assets: Iterable[PerpAssetContext],
    *,
    ts_ms: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Persist native Hyperliquid OI snapshots from `metaAndAssetCtxs` into `crypto_market.db`."""
    stamp = int(ts_ms if ts_ms is not None else time.time() * 1000)
    rows: List[Dict[str, Any]] = []
    for a in assets:
        if a.is_delisted or a.mark_px <= 0.0:
            continue
        rows.append(
            {
                "venue": "hyperliquid",
                "coin": a.coin,
                "ts_ms": stamp,
                "oi_base": a.open_interest_base,
                "oi_usd": a.open_interest_usd,
                "mark_px": a.mark_px,
                "oracle_px": a.oracle_px,
                "funding_rate": a.funding_hourly,
                "day_ntl_vlm": a.day_ntl_vlm,
            }
        )
    return insert_oi_snapshots(rows, venue="hyperliquid", db_path=db_path)


def sync_predicted_fundings(
    quotes: Mapping[str, Mapping[str, PredictedFundingQuote]],
    *,
    ts_ms: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Persist one `predictedFundings` reading, each venue already normalized to an hourly rate.

    Hyperliquid does not archive its predictions, so a study of them needs this forward record.
    """
    stamp = int(ts_ms if ts_ms is not None else time.time() * 1000)
    return insert_predicted_fundings(
        (
            {
                "coin": q.coin, "venue": q.venue, "ts_ms": stamp, "rate_raw": q.funding_rate_raw,
                "interval_hours": q.interval_hours, "rate_hourly": q.funding_rate_hourly,
                "next_funding_ms": q.next_funding_time_ms or None,
            }
            for venues in quotes.values() for q in venues.values()
        ),
        db_path=db_path,
    )


def oldest_candle_ms(interval: str, now_ms: int) -> int:
    """Earliest candle Hyperliquid still serves: it keeps only the latest 5,000 bars of each interval."""
    bar = VALID_CANDLE_INTERVALS[interval]
    return int(now_ms) - int(now_ms) % bar - (HL_CANDLE_PAGE_LIMIT - 1) * bar


# ── Client Class ──────────────────────────────────────────────────────────

class HyperliquidClient:
    """Rate-limited, zero-key Hyperliquid Info API client with injectable transport."""

    def __init__(
        self,
        *,
        base_url: str = HL_INFO_URL,
        timeout: float = 15.0,
        max_retries: int = 2,
        rate_limiter: Optional[TokenBucketRateLimiter] = None,
        transport: Optional[Transport] = None,
    ) -> None:
        self.base_url = base_url
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.rate_limiter = rate_limiter if rate_limiter is not None else TokenBucketRateLimiter()
        self._session: Optional[requests.Session] = None
        self._session_lock = threading.Lock()
        self._transport = transport

    def _get_session(self) -> requests.Session:
        with self._session_lock:
            if self._session is None:
                sess = requests.Session()
                sess.headers.update(
                    {"Content-Type": "application/json", "User-Agent": _USER_AGENT}
                )
                self._session = sess
            return self._session

    def _default_transport(self, url: str, payload: Dict[str, Any], timeout: float) -> Any:
        sess = self._get_session()
        req_type = str(payload.get("type") or "")
        retry_weight = float(_ENDPOINT_WEIGHTS.get(req_type, 20))
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            if attempt > 0:
                # Re-acquire weight for retry attempts so retries never breach rate budget
                self.rate_limiter.acquire(retry_weight)
            try:
                resp = sess.post(url, json=payload, timeout=timeout)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = 0.5 * (2**attempt)
                    if resp.status_code == 429:
                        ra = _opt_float(resp.headers.get("Retry-After"))
                        if ra is not None and ra > 0.0:
                            delay = max(delay, min(10.0, ra))
                    time.sleep(delay)
                    continue
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
        if last_err is not None:
            raise last_err
        raise RuntimeError("Hyperliquid transport failed unexpectedly")

    def _post_info(self, payload: Dict[str, Any]) -> Any:
        req_type = str(payload.get("type") or "")
        weight = _ENDPOINT_WEIGHTS.get(req_type, 20)
        self.rate_limiter.acquire(weight)
        fn = self._transport if self._transport is not None else self._default_transport
        return fn(self.base_url, payload, self.timeout)

    def post_info_weighted(self, payload: Dict[str, Any], *, weight: float) -> Any:
        """An info request charged `weight` against the shared budget instead of this table's default.

        For bulk reads of an endpoint Hyperliquid charges less than the table assumes: the liquidation map reads
        `clearinghouseState` at weight 2 (measured 2026-12-08: 1,200 reads at about 1,090 weight a minute, no 429s).
        """
        self.rate_limiter.acquire(weight)
        fn = self._transport if self._transport is not None else self._default_transport
        return fn(self.base_url, payload, self.timeout)

    def get_meta_and_asset_ctxs(
        self,
        *,
        include_delisted: bool = False,
        record_oi_db_path: Optional[str] = None,
    ) -> Tuple[Dict[str, PerpAssetContext], Dict[int, MarginTable]]:
        raw = self._post_info({"type": "metaAndAssetCtxs"})
        assets, tables = parse_meta_and_asset_ctxs(raw, include_delisted=include_delisted)
        if record_oi_db_path is not None and assets:
            sync_oi_snapshots_from_ctxs(assets.values(), db_path=record_oi_db_path)
        return assets, tables

    def get_spot_meta_and_asset_ctxs(self) -> List[SpotAssetContext]:
        raw = self._post_info({"type": "spotMetaAndAssetCtxs"})
        return parse_spot_meta_and_asset_ctxs(raw)

    def get_predicted_fundings(self) -> Dict[str, Dict[str, PredictedFundingQuote]]:
        raw = self._post_info({"type": "predictedFundings"})
        return parse_predicted_fundings(raw)

    def get_funding_history(
        self,
        coin: str,
        start_ms: int,
        end_ms: Optional[int] = None,
        *,
        max_pages: int = 20,
    ) -> List[Dict[str, Any]]:
        """Fetch historical 1h Hyperliquid funding with 500-row pagination."""
        coin_norm = str(coin or "").strip()
        if not coin_norm:
            raise ValueError("coin is required")
        cur = int(start_ms)
        end_bound = int(end_ms) if end_ms is not None else None
        if end_bound is not None and cur > end_bound:
            return []

        dedup: Dict[int, Dict[str, Any]] = {}
        for _ in range(max(1, int(max_pages))):
            req: Dict[str, Any] = {
                "type": "fundingHistory",
                "coin": coin_norm,
                "startTime": cur,
            }
            if end_bound is not None:
                req["endTime"] = end_bound
            raw = self._post_info(req)
            if not isinstance(raw, list) or not raw:
                break
            # Hyperliquid charges +1 extra weight per 20 items returned
            extra_wt = math.ceil(len(raw) / 20.0)
            if extra_wt > 0:
                self.rate_limiter.charge_extra(float(extra_wt))

            max_ts = -1
            for item in raw:
                if not isinstance(item, dict):
                    continue
                ts = int(_safe_float(item.get("time"), default=-1.0))
                if ts < 0:
                    continue
                if end_bound is not None and ts > end_bound:
                    continue
                dedup[ts] = {
                    "venue": "hyperliquid",
                    "coin": str(item.get("coin") or coin_norm),
                    "time_ms": ts,
                    "funding_rate": _safe_float(item.get("fundingRate")),
                    "premium": _opt_float(item.get("premium")),
                    "interval_hours": 1.0,
                }
                if ts > max_ts:
                    max_ts = ts

            if len(raw) < HL_FUNDING_PAGE_LIMIT:
                break
            if max_ts < cur:
                # Defensive anti-loop guard if API stops advancing timestamps
                break
            cur = max_ts + 1
            if end_bound is not None and cur > end_bound:
                break

        return [dedup[k] for k in sorted(dedup.keys())]

    def get_candle_snapshot(
        self,
        coin: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        *,
        max_pages: int = 10,
    ) -> List[Dict[str, Any]]:
        """Fetch Hyperliquid OHLCV candles (`candleSnapshot`) with 5,000-bar pagination."""
        coin_norm = str(coin or "").strip()
        if not coin_norm:
            raise ValueError("coin is required")
        if interval not in VALID_CANDLE_INTERVALS:
            raise ValueError(
                f"Unsupported Hyperliquid interval {interval!r}; expected one of {sorted(VALID_CANDLE_INTERVALS)}"
            )
        cur = int(start_ms)
        end_bound = int(end_ms)
        if cur > end_bound:
            return []

        bar_ms = VALID_CANDLE_INTERVALS[interval]
        dedup: Dict[int, Dict[str, Any]] = {}

        for _ in range(max(1, int(max_pages))):
            page_end = min(end_bound, cur + (HL_CANDLE_PAGE_LIMIT - 1) * bar_ms)
            req = {
                "type": "candleSnapshot",
                "req": {
                    "coin": coin_norm,
                    "interval": interval,
                    "startTime": cur,
                    "endTime": page_end,
                },
            }
            raw = self._post_info(req)
            if not isinstance(raw, list) or not raw:
                if page_end >= end_bound:
                    break
                cur = page_end + 1
                continue

            # Hyperliquid charges +1 extra weight per 60 candles returned
            extra_wt = math.ceil(len(raw) / 60.0)
            if extra_wt > 0:
                self.rate_limiter.charge_extra(float(extra_wt))

            max_open = -1
            for item in raw:
                if not isinstance(item, dict):
                    continue
                open_ts = int(_safe_float(item.get("t"), default=-1.0))
                if open_ts < 0:
                    continue
                close_ts = int(_safe_float(item.get("T"), default=float(open_ts + bar_ms - 1)))
                dedup[open_ts] = {
                    "venue": "hyperliquid",
                    "coin": str(item.get("s") or coin_norm),
                    "interval": str(item.get("i") or interval),
                    "open_time_ms": open_ts,
                    "close_time_ms": close_ts,
                    "open": _safe_float(item.get("o")),
                    "high": _safe_float(item.get("h")),
                    "low": _safe_float(item.get("l")),
                    "close": _safe_float(item.get("c")),
                    "volume": _safe_float(item.get("v")),
                    "trades": int(_safe_float(item.get("n"), default=0.0)),
                }
                if open_ts > max_open:
                    max_open = open_ts

            if page_end >= end_bound:
                break
            next_cur = max(page_end + 1, max_open + bar_ms)
            if next_cur <= cur:
                break
            cur = next_cur

        return [dedup[k] for k in sorted(dedup.keys())]

    def get_l2_book(
        self,
        coin: str,
        *,
        n_sig_figs: Optional[int] = None,
        mantissa: Optional[int] = None,
    ) -> L2BookSnapshot:
        """Fetch top-20-per-side L2 order book snapshot (perp coin or spot `@index`)."""
        coin_norm = str(coin or "").strip()
        if not coin_norm:
            raise ValueError("coin is required")
        req: Dict[str, Any] = {"type": "l2Book", "coin": coin_norm}
        if n_sig_figs is not None:
            req["nSigFigs"] = int(n_sig_figs)
        if mantissa is not None:
            req["mantissa"] = int(mantissa)
        raw = self._post_info(req)
        return parse_l2_book(raw, fallback_coin=coin_norm)

    # ── Read-Only Public Wallet Endpoints ─────────────────────────────────

    def get_clearinghouse_state(self, user: str) -> Dict[str, Any]:
        """Read-only perp account equity, margin summary, and open positions for public `0x` address."""
        addr = validate_evm_address(user)
        raw = self._post_info({"type": "clearinghouseState", "user": addr})
        if not isinstance(raw, dict):
            return {"user": addr, "margin_summary": {}, "withdrawable_usd": 0.0, "positions": []}

        raw_ms = raw.get("marginSummary")
        ms: Dict[str, Any] = raw_ms if isinstance(raw_ms, dict) else {}
        raw_cross = raw.get("crossMarginSummary")
        cross_ms: Dict[str, Any] = raw_cross if isinstance(raw_cross, dict) else {}
        positions: List[Dict[str, Any]] = []
        for wrap in raw.get("assetPositions") or []:
            pos = wrap.get("position") if isinstance(wrap, dict) else None
            if not isinstance(pos, dict):
                continue
            szi = _safe_float(pos.get("szi"))
            if abs(szi) <= 1e-12:
                continue
            raw_lev = pos.get("leverage")
            lev_obj: Dict[str, Any] = raw_lev if isinstance(raw_lev, dict) else {}
            raw_cf = pos.get("cumFunding")
            cf_obj: Dict[str, Any] = raw_cf if isinstance(raw_cf, dict) else {}
            positions.append(
                {
                    "coin": str(pos.get("coin") or ""),
                    "szi": szi,
                    "side": "long" if szi > 0.0 else "short",
                    "entry_px": _safe_float(pos.get("entryPx")),
                    "position_value_usd": _safe_float(pos.get("positionValue")),
                    "unrealized_pnl_usd": _safe_float(pos.get("unrealizedPnl")),
                    "return_on_equity": _safe_float(pos.get("returnOnEquity")),
                    "liquidation_px": _opt_float(pos.get("liquidationPx")),
                    "margin_used_usd": _safe_float(pos.get("marginUsed")),
                    "leverage_type": str(lev_obj.get("type") or ""),
                    "leverage_value": _safe_float(lev_obj.get("value")),
                    "cum_funding_since_open_usd": _safe_float(cf_obj.get("sinceOpen")),
                    "cum_funding_all_time_usd": _safe_float(cf_obj.get("allTime")),
                }
            )

        return {
            "user": addr,
            "margin_summary": {
                "account_value_usd": _safe_float(ms.get("accountValue")),
                "total_ntl_pos_usd": _safe_float(ms.get("totalNtlPos")),
                "total_raw_usd": _safe_float(ms.get("totalRawUsd")),
                "total_margin_used_usd": _safe_float(ms.get("totalMarginUsed")),
            },
            "cross_account_value_usd": _safe_float(cross_ms.get("accountValue")),
            "cross_maintenance_margin_usd": _safe_float(raw.get("crossMaintenanceMarginUsed")),
            "withdrawable_usd": _safe_float(raw.get("withdrawable")),
            "positions": positions,
            "time_ms": int(_safe_float(raw.get("time"), default=0.0)),
        }

    def get_open_orders(self, user: str) -> List[Dict[str, Any]]:
        """Read-only open orders including stop/take-profit triggers for public `0x` address."""
        addr = validate_evm_address(user)
        raw = self._post_info({"type": "frontendOpenOrders", "user": addr})
        if not isinstance(raw, list):
            raise ValueError("Unexpected frontendOpenOrders payload")
        return [
            {
                "coin": str(o.get("coin") or ""),
                "side": str(o.get("side") or ""),          # "B" buy / "A" sell
                "size": _safe_float(o.get("sz")),
                "limit_px": _safe_float(o.get("limitPx")),
                "is_trigger": bool(o.get("isTrigger", False)),
                "trigger_px": _safe_float(o.get("triggerPx")),
                "reduce_only": bool(o.get("reduceOnly", False)),
                "is_position_tpsl": bool(o.get("isPositionTpsl", False)),
                "order_type": str(o.get("orderType") or ""),
            }
            for o in raw
            if isinstance(o, dict)
        ]

    def get_spot_clearinghouse_state(self, user: str) -> List[Dict[str, Any]]:
        """Read-only Hyperliquid spot token balances for public `0x` address."""
        addr = validate_evm_address(user)
        raw = self._post_info({"type": "spotClearinghouseState", "user": addr})
        if not isinstance(raw, dict):
            return []
        out: List[Dict[str, Any]] = []
        for item in raw.get("balances") or []:
            if not isinstance(item, dict):
                continue
            total = _safe_float(item.get("total"))
            hold = _safe_float(item.get("hold"))
            if total <= 0.0 and hold <= 0.0:
                continue
            coin = str(item.get("coin") or "").strip().upper()
            out.append(
                {
                    "coin": coin,
                    "canonical_coin": resolve_unit_alias(coin),
                    "token": int(_safe_float(item.get("token"), default=0.0)),
                    "total": total,
                    "hold": hold,
                    "available": max(0.0, total - hold),
                    "entry_ntl_usd": _opt_float(item.get("entryNtl")),
                }
            )
        return out

    def get_user_funding(
        self,
        user: str,
        start_ms: int,
        end_ms: Optional[int] = None,
        *,
        max_pages: int = 20,
    ) -> List[Dict[str, Any]]:
        """Read-only user funding ledger history for public `0x` address (500-row paginated)."""
        addr = validate_evm_address(user)
        cur = int(start_ms)
        end_bound = int(end_ms) if end_ms is not None else None
        if end_bound is not None and cur > end_bound:
            return []

        dedup: Dict[Tuple[int, str, str, float], Dict[str, Any]] = {}
        for _ in range(max(1, int(max_pages))):
            req: Dict[str, Any] = {
                "type": "userFunding",
                "user": addr,
                "startTime": cur,
            }
            if end_bound is not None:
                req["endTime"] = end_bound
            raw = self._post_info(req)
            if not isinstance(raw, list) or not raw:
                break

            # Hyperliquid charges +1 extra weight per 20 items returned on userFunding
            extra_wt = math.ceil(len(raw) / 20.0)
            if extra_wt > 0:
                self.rate_limiter.charge_extra(float(extra_wt))

            max_ts = -1
            for item in raw:
                if not isinstance(item, dict):
                    continue
                ts = int(_safe_float(item.get("time"), default=-1.0))
                if ts < 0:
                    continue
                if end_bound is not None and ts > end_bound:
                    continue
                raw_delta = item.get("delta")
                delta: Dict[str, Any] = raw_delta if isinstance(raw_delta, dict) else {}
                ev_hash = str(item.get("hash") or "")
                ev_coin = str(delta.get("coin") or "")
                ev_usdc = _safe_float(delta.get("usdc"))
                # Composite key preserves multiple positions settling at the exact same hour
                dedup[(ts, ev_coin, ev_hash, ev_usdc)] = {
                    "time_ms": ts,
                    "hash": ev_hash,
                    "coin": ev_coin,
                    "usdc": ev_usdc,
                    "szi": _safe_float(delta.get("szi")),
                    "funding_rate": _safe_float(delta.get("fundingRate")),
                }
                if ts > max_ts:
                    max_ts = ts

            if len(raw) < HL_FUNDING_PAGE_LIMIT:
                break
            if max_ts < cur:
                break
            cur = max_ts + 1
            if end_bound is not None and cur > end_bound:
                break

        events = list(dedup.values())
        events.sort(key=lambda e: (e["time_ms"], e["coin"]))
        return events
