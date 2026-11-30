"""Ring-fenced Option B Crypto & Leverage Desk profile (`data/crypto_profile.json`).

Strictly separated from Option A's TFSA profile (`data/tfsa_profile.json`).
Tracks dedicated crypto bankroll, risk budgets, volatility targeting, hard
liquidation safety buffer, fee tier, and READ-ONLY public wallet addresses
(Hyperliquid EVM `0x...` + Phantom Solana Base58 pubkey).

Security invariant: NEVER stores, accepts, or persists private keys, seed
phrases, mnemonics, or signing secrets.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from src.paths import repo_path

DEFAULT_CRYPTO_PROFILE_PATH = "data/crypto_profile.json"

VALID_ORDER_MODES: frozenset[str] = frozenset({"maker_alo", "taker"})
VALID_DEX_VENUES: frozenset[str] = frozenset(
    {"hyperliquid", "drift", "jupiter_perps", "gtrade", "ostium"}
)

_EVM_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
_EVM_PRIVKEY_RE = re.compile(r"^(?:0x)?[0-9a-fA-F]{64}$")
_BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_BASE58_MAP = {ch: idx for idx, ch in enumerate(_BASE58_ALPHABET)}
_FORBIDDEN_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "private_key",
        "privkey",
        "secret_key",
        "secret",
        "mnemonic",
        "seed",
        "seed_phrase",
        "recovery_phrase",
        "passphrase",
        "wallet_secret",
        "hl_private_key",
        "solana_private_key",
        "phantom_private_key",
    }
)


def _base58_decode(text: str) -> bytes:
    """Decode a Base58 string to raw bytes without third-party dependencies."""
    if not text:
        raise ValueError("Empty Base58 string")
    num = 0
    for ch in text:
        val = _BASE58_MAP.get(ch)
        if val is None:
            raise ValueError(f"Invalid Base58 character: {ch!r}")
        num = num * 58 + val
    # Convert integer to big-endian bytes
    if num == 0:
        raw = b""
    else:
        byte_len = (num.bit_length() + 7) // 8
        raw = num.to_bytes(byte_len, "big")
    # Preserve leading '1' characters as leading zero bytes
    leading_zeros = 0
    for ch in text:
        if ch == "1":
            leading_zeros += 1
        else:
            break
    return (b"\x00" * leading_zeros) + raw


_SOLANA_JSON_KEYPAIR_RE = re.compile(r"^\[\s*\d+(?:\s*,\s*\d+){31,}\s*\]$")


def _looks_like_solana_secret_base58(value: str) -> bool:
    """Detect a Base58-encoded 64-byte Solana secret keypair (typically 80-95 chars)."""
    if not (64 <= len(value) <= 100):
        return False
    try:
        decoded = _base58_decode(value)
    except ValueError:
        return False
    return len(decoded) == 64


def _looks_like_mnemonic(value: str) -> bool:
    words = [w for w in value.strip().split() if w]
    return len(words) >= 6


def _assert_no_secret_value(field_path: str, raw_v: Any) -> None:
    if isinstance(raw_v, dict):
        assert_no_secret_fields(raw_v, _prefix=field_path)
    elif isinstance(raw_v, (list, tuple)):
        if len(raw_v) >= 32 and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x <= 255 for x in raw_v):
            raise ValueError(
                f"Field {field_path!r} looks like a raw byte-array keypair; refusing to store."
            )
        for idx, item in enumerate(raw_v):
            _assert_no_secret_value(f"{field_path}[{idx}]", item)
    elif isinstance(raw_v, str):
        val = raw_v.strip()
        if _looks_like_mnemonic(val):
            raise ValueError(
                f"Field {field_path!r} looks like a seed phrase; refusing to store."
            )
        if _EVM_PRIVKEY_RE.match(val):
            raise ValueError(
                f"Field {field_path!r} looks like a 32-byte private key; refusing to store."
            )
        if _SOLANA_JSON_KEYPAIR_RE.match(val):
            raise ValueError(
                f"Field {field_path!r} looks like a JSON byte-array keypair; refusing to store."
            )
        if _looks_like_solana_secret_base58(val):
            raise ValueError(
                f"Field {field_path!r} looks like a 64-byte Solana secret keypair; refusing to store."
            )


def assert_no_secret_fields(data: Dict[str, Any], *, _prefix: str = "") -> None:
    """Recursively reject payloads containing private-key / mnemonic field names or values."""
    for raw_k, raw_v in data.items():
        key_str = str(raw_k)
        field_path = f"{_prefix}.{key_str}" if _prefix else key_str
        key_norm = key_str.strip().lower()
        if (
            key_norm in _FORBIDDEN_SECRET_KEYS
            or "private_key" in key_norm
            or "secret_key" in key_norm
            or "mnemonic" in key_norm
            or "seed_phrase" in key_norm
        ):
            raise ValueError(
                f"Forbidden secret field {field_path!r}: crypto profile is strictly read-only "
                "and never accepts private keys or seed phrases."
            )
        _assert_no_secret_value(field_path, raw_v)


def validate_evm_address(address: str) -> str:
    """Validate a public 20-byte EVM / Hyperliquid address (`0x` + 40 hex chars).

    Explicitly rejects 32-byte private keys, seed phrases, and malformed strings.
    """
    cleaned = str(address or "").strip()
    if not cleaned:
        raise ValueError("EVM address is empty")
    if _looks_like_mnemonic(cleaned):
        raise ValueError("Refusing mnemonic/seed phrase in EVM address field")
    if _EVM_PRIVKEY_RE.match(cleaned):
        raise ValueError(
            "Input is 64 hex chars (looks like a private key); provide only a 42-char public 0x address."
        )
    if not _EVM_ADDR_RE.match(cleaned):
        raise ValueError(
            f"Invalid EVM public address {cleaned!r}: expected 0x followed by 40 hex characters."
        )
    return cleaned


def validate_solana_address(address: str) -> str:
    """Validate a public 32-byte Solana Ed25519 address in Base58.

    Decodes the Base58 payload to enforce exact 32-byte public key length,
    explicitly rejecting 64-byte Solana secret keypairs and seed phrases.
    """
    cleaned = str(address or "").strip()
    if not cleaned:
        raise ValueError("Solana address is empty")
    if _looks_like_mnemonic(cleaned):
        raise ValueError("Refusing mnemonic/seed phrase in Solana address field")
    if cleaned.startswith("[") and cleaned.endswith("]"):
        raise ValueError("Refusing JSON byte-array keypair in Solana address field")
    if not (32 <= len(cleaned) <= 44):
        raise ValueError(
            f"Invalid Solana public address length ({len(cleaned)} chars); expected 32-44 Base58 chars."
        )
    decoded = _base58_decode(cleaned)
    if len(decoded) != 32:
        raise ValueError(
            f"Invalid Solana public key byte length ({len(decoded)} bytes); expected exactly 32 bytes."
        )
    return cleaned


def _optional_evm(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    return validate_evm_address(s)


def _optional_solana(raw: Any) -> Optional[str]:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    return validate_solana_address(s)


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(val, bool):
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if f != f or f in (float("inf"), float("-inf")):  # NaN / inf guard
        return default
    return max(lo, min(hi, f))


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(val, bool):
        return default
    try:
        i = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, i))


@dataclass
class CryptoProfile:
    """Dedicated high-risk crypto desk risk & venue settings (ring-fenced from Option A)."""

    bankroll_usd: float = 10_000.0
    risk_per_trade_pct: float = 2.0
    max_portfolio_heat_pct: float = 10.0
    daily_loss_limit_pct: float = 6.0
    target_annual_vol: float = 0.40
    max_leverage_cap: float = 10.0
    liq_safety_buffer: float = 3.0
    default_order_mode: str = "maker_alo"
    hl_fee_tier: int = 0
    hl_staking_discount_pct: float = 0.0
    default_staged_notional_usd: float = 10_000.0
    hl_wallet_address: Optional[str] = None
    solana_wallet_address: Optional[str] = None
    phantom_evm_address: Optional[str] = None
    preferred_dex_venue: str = "hyperliquid"
    min_24h_volume_usd: float = 5_000_000.0
    min_oi_usd: float = 1_000_000.0
    updated_at: Optional[str] = None

    def validate(self) -> "CryptoProfile":
        """Validate all public wallet addresses and risk invariants in place."""
        self.hl_wallet_address = _optional_evm(self.hl_wallet_address)
        self.phantom_evm_address = _optional_evm(self.phantom_evm_address)
        self.solana_wallet_address = _optional_solana(self.solana_wallet_address)

        self.bankroll_usd = _clamp_float(self.bankroll_usd, 10_000.0, 100.0, 100_000_000.0)
        self.risk_per_trade_pct = _clamp_float(self.risk_per_trade_pct, 2.0, 0.25, 5.0)
        self.max_portfolio_heat_pct = _clamp_float(self.max_portfolio_heat_pct, 10.0, 1.0, 25.0)
        if self.max_portfolio_heat_pct < self.risk_per_trade_pct:
            self.max_portfolio_heat_pct = self.risk_per_trade_pct
        self.daily_loss_limit_pct = _clamp_float(self.daily_loss_limit_pct, 6.0, 1.0, 20.0)
        self.target_annual_vol = _clamp_float(self.target_annual_vol, 0.40, 0.10, 1.50)
        self.max_leverage_cap = _clamp_float(self.max_leverage_cap, 10.0, 1.0, 50.0)
        self.liq_safety_buffer = _clamp_float(self.liq_safety_buffer, 3.0, 2.0, 10.0)
        self.hl_fee_tier = _clamp_int(self.hl_fee_tier, 0, 0, 6)
        self.hl_staking_discount_pct = _clamp_float(self.hl_staking_discount_pct, 0.0, 0.0, 40.0)
        self.default_staged_notional_usd = _clamp_float(
            self.default_staged_notional_usd, 10_000.0, 10.0, 10_000_000.0
        )
        self.min_24h_volume_usd = _clamp_float(
            self.min_24h_volume_usd, 5_000_000.0, 0.0, 10_000_000_000.0
        )
        self.min_oi_usd = _clamp_float(self.min_oi_usd, 1_000_000.0, 0.0, 10_000_000_000.0)

        mode = str(self.default_order_mode or "maker_alo").strip().lower()
        self.default_order_mode = mode if mode in VALID_ORDER_MODES else "maker_alo"
        venue = str(self.preferred_dex_venue or "hyperliquid").strip().lower()
        self.preferred_dex_venue = venue if venue in VALID_DEX_VENUES else "hyperliquid"
        return self

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_crypto_profile(path: str = DEFAULT_CRYPTO_PROFILE_PATH) -> CryptoProfile:
    """Load persisted Option B crypto profile.

    Never raises on missing or malformed disk files; falls back gracefully to
    safe defaults and drops invalid wallet addresses instead of crashing.
    """
    full = Path(repo_path(path))
    data: Dict[str, Any] = {}
    if full.is_file():
        try:
            raw = json.loads(full.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                data = raw
        except (OSError, ValueError):
            data = {}

    base = CryptoProfile()

    def _safe_addr(raw_val: Any, validator: Any) -> Optional[str]:
        if raw_val is None or not str(raw_val).strip():
            return None
        try:
            return str(validator(str(raw_val)))
        except ValueError:
            return None

    profile = CryptoProfile(
        bankroll_usd=_clamp_float(data.get("bankroll_usd"), base.bankroll_usd, 100.0, 100_000_000.0),
        risk_per_trade_pct=_clamp_float(
            data.get("risk_per_trade_pct"), base.risk_per_trade_pct, 0.25, 5.0
        ),
        max_portfolio_heat_pct=_clamp_float(
            data.get("max_portfolio_heat_pct"), base.max_portfolio_heat_pct, 1.0, 25.0
        ),
        daily_loss_limit_pct=_clamp_float(
            data.get("daily_loss_limit_pct"), base.daily_loss_limit_pct, 1.0, 20.0
        ),
        target_annual_vol=_clamp_float(
            data.get("target_annual_vol"), base.target_annual_vol, 0.10, 1.50
        ),
        max_leverage_cap=_clamp_float(
            data.get("max_leverage_cap"), base.max_leverage_cap, 1.0, 50.0
        ),
        liq_safety_buffer=_clamp_float(
            data.get("liq_safety_buffer"), base.liq_safety_buffer, 2.0, 10.0
        ),
        default_order_mode=str(data.get("default_order_mode") or base.default_order_mode),
        hl_fee_tier=_clamp_int(data.get("hl_fee_tier"), base.hl_fee_tier, 0, 6),
        hl_staking_discount_pct=_clamp_float(
            data.get("hl_staking_discount_pct"), base.hl_staking_discount_pct, 0.0, 40.0
        ),
        default_staged_notional_usd=_clamp_float(
            data.get("default_staged_notional_usd"),
            base.default_staged_notional_usd,
            10.0,
            10_000_000.0,
        ),
        hl_wallet_address=_safe_addr(data.get("hl_wallet_address"), validate_evm_address),
        solana_wallet_address=_safe_addr(data.get("solana_wallet_address"), validate_solana_address),
        phantom_evm_address=_safe_addr(data.get("phantom_evm_address"), validate_evm_address),
        preferred_dex_venue=str(data.get("preferred_dex_venue") or base.preferred_dex_venue),
        min_24h_volume_usd=_clamp_float(
            data.get("min_24h_volume_usd"), base.min_24h_volume_usd, 0.0, 10_000_000_000.0
        ),
        min_oi_usd=_clamp_float(
            data.get("min_oi_usd"), base.min_oi_usd, 0.0, 10_000_000_000.0
        ),
        updated_at=str(data["updated_at"]) if data.get("updated_at") else None,
    )
    return profile.validate()


def save_crypto_profile(
    profile: CryptoProfile,
    path: str = DEFAULT_CRYPTO_PROFILE_PATH,
) -> str:
    """Validate and atomically persist `profile` to `path` via temp file + `os.replace`."""
    profile.validate()
    payload = profile.to_dict()
    assert_no_secret_fields(payload)
    payload["updated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    profile.updated_at = payload["updated_at"]

    full = Path(repo_path(path))
    full.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{full.name}.", suffix=".tmp", dir=str(full.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, full)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return str(full)
