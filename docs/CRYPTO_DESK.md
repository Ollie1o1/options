# Option B: the crypto and leverage desk

A separate desk for Hyperliquid perps, funding carry and Deribit options. It shares no data, sizing or paper book with
the TFSA desk. It cannot place, change or cancel an order: it reads public data, tracks a paper book, and can watch a
wallet by its public address.

## Open it

| Where | How |
|---|---|
| Web | `opt web`, then http://127.0.0.1:8000/crypto (or **[B] CRYPTO** in the TFSA top bar, or Shift+B) |
| Terminal app | `opt crypto tui` or `opt desk --crypto` |
| Command line | `opt crypto` (see `docs/COMMANDS.md`) |
| Alerts | `opt notify --crypto` (`--dry-run` to preview) |

The first scan downloads price history and takes about a minute. Later scans take seconds.

## The liquidation rail

Every signal, ticket and position is drawn on one price line, to scale. **Crimson** is past liquidation, **amber** is
the distance between entry and stop, and the dot is the current price. The desk refuses any ticket whose liquidation
is less than three stop-distances away.

## Setup

1. **Lab → Settings** (or `opt crypto profile`): bankroll, risk per trade, heat budget, daily loss limit, leverage cap,
   fee tier, and the liquidity floor that defines which coins are scanned.
2. To watch a live account, paste its **public** 0x address. Private keys and seed phrases are refused by the profile,
   the API and the command line.
3. Optional keys in `.env`: `COINALYZE_API_KEY` (liquidations, aggregated open interest), `HELIUS_API_KEY` (Solana
   balances), `COINGECKO_API_KEY`. Everything else is free and needs no key.

## The four playbooks

| Playbook | Idea | Exit |
|---|---|---|
| Momentum | strongest and weakest coins per unit of volatility | 5 days or a 2.5 ATR stop |
| Funding carry | long spot, short the same amount of perp, collect funding | funding fades, or 21 days |
| Washout reversal | buy after open interest collapses and a closed 4h bar reclaims the break | 2R target, wick stop, or 2 days |
| Short squeeze | strong coins while crowded shorts pay to stay short | 2.2R target, 2 ATR stop, or 4 days |

Each carries a tier from its registered walk-forward test. **Dead** playbooks are blocked. **Speculative** means the
test could not separate the result from noise. **Lead** earns forward tracking. Nothing reaches **validated** from
history alone. Expected value uses the test's mean edge shrunk by its standard error, which is zero when the error is
larger than the edge.

## Gates

*Hard* gates protect the account and cannot be overridden, even on paper: liquidation too close, daily loss limit,
heat budget, exposure above 3x equity, a coin already held, or size below the venue minimum. *Soft* gates (no positive
expected value, dead playbook, macro block, thin book, stale signal) can be overridden on paper with a written reason
that is stored with the trade.

If the macro calendar cannot be read, size is halved. Missing data is never read as an all-clear.

## Paper rules

- A resting order fills only when price trades **through** it. Orders that never fill expire after four hours and are
  counted, so the fill rate is honest.
- A stop beats a target inside one bar. Gaps fill at the worse price. Stops pay taker fees and the slippage measured
  when the ticket was staged.
- Hourly funding is charged or credited print by print.
- A position with no price data waits; it is never expired, filled or closed on a guess.

## Forward sample

Every signal the scanners emit is logged by rule in a separate shadow book. Its results stay unread until
**2027-06-01** (`docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md`); until then only counts are shown. Signals are only logged
when a scan runs, so install the recorder for an even sample:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1              # record every 30 minutes
powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1 -WithAlerts  # also send alerts
powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1 -Uninstall
```

## Files

| Path | Contents |
|---|---|
| `data/crypto_profile.json` | settings and public addresses |
| `data/crypto_market.db` | candles, funding, open interest, walk-forward scoreboard |
| `data/crypto_paper.db` | desk and shadow paper books |
| `data/crypto_notify_state.json` | alert cooldowns |
| `src/crypto_desk/` | the engine (`live.py`), pricing, scanners, staging, paper book, wallet, web, TUI |

## Security

The web cockpit answers only to this machine's own address. Writes need a header another website cannot send, the page
loads nothing external, and it cannot be framed.
