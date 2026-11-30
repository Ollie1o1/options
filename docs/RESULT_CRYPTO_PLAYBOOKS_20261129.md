# Do the four Option B crypto playbooks earn after costs? — RESULT

**Three of four are DEAD. Funding carry is SPECULATIVE: positive only if every order fills passively.**

Registered in `docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md`. Estimator `src/crypto_desk/study.py` at commit `4406d70`, run
once on 2026-11-30 (15:21 UTC). No parameter was changed before or after reading.

| Playbook | Tier | Blocks positive | Trades | Sharpe | t (maker) | Maker bps | Taker bps | 2x-cost maker bps | Drawdown |
|---|---|---|---|---|---|---|---|---|---|
| `xsect_momentum` | DEAD | 16/34 | 662 | -0.04 | -0.06 | -48 | -94 | -54 | 52% |
| `funding_carry` | SPECULATIVE | 22/34 | 179 | +3.12 | +4.25 | +20 | -30 | -34 | 0.8% |
| `oi_washout_reversal` | DEAD | 8/31 | 61 | -0.10 | -0.13 | -16 | -58 | -30 | 14% |
| `neg_funding_squeeze` | DEAD | 12/34 | 74 | -0.12 | -0.17 | -38 | -91 | -47 | 34% |

Bps are per trade. Drawdown is on the maker path. 680 out-of-sample days (620 for the washout, because Hyperliquid serves
4h candles only from August 2024).

## Reading

- **The directional playbooks have no measured edge.** Mean gross return per trade, before any cost, was -42 bps
  (momentum), -3 bps (washout) and -28 bps (squeeze). No cost saving rescues a negative gross return.
- **This does not show that the opposite trades would win.** The clustered standard errors of the price edge are 77, 103
  and 211 bps, so none of these means is distinguishable from zero. Inverting a rule after reading it is also a new
  question, and this grid is spent.
- **Carry is the only positive result, and it fails its own bar.** The gross edge is real in this sample (62 bps funding,
  12 bps basis, se 1.4 on the basis) but the round trip costs about 54 bps filled passively and about 104 bps crossed.
  Crossing turns +20 into -30 bps, and 2/34 blocks are positive on that path. The maker path assumes every passive order on
  both legs fills, and unfilled orders are more likely when the basis is moving against you.
- Four playbooks were read together. Carry cannot be a chance LEAD because it did not reach LEAD.
- The registered power statement still holds: an annual Sharpe below about 1.8 is not detectable with 680 days. For the
  DEAD playbooks the negative gross mean decides the tier, not a lack of power.

## Effect on the desk

Momentum, washout and squeeze are gated `STRATEGY_DEAD`. Carry stays visible as Speculative, paper only. The forward
shadow sample continues under its own registration and stays locked until 2027-06-01.

## Caveats

- The two OI playbooks exclude 14 eligible coins without usable Bybit open interest, most because Bybit closed the
  contract, so they keep some survivorship. The universe itself includes delisted coins.
- Hyperliquid spot pairs are today's list, so carry costs for coins whose pair appeared or vanished are approximate.
- Data corrections made before the run are listed in the registration's pre-run note.
- `window_returns` (per-block maker returns) is stored with the scoreboard for reference and was not used to choose anything.
