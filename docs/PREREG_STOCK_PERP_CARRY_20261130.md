# Does carry on Hyperliquid stock perps beat Treasury bills after costs? — REGISTRATION

**Frozen 2026-11-30, before any historical funding or return was computed.** Paper only. Seen before freezing: market
names, dates, dollar volume, live spreads, and the standard deviation (no mean) of the perp-minus-stock gap, 7 to 22 bps
over 20 days. Also seen: one live funding snapshot ("most large ones pay about 5%, one 24%") and published averages (Talos:
about 11% in 2026, cooling since August). Those published averages are why the recent-weeks condition below exists.

## Trade

Buy the stock, short the same-dollar `xyz` perp, collect funding. Return is on 1.5x the stock's value: the stock in full
plus a 50% margin on the short, reset every week. All of that capital is charged the 3-month Treasury bill yield (FRED
DTB3, the last value dated before the decision). Dividends received are **not** credited.

## Data

- `xyz` 4h candles and hourly funding, **2025-12-22 on**. trade.xyz halved its funding formula on 2025-12-19, so earlier
  weeks are a different contract and are not used. Delisted markets are included. Funding stamps are rounded to the hour.
- Stocks: Alpaca SIP raw 1-minute bars, the last bar starting 15:55 to 15:59 UTC. Perp: close of the 4h bar ending 16:00 UTC.
- A market is usable on a date only if its ticker has a US price then and the two prices are within 5% (this removes name
  clashes such as GOLD and CL). Splits from Yahoo: no position is held over a week that contains one.

## Rule (fixed)

Decisions at 16:00 UTC on the first US trading day of each week, from 2026-01-05; the last week starts 2026-11-16.

- **Eligible:** usable, at least 160 of the last 168 hourly prints, and a median of at least $5M daily dollar volume over the 20
  complete UTC days before.
- **Open** if the mean of those prints is 10% a year or more. **Keep** while it is 6% or more. Why: 1.5x capital at about 4%
  costs 6%, and a round trip held a month or two adds 1% to 4%.
- At most 10 positions, each with a tenth of the capital. Holders keep their place; new ones enter by highest funding.
  An unused tenth earns the bill, so its excess is zero.
- Costs per side: perp fee 0.9 bps if the market is in growth mode today, else 9; perp slippage 5; stock 3. Today's flag is
  applied to the past, so the 2x stress also covers a different fee.
- Funding is credited on the perp's value at the last 4h close before the print, relative to the week's start.
- **Liquidation:** if any 4h high in the week reaches 1.40x the week's starting perp price, the whole margin (50%) is lost, funding
  stops at that bar, and the stock is sold at the next decision.
- If either price is missing at the next decision, the position closes on the last earlier trading day of the week with
  both prices. With none, the week is dropped and counted.

## Statistic and reading

Weekly excess return on the whole book. Newey-West t with 4 lags, one-sided.

**PASS** needs all of these. One run, no changes after.

1. t ≥ 1.645 and a positive mean.
2. A positive mean at 2x costs.
3. A positive mean over weeks starting 2026-08-03 or later, with at least 20 position-weeks in them.
4. A positive mean after removing the one symbol that added the most.

**INCONCLUSIVE** if there are fewer than 100 position-weeks or 5 symbols overall, or fewer than 20 position-weeks since 2026-08-03 with the
others passing. **FAIL** otherwise.

**Power.** About 46 weeks. The gap noise is small beside funding of 10% a year, so this design would see a real edge easily. It
cannot see rare losses: it is one year of one venue, and a venue failure or a trading halt does not appear in it.

## Effect on the desk (fixed now)

- PASS: a read-only weekly list, stock carry pairs that clear the same rule, or "none, hold cash". Paper only, labelled "one year, one venue".
- FAIL or INCONCLUSIVE: nothing is built.

**Estimator:** `src/crypto_desk/stock_carry_study.py` (`opt crypto validate-stock-carry`).
**Result:** `docs/RESULT_STOCK_PERP_CARRY_20261130.md`.

## Pre-run data note (2026-11-30, committed before the estimator ran)

Coverage, dates and name matching only. No funding rate, price change or average was computed.

- **One change:** `CL` is excluded by identity. The perp is crude oil and the US ticker is Colgate, and their prices happened to
  be within 5% on 7 decision dates. `GOLD` is excluded for the same reason (it never passed). No other market has a price clash.
- The other 36 markets have no gap in 4h bars or hourly prints. No delisted market passed the volume screen on any date.
- The first week has no 20 complete volume days behind it, so it has no position. Eligible markets rise from 2 to about 31.
- "Eligible" applies to keeping as well as opening: a holder that stops being usable, liquid or printed is closed.
- Splits in the sample: KORU 2026-07-15 and SNXX 2026-06-03 (before they were eligible), SNDK 2026-11-20 (that week is skipped).
- If a print is missing it is not credited. None is missing.
