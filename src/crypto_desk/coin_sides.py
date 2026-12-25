"""Both sides for one coin, in the shape of `src/both_sides.py`, from the Levels payload. No network.

The only direction rule that passed anything is the weekly trend rule, for buying Bitcoin and ETH, on data from
before 2020. Everything else here is where money sits, what holding costs, and how far price usually moves.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from src.both_sides import DOWN, FACT, UP, assemble, choice, fin, reading, sign, tested

TREND_STUDY = {"BTC": "crypto-btc-trend", "ETH": "crypto-eth-trend"}
FUND = {"BTC": "IBIT", "ETH": "ETHA"}
CROWDED_APR, PAID_APR = 0.15, -0.05      # the same lines the evidence compass uses
FOLLOWS_BTC = 0.6
ONE_SIDED = 0.60                         # share of large positions on one side before it is called one-sided


def _money(x: float) -> str:
    a = abs(x)
    return f"${a / 1e9:.1f}B" if a >= 1e9 else f"${a / 1e6:.0f}M" if a >= 1e6 else f"${a / 1e3:.0f}K" if a >= 1e3 else f"${a:.0f}"


def _px(x: float) -> str:
    return f"${x:,.0f}" if x >= 1000 else f"${x:,.2f}" if x >= 1 else f"${x:.5g}"


def coin_sides(s: Mapping[str, Any], *, btc: Optional[Mapping[str, Any]] = None,
               ledger: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """`s` is the Levels payload; `btc` is {"corr", "ret28", "vs_sma100"} for Bitcoin, or None when not read."""
    coin, price = str(s.get("coin") or ""), fin(s.get("price")) or 0.0
    if ledger is None:
        from src.decision_hub.evidence import load_ledger

        ledger = load_ledger()

    def t(*ids: str, only: str = "") -> Dict[str, Any]:
        return tested(*ids, ledger=ledger, only=only)

    none = t()
    up: List[Dict[str, Any]] = []
    down: List[Dict[str, Any]] = []
    either: List[Dict[str, Any]] = []
    gaps: List[Dict[str, Any]] = []
    ind: List[Dict[str, Any]] = []
    atr = fin(s.get("atr_frac"))

    # ── Trend: the tested rule needs both readings up
    lean: Mapping[str, Any] = s.get("lean") or {}
    r28, sma = fin(lean.get("ret28")), fin(lean.get("vs_sma100"))
    study = TREND_STUDY.get(coin)
    both_up = r28 is not None and sma is not None and r28 > 0 and sma > 0

    def trend_test(value: float) -> Dict[str, Any]:
        if not study:
            return none
        return t(study) if both_up else t(study, only="Only buying passed" if value < 0 else "Needs both trend signs up")

    for val, rise, fall, why, name, good, bad in (
        (r28, "Up {} over 28 days", "Down {} over 28 days", "One half of the weekly trend rule." if study else "The recent direction.", "28-day move", "Rising", "Falling"),
        (sma, "{} above its 100-day average", "{} below its 100-day average",
         ("The other half of the rule. " if study else "The longer trend. ") + "It turns late: price has usually moved a long way before it crosses.",
         "100-day average", "Above its trend", "Below its trend"),
    ):
        if val is None:
            continue
        if abs(val) >= 0.01:
            (up if val > 0 else down).append(sign((rise if val > 0 else fall).format(f"{abs(val) * 100:.0f}%"), why, "price trend", trend_test(val)))
        ind.append(reading(name, f"{val * 100:+.1f}%", good if val > 0 else bad, UP if val > 0 else DOWN,
                           "The rule passed on data from before 2020, for buying only. Selling short on it lost money." if study
                           else f"Only Bitcoin and ETH have a trend rule that passed anything. For {coin} it is untested.", trend_test(val)))
    if r28 is None or sma is None:
        gaps.append({"what": "Trend", "why": "Fewer than 100 finished days of prices for this coin."})

    # ── The last few days, when they go against the longer trend
    bars = [b for b in ((s.get("chart") or {}).get("daily") or []) if isinstance(b, Mapping)]
    last5 = fin(bars[-6].get("c")) if len(bars) >= 6 else None
    if last5 and price > 0 and atr:
        m5 = price / last5 - 1.0
        against = r28 is not None and m5 * r28 < 0
        if abs(m5) >= atr:
            (up if m5 > 0 else down).append(sign(
                f"{'Up' if m5 > 0 else 'Down'} {abs(m5) * 100:.0f}% in the last 5 days" + (", against the longer trend" if against else ""),
                "Bounces inside a falling trend are common and often fail." if against and m5 > 0
                else "Dips inside a rising trend are normal." if against else "A short move that agrees with the trend. It is the same prices again, not new information.",
                "last few days", none))
        ind.append(reading("5-day move", f"{m5 * 100:+.1f}%", "More than a normal day's range" if abs(m5) >= atr else "Within a normal day's range", "",
                           "Chasing short moves lost money before costs in the tests here.", t("crypto-playbooks")))

    # ── Bitcoin leads most coins
    if coin != "BTC":
        corr = fin((btc or {}).get("corr"))
        b28, bsma = fin((btc or {}).get("ret28")), fin((btc or {}).get("vs_sma100"))
        if corr is None or b28 is None or bsma is None:
            gaps.append({"what": "How closely it follows Bitcoin", "why": "Not enough shared price history. Most coins do, so look at Bitcoin first."})
        else:
            side = UP if b28 > 0 and bsma > 0 else DOWN if b28 < 0 and bsma < 0 else ""
            state = "rising" if side == UP else "falling" if side == DOWN else "without a clear trend"
            if corr >= FOLLOWS_BTC and side:
                (up if side == UP else down).append(sign(f"Bitcoin is {state}, and {coin} moves with it",
                                                         f"Their daily moves matched {corr:.2f} out of 1 lately. Buying {coin} is largely a bet on Bitcoin.", "bitcoin", none))
            elif corr >= FOLLOWS_BTC:
                either.append(sign(f"{coin} moves with Bitcoin", f"Their daily moves matched {corr:.2f} out of 1 lately, and Bitcoin has no clear trend now.", "bitcoin", FACT))
            ind.append(reading("Moves with Bitcoin", f"{corr:.2f} of 1", "Closely" if corr >= FOLLOWS_BTC else "Loosely", side if corr >= FOLLOWS_BTC else "",
                               "In a sharp fall nearly every coin follows Bitcoin, also those that looked independent before.", none))

    # ── Cost of holding, and crowding
    flow: Mapping[str, Any] = s.get("micro_flow") or {}
    apr = fin(flow.get("funding_apr"))
    if apr is not None:
        week = apr * 7.0 / 365.0
        payer = "Buyers pay sellers" if apr > 0 else "Sellers pay buyers"
        if apr >= CROWDED_APR:
            down.append(sign(f"Buyers pay {apr * 100:.0f}% a year to hold", "A high price for holding means the buying side is crowded. Crowded sides get shaken out.",
                             "funding", t("crypto-crowding-odds-forward")))
        elif apr <= PAID_APR:
            up.append(sign(f"Sellers pay {-apr * 100:.0f}% a year to hold", "The selling side is crowded, and you are paid to hold a long.", "funding", t("crypto-crowding-odds-forward")))
        elif abs(week) >= 0.0005:
            either.append(sign(f"Holding with leverage costs {'buyers' if apr > 0 else 'sellers'} about {abs(week) * 100:.2f}% a week",
                               f"{payer} while a perpetual future is open. It is charged on the full position, not on the money you put in. Owning the coin itself costs nothing to hold.",
                               "funding", FACT))
        ind.append(reading("Funding, the cost of holding a perpetual", f"{apr * 100:+.0f}% a year", payer, DOWN if apr >= CROWDED_APR else UP if apr <= PAID_APR else "",
                           "It can stay high for weeks in a strong rise. Trading on it alone failed here.", t("crypto-playbooks")))
    else:
        gaps.append({"what": "Cost of holding", "why": "Funding could not be read for this coin."})
    for f in [x for x in (flow.get("flags") or []) if isinstance(x, Mapping)][:3]:
        crowd = str(f.get("code") or "")
        said = {"CROWDED_LONG_TRAP": "Buyers are piling in with borrowed money while price stands still",
                "CROWDED_SHORT_TRAP": "Sellers are piling in with borrowed money while price stands still",
                "LONG_INTO_SHELF": "Buyers with borrowed money are pushing into a large sell order",
                "SHORT_INTO_SHELF": "Sellers with borrowed money are pushing into a large buy order"}.get(crowd)
        if said:
            (down if "LONG" in crowd else up).append(sign(said, "If they give up, they push price the other way.", "crowding", t("crypto-crowding-odds-forward")))

    # ── Who holds it
    pos: Mapping[str, Any] = s.get("positioning") or {}
    whale: Mapping[str, Any] = (pos.get("cohorts") or {}).get("whale") or {}
    share = fin(whale.get("long_share"))
    if share is not None and (fin(whale.get("gross_usd")) or 0.0) > 0:
        heavy = max(share, 1.0 - share)
        side = "" if heavy < ONE_SIDED else UP if share > 0.5 else DOWN
        if side:
            (up if side == UP else down).append(sign(f"{heavy * 100:.0f}% of the money in the largest accounts is betting on a {'rise' if side == UP else 'fall'}",
                                                     "Only accounts on Hyperliquid. A large short can be a hedge for coins held somewhere else.", "large accounts", none))
        ind.append(reading("Largest accounts on Hyperliquid", f"{share * 100:.0f}% long", "Split" if not side else "Leaning long" if side == UP else "Leaning short", side,
                           "You see one exchange, not the whole market, and never why they hold it.", none))

    # ── What can hurt either way
    liq: Mapping[str, Any] = s.get("liq") or {}
    near: Mapping[str, Any] = (liq.get("map") or {}).get("within_usd") or {}
    lo, sh = fin(near.get("long")), fin(near.get("short"))
    if lo is not None and sh is not None and atr:
        reach = atr * 6.0 * 100.0
        either.append(sign(f"{_money(lo)} of buyers get closed by force below, {_money(sh)} of sellers above",
                           f"That is within {reach:.0f}% of the price. Forced closing speeds a move up once it starts. It does not start one, and does not say which side goes first.",
                           "forced closing", t("crypto-liq-map-forward")))
    else:
        reading_now = liq.get("status") == "reading"
        gaps.append({"what": "Where others get closed by force",
                     "why": "Accounts are still being read. This fills in within a few minutes." if reading_now else "Not read on this screen. The Levels screen shows it."})
    if atr:
        either.append(sign(f"A normal day covers {atr * 100:.1f}% from low to high", f"A stop closer than that gets hit by noise. At 10x borrowing, a normal day against you costs {min(atr * 1000, 100):.0f}% of the money you put in.",
                           "size of moves", FACT))
        ind.append(reading("Normal day, low to high", f"{atr * 100:.1f}%", f"About {_px(price * atr)}", "", "Looks backwards. It is lowest just before things change.", none))
    intra: Mapping[str, Any] = s.get("intraday_odds") or {}
    calm = fin(intra.get("vol_regime_ratio"))
    if calm is not None and calm <= 0.8:
        either.append(sign("Quieter than the rest of this month", f"Hourly moves are {calm:.2f} times their usual size for the month. Stops and sizes set for a calm day are too tight when it wakes up.", "size of moves", FACT))
    elif calm is not None and calm >= 1.3:
        either.append(sign("Wilder than the rest of this month", f"Hourly moves are {calm:.2f} times their usual size for the month. Give a stop more room and make the position smaller.", "size of moves", FACT))
    if intra.get("is_weekend_now"):
        either.append(sign("It is the weekend", "Fewer people trade, so orders fill worse and single trades move the price more.", "size of moves", FACT))

    lines = [x for x in [*(s.get("intraday_levels") or []), *(s.get("levels") or [])] if isinstance(x, Mapping) and fin(x.get("price"))]
    above = min((x for x in lines if x["price"] > price), key=lambda x: x["price"], default=None)
    below = max((x for x in lines if x["price"] < price), key=lambda x: x["price"], default=None)
    if above and below and price > 0:
        drawn = [x for x in (below, above) if str(x.get("finding") or "") == "DRAW"]
        same = "Both are the kind of price" if len(drawn) == 2 else f"{_px(drawn[0]['price'])} is the kind of price" if drawn else ""
        tail = (f"{same} that gets visited a little more often than others. That does not make it turn there." if same
                else "Prices like these were reached no more often than any others when tested here.")
        either.append(sign(f"Between {_px(below['price'])} ({below.get('label')}) and {_px(above['price'])} ({above.get('label')})",
                           f"{(1 - below['price'] / price) * 100:.1f}% down and {(above['price'] / price - 1) * 100:.1f}% up. {tail}", "levels",
                           t("crypto-intraday-levels") if drawn else {"label": "Tested, no effect", "tone": "bad", "studies": ["crypto-levels"]}))
    gex: Mapping[str, Any] = s.get("gex") or {}
    if gex.get("regime") in ("pinning", "accelerating"):
        pin = gex["regime"] == "pinning"
        ind.append(reading("Option dealers' hedging (Deribit)", "Damping" if pin else "Amplifying", "May slow moves down" if pin else "May speed moves up", "",
                           "Rests on a guess about which side dealers are on. It is not tested.", none))
    elif coin not in ("BTC", "ETH"):
        gaps.append({"what": "Option prices", "why": f"There is no option market for {coin} this desk reads, so there is no outside view of how far it could move."})
    gaps.append({"what": "News, hacks, and new coins being released", "why": f"This desk reads prices and positions only. Search for {coin} news before you buy."})

    return assemble(subject=coin, desk="crypto", up=up, down=down, either=either, gaps=gaps, indicators=ind,
                    choices=_coin_choices(coin, both_up=both_up, t=t, none=none), more=f"/crypto#tab=coin&coin={coin}")


def _coin_choices(coin: str, *, both_up: bool, t: Any, none: Mapping[str, Any]) -> List[Dict[str, Any]]:
    study = TREND_STUDY.get(coin)

    def link(direction: str, vehicle: str) -> str:
        return f"/decide#tab=evaluate&symbol={coin}&asset=crypto&dir={direction}&days=7&vehicle={vehicle}"

    rules = t("crypto-ideas")
    if rules["tone"] == "bad":
        rules["label"] = "Rules tested so far failed"
    rule_on = "The rule is on now. " if study and both_up else ""
    rule_off = "The rule is off now: it needs the 28-day move and the 100-day average both up. " if study and not both_up else ""
    out = [
        choice("Wait", "The signs disagree, or nothing here has passed a test.", "Costs nothing. Crypto trades every day, so there is always another entry.", "You can miss a move.", none),
        choice(f"Buy {coin} itself, without borrowing", "You think it rises over weeks and can sit through a deep fall.", f"{rule_on}You cannot be closed by force, and holding is free.",
               rule_off + "Falls of half or more have happened many times.", (t(study) if both_up else t(study, only="Rule is off now")) if study else none, link=link("bull", "spot_1x")),
    ]
    if coin in FUND:
        out.append(choice(f"Buy the US fund {FUND[coin]}", "You want it in a TFSA or a normal brokerage account.", "Allowed in a TFSA, with no wallet and no forced closing.",
                          "Closed at night and at weekends, when the coin keeps moving. It can open far from where it closed.", t("crypto-trend-etf-paper-forward")))
    out += [
        choice("Buy with a perpetual future", "You want a tight, planned loss and a short hold.", "Small amount of money down, open all day and night.",
               "Costs a fee each way plus funding, and you can be closed by force before you are proven right.",
               t(study) if study and both_up else rules, link=link("bull", "hl_perp")),
        choice("Bet on a fall with a perpetual future", "You expect a drop soon and have a clear price where you are wrong.", "The simplest way to gain from a fall.",
               "Selling short on the trend lost money in the tests here, and sharp rebounds are common.", rules, link=link("bear", "hl_perp")),
    ]
    if coin in ("BTC", "ETH"):
        out.append(choice("Buy an option (Deribit)", "You expect a big move and want a loss that cannot grow.", "The most you can lose is what you paid, and no stop can be hunted.",
                          "It loses value every day, and prices for buying and selling are far apart.", none, link=link("bull", "deribit_option")))
    out.append(choice("Collect funding (own the coin, sell the future)", "You do not care about direction and funding is high.", "Paid for holding, with little exposure to price.",
                      "It paid only when every order filled at the better price. The registered test failed.", t("crypto-playbooks")))
    return out


__all__ = ["coin_sides"]
