"""Both sides of one idea (`src/both_sides.py`): signs land on the right side, test status comes from the ledger,
missing data is said, and nothing here reads real prices. All figures are made up."""
from __future__ import annotations

import json
import re
import shutil
import subprocess

import pytest

from src import both_sides as bs
from src.both_sides_ui import SIDES_CSS, SIDES_JS


def _ledger(**status):
    return {"studies": [{"id": k.replace("_", "-"), "status": v} for k, v in status.items()]}


LEDGER = _ledger(equity_pullbacks="LEAD", pead_and_revisions="LOCKED", vol_managed_outlook="VALIDATED", covered_call_tfsa_dolt="CLOSED",
                 options_dte_o1="LEAD", pullback_peers="NULL", sector_relative_forward="LOCKED")


def _card(**dossier):
    d = {"ticker": "ABC", "spot": 100.0, "dist_sma200_pct": 12.0, "dist_sma50_pct": 3.0, "mom_12_1_pct": 25.0, "chg_21d_pct": 0.4,
         "rsi_2": 50.0, "rsi_14": 55.0, "rv_20_ann": 32.0, "atm_iv": 30.0, "iv_vs_rv_ratio": 0.94, "implied_move_1s_pct": 8.6,
         "rnd_prob_up_5pct": 0.27, "rnd_prob_dn_5pct": 0.26, "chain_source": "chain_archive", "skew_25d_vp": 2.0, "sector_etf": "XYZ",
         "sector_posture": "NEUTRAL", "rev_breadth_30d": 0.0, "supports": [{"label": "20d low / 60d low", "pct": -0.08}],
         "resistances": [{"label": "50d MA", "pct": 0.04}], "next_macro_event": "none", "closes_60d": []}
    d.update(dossier)
    return {"ticker": "ABC", "dossier": d, "sector": {"etf": "XYZ", "posture": d["sector_posture"], "rs_63d_pct": 1.0},
            "lens_hits": [], "lens_sides": [], "peers": {"standing": {}}, "portfolio_fit": None}


def _sides(card=None, **kw):
    return bs.stock_sides(card or _card(), ledger=LEDGER, **kw)


def _texts(rows):
    return [r["text"] for r in rows]


def test_a_rising_stock_and_a_falling_stock_land_on_opposite_sides():
    up = _sides()
    down = _sides(_card(dist_sma200_pct=-12.0, mom_12_1_pct=-25.0, chg_21d_pct=-15.0))
    assert _texts(up["up"])[:2] == ["12% above its 200-day average", "Up 25% over the past year, leaving out the last month"] and not up["down"]
    assert _texts(down["down"]) == ["12% below its 200-day average", "Down 25% over the past year, leaving out the last month", "Down 15% over the last month"]
    assert not down["up"]


def test_a_month_inside_the_usual_noise_is_not_a_sign():
    # 32% a year is about 9% a month; a third of that is the floor.
    assert not any("last month" in t and "year" not in t for t in _texts(_sides(_card(chg_21d_pct=-2.9))["down"]))
    assert "Down 4% over the last month" in _texts(_sides(_card(chg_21d_pct=-4.0))["down"])


def test_the_headline_counts_kinds_of_information_not_only_signs():
    s = _sides(_card(chg_21d_pct=9.0, rev_breadth_30d=-0.5))
    assert s["headline"] == "3 signs point up (all from 1 kind of information), 1 sign points down."
    assert "not odds" in s["note"]
    assert s["proof"] == "None of them has passed a test here, so none is a reason to trade by itself."


def test_nothing_measured_says_so():
    blank = {"ticker": "ABC", "dossier": {"ticker": "ABC"}}
    s = _sides(blank)
    assert s["headline"] == "Nothing measured here points either way for ABC." and not s["up"] and not s["down"]
    assert {"Long trend", "Option prices", "Profit estimate changes"} <= {g["what"] for g in s["gaps"]}


@pytest.mark.parametrize("status,label,tone", [("VALIDATED", "Passed its test", "good"), ("LEAD", "Passed part of its test", "part"),
                                              ("LOCKED", "Test still running", "none"), ("NULL", "Tested, no effect", "bad"),
                                              ("CLOSED", "Failed its test", "bad"), ("RECORDED", "Not tested here", "none")])
def test_the_test_label_follows_the_ledger(status, label, tone):
    got = bs.tested("a-study", ledger=_ledger(a_study=status))
    assert (got["label"], got["tone"]) == (label, tone)


def test_the_weakest_study_decides_and_an_unknown_one_counts_as_untested():
    led = _ledger(good="VALIDATED", bad="CLOSED")
    assert bs.tested("good", "bad", ledger=led)["label"] == "Failed its test"
    assert bs.tested("good", "missing", ledger=led)["label"] == "Not tested here"
    assert bs.tested("good", ledger=led, only="Passed for the fund only") == {"label": "Passed for the fund only", "tone": "none", "studies": ["good"]}
    assert bs.tested("bad", ledger=led, only="Passed for the fund only")["label"] == "Failed its test"


def test_a_sector_pass_is_not_a_pass_for_the_stock():
    card = _card(sector_posture="FAVOR")
    s = _sides(card)
    sector = next(x for x in s["up"] if x["kind"] == "sector")
    assert sector["test"]["label"] == "Passed for the fund only" and "None of them has passed" in s["proof"]
    fund = _card(sector_posture="FAVOR", sector_etf="ABC")
    fund["sector"]["etf"] = "ABC"
    assert "1 sign has passed at least part of a test here, pointing up." == _sides(fund)["proof"]


def test_a_list_built_on_a_sign_already_shown_is_not_counted_again():
    from src.topdown.lenses import LENSES

    title = {x.id: x.title for x in LENSES}
    card = _card(rev_breadth_30d=0.6)
    card["lens_hits"], card["lens_sides"] = [[title["revisions"], "TESTING"], [title["insiders"], "WATCHLIST"], [title["leaders"], "CONTEXT"]], ["bull"] * 3
    texts = _texts(_sides(card)["up"])
    assert sum("estimate" in t.lower() for t in texts) == 1 and f"On the “{title['insiders']}” list" in texts
    assert not any(title["leaders"] in t for t in texts)


def test_estimate_changes_are_stated_as_the_share_that_were_raises_or_cuts():
    assert "89% of analysts' estimate changes this month were raises" in _texts(_sides(_card(rev_breadth_30d=0.783))["up"])
    assert "75% of analysts' estimate changes this month were cuts" in _texts(_sides(_card(rev_breadth_30d=-0.5))["down"])


def test_analyst_notes_go_to_their_side_and_say_they_had_no_effect():
    acts = [{"date": "2026-01-05", "action": "down", "current_pt": 80.0, "prior_pt": 100.0}, {"date": "2026-01-07", "action": "up", "current_pt": 120.0, "prior_pt": 0.0}]
    s = _sides(_card(analyst_actions=acts))
    assert "1 downgrade and 1 price target cut in the latest analyst notes (last 2026-01-07)" in _texts(s["down"])
    up = next(x for x in s["up"] if "analyst notes" in x["text"])
    assert up["text"].startswith("1 upgrade in") and up["test"]["label"] == "Tested, no effect"


def _path(days, daily, jump_at=None, jump=0.0):
    out = [100.0]
    for i in range(1, days):
        out.append(out[-1] * (1.0 + (jump if i == jump_at else daily if i % 2 else -daily)))
    return out


def test_one_big_day_is_named_when_options_only_look_cheap():
    closes = _path(61, 0.01, jump_at=50, jump=-0.18)
    s = _sides(_card(closes_60d=closes, rv_20_ann=66.0, atm_iv=30.0, iv_vs_rv_ratio=0.45))
    row = next(x for x in s["either"] if x["kind"] == "option prices")
    assert row["text"] == "Options look cheap, but one day explains much of it"
    assert "-18%" in row["why"] and "not cheap at all" in row["why"]
    calm = _sides(_card(closes_60d=_path(61, 0.01), rv_20_ann=16.0, atm_iv=10.0, iv_vs_rv_ratio=0.62))
    assert any(x["text"] == "Options are cheap against how much it has moved" for x in calm["either"])


def test_the_normal_day_leaves_out_the_one_jump_and_names_the_worst_day():
    s = _sides(_card(closes_60d=_path(61, 0.01, jump_at=50, jump=-0.18), rv_20_ann=66.0))
    row = next(x for x in s["either"] if x["text"].startswith("A normal day"))
    assert row["text"] == "A normal day is a move of about 1.0%" and "-18%" in row["why"]


def test_jump_check_needs_a_full_window_of_good_prices():
    assert bs.jump_check([100.0] * 5) is None and bs.jump_check([100.0] * 30) is None
    assert bs.jump_check([100.0, None] + _path(40, 0.01)) is None


def test_cheap_options_never_count_as_a_direction():
    s = _sides(_card(iv_vs_rv_ratio=0.5))
    assert all(x["kind"] != "option prices" for x in s["up"] + s["down"])


def test_the_expected_move_carries_the_days_it_covers():
    row = next(i for i in _sides()["indicators"] if i["name"].startswith("Expected move"))
    assert row["value"] == "±9% in 30 days"


def test_no_option_quotes_is_a_gap_and_blocks_the_option_choices():
    s = _sides(_card(chain_source="rv_proxy"))
    assert "Option prices" in {g["what"] for g in s["gaps"]}
    assert all(c["blocked"] and not c["link"] for c in s["choices"] if c["title"] in ("Buy a call", "Buy a put"))
    assert not any("option prices" in i["name"].lower() for i in s["indicators"])


def test_a_known_and_an_unknown_earnings_date():
    known = _sides(_card(days_to_earnings=9, earnings_date="2026-02-01"))
    assert "Earnings in 9 days (2026-02-01)" in _texts(known["either"]) and "Next earnings date" not in {g["what"] for g in known["gaps"]}
    assert "Next earnings date" in {g["what"] for g in _sides()["gaps"]}


def test_levels_are_named_and_a_price_on_top_of_one_says_so():
    assert "4% up to its 50-day average, 8% down to its 20-day low" in _texts(_sides()["either"])
    near = _sides(_card(supports=[{"label": "50d MA", "pct": -0.001}], resistances=[{"label": "20d high", "pct": 0.017}]))
    assert "Right at its 50-day average, 1.7% up to its 20-day high" in _texts(near["either"])


def test_a_rotation_target_is_not_something_the_user_owns():
    card = _card()
    card["portfolio_fit"] = {"holdings": [{"ticker": "ABC", "source": "core sleeve (target)"}, {"ticker": "DEF", "source": "core sleeve (target)"}],
                             "correlations": [["DEF", 0.95]]}
    s = _sides(card)
    assert "You already own this" not in _texts(s["either"]) and not any("Moves with" in t for t in _texts(s["either"]))
    card["portfolio_fit"]["holdings"] = [{"ticker": "ABC", "source": "own picks"}, {"ticker": "DEF", "source": "long-term plan"}]
    s = _sides(card)
    assert "You already own this" in _texts(s["either"]) and "Moves with what you own: DEF" in _texts(s["either"])
    assert next(c for c in s["choices"] if c["title"].startswith("Sell a call"))["blocked"] == ""


def test_a_tfsa_blocks_spreads_and_another_account_does_not():
    spread = lambda **kw: next(c for c in _sides(**kw)["choices"] if c["title"] == "An option spread")  # noqa: E731
    assert spread()["blocked"] == "Not allowed in a TFSA." and spread()["link"] == ""
    assert spread(account_type="taxable")["blocked"] == "" and "vehicle=debit_vertical" in spread(account_type="taxable")["link"]


def test_every_check_it_link_names_a_vehicle_evaluate_knows():
    from pathlib import Path

    src = Path("src/decision_hub/scenarios.py").read_text(encoding="utf-8")
    for c in _sides(account_type="taxable")["choices"]:
        if c["link"]:
            got = re.fullmatch(r"/decide#tab=evaluate&symbol=[A-Z]+&asset=equity&dir=(bull|bear)&days=\d+&vehicle=(\w+)", c["link"])
            assert got and f'"{got.group(2)}"' in src


def test_no_running_study_shows_more_than_that_it_is_running():
    s = _sides(_card(rev_breadth_30d=0.9, sector_posture="FAVOR"))
    for x in s["up"] + s["down"] + s["indicators"]:
        if x["test"]["label"] == "Test still running":
            assert not re.search(r"beat|earned|return|hit rate|t-stat", json.dumps(x), re.I)


def test_discover_signs_read_the_row_and_mark_only_what_passed():
    row = {"ticker": "ABC", "dist_sma200_pct": 38.5, "mom_12_1_pct": -4.2, "sector_etf": "XYZ", "sector_posture": "FAVOR", "rsi_2": 5.0,
           "tags": ["PULLBACK", "HOT_FLOW"], "flags": ["EARN:3d", "POST_EARN_CRASH"], "pos_52w_pct": 97.0, "chg_5d_pct": 6.0}
    g = bs.discover_signs(row, ledger=LEDGER)
    assert [x["text"] for x in g["up"]][:2] == ["38.5% above its 200-day average", "its sector fund XYZ is held by the monthly rotation"]
    assert [x["passed"] for x in g["up"]] == [False, False, True]
    assert [x["text"] for x in g["down"]] == ["down 4.2% over the past year, leaving out the last month"]
    assert {"earnings in 3 days", "post earn crash"} <= {x["text"] for x in g["watch"]}
    assert bs.discover_signs({"ticker": "ABC"}, ledger=LEDGER) == {"up": [], "down": [], "watch": []}


def test_the_terminal_version_carries_every_sign_and_choice():
    s = _sides(_card(rev_breadth_30d=-0.5))
    text = "\n".join(line for _style, line in bs.text_lines(s))
    for x in s["up"] + s["down"] + s["either"]:
        assert x["text"] in text and x["why"] in text and x["test"]["label"] in text
    assert all(c["title"] in text for c in s["choices"]) and all(g["what"] in text for g in s["gaps"])


# ── The page side ─────────────────────────────────────────────────────────

def test_every_page_loads_the_panel():
    from src.crypto_desk.ui import CRYPTO_HTML
    from src.decision_hub.ui import DECIDE_HTML
    from src.web_desk.ui import TERMINAL_HTML

    for page, hook in ((TERMINAL_HTML, "sidesPanel(d.both_sides)"), (CRYPTO_HTML, "sidesPanel(r.both_sides)"), (DECIDE_HTML, "sidesLoad($('ev-sides')")):
        assert "function sidesPanel(" in page and ".sd-cols" in page and hook in page


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node")
def test_the_panel_draws_in_node_escapes_text_and_turns_for_a_bear():
    s = _sides(_card(rev_breadth_30d=-0.5))
    s["up"][0]["text"] = "<img src=x>"
    stub = "globalThis.document={addEventListener(){}};\n"
    out = subprocess.run(["node", "-e", stub + SIDES_JS + f"\nconst s={json.dumps(s)};console.log(JSON.stringify([sidesPanel(s),sidesPanel(s,'bear',true),"
                          "sidesStrip(s,'x'),sidesStrip(null,'x'),sidesCell({up:[{text:'a',passed:true}],down:[],watch:[]})]));"],
                         capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert out.returncode == 0, out.stderr
    full, bear, strip, failed, cell = json.loads(out.stdout)
    assert "<img" not in full and "&lt;img" in full and "undefined" not in full + bear + strip
    assert bear.index("For you: points down") < bear.index("Against you: points up") and "What you could do" not in bear
    assert "What you could do" in full and full.count("Check it") == sum(1 for c in s["choices"] if c["link"])
    assert "could not be worked out" in failed and 'class="up on"' in cell


def test_the_stylesheet_uses_theme_colours_only():
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b(?!-sides)", re.sub(r"#(c|coin)-sides", "", SIDES_CSS))


# ── Evaluate's own for and against lists ──────────────────────────────────

def _steelman(direction, **kw):
    from src.decision_hub.gate import build_steelman_redteam_equity

    args = {"card_dict": None, "analogues": {"available": False}, "scenario_matrix": {}, "execution_window": ""}
    args.update(kw)
    return build_steelman_redteam_equity(direction=direction, symbol="ABC", **args)


def test_a_falling_trend_argues_for_a_bear_and_against_a_bull():
    card = {"warnings": ["Below its 200-day average", "Earnings in 3d (2026-02-01), gap risk"]}
    bull, bear = _steelman("bull", card_dict=card), _steelman("bear", card_dict=card)
    assert "Below its 200-day average" in _texts(bull["against_side"]) and "Below its 200-day average" in _texts(bear["for_side"])
    assert all(any(t.startswith("Earnings") for t in _texts(s["against_side"])) for s in (bull, bear))


def test_the_sector_line_reads_the_fields_the_card_has():
    card = {"sector": {"etf": "XYZ", "rs_21d_pct": 3.2}}
    line = "Its sector fund XYZ is 3.2 points ahead of SPY over the last month."
    assert line in _texts(_steelman("bull", card_dict=card)["for_side"]) and line in _texts(_steelman("bear", card_dict=card)["against_side"])


@pytest.mark.parametrize("hit,side", [(0.60, "for_side"), (0.50, None), (0.40, "against_side")])
def test_a_coin_flip_history_argues_for_neither_side(hit, side):
    an = {"available": True, "n_found": 20, "horizon_bars": 5, "summary": {"favorable_hit_rate": hit, "median_favorable_ret": 0.01}}
    s = _steelman("bull", analogues=an)
    where = [k for k in ("for_side", "against_side") if any("closest past regimes" in t for t in _texts(s[k]))]
    assert where == ([side] if side else [])
