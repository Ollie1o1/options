"""`opt review --weekly` — the Sunday Quant Digest.

Read-only. Combines the weekly behavioural review (`src/trader_review.py`: Process x Outcome, tilt, rule-break cost,
Chart Read adherence, the Mastery Flywheel) with Mission Control (`src/mission_control.py`: capture gaps and days to
the next unlock). Mission Control reports counts and timestamps only, so no locked forward-study result can appear
here; this command adds nothing beyond what those two builders return.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping

import click


def _n(block: Mapping[str, Any], key: str) -> int:
    value = (block or {}).get(key) or {}
    return int(value.get("count") or 0) if isinstance(value, Mapping) else 0


def _usd(value: Any) -> str:
    try:
        return f"${float(value):,.0f}"
    except (TypeError, ValueError):
        return "$0"


def digest_lines(review: Mapping[str, Any], mission: Mapping[str, Any]) -> List[str]:
    """The digest as plain lines: the same text the terminal prints and Discord receives."""
    m = review.get("matrix_2x2") or {}
    rate = m.get("good_process_rate")
    tilt = review.get("tilt_guard") or {}
    post_loss = int(((review.get("post_loss_tilt") or {}).get("tilt_entries") or {}).get("count") or 0)
    broke = review.get("broke_rules") or {}
    adherence = review.get("chart_read_adherence") or {}
    fly = review.get("mastery_flywheel") or {}
    o1, reps, tags = fly.get("o1_fills") or {}, fly.get("replay_reps") or {}, fly.get("thesis_tags") or {}
    summary = mission.get("summary") or {}
    gaps = mission.get("gap_alerts") or []

    lines = [
        f"Sunday Quant Digest · {review.get('window_label') or 'Last 7d'} · {int(review.get('total_closed') or 0)} closed",
        (f"Process x Outcome: deserved {_n(m, 'deserved_win')} · disciplined {_n(m, 'disciplined_loss')} · "
         f"lucky {_n(m, 'lucky_win')} · self-inflicted {_n(m, 'self_inflicted_loss')}"
         + (f" · good process {float(rate):.0f}%" if rate is not None else "")),
        ("Tilt guard: " + (f"ACTIVE ({str(tilt.get('severity') or 'soft_cooldown').replace('_', ' ')})"
                           if tilt.get("triggered") else "clear")
         + f" · {post_loss} post-loss entr{'y' if post_loss == 1 else 'ies'} within 4h"),
        f"Rule-break cost: {_usd(broke.get('dollar_cost_usd'))} across {int(broke.get('count') or 0)} trade(s)",
        (f"Chart Read: adhered {_n(adherence, 'adhered')} · overrode {_n(adherence, 'overridden')} · "
         f"untagged {int(adherence.get('untagged_count') or 0)}"),
        (f"Mastery Flywheel: O1 fills {int(o1.get('total') or 0)}/{int(o1.get('target') or 20)} "
         f"(+{int(o1.get('week') or 0)} this week) · replay reps {int(reps.get('total') or 0)}/"
         f"{int(reps.get('target') or 50)} (+{int(reps.get('week') or 0)}) · thesis-tagged "
         + (f"{float(tags['pct']):.0f}%" if tags.get("pct") is not None else "n/a")),
    ]
    if gaps:
        lines.append(f"Capture gaps: {len(gaps)}")
        lines += [f"  {g.get('health') or 'GAP_ALERT'} {g.get('label') or g.get('id')}: {g.get('reason') or ''}"
                  for g in gaps]
    else:
        lines.append("Capture gaps: none")
    if summary.get("next_unlock_label"):
        lines.append(f"Next unlock: {summary['next_unlock_label']} {summary.get('next_unlock_date') or ''} "
                     f"({summary.get('next_unlock_days')}d)")
    lines.append("Locked forward studies: counts and capture health only, no results before their read dates.")
    return lines


def _embed(lines: List[str]) -> Dict[str, Any]:
    return {"title": lines[0], "description": "\n".join(lines[1:])[:3900], "color": 0x3B82F6}


@click.command("review")
@click.option("--weekly", is_flag=True, help="Print the Sunday Quant Digest (review + Mission Control).")
@click.option("--days", default=7, show_default=True, type=int, help="Review window in days (0 = all time).")
@click.option("--discord", is_flag=True, help="Also post the digest to DISCORD_WEBHOOK_URL.")
@click.pass_context
def review_cmd(ctx: click.Context, weekly: bool, days: int, discord: bool) -> None:
    """Read-only weekly digest of your process and the locked studies' capture health."""
    if not weekly:
        click.echo("Nothing to review: pass --weekly for the Sunday Quant Digest.")
        ctx.exit(2)
    from src import mission_control, notifications, trader_review

    review = trader_review.build_weekly_review(days=days)
    mission = mission_control.build_mission_control(verify_scripts=False)
    lines = digest_lines(review, mission)
    if (ctx.obj or {}).get("json"):
        click.echo(json.dumps({"lines": lines}, indent=2))
    else:
        click.echo("\n".join(lines))
    if discord:
        if notifications.send_discord_embed(_embed(lines)):
            click.echo("Posted to Discord.")
        else:
            click.echo("Discord post failed: set DISCORD_WEBHOOK_URL in .env (see `opt notify --test-discord`).")
            ctx.exit(1)
