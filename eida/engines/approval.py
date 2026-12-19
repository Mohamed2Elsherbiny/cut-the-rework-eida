"""M2 — Deterministic approver routing (cost ladder + visible approver context)."""
from __future__ import annotations

from typing import Any

from eida.adapters.challenge_input import NormalizedCard, NormalizedPerson, NormalizedRequest
from eida.core.contracts import OperationalContext
from eida.engines.context import effective_person_context

LEVELS = ["team_lead", "desk_manager", "head_of_unit"]
OUT_OF_HOURS_FROM = 18


def parse_limits(card: NormalizedCard) -> tuple[float, float]:
    lead = float(card.sign_off["team_lead"].split()[-1])
    manager = float(card.sign_off["desk_manager"].split()[-1])
    return lead, manager


def approver_rule_record(
    card: NormalizedCard,
    ctx: OperationalContext,
    lead: float,
    manager: float,
) -> dict[str, Any]:
    desk = ctx.desk_signals
    return {
        "levels": list(LEVELS),
        "team_lead_limit": lead,
        "desk_manager_limit": manager,
        "plan_cost_formula": "sum(hourly_rate * shift_hours)",
        "out_of_hours_from_hour": OUT_OF_HOURS_FROM,
        "approver_context_source": desk.source,
        "team_lead_out_of_hours": desk.team_lead_out_of_hours,
        "team_lead_max_headcount": desk.team_lead_max_headcount,
        "consult_requires_desk_manager": True,
    }


def route_approver(
    card: NormalizedCard,
    request: NormalizedRequest,
    chosen: list[NormalizedPerson],
    ctx: OperationalContext,
) -> tuple[str, str, dict[str, Any]]:
    """Return (approver, reason, diagnostic details)."""
    cost = sum(person.hourly_rate * request.shift_hours for person in chosen)
    lead, manager = parse_limits(card)
    level = 0 if cost <= lead else 1 if cost <= manager else 2
    why = f"a plan costing {cost:.0f}"
    rule_applied = "cost_ladder"

    desk = ctx.desk_signals
    has_approver_ctx = desk.source == "maya_approver"
    if level == 0:
        if (
            has_approver_ctx
            and desk.team_lead_out_of_hours is not None
            and request.shift_dt.hour >= OUT_OF_HOURS_FROM
            and not desk.team_lead_out_of_hours
        ):
            level = 1
            rule_applied = "team_lead_out_of_hours"
            why = "an out-of-hours shift (the team lead cannot sign these at this desk)"
        elif (
            has_approver_ctx
            and desk.team_lead_max_headcount is not None
            and request.headcount > desk.team_lead_max_headcount
        ):
            level = 1
            rule_applied = "team_lead_max_headcount"
            why = (
                f"a team of {request.headcount} (the team lead signs for at most "
                f"{desk.team_lead_max_headcount})"
            )
        else:
            need = [
                person.person_id
                for person in chosen
                if effective_person_context(ctx, person.person_id)["consult"]
            ]
            if need:
                level = 1
                rule_applied = "consult_requires_desk_manager"
                why = f"a plan where {', '.join(need)} must be consulted first"
    details = {
        "plan_cost": cost,
        "team_lead_limit": lead,
        "desk_manager_limit": manager,
        "level_index": level,
        "rule_applied": rule_applied,
        "approver_context_available": has_approver_ctx,
        "headcount": request.headcount,
        "chosen_ids": [p.person_id for p in chosen],
    }
    return LEVELS[level], why, details
