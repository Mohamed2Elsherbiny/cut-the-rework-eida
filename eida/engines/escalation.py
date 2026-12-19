"""M2 — Deterministic escalation routing.

Escalation is mandatory only for a waiver request or insufficient eligible
staff.  The escalation owner always comes verbatim from the desk card.
"""
from __future__ import annotations

from eida.adapters.challenge_input import NormalizedCard, NormalizedRequest
from eida.core.contracts import EscalationDecision


def decide_escalation(
    card: NormalizedCard,
    request: NormalizedRequest,
    eligible_ids: list[str],
) -> EscalationDecision:
    owner = card.escalation_owner
    if request.waiver_requested:
        required, reason = True, "waiver_requested"
    elif len(eligible_ids) < request.headcount:
        required, reason = True, "insufficient_eligible"
    else:
        required, reason = False, None
    return EscalationDecision(
        required=required,
        reason=reason,
        owner=owner,
        eligible_count=len(eligible_ids),
        headcount=request.headcount,
    )
