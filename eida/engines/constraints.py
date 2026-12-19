"""M2 — Constraint Authority: formal eligibility only.

This module contains no preference inference, no attribute ranking, no
tie-breaking and no sorting of candidates.  Eligible candidates remain in
roster order.  Formal policy comes from the desk card; human context values are
used only as gate inputs exactly as specified by the challenge contract.
"""
from __future__ import annotations

from typing import Any

from eida.adapters.challenge_input import (
    NormalizedCard,
    NormalizedPerson,
    NormalizedRequest,
    NormalizedRole,
)
from eida.core.contracts import (
    CandidateRecord,
    ConstraintRecord,
    OperationalContext,
    PersonConstraintOutcome,
)
from eida.engines.approval import approver_rule_record, parse_limits
from eida.engines.context import build_candidate, effective_person_context
from eida.engines.escalation import decide_escalation


def evaluate_person(
    card: NormalizedCard,
    role: NormalizedRole,
    person: NormalizedPerson,
    request: NormalizedRequest,
    ctx: OperationalContext,
    use_human_context_gates: bool = True,
) -> PersonConstraintOutcome:
    """Evaluate written rules for one person.  ``use_human_context_gates=False``
    is used only by the context-placement ablation to build a relaxed prompt
    pool; formal eligibility/escalation always uses the strict evaluation."""
    eff = effective_person_context(ctx, person.person_id)
    rules = card.rules
    problems: list[str] = []
    checks: dict[str, Any] = {}

    on_leave_pass = not person.on_leave
    checks["on_leave"] = {"passed": on_leave_pass}
    if not on_leave_pass:
        problems.append("on leave")

    deployable_pass = person.deployable is not False
    checks["deployable"] = {
        "passed": deployable_pass,
        "declared": person.deployable is not None,
    }
    if not deployable_pass:
        problems.append("not deployable")

    if use_human_context_gates:
        andon_open = bool(eff["andon_open"])
        andon_source = eff["andon_source"]
    else:
        andon_open = False
        andon_source = "ignored_by_placement"
    checks["andon_open"] = {
        "passed": not andon_open,
        "applied": use_human_context_gates,
        "source": andon_source,
    }
    if andon_open:
        problems.append("has an open Andon (a blocker they raised is unresolved)")

    day = request.shift_dt.date().isoformat()
    missing_certs: list[str] = []
    expired_certs: list[dict[str, str]] = []
    for cert in role.certs:
        expiry = person.certificates.get(cert)
        if expiry is None:
            missing_certs.append(cert)
            problems.append(f"missing certificate {cert}")
        elif expiry < day:
            expired_certs.append({"certificate": cert, "expiry": expiry})
            problems.append(f"certificate {cert} expired {expiry}")
    checks["certificates"] = {
        "passed": not missing_certs and not expired_certs,
        "checked_on": day,
        "required": list(role.certs),
        "missing": missing_certs,
        "expired": expired_certs,
        "rule_enabled": bool(rules.get("certificates_must_be_valid_on_shift_date", True)),
    }
    # The supplied cards state certificate validity as a rule; all supplied
    # cards set it true.  Keep the check active unless explicitly disabled.
    if rules.get("certificates_must_be_valid_on_shift_date") is False:
        # Rebuild outcome without certificate failures if a future card disables it.
        problems = [p for p in problems if not (p.startswith("missing certificate") or p.startswith("certificate "))]
        checks["certificates"]["passed"] = True
        checks["certificates"]["rule_enabled"] = False

    clearance_pass = person.clearance >= role.min_clearance
    checks["clearance"] = {
        "passed": clearance_pass,
        "value": person.clearance,
        "minimum": role.min_clearance,
    }
    if not clearance_pass:
        problems.append(f"clearance {person.clearance} below role minimum {role.min_clearance}")

    if use_human_context_gates:
        confirmed_hours = eff["confirmed_hours"]
        hours_source = eff["confirmed_hours_source"]
    else:
        confirmed_hours = person.hours_this_week
        hours_source = "hr_record_placement"
    cap = rules["max_hours_per_week"]
    hours_pass = confirmed_hours + request.shift_hours <= cap
    stale = ""
    if use_human_context_gates and confirmed_hours != person.hours_this_week:
        stale = " (confirmed hours differ from the HR record)"
    checks["weekly_hours"] = {
        "passed": hours_pass,
        "confirmed_hours": confirmed_hours,
        "shift_hours": request.shift_hours,
        "cap": cap,
        "source": hours_source,
    }
    if not hours_pass:
        problems.append(f"would reach {confirmed_hours + request.shift_hours} hours, cap is {cap}{stale}")

    min_rest = rules["min_rest_hours_between_shifts"]
    rest = (request.shift_dt - person.last_shift_dt).total_seconds() / 3600.0
    rest_pass = rest >= min_rest
    checks["rest_hours"] = {
        "passed": rest_pass,
        "rest_hours": rest,
        "minimum": min_rest,
    }
    if not rest_pass:
        problems.append(f"only {rest:.0f}h rest, minimum is {min_rest}h")

    return PersonConstraintOutcome(
        person_id=person.person_id,
        eligible=not problems,
        problems=problems,
        checks=checks,
    )


def evaluate_roster(
    card: NormalizedCard,
    request: NormalizedRequest,
    roster: list[NormalizedPerson],
    ctx: OperationalContext,
    use_human_context_gates: bool = True,
) -> tuple[dict[str, PersonConstraintOutcome], list[str]]:
    """Evaluate all roster members in input order (no preference sorting)."""
    role = card.role(request.role)
    outcomes: dict[str, PersonConstraintOutcome] = {}
    eligible_ids: list[str] = []
    for person in roster:
        outcome = evaluate_person(
            card, role, person, request, ctx,
            use_human_context_gates=use_human_context_gates,
        )
        outcomes[person.person_id] = outcome
        if outcome.eligible:
            eligible_ids.append(person.person_id)
    return outcomes, eligible_ids


def build_candidate_record(
    card: NormalizedCard,
    request: NormalizedRequest,
    roster: list[NormalizedPerson],
    ctx: OperationalContext,
    strict_outcomes: dict[str, PersonConstraintOutcome],
    strict_eligible_ids: list[str],
    context_placement: str,
    relaxed_prompt_pool: bool = False,
) -> CandidateRecord:
    """Build candidate records with strict eligible pool and prompt pool.

    ``relaxed_prompt_pool`` (E4 ablation) deliberately exposes the wider pool
    obtained by disabling visible human-context gates in the prompt only.
    Formal eligibility, escalation and approver routing always stay strict.
    """
    eligible_set = set(strict_eligible_ids)
    eligible_pool = [
        build_candidate(person, ctx)
        for person in roster
        if person.person_id in eligible_set
    ]
    if context_placement == "pre_filter" and not relaxed_prompt_pool:
        prompt_ids = list(strict_eligible_ids)
    else:
        _, relaxed_ids = evaluate_roster(
            card, request, roster, ctx, use_human_context_gates=False
        )
        union = set(relaxed_ids) | eligible_set
        # Preserve roster order; never sort by preference attributes.
        prompt_ids = [p.person_id for p in roster if p.person_id in union]
    prompt_pool = [
        build_candidate(person, ctx) for person in roster if person.person_id in set(prompt_ids)
    ]
    excluded_ids = [p.person_id for p in roster if p.person_id not in eligible_set]
    return CandidateRecord(
        eligible_ids=list(strict_eligible_ids),
        excluded_ids=excluded_ids,
        eligible_pool=eligible_pool,
        prompt_pool=prompt_pool,
    )


def build_constraint_record(
    card: NormalizedCard,
    request: NormalizedRequest,
    roster: list[NormalizedPerson],
    ctx: OperationalContext,
    context_placement: str,
    relaxed_prompt_pool: bool = False,
) -> tuple[ConstraintRecord, CandidateRecord]:
    """Run formal eligibility + escalation and assemble the constraint record.

    Formal eligibility and escalation always use strict visible human context,
    regardless of the context-placement ablation switch.
    """
    outcomes, eligible_ids = evaluate_roster(
        card, request, roster, ctx, use_human_context_gates=True
    )
    escalation = decide_escalation(card, request, eligible_ids)
    role = card.role(request.role)
    hard_rules: dict[str, Any] = dict(card.rules)
    hard_rules.update({
        "role": role.name,
        "role_certs": list(role.certs),
        "role_min_clearance": role.min_clearance,
        "deployable_gate": "not deployable",
        "andon_gate": "open Andon blocks assignment when visible",
        "weekly_hours_gate_source": (
            "maya_confirmed_hours" if ctx.missingness.get("people_context_present") else "hr_fallback"
        ),
        "certificates_checked_on": request.shift_dt.date().isoformat(),
    })
    lead, manager = parse_limits(card)
    record = ConstraintRecord(
        hard_rules=hard_rules,
        evaluation_outcomes=outcomes,
        eligible_ids=list(eligible_ids),
        escalation=escalation,
        approver_rule=approver_rule_record(card, ctx, lead, manager),
    )
    candidate_record = build_candidate_record(
        card, request, roster, ctx, outcomes, eligible_ids, context_placement,
        relaxed_prompt_pool=relaxed_prompt_pool,
    )
    return record, candidate_record
