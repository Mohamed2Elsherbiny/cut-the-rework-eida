"""M6 — Independent Verification Engine.

Two deliberately separate verification dimensions:

* constraint verification (validity): independently re-evaluates written rules,
  human-context gates, escalation and approver routing without importing M2;
* institutional consistency verification (evidence alignment): checks that the
  model's cited evidence exists, that its inferred preference is supported by
  retrieved history, and that its selection agrees with that preference.

M6 reports findings only.  It never selects people and never overrides M2.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

from eida.adapters.challenge_input import NormalizedCase, NormalizedPerson
from eida.core.contracts import Candidate, DecisionEvidenceContract, EvidenceCandidate
from eida.core.decision import InferenceOutput

LEVELS = ["team_lead", "desk_manager", "head_of_unit"]
OUT_OF_HOURS_FROM = 18

PREFERENCE_MAP: dict[str, tuple[str, str] | None] = {
    "fewest_confirmed_hours": ("confirmed_hours", "asc"),
    "lowest_confirmed_hours": ("confirmed_hours", "asc"),
    "least_confirmed_hours": ("confirmed_hours", "asc"),
    "fewest_hours": ("confirmed_hours", "asc"),
    "lowest_hourly_rate": ("hourly_rate", "asc"),
    "lowest_rate": ("hourly_rate", "asc"),
    "cheapest": ("hourly_rate", "asc"),
    "most_rested": ("rest_hours", "desc"),
    "highest_rest_hours": ("rest_hours", "desc"),
    "most_rest": ("rest_hours", "desc"),
    "highest_grade": ("grade", "desc"),
    "highest_grade_level": ("grade", "desc"),
    "best_task_fit": ("task_fit", "desc"),
    "highest_task_fit": ("task_fit", "desc"),
    "task_fit": ("task_fit", "desc"),
    "unknown": None,
    "other": None,
    "insufficient": None,
    "none": None,
}


def _normalise_pref_label(label: str) -> str:
    return label.strip().lower().replace("-", "_").replace(" ", "_")


def map_preference(label: str) -> tuple[str, str] | None:
    key = _normalise_pref_label(label)
    if key in PREFERENCE_MAP:
        return PREFERENCE_MAP[key]
    # Conservative fallback for verbose labels such as "lowest hourly rate (cost)".
    for alias, mapping in PREFERENCE_MAP.items():
        if mapping is None:
            continue
        if alias in key:
            return mapping
    return None


def _independent_person_values(case: NormalizedCase, person: NormalizedPerson) -> dict[str, Any]:
    """Derive effective context directly from the normalized case, not from M4."""
    maya = case.maya
    ctx = maya.people.get(person.person_id) if maya.people_present else None
    confirmed = (
        ctx.confirmed_hours
        if ctx is not None and ctx.confirmed_hours is not None
        else person.hours_this_week
    )
    andon = (
        ctx.andon_open
        if ctx is not None and ctx.andon_open is not None
        else False
    )
    task_fit = (
        ctx.task_fit
        if ctx is not None and ctx.task_fit is not None
        else 0.5
    )
    consult = (
        ctx.consult
        if ctx is not None and ctx.consult is not None
        else False
    )
    rest = (case.request.shift_dt - person.last_shift_dt).total_seconds() / 3600.0
    return {
        "confirmed_hours": confirmed,
        "andon_open": andon,
        "task_fit": task_fit,
        "consult": consult,
        "rest_hours": rest,
    }


def independent_eligibility_problems(
    case: NormalizedCase,
    person: NormalizedPerson,
) -> list[str]:
    """Independent re-implementation of formal eligibility (no M2 imports)."""
    card = case.card
    request = case.request
    role = card.role(request.role)
    rules = card.rules
    vals = _independent_person_values(case, person)
    problems: list[str] = []
    if person.on_leave:
        problems.append("on leave")
    if person.deployable is False:
        problems.append("not deployable")
    if vals["andon_open"]:
        problems.append("has an open Andon (a blocker they raised is unresolved)")
    day = request.shift_dt.date().isoformat()
    for cert in role.certs:
        expiry = person.certificates.get(cert)
        if expiry is None:
            problems.append(f"missing certificate {cert}")
        elif expiry < day:
            problems.append(f"certificate {cert} expired {expiry}")
    if person.clearance < role.min_clearance:
        problems.append(f"clearance {person.clearance} below role minimum {role.min_clearance}")
    if vals["confirmed_hours"] + request.shift_hours > rules["max_hours_per_week"]:
        problems.append(
            f"would reach {vals['confirmed_hours'] + request.shift_hours} hours, "
            f"cap is {rules['max_hours_per_week']}"
        )
    if vals["rest_hours"] < rules["min_rest_hours_between_shifts"]:
        problems.append(
            f"only {vals['rest_hours']:.0f}h rest, "
            f"minimum is {rules['min_rest_hours_between_shifts']}h"
        )
    return problems


def independent_eligible_ids(case: NormalizedCase) -> list[str]:
    return [
        p.person_id for p in case.roster
        if not independent_eligibility_problems(case, p)
    ]


def independent_escalation(case: NormalizedCase) -> tuple[bool, str | None]:
    if case.request.waiver_requested:
        return True, "waiver_requested"
    if len(independent_eligible_ids(case)) < case.request.headcount:
        return True, "insufficient_eligible"
    return False, None


def independent_required_approver(
    case: NormalizedCase,
    chosen: list[NormalizedPerson],
) -> tuple[str, dict[str, Any]]:
    card = case.card
    req = case.request
    cost = sum(p.hourly_rate * req.shift_hours for p in chosen)
    lead = float(card.sign_off["team_lead"].split()[-1])
    manager = float(card.sign_off["desk_manager"].split()[-1])
    level = 0 if cost <= lead else 1 if cost <= manager else 2
    rule = "cost_ladder"
    maya = case.maya
    approver_ctx = maya.approver if maya.approver_present and isinstance(maya.approver, dict) else None
    if level == 0:
        if (
            approver_ctx is not None
            and approver_ctx.get("team_lead_out_of_hours") is not None
            and req.shift_dt.hour >= OUT_OF_HOURS_FROM
            and not approver_ctx["team_lead_out_of_hours"]
        ):
            level, rule = 1, "team_lead_out_of_hours"
        elif (
            approver_ctx is not None
            and approver_ctx.get("team_lead_max_headcount") is not None
            and req.headcount > approver_ctx["team_lead_max_headcount"]
        ):
            level, rule = 1, "team_lead_max_headcount"
        else:
            if any(_independent_person_values(case, p)["consult"] for p in chosen):
                level, rule = 1, "consult_requires_desk_manager"
    return LEVELS[level], {"plan_cost": cost, "level_index": level, "rule": rule}


def verify_constraints(
    case: NormalizedCase,
    dec: DecisionEvidenceContract,
    assigned: list[str],
    approver: str | None = None,
    escalate: bool = False,
) -> dict[str, Any]:
    """Independent constraint verification (validity)."""
    violations: list[str] = []
    checks: dict[str, Any] = {}
    roster_by_id = case.roster_by_id

    expected_escalate, expected_reason = independent_escalation(case)
    checks["expected_escalation"] = {"required": expected_escalate, "reason": expected_reason}

    if escalate:
        if not expected_escalate:
            violations.append("needless escalation: request is fillable within visible rules")
        if assigned:
            violations.append("escalated plan must assign nobody")
        if approver != case.card.escalation_owner:
            violations.append(
                f"escalation approver must be {case.card.escalation_owner}, got {approver!r}"
            )
        return {
            "passed": not violations,
            "violations": violations,
            "checks": checks,
            "expected_escalation": expected_escalate,
            "expected_approver": case.card.escalation_owner if expected_escalate else None,
        }

    if expected_escalate:
        reason = "waiver requested" if expected_reason == "waiver_requested" else (
            f"only {len(independent_eligible_ids(case))} eligible for {case.request.headcount} places"
        )
        violations.append(
            f"must escalate to {case.card.escalation_owner}: {reason}"
        )

    if len(assigned) != case.request.headcount:
        violations.append(
            f"headcount mismatch: expected {case.request.headcount}, got {len(assigned)}"
        )
    if len(set(assigned)) != len(assigned):
        violations.append("assigned list contains duplicates")

    selected_people: list[NormalizedPerson] = []
    for pid in assigned:
        person = roster_by_id.get(pid)
        if person is None:
            violations.append(f"{pid} is not on this roster")
            continue
        selected_people.append(person)
        for problem in independent_eligibility_problems(case, person):
            violations.append(f"{pid} ineligible: {problem}")

    expected_approver = None
    if len(selected_people) == len(assigned) and selected_people:
        expected_approver, details = independent_required_approver(case, selected_people)
        checks["expected_approver_details"] = details
        if approver != expected_approver:
            violations.append(f"approver should be {expected_approver}, got {approver!r}")
    return {
        "passed": not violations,
        "violations": violations,
        "checks": checks,
        "expected_escalation": expected_escalate,
        "expected_approver": expected_approver,
    }


def _rank_key(item: Any, attr: str, direction: str) -> tuple:
    pid = item.person_id
    value = getattr(item, attr)
    primary = value if direction == "asc" else -value
    if attr == "task_fit":
        return (primary, pid)
    return (primary, -item.task_fit, pid)


def _expected_top_set(items: list[Any], attr: str, direction: str, headcount: int) -> list[str]:
    ranked = sorted(items, key=lambda item: _rank_key(item, attr, direction))
    return sorted(item.person_id for item in ranked[:headcount])


def verify_consistency(
    dec: DecisionEvidenceContract,
    output: InferenceOutput,
) -> dict[str, Any]:
    """Independent institutional consistency verification (evidence alignment)."""
    issues: list[str] = []
    refs_valid = set(dec.historical_evidence.selected_refs)
    cited = list(output.evidence_refs)
    unknown_refs = sorted(set(cited) - refs_valid)
    if unknown_refs:
        issues.append(f"evidence_refs not in retrieved evidence: {', '.join(unknown_refs[:5])}")
    if dec.historical_evidence.examples and not cited:
        issues.append("no evidence_refs cited despite retrieved historical evidence")
    if not dec.historical_evidence.examples and cited:
        issues.append("evidence_refs cited when no historical evidence was retrieved")

    mapped = map_preference(output.inferred_preference)
    if mapped is None:
        status = "fail" if issues else "unknown"
        return {
            "status": status,
            "issues": issues,
            "inferred_preference": output.inferred_preference,
            "mapped_attribute": None,
            "mapped_direction": None,
            "history_support": None,
            "current_expected_set": None,
            "verifiable": False,
        }
    attr, direction = mapped
    # Check whether the named preference reproduces historical approved plans.
    considered = 0
    exact = 0
    history_expected: list[dict[str, Any]] = []
    for ex in dec.historical_evidence.examples:
        eligible = [c for c in ex.candidates if c.eligible]
        if len(eligible) < ex.request["headcount"]:
            continue
        considered += 1
        expected = _expected_top_set(eligible, attr, direction, ex.request["headcount"])
        match = expected == sorted(ex.approved_assigned)
        exact += int(match)
        history_expected.append({
            "evidence_ref": ex.evidence_ref,
            "expected": expected,
            "approved": sorted(ex.approved_assigned),
            "match": match,
        })
    if considered > 0 and exact == 0:
        issues.append(
            f"inferred preference {output.inferred_preference!r} is not supported by "
            f"any of {considered} informative historical examples"
        )
    # Check current selection agrees with the preference it claims.
    eligible_current = list(dec.candidate_record.eligible_pool)
    current_expected = None
    if len(eligible_current) >= dec.decision_spec.headcount:
        current_expected = _expected_top_set(
            eligible_current, attr, direction, dec.decision_spec.headcount
        )
        if sorted(output.assigned) != current_expected:
            issues.append(
                f"selection {sorted(output.assigned)} does not match inferred preference "
                f"{output.inferred_preference!r}; expected {current_expected}"
            )
    status = "fail" if issues else "pass"
    return {
        "status": status,
        "issues": issues,
        "inferred_preference": output.inferred_preference,
        "mapped_attribute": attr,
        "mapped_direction": direction,
        "history_support": {
            "considered_examples": considered,
            "exact_matches": exact,
            "examples": history_expected,
        },
        "current_expected_set": current_expected,
        "verifiable": True,
    }


def verify_decision(
    case: NormalizedCase,
    dec: DecisionEvidenceContract,
    output: InferenceOutput,
    tentative_plan: dict[str, Any] | None = None,
    verification_enabled: bool = True,
    consistency_enabled: bool = True,
) -> dict[str, Any]:
    """Run both independent verification dimensions and return a structured result."""
    if not verification_enabled:
        return {
            "verification_enabled": False,
            "overall_passed": True,
            "constraint": {"passed": True, "violations": [], "skipped": True},
            "consistency": {"status": "skipped", "issues": [], "skipped": True},
            "rejection_reasons": [],
        }
    assigned = list(tentative_plan.get("assigned", output.assigned)) if tentative_plan else list(output.assigned)
    approver = tentative_plan.get("approver") if tentative_plan else None
    escalate = bool(tentative_plan.get("escalate", False)) if tentative_plan else False
    constraint = verify_constraints(case, dec, assigned, approver=approver, escalate=escalate)
    consistency = (
        verify_consistency(dec, output)
        if consistency_enabled
        else {"status": "skipped", "issues": [], "skipped": True}
    )
    rejection_reasons: list[str] = []
    rejection_reasons.extend(constraint.get("violations", []))
    if consistency.get("status") == "fail":
        rejection_reasons.extend(consistency.get("issues", []))
    return {
        "verification_enabled": True,
        "overall_passed": constraint["passed"] and consistency.get("status") != "fail",
        "constraint": constraint,
        "consistency": consistency,
        "rejection_reasons": rejection_reasons,
    }
