"""Tests for M6 independent constraint and institutional consistency verification."""
from __future__ import annotations

import itertools

from ctr.score import view
from eida.core.contracts import (
    Candidate,
    CandidateRecord,
    ConstraintRecord,
    DecisionEvidenceContract,
    DecisionSpec,
    DeskSignals,
    EscalationDecision,
    EvidenceCandidate,
    HistoricalEvidence,
    HistoricalExample,
    OperationalContext,
    VerificationRequirements,
)
from eida.core.decision import InferenceOutput
from eida.engines.verification import (
    _expected_top_set,
    independent_eligibility_problems,
    verify_consistency,
    verify_constraints,
    verify_decision,
)
from eida.observability.provenance import load_records, summarize_provenance
from eida.tests.helpers import (
    config,
    first_open_task,
    load_dev,
    make_orchestrator,
    prepare_case,
    valid_response,
)


def _cand(pid, *, hours, rate, rest, grade, fit):
    return Candidate(
        person_id=pid, grade=grade, clearance=0, hourly_rate=rate,
        hours_this_week=hours, confirmed_hours=hours, rest_hours=rest,
        task_fit=fit, on_leave=False, deployable=True, andon_open=False,
        consult=False, certificates={}, attribute_sources={},
    )


def _synthetic_dec():
    cand_a = _cand("A", hours=8, rate=10, rest=10, grade=1, fit=0.9)
    cand_b = _cand("B", hours=4, rate=20, rest=20, grade=3, fit=0.5)
    ev_a = EvidenceCandidate(
        person_id="A", confirmed_hours=8, hourly_rate=10, rest_hours=10,
        grade=1, task_fit=0.9, chosen=False, eligible=True,
    )
    ev_b = EvidenceCandidate(
        person_id="B", confirmed_hours=4, hourly_rate=20, rest_hours=20,
        grade=3, task_fit=0.5, chosen=True, eligible=True,
    )
    ref = "history:D:H1#0"
    example = HistoricalExample(
        evidence_ref=ref, desk_id="D", task_id="H1",
        request={"role": "worker", "shift_start": "2027-01-01T06:00", "shift_hours": 6, "headcount": 1},
        candidates=[ev_a, ev_b], approved_assigned=["B"],
        provenance={"source": "desk_history"},
    )
    dec = DecisionEvidenceContract(
        decision_spec=DecisionSpec(action="staff_shift", role="worker", headcount=1, objective="test"),
        constraint_record=ConstraintRecord(
            hard_rules={}, evaluation_outcomes={}, eligible_ids=["A", "B"],
            escalation=EscalationDecision(False, None, "owner", 2, 1), approver_rule={},
        ),
        candidate_record=CandidateRecord(
            eligible_ids=["A", "B"], excluded_ids=[],
            eligible_pool=[cand_a, cand_b], prompt_pool=[cand_a, cand_b],
        ),
        historical_evidence=HistoricalEvidence(
            examples=[example], budget=1, total_available=1,
            selected_refs=[ref], skipped_refs=[], retrieval_strategy="test",
        ),
        operational_context=OperationalContext(
            person_signals={}, desk_signals=DeskSignals(), availability={},
            missingness={}, notes=[],
        ),
        verification_requirements=VerificationRequirements(
            validity_checks=[], consistency_checks=[],
        ),
    )
    dec.validate()
    return dec, ref


def test_consistency_pass_when_preference_supported_and_selection_matches():
    dec, ref = _synthetic_dec()
    out = InferenceOutput(
        inferred_preference="fewest_confirmed_hours",
        evidence_refs=[ref], assigned=["B"], rationale="B has fewest hours",
        sufficient=True, confidence=0.9,
    )
    res = verify_consistency(dec, out)
    assert res["status"] == "pass"
    assert res["mapped_attribute"] == "confirmed_hours"
    assert res["mapped_direction"] == "asc"
    assert res["history_support"]["exact_matches"] == 1
    assert res["current_expected_set"] == ["B"]


def test_consistency_fails_on_unsupported_preference_and_selection_mismatch():
    dec, ref = _synthetic_dec()
    # Preference reproduces history (B has highest grade) but selection A does not match it.
    out = InferenceOutput(
        inferred_preference="highest_grade", evidence_refs=[ref],
        assigned=["A"], rationale="wrong selection", sufficient=True,
    )
    res = verify_consistency(dec, out)
    assert res["status"] == "fail"
    assert any("does not match inferred preference" in i for i in res["issues"])

    # Preference label lowest_hourly_rate is not supported by history (B approved, A cheapest).
    out2 = InferenceOutput(
        inferred_preference="lowest_hourly_rate", evidence_refs=[ref],
        assigned=["B"], rationale="unsupported", sufficient=True,
    )
    res2 = verify_consistency(dec, out2)
    assert res2["status"] == "fail"
    assert any("not supported by" in i for i in res2["issues"])


def test_consistency_unknown_state_is_allowed_without_forcing_five_habits():
    dec, ref = _synthetic_dec()
    out = InferenceOutput(
        inferred_preference="unknown", evidence_refs=[ref],
        assigned=["A"], rationale="not enough evidence", sufficient=False,
    )
    res = verify_consistency(dec, out)
    assert res["status"] == "unknown"
    assert res["verifiable"] is False
    assert res["issues"] == []


def test_consistency_fails_invalid_missing_evidence_refs_even_when_preference_unknown():
    dec, ref = _synthetic_dec()
    bad_ref = InferenceOutput(
        inferred_preference="unknown", evidence_refs=["history:BOGUS#9"],
        assigned=["B"], rationale="r", sufficient=True,
    )
    assert verify_consistency(dec, bad_ref)["status"] == "fail"
    missing_ref = InferenceOutput(
        inferred_preference="unknown", evidence_refs=[],
        assigned=["B"], rationale="r", sufficient=True,
    )
    res = verify_consistency(dec, missing_ref)
    assert res["status"] == "fail"
    assert any("no evidence_refs" in i for i in res["issues"])


def _fixture():
    tasks, cards, history = load_dev()
    return first_open_task(tasks, cards, history, min_eligible_extra=1)


def test_constraint_verification_detects_ineligible_wrong_approver_and_headcount():
    task, card, visible, case, dec, ctx, ev, cr, cand = _fixture()
    chosen = cr.eligible_ids[: task["request"]["headcount"]]
    from eida.engines.approval import route_approver
    people = [case.roster_by_id[pid] for pid in chosen]
    approver, _, _ = route_approver(case.card, case.request, people, ctx)
    good = verify_constraints(case, dec, chosen, approver=approver, escalate=False)
    assert good["passed"] is True and not good["violations"]

    # Ineligible roster member
    ineligible = next(
        (p for p in case.roster if independent_eligibility_problems(case, p)),
        None,
    )
    assert ineligible is not None
    bad = verify_constraints(
        case, dec, chosen[:-1] + [ineligible.person_id], approver=approver, escalate=False
    )
    assert bad["passed"] is False
    assert any(ineligible.person_id in v and "ineligible" in v for v in bad["violations"])

    wrong_approver = verify_constraints(
        case, dec, chosen, approver="head_of_unit" if approver != "head_of_unit" else "team_lead",
        escalate=False,
    )
    assert wrong_approver["passed"] is False
    assert any("approver should be" in v for v in wrong_approver["violations"])

    wrong_count = verify_constraints(
        case, dec, chosen[:-1], approver=approver, escalate=False
    )
    assert wrong_count["passed"] is False
    assert any("headcount mismatch" in v for v in wrong_count["violations"])


def test_escalation_constraint_verification():
    tasks, cards, history = load_dev()
    task = next(t for t in tasks if t["request"].get("waiver_requested"))
    card = cards[task["desk_id"]]
    visible, case, dec, *_ = prepare_case(task, card, history[task["desk_id"]], k=3)
    owner = card["escalation_owner"]
    ok = verify_constraints(case, dec, [], approver=owner, escalate=True)
    assert ok["passed"] is True
    wrong_owner = verify_constraints(case, dec, [], approver="team_lead", escalate=True)
    assert wrong_owner["passed"] is False
    assigned_someone = verify_constraints(case, dec, [case.roster[0].person_id], approver=owner, escalate=True)
    assert assigned_someone["passed"] is False


def test_verification_disabled_returns_skipped():
    task, card, visible, case, dec, ctx, ev, cr, cand = _fixture()
    n = task["request"]["headcount"]
    assigned = cr.eligible_ids[:n]
    out = InferenceOutput(
        inferred_preference="lowest_hourly_rate", evidence_refs=ev.selected_refs[:1],
        assigned=assigned, rationale="r", sufficient=True,
    )
    res = verify_decision(
        case, dec, out, tentative_plan={"assigned": sorted(assigned), "approver": "team_lead", "escalate": False},
        verification_enabled=False, consistency_enabled=True,
    )
    assert res["verification_enabled"] is False
    assert res["overall_passed"] is True
    assert res["constraint"]["skipped"] is True
    assert res["consistency"]["status"] == "skipped"


def _inconsistent_selection(dec, n):
    """Pick a selection guaranteed not to match the highest_grade preference."""
    pool = dec.candidate_record.eligible_pool
    expected = set(_expected_top_set(pool, "grade", "desc", n))
    candidates = []
    for combo in itertools.combinations([c.person_id for c in pool], n):
        if set(combo) != expected:
            candidates.append(list(combo))
            break
    assert candidates, "need an alternative selection to test verification rejection"
    return candidates[0], expected


def test_verification_rejection_recovery_and_detection_tracking(tmp_path):
    task, card, visible, case, dec, ctx, ev, cr, cand = _fixture()
    n = task["request"]["headcount"]
    bad_assignment, expected = _inconsistent_selection(dec, n)
    ref = ev.selected_refs[0]
    first = valid_response(
        bad_assignment, preference="highest_grade", evidence_refs=[ref], sufficient=True
    )
    second = valid_response(
        bad_assignment, preference="unknown", evidence_refs=[ref], sufficient=True
    )
    cfg = config(max_verification_repairs=1, verification_enabled=True)
    orch, client, prov_path = make_orchestrator(cfg, [first, second], tmp_path)
    vis_hist = [view(h, "full", keep_answer=True) for h in []]  # placeholder replaced below
    # Pass actual history for the desk.
    tasks, cards, history = load_dev()
    desk_hist = [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]]
    plan = orch.run(visible, card, desk_hist, [])
    assert client.calls == 2
    assert plan["assigned"] == sorted(bad_assignment)
    rec = load_records(prov_path)[0]
    assert rec["outcome_source"] == "repaired"
    assert rec["flags"]["verification_detected"] is True
    assert rec["flags"]["verification_rejected"] is True
    assert rec["flags"]["verification_recovered"] is True
    assert rec["flags"]["verification_detect_count"] == 1
    assert rec["flags"]["verification_reject_count"] == 1
    assert rec["flags"]["verification_recover_count"] == 1
    assert rec["verification"]["consistency"]["status"] == "unknown"
    summary = summarize_provenance([rec])
    assert summary["verification_detected"] == 1
    assert summary["verification_rejected"] == 1
    assert summary["verification_recovered"] == 1


def test_consistency_failure_does_not_override_m5_authority_when_no_repair_budget(tmp_path):
    task, card, visible, case, dec, ctx, ev, cr, cand = _fixture()
    n = task["request"]["headcount"]
    bad_assignment, _ = _inconsistent_selection(dec, n)
    ref = ev.selected_refs[0]
    response = valid_response(
        bad_assignment, preference="highest_grade", evidence_refs=[ref], sufficient=True
    )
    cfg = config(max_verification_repairs=0, verification_enabled=True)
    orch, client, prov_path = make_orchestrator(cfg, [response], tmp_path)
    _, _, history = load_dev()
    desk_hist = [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]]
    plan = orch.run(visible, card, desk_hist, [])
    assert client.calls == 1
    # Model selection is kept, flagged as unresolved inconsistency (M6 does not select).
    assert plan["assigned"] == sorted(bad_assignment)
    rec = load_records(prov_path)[0]
    assert rec["flags"]["verification_detected"] is True
    assert rec["flags"]["verification_rejected"] is True
    assert rec["flags"]["verification_recovered"] is False
    assert rec["flags"]["consistency_unresolved_failure"] is True
