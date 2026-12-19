"""Tests for M3 evidence preservation, retrieval budgets, formats and M4 missingness."""
from __future__ import annotations

import json

import pytest
from ctr.score import view

from eida.adapters.challenge_input import ingest_case
from eida.core.contracts import PREFERENCE_ATTRIBUTES
from eida.engines.constraints import build_constraint_record
from eida.engines.context import build_operational_context
from eida.engines.evidence import (
    build_historical_evidence,
    render_evidence,
    render_evidence_compact,
    render_evidence_raw,
    render_evidence_structured,
)
from eida.tests.helpers import load_dev, prepare_case


def test_dec_has_exactly_six_sections_and_validates():
    tasks, cards, history = load_dev()
    task = tasks[0]
    _, _, dec, _, _, _, _ = prepare_case(task, cards[task["desk_id"]], history[task["desk_id"]])
    assert list(dec.to_dict().keys()) == [
        "decision_spec",
        "constraint_record",
        "candidate_record",
        "historical_evidence",
        "operational_context",
        "verification_requirements",
    ]
    assert len(dec.to_dict()) == 6
    dec.validate()
    dec.decision_spec.headcount = 999
    with pytest.raises(ValueError):
        dec.validate()


def test_historical_evidence_preserves_all_five_attributes_and_provenance():
    tasks, cards, history = load_dev()
    task = tasks[0]
    _, _, dec, _, ev, _, _ = prepare_case(
        task, cards[task["desk_id"]], history[task["desk_id"]], k=12
    )
    assert ev.examples
    assert len(ev.selected_refs) == len(ev.examples)
    for ex in ev.examples:
        assert ex.evidence_ref in ev.selected_refs
        assert ex.approved_assigned
        assert ex.provenance["source"] == "desk_history"
        assert ex.provenance["task_id"] == ex.task_id
        assert ex.candidates
        for c in ex.candidates:
            for attr in PREFERENCE_ATTRIBUTES:
                assert hasattr(c, attr)
                assert getattr(c, attr) is not None
            assert isinstance(c.chosen, bool)
            assert isinstance(c.eligible, bool)
        assert any(c.chosen for c in ex.candidates)
        assert {c.person_id for c in ex.candidates if c.chosen} == set(ex.approved_assigned)


def test_retrieval_budget_is_respected_and_escalated_history_skipped():
    tasks, cards, history = load_dev()
    task = tasks[0]
    card = cards[task["desk_id"]]
    vis_h = [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]]
    case = ingest_case(view(task, "full"), card, vis_h, [])
    full = build_historical_evidence(case, 12)
    assert not any(
        item["answer"]["escalate"] for item in []
    )  # documented expectation: escalation skipped
    for budget in (0, 1, 2, 3, 6):
        ev = build_historical_evidence(case, budget)
        assert len(ev.examples) == min(budget, full.total_available)
        assert ev.budget == budget
        assert len(ev.selected_refs) == len(ev.examples)
        if budget < full.total_available:
            assert any(s.get("reason") == "beyond_budget" for s in ev.skipped_refs)
    # Escalated history entries never become evidence examples.
    escalated_ids = {h["task_id"] for h in vis_h if h["answer"]["escalate"]}
    assert not any(ex.task_id in escalated_ids for ex in full.examples)


def test_evidence_formats_are_deterministic_and_preserve_columns():
    tasks, cards, history = load_dev()
    task = tasks[0]
    _, _, dec, _, ev, _, _ = prepare_case(
        task, cards[task["desk_id"]], history[task["desk_id"]], k=3
    )
    compact = render_evidence(ev.examples, "compact")
    structured = render_evidence(ev.examples, "structured")
    raw = render_evidence(ev.examples, "raw")
    assert compact == render_evidence_compact(ev.examples)
    assert structured == render_evidence_structured(ev.examples)
    assert raw == render_evidence_raw(ev.examples)
    for col in PREFERENCE_ATTRIBUTES:
        assert col in compact
    parsed = json.loads(structured)
    assert isinstance(parsed, list) and len(parsed) == len(ev.examples)
    for row in parsed:
        assert "evidence_ref" in row and "approved_assigned" in row
        for cand in row["candidates"]:
            for col in PREFERENCE_ATTRIBUTES:
                assert col in cand
    raw_parsed = json.loads(raw)
    assert isinstance(raw_parsed, list) and len(raw_parsed) == len(ev.examples)
    assert "roster" in raw_parsed[0] and "approved_plan" in raw_parsed[0]
    # Deterministic repeated builds.
    _, _, _, _, ev2, _, _ = prepare_case(
        task, cards[task["desk_id"]], history[task["desk_id"]], k=3
    )
    assert render_evidence(ev2.examples, "structured") == structured


def test_missing_context_is_explicit_not_silent():
    tasks, cards, history = load_dev()
    task = tasks[0]
    card = cards[task["desk_id"]]

    off = ingest_case(view(task, "off"), card,
                      [view(h, "off", keep_answer=True) for h in history[task["desk_id"]]], [])
    off_ctx = build_operational_context(off.request, off.roster, off.maya)
    m = off_ctx.missingness
    assert m["maya_block_present"] is False
    assert m["people_context_present"] is False
    assert m["approver_context_present"] is False
    assert m["any_human_context_missing"] is True
    assert len(m["confirmed_hours_fallback_ids"]) == len(off.roster)
    assert set(m["confirmed_hours_fallback_ids"]) == {p.person_id for p in off.roster}
    for p in off.roster:
        sig = off_ctx.person_signals[p.person_id]
        assert sig.confirmed_hours == p.hours_this_week
        assert sig.confirmed_hours_source == "hr_fallback"
        assert sig.task_fit == 0.5 and sig.task_fit_source == "default_0.5"
        assert sig.andon_open is False

    on = ingest_case(view(task, "on"), card,
                     [view(h, "on", keep_answer=True) for h in history[task["desk_id"]]], [])
    on_ctx = build_operational_context(on.request, on.roster, on.maya)
    assert on_ctx.missingness["people_context_present"] is True
    assert on_ctx.missingness["approver_context_present"] is False
    assert on_ctx.missingness["any_human_context_missing"] is True
    assert on_ctx.desk_signals.source == "missing"
    for p in on.roster:
        assert on_ctx.person_signals[p.person_id].confirmed_hours_source == "maya_people"

    full = ingest_case(view(task, "full"), card,
                       [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]], [])
    full_ctx = build_operational_context(full.request, full.roster, full.maya)
    assert full_ctx.missingness["people_context_present"] is True
    assert full_ctx.missingness["approver_context_present"] is True
    assert full_ctx.desk_signals.source == "maya_approver"
    assert full_ctx.desk_signals.team_lead_max_headcount is not None


def test_history_with_missing_context_still_preserves_preference_columns():
    tasks, cards, history = load_dev()
    task = tasks[0]
    _, _, _, _, ev, _, _ = prepare_case(
        task, cards[task["desk_id"]], history[task["desk_id"]], arm="off", k=3
    )
    for ex in ev.examples:
        for c in ex.candidates:
            for attr in PREFERENCE_ATTRIBUTES:
                assert getattr(c, attr) is not None
            assert c.attribute_sources["confirmed_hours"] in {"maya_people", "hr_fallback"}
