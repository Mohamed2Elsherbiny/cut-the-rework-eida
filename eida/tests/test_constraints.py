"""Unit tests for M2 formal constraints (eligibility only, no habit logic)."""
from __future__ import annotations

import copy
import datetime as dt

import pytest

from ctr.score import _problems, context_for, load_split, view
from eida.adapters.challenge_input import SchemaValidationError, ingest_case
from eida.core.configuration import EIDAConfig
from eida.engines.constraints import build_constraint_record, evaluate_person, evaluate_roster
from eida.engines.context import build_operational_context
from eida.tests.helpers import ROOT, config, load_dev, make_orchestrator, valid_response


def _setup(task, card, history=None, arm="full"):
    visible = view(task, arm)
    case = ingest_case(visible, card, history or [], [])
    ctx = build_operational_context(case.request, case.roster, case.maya)
    return visible, case, ctx


def test_eligibility_parity_with_challenge_scorer_on_dev():
    tasks, cards, _ = load_dev()
    checked = 0
    for task in tasks[:120]:
        card = cards[task["desk_id"]]
        for arm in ("off", "on", "full"):
            visible, case, ctx = _setup(task, card, arm=arm)
            cr, _ = build_constraint_record(case.card, case.request, case.roster, ctx, "pre_filter")
            req = task["request"]
            role = next(r for r in card["roles"] if r["name"] == req["role"])
            start = dt.datetime.fromisoformat(req["shift_start"])
            expected = [
                p["person_id"] for p in visible["roster"]
                if not _problems(card, role, p, start, req["shift_hours"], context_for(visible, p))
            ]
            assert cr.eligible_ids == expected
            checked += 1
    assert checked == 360


def test_specific_hard_gate_rejections():
    _, cards, _ = load_dev()
    task = load_dev()[0][0]
    card = cards[task["desk_id"]]
    _, case, ctx = _setup(task, card)
    role = case.card.role(case.request.role)
    base_person = copy.deepcopy(case.roster[0])

    # on leave
    p = copy.deepcopy(base_person)
    p.on_leave = True
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and "on leave" in out.problems

    # not deployable
    p = copy.deepcopy(base_person)
    p.deployable = False
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and "not deployable" in out.problems

    # missing required certificate
    p = copy.deepcopy(base_person)
    for cert in role.certs:
        p.certificates.pop(cert, None)
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and any("missing certificate" in x for x in out.problems)

    # expired certificate
    p = copy.deepcopy(base_person)
    for cert in role.certs:
        p.certificates[cert] = "2000-01-01"
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and any("expired" in x for x in out.problems)

    # clearance failure
    p = copy.deepcopy(base_person)
    p.clearance = role.min_clearance - 1
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and any("below role minimum" in x for x in out.problems)

    # weekly hours cap using confirmed hours
    p = copy.deepcopy(base_person)
    p.hours_this_week = 0
    p.person_id = base_person.person_id
    ctx.person_signals[p.person_id].confirmed_hours = case.card.rules["max_hours_per_week"]
    ctx.person_signals[p.person_id].confirmed_hours_source = "maya_people"
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and any("cap is" in x for x in out.problems)

    # rest below minimum
    p = copy.deepcopy(base_person)
    p.last_shift_dt = case.request.shift_dt - dt.timedelta(hours=1)
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and any("rest, minimum is" in x for x in out.problems)

    # open Andon
    p = copy.deepcopy(base_person)
    ctx.person_signals[p.person_id].andon_open = True
    ctx.person_signals[p.person_id].andon_source = "maya_people"
    out = evaluate_person(case.card, role, p, case.request, ctx)
    assert not out.eligible and any("open Andon" in x for x in out.problems)


def test_m2_has_no_preference_ranking_and_preserves_roster_order():
    tasks, cards, _ = load_dev()
    task = tasks[0]
    card = cards[task["desk_id"]]
    visible, case, ctx = _setup(task, card)
    outcomes, eligible_ids = evaluate_roster(case.card, case.request, case.roster, ctx)
    expected = [p.person_id for p in case.roster if outcomes[p.person_id].eligible]
    assert eligible_ids == expected
    # Permuting roster changes prompt order only by input order; eligibility set unchanged.
    shuffled = list(reversed(case.roster))
    _, eligible_shuffled = evaluate_roster(case.card, case.request, shuffled, ctx)
    assert set(eligible_shuffled) == set(eligible_ids)
    assert eligible_shuffled == [p.person_id for p in shuffled if outcomes[p.person_id].eligible]


def test_enterable_pool_includes_all_eligible_without_habit_filtering():
    tasks, cards, _ = load_dev()
    found = False
    for task in tasks:
        card = cards[task["desk_id"]]
        visible, case, ctx = _setup(task, card)
        cr, cand = build_constraint_record(case.card, case.request, case.roster, ctx, "pre_filter")
        if not cr.escalation.required and len(cr.eligible_ids) > task["request"]["headcount"]:
            assert [c.person_id for c in cand.eligible_pool] == cr.eligible_ids
            assert len(cand.eligible_pool) == len(cr.eligible_ids)
            assert set(cand.preference_attributes) == {
                "confirmed_hours", "hourly_rate", "rest_hours", "grade", "task_fit"
            }
            found = True
            break
    assert found


def test_m1_rejects_task_with_answer_leakage():
    tasks, cards, _ = load_dev()
    task = copy.deepcopy(tasks[0])
    task["answer"] = {"assigned": [], "approver": "team_lead", "escalate": False}
    with pytest.raises(SchemaValidationError):
        ingest_case(task, cards[task["desk_id"]], [], [])


def test_m1_rejects_malformed_task_and_skips_bad_history():
    tasks, cards, history = load_dev()
    task = tasks[0]
    card = cards[task["desk_id"]]
    bad_task = copy.deepcopy(view(task, "full"))
    del bad_task["request"]["role"]
    with pytest.raises(SchemaValidationError):
        ingest_case(bad_task, card, [], [])
    good_hist = [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]]
    mixed = good_hist[:2] + [{"task_id": "bad", "request": {"role": "nope"}}] + good_hist[2:3]
    case = ingest_case(view(task, "full"), card, mixed, [])
    assert len(case.history) == 3
    assert len(case.history_warnings) == 1
