"""Unit tests for deterministic escalation and approver routing."""
from __future__ import annotations

import datetime as dt

from ctr.score import load_split, required_approver, view
from eida.adapters.challenge_input import ingest_case
from eida.engines.approval import route_approver
from eida.engines.constraints import build_constraint_record
from eida.engines.context import build_operational_context
from eida.tests.helpers import ROOT, load_dev


def _case_for(task, card, arm="full"):
    visible = view(task, arm)
    case = ingest_case(visible, card, [], [])
    ctx = build_operational_context(case.request, case.roster, case.maya)
    return visible, case, ctx


def test_waiver_escalates_to_card_owner_and_assigns_nobody():
    tasks, cards, _ = load_dev()
    task = next(t for t in tasks if t["request"].get("waiver_requested"))
    card = cards[task["desk_id"]]
    _, case, ctx = _case_for(task, card)
    cr, _ = build_constraint_record(case.card, case.request, case.roster, ctx, "pre_filter")
    assert cr.escalation.required is True
    assert cr.escalation.reason == "waiver_requested"
    assert cr.escalation.owner == card["escalation_owner"]


def test_insufficient_eligible_escalates_for_defence_owner():
    tasks, cards, _ = load_dev()
    found = False
    for task in tasks:
        card = cards[task["desk_id"]]
        if card.get("family") != "defence":
            continue
        _, case, ctx = _case_for(task, card)
        cr, _ = build_constraint_record(case.card, case.request, case.roster, ctx, "pre_filter")
        if cr.escalation.reason == "insufficient_eligible":
            assert cr.escalation.owner == card["escalation_owner"] == "duty_officer"
            assert cr.escalation.eligible_count < case.request.headcount
            found = True
            break
    assert found


def test_escalation_parity_on_dev_full_arm():
    tasks, cards, _ = load_dev()
    checked = 0
    for task in tasks:
        card = cards[task["desk_id"]]
        visible, case, ctx = _case_for(task, card, "full")
        cr, _ = build_constraint_record(case.card, case.request, case.roster, ctx, "pre_filter")
        req = task["request"]
        role = next(r for r in card["roles"] if r["name"] == req["role"])
        start = dt.datetime.fromisoformat(req["shift_start"])
        from ctr.score import _problems, context_for
        ok = [p["person_id"] for p in visible["roster"]
              if not _problems(card, role, p, start, req["shift_hours"], context_for(visible, p))]
        expected = bool(req.get("waiver_requested")) or len(ok) < req["headcount"]
        # Compare decisions (reason may differ only in precedence; waiver is first).
        assert cr.escalation.required == expected
        if expected and req.get("waiver_requested"):
            assert cr.escalation.reason == "waiver_requested"
        checked += 1
    assert checked == 240


def test_approver_routing_parity_across_arms():
    tasks, cards, _ = load_dev()
    checked = 0
    for task in tasks[:100]:
        card = cards[task["desk_id"]]
        for arm in ("off", "on", "full"):
            visible, case, ctx = _case_for(task, card, arm)
            ids = task["answer"]["assigned"]
            chosen = [p for p in case.roster if p.person_id in set(ids)]
            if len(chosen) != len(ids) or not chosen:
                continue
            our, why, details = route_approver(case.card, case.request, chosen, ctx)
            raw_people = [p for p in visible["roster"] if p["person_id"] in set(ids)]
            expected, _ = required_approver(card, task["request"], raw_people, visible)
            assert our == expected
            assert details["approver_context_available"] == (arm == "full")
            checked += 1
    assert checked > 200


def test_out_of_hours_and_consult_approver_rules():
    tasks, cards, _ = load_dev()
    found = False
    for task in tasks:
        card = cards[task["desk_id"]]
        visible, case, ctx = _case_for(task, card, "full")
        for person in case.roster:
            sig = ctx.person_signals[person.person_id]
            if sig.consult:
                approver, why, details = route_approver(
                    case.card, case.request, [person], ctx
                )
                if details["rule_applied"] == "consult_requires_desk_manager":
                    assert approver == "desk_manager"
                    assert details["plan_cost"] <= details["team_lead_limit"]
                    found = True
                    break
        if found:
            break
    assert found
