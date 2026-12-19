"""End-to-end EIDA integration tests through orchestrator, provenance and ctr.run contract."""
from __future__ import annotations

import copy
import json

from ctr.score import load_split, review, run as score_run, view
from eida.adapters.challenge_output import validate_plan
from eida.core.orchestration import EIDAOrchestrator
from eida.observability.provenance import ProvenanceLogger, load_records, summarize_provenance
from eida.tests.helpers import (
    config,
    first_open_task,
    load_dev,
    make_orchestrator,
    prepare_case,
    valid_response,
)


def test_model_correct_selection_passes_reviewer_and_emits_full_provenance(tmp_path):
    tasks, cards, history = load_dev()
    task, card, visible, case, dec, ctx, ev, cr, cand = first_open_task(tasks, cards, history, 1)
    answer = task["answer"]
    response = valid_response(
        answer["assigned"], preference="unknown",
        evidence_refs=[ev.selected_refs[0]], sufficient=True,
    )
    cfg = config()
    orch, client, prov_path = make_orchestrator(cfg, [response], tmp_path)
    desk_hist = [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]]
    plan = orch.run(view(task, "full"), card, desk_hist, [])
    assert not validate_plan(plan)
    ok, notes = review(task, card, plan)
    assert ok, notes
    assert plan["assigned"] == sorted(answer["assigned"])
    assert plan["approver"] == answer["approver"]
    assert client.calls == 1
    records = load_records(prov_path)
    assert len(records) == 1
    rec = records[0]
    assert rec["schema"] == "eida.provenance.v1"
    assert rec["outcome_source"] == "model_only"
    assert rec["inference"]["inferred_preference"] == "unknown"
    assert rec["inference"]["sufficient"] is True
    assert rec["dec"] is not None and len(rec["dec"]) == 6
    for section in (
        "decision_spec", "constraint_record", "candidate_record",
        "historical_evidence", "operational_context", "verification_requirements",
    ):
        assert section in rec["dec"]
    assert rec["dec"]["historical_evidence"]["examples"]
    assert rec["metrics"]["tokens"]["model_calls"] == 1
    assert rec["metrics"]["tokens"]["total_tokens"] > 0
    assert rec["metrics"]["tokens"]["estimated_cost_usd"] == 0.0
    assert "M1" in rec["metrics"]["modules"]
    assert "M4" in rec["metrics"]["modules"]
    assert "M2" in rec["metrics"]["modules"]
    assert "M3" in rec["metrics"]["modules"]
    assert "M5_model_call" in rec["metrics"]["modules"]
    assert "M6" in rec["metrics"]["modules"]
    assert "M7" in rec["metrics"]["modules"]
    assert rec["total_latency_ms"] >= 0
    assert rec["model_calls"][0]["usage_reported"] is True


def test_deterministic_paths_repeat_identically(tmp_path):
    tasks, cards, history = load_dev()
    task, card, visible, case, dec, ctx, ev, cr, cand = first_open_task(tasks, cards, history, 1)
    n = task["request"]["headcount"]
    assigned = cr.eligible_ids[:n]
    response = valid_response(assigned, preference="unknown",
                              evidence_refs=ev.selected_refs[:1], sufficient=True)
    desk_hist = [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]]

    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    orch_a, _, prov_a = make_orchestrator(config(), [response], tmp_path / "a")
    plan_a = orch_a.run(visible, card, desk_hist, [])
    orch_b, _, prov_b = make_orchestrator(config(), [response], tmp_path / "b")
    plan_b = orch_b.run(visible, card, desk_hist, [])
    assert plan_a == plan_b
    rec_a = load_records(prov_a)[0]
    rec_b = load_records(prov_b)[0]
    assert rec_a["dec"] == rec_b["dec"]
    assert rec_a["plan"] == rec_b["plan"]
    assert rec_a["outcome_source"] == rec_b["outcome_source"]
    for module in ("M1", "M2", "M3", "M4", "M6", "M7"):
        assert rec_a["metrics"]["modules"][module]["calls"] == rec_b["metrics"]["modules"][module]["calls"]
    # Deterministic dry fallback across arms also identical.
    for arm in ("off", "on", "full"):
        vis = view(task, arm)
        hist_arm = [view(h, arm, keep_answer=True) for h in history[task["desk_id"]]]
        o1 = EIDAOrchestrator(config=config(dry=True, provenance_path=None))
        o2 = EIDAOrchestrator(config=config(dry=True, provenance_path=None))
        assert o1.run(vis, card, hist_arm, []) == o2.run(vis, card, hist_arm, [])


def test_ctr_score_run_contract_with_eida_dry_drafter():
    tasks, cards, history = load_dev()
    cfg = config(dry=True, provenance_path=None)
    orchestrator = EIDAOrchestrator(config=cfg)

    def drafter(task, card, desk_history, notes):
        return orchestrator.run(task, card, desk_history, notes)

    rows, summary = score_run(
        tasks[:3], cards, history, drafter, max_revisions=0, arm="full"
    )
    assert len(rows) == 3
    assert set(summary) == {
        "tasks", "right_first_time", "mean_correction_rounds",
        "unresolved", "escalation_cases_first_time",
    }
    assert summary["tasks"] == 3
    for row in rows:
        assert isinstance(row["first_pass"], bool)


def test_all_dev_arms_produce_schema_valid_plans_without_crashes():
    tasks, cards, history = load_dev()
    for arm in ("off", "on", "full"):
        orch = EIDAOrchestrator(config=config(dry=True, provenance_path=None))
        for task in tasks[:25]:
            vis = view(task, arm)
            desk_hist = [view(h, arm, keep_answer=True) for h in history[task["desk_id"]]]
            plan = orch.run(vis, cards[task["desk_id"]], desk_hist, [])
            assert not validate_plan(plan), (arm, task["task_id"], plan)
            if arm == "full" and task["answer"]["escalate"]:
                assert plan["escalate"] is True
                assert plan["approver"] == cards[task["desk_id"]]["escalation_owner"]
                assert plan["assigned"] == []


def test_malformed_task_returns_safe_flagged_plan_and_provenance(tmp_path):
    tasks, cards, _ = load_dev()
    task = copy.deepcopy(tasks[0])
    card = cards[task["desk_id"]]
    task["answer"] = {"assigned": [], "approver": "team_lead", "escalate": False}
    prov_path = tmp_path / "prov.jsonl"
    orch = EIDAOrchestrator(
        config=config(), client=None, provenance_logger=ProvenanceLogger(str(prov_path))
    )
    plan = orch.run(task, card, [], [])
    assert plan == {"assigned": [], "approver": card["escalation_owner"], "escalate": True}
    assert not validate_plan(plan)
    rec = load_records(prov_path)[0]
    assert rec["outcome_source"] == "schema_error"
    assert rec["dec"] is None
    assert "answer" in rec["error"]


def test_provenance_summary_separates_model_only_repair_and_fallback(tmp_path):
    tasks, cards, history = load_dev()
    task, card, visible, case, dec, ctx, ev, cr, cand = first_open_task(tasks, cards, history, 1)
    n = task["request"]["headcount"]
    assigned = cr.eligible_ids[:n]
    ref = ev.selected_refs[0]
    good = valid_response(assigned, preference="unknown", evidence_refs=[ref], sufficient=True)

    (tmp_path / "model").mkdir()
    (tmp_path / "fallback").mkdir()
    desk_hist = [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]]
    orch1, _, prov1 = make_orchestrator(config(), [good], tmp_path / "model")
    orch1.run(visible, card, desk_hist, [])
    orch2, _, prov2 = make_orchestrator(config(max_parse_repairs=0), ["bad"], tmp_path / "fallback")
    orch2.run(visible, card, desk_hist, [])
    records = load_records(prov1) + load_records(prov2)
    summary = summarize_provenance(records)
    assert summary["records"] == 2
    assert summary["outcome_sources"] == {"model_only": 1, "fallback": 1}
    assert summary["total_tokens"] > 0
    assert summary["model_calls"] == 2
    assert summary["tokens_per_record"] > 0
