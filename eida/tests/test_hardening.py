"""Phase 4 hardening tests: env config, E4 relaxed pool, approver strictness, hidden script."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ctr.score import view
from eida.adapters.challenge_input import ingest_case
from eida.adapters.challenge_output import validate_plan
from eida.core.configuration import EIDAConfig
from eida.engines.approval import route_approver
from eida.engines.constraints import build_constraint_record
from eida.engines.context import build_operational_context
from eida.engines.verification import verify_constraints
from eida.tests.helpers import ROOT, config, load_dev, make_orchestrator, prepare_case, valid_response


def test_env_config_parses_switches_and_redacts_key(monkeypatch):
    monkeypatch.setenv("CTR_BASE_URL", "http://example.test/v1/")
    monkeypatch.setenv("CTR_MODEL", "fixed-open-model")
    monkeypatch.setenv("CTR_API_KEY", "super-secret")
    monkeypatch.setenv("CTR_HISTORY", "4")
    monkeypatch.setenv("CTR_DRY", "0")
    monkeypatch.setenv("EIDA_EVIDENCE_FORMAT", "structured")
    monkeypatch.setenv("EIDA_CONTEXT_PLACEMENT", "in_prompt")
    monkeypatch.setenv("EIDA_RELAXED_PROMPT_POOL", "1")
    monkeypatch.setenv("EIDA_VERIFICATION", "false")
    monkeypatch.setenv("EIDA_CONSISTENCY_VERIFICATION", "0")
    monkeypatch.setenv("EIDA_ADAPTIVE", "conditional")
    monkeypatch.setenv("EIDA_MAX_PARSE_REPAIRS", "0")
    monkeypatch.setenv("EIDA_MAX_VERIFICATION_REPAIRS", "2")
    monkeypatch.setenv("EIDA_MAX_TOTAL_MODEL_CALLS", "3")
    monkeypatch.setenv("EIDA_PROVENANCE_PATH", "none")
    cfg = EIDAConfig.from_env()
    assert cfg.base_url == "http://example.test/v1"
    assert cfg.model == "fixed-open-model"
    assert cfg.history_k == 4
    assert cfg.dry is False
    assert cfg.evidence_format == "structured"
    assert cfg.context_placement == "in_prompt"
    assert cfg.relaxed_prompt_pool is True
    assert cfg.verification_enabled is False
    assert cfg.consistency_enabled is False
    assert cfg.adaptive_mode == "conditional"
    assert cfg.max_parse_repairs == 0
    assert cfg.max_verification_repairs == 2
    assert cfg.max_total_model_calls == 3
    assert cfg.provenance_path is None
    snap = cfg.to_dict()
    assert snap["api_key"] == "***"
    assert "super-secret" not in json.dumps(snap)
    monkeypatch.setenv("EIDA_EVIDENCE_FORMAT", "bogus")
    with pytest.raises(ValueError):
        EIDAConfig.from_env()


def test_e4_relaxed_pool_widens_prompt_only_and_strict_authority_blocks(monkeypatch, tmp_path):
    tasks, cards, history = load_dev()
    # Find a dev task where relaxed human-context gates add a prompt candidate.
    chosen = None
    for task in tasks:
        if task["answer"]["escalate"] or task["request"]["headcount"] < 2:
            continue
        card = cards[task["desk_id"]]
        visible, case, dec, ctx, ev, cr, cand = prepare_case(
            task, card, history[task["desk_id"]], k=2
        )
        if cr.escalation.required:
            continue
        _, relaxed = build_constraint_record(
            case.card, case.request, case.roster, ctx, "pre_filter", True
        )
        if len(relaxed.prompt_pool) > len(cand.prompt_pool):
            chosen = (task, card, visible, case, dec, ctx, ev, cr, cand, relaxed)
            break
    assert chosen is not None
    task, card, visible, case, dec, ctx, ev, cr, cand, relaxed = chosen
    assert relaxed.eligible_ids == cr.eligible_ids
    relaxed_only = [c for c in relaxed.prompt_pool if c.person_id not in {x.person_id for x in cand.prompt_pool}]
    assert relaxed_only
    extra_ids = {c.person_id for c in relaxed_only}
    base_ids = {c.person_id for c in cand.prompt_pool}
    assert base_ids.isdisjoint(extra_ids)
    # E4 ablation prompt pool is wider but M6 constraint verification rejects the extra ID.
    n = task["request"]["headcount"]
    bad_assigned = [next(iter(extra_ids))] + cr.eligible_ids[: n - 1]
    bad_plan = {
        "assigned": sorted(bad_assigned),
        "approver": route_approver(
            case.card, case.request,
            [case.roster_by_id[pid] for pid in bad_assigned], ctx
        )[0],
        "escalate": False,
    }
    res = verify_constraints(
        case, dec, bad_assigned, approver=bad_plan["approver"], escalate=False
    )
    assert res["passed"] is False
    assert any("ineligible" in v for v in res["violations"])


def test_verification_flags_missing_approver():
    tasks, cards, history = load_dev()
    task = next(t for t in tasks if not t["answer"]["escalate"] and t["request"].get("waiver_requested") is False)
    card = cards[task["desk_id"]]
    visible, case, dec, ctx, ev, cr, cand = prepare_case(
        task, card, history[task["desk_id"]], k=2
    )
    if cr.escalation.required:
        res = verify_constraints(case, dec, [], approver=None, escalate=True)
        assert res["passed"] is False
    else:
        n = task["request"]["headcount"]
        chosen = cr.eligible_ids[:n]
        res = verify_constraints(case, dec, chosen, approver=None, escalate=False)
        assert res["passed"] is False
        assert any("approver should be" in v for v in res["violations"])


def test_hidden_prediction_script_is_dry_safe_and_refuses_overwrite(tmp_path):
    out = tmp_path / "predictions_hidden.jsonl"
    prov = tmp_path / "hidden_prov.jsonl"
    env = dict(os.environ)
    env.update({
        "CTR_DRY": "1",
        "EIDA_PROVENANCE_PATH": str(prov),
        "CTR_BASE_URL": "http://mock.invalid/v1",
        "CTR_MODEL": "mock",
    })
    cmd = [
        sys.executable, "-m", "eida.scripts.predict_hidden",
        "--tasks", str(ROOT / "data/tasks_dev.jsonl"),
        "--desks", str(ROOT / "data/desks_dev.jsonl"),
        "--history", str(ROOT / "data/history_dev.jsonl"),
        "--out", str(out),
        "--arm", "full",
        "--limit", "2",
    ]
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(x) for x in out.read_text().splitlines() if x.strip()]
    assert len(lines) == 2
    for line in lines:
        assert set(line.keys()) == {"task_id", "assigned", "approver", "escalate"}
        assert not validate_plan({k: line[k] for k in ("assigned", "approver", "escalate")})
    # Second run must refuse to overwrite without --force.
    proc2 = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    assert proc2.returncode != 0
    assert "already exists" in (proc2.stderr + proc2.stdout)
