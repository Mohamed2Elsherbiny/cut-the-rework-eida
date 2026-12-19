"""Shared test helpers for EIDA tests (no network required)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from ctr.score import load_split, view
from eida.core.configuration import EIDAConfig
from eida.observability.provenance import ProvenanceLogger
from eida.models.client import ChatResult

ROOT = Path(__file__).resolve().parents[2]


def load_dev():
    return load_split(ROOT / "data", "dev")


def visible_task(task: dict, arm: str = "full") -> dict:
    return view(task, arm)


def visible_history(history: dict, arm: str = "full"):
    return {d: [view(h, arm, keep_answer=True) for h in hs] for d, hs in history.items()}


def config(**overrides) -> EIDAConfig:
    base = dict(
        base_url="http://mock.invalid/v1",
        model="mock-fixed-open-model",
        api_key="test",
        history_k=3,
        evidence_format="compact",
        context_placement="pre_filter",
        verification_enabled=True,
        consistency_enabled=True,
        adaptive_mode="single",
        max_parse_repairs=1,
        max_verification_repairs=1,
        max_adaptive_passes=1,
        max_total_model_calls=4,
        max_tokens=300,
        temperature=0.0,
        dry=False,
        provenance_path=None,
    )
    base.update(overrides)
    return EIDAConfig(**base)


class ScriptedClient:
    """Deterministic fake M5 client returning queued responses and recording prompts."""

    def __init__(self, responses: list[str | Exception], usage_tokens: int = 100):
        self.responses = list(responses)
        self.prompts: list[str] = []
        self.calls = 0
        self.usage_tokens = usage_tokens

    def chat(self, system: str, prompt: str, purpose: str = "inference", max_tokens=None) -> ChatResult:
        self.prompts.append(prompt)
        self.calls += 1
        if not self.responses:
            response = self.responses[-1] if self.responses else '{"invalid": true}'
        else:
            response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        prompt_tokens = max(1, len(prompt) // 4)
        completion_tokens = max(1, len(response) // 4)
        return ChatResult(
            text=response,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            latency_ms=1.0,
            usage_reported=True,
        )


def valid_response(assigned: list[str], preference: str = "unknown",
                   evidence_refs: list[str] | None = None, sufficient: bool = True,
                   rationale: str = "test rationale", confidence: float = 0.5) -> str:
    return json.dumps({
        "inferred_preference": preference,
        "evidence_refs": evidence_refs or [],
        "assigned": assigned,
        "rationale": rationale,
        "sufficient": sufficient,
        "confidence": confidence,
    })


def make_orchestrator(cfg: EIDAConfig, responses: list[str | Exception], tmp_path: Path | None = None):
    from eida.core.orchestration import EIDAOrchestrator
    client = ScriptedClient(responses)
    prov_path = str(tmp_path / "prov.jsonl") if tmp_path is not None else None
    logger = ProvenanceLogger(prov_path)
    orch = EIDAOrchestrator(config=cfg, client=client, provenance_logger=logger)
    return orch, client, prov_path


def prepare_case(task, card, desk_history, arm="full", k=3, placement="pre_filter"):
    """Build normalized case, DEC parts and evidence refs for a test fixture."""
    from eida.adapters.challenge_input import ingest_case
    from eida.core.contracts import DecisionEvidenceContract, DecisionSpec, VerificationRequirements
    from eida.engines.constraints import build_constraint_record
    from eida.engines.context import build_operational_context
    from eida.engines.evidence import build_historical_evidence

    visible = view(task, arm)
    hist_visible = [view(h, arm, keep_answer=True) for h in desk_history]
    case = ingest_case(visible, card, hist_visible, [])
    ctx = build_operational_context(case.request, case.roster, case.maya)
    cr, cand = build_constraint_record(case.card, case.request, case.roster, ctx, placement)
    ev = build_historical_evidence(case, k)
    spec = DecisionSpec(
        action="staff_shift",
        role=case.request.role,
        headcount=case.request.headcount,
        objective="test",
        shift_start=case.request.shift_start,
        shift_hours=case.request.shift_hours,
        waiver_requested=case.request.waiver_requested,
        note=case.request.note,
    )
    dec = DecisionEvidenceContract(
        decision_spec=spec,
        constraint_record=cr,
        candidate_record=cand,
        historical_evidence=ev,
        operational_context=ctx,
        verification_requirements=VerificationRequirements(
            validity_checks=["test"], consistency_checks=["test"],
            verification_enabled=True, consistency_enabled=True, context_placement=placement,
        ),
    )
    dec.validate()
    return visible, case, dec, ctx, ev, cr, cand


def first_open_task(tasks, cards, history, min_eligible_extra: int = 0):
    """Find a non-escalated, non-waiver dev task with usable history."""
    for task in tasks:
        if task["answer"]["escalate"] or task["request"].get("waiver_requested"):
            continue
        card = cards[task["desk_id"]]
        visible, case, dec, ctx, ev, cr, cand = prepare_case(
            task, card, history[task["desk_id"]], arm="full", k=3
        )
        if cr.escalation.required:
            continue
        if len(cr.eligible_ids) < task["request"]["headcount"] + min_eligible_extra:
            continue
        if not ev.examples:
            continue
        return task, card, visible, case, dec, ctx, ev, cr, cand
    raise AssertionError("no suitable fixture task found")
