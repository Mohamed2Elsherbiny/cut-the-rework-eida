"""EIDA orchestration: M1 -> M4 -> M2 -> M3 -> M5 -> M6 -> M7.

The orchestrator coordinates modules and records provenance.  Model choice is
made only by M5; M2 enforces formal constraints and escalation/approval routing;
M6 independently verifies without selecting people.
"""
from __future__ import annotations

import time
from typing import Any

from eida.adapters.challenge_input import SchemaValidationError, ingest_case
from eida.adapters.challenge_output import escalation_plan, selection_plan, validate_plan
from eida.core.configuration import EIDAConfig
from eida.core.contracts import (
    DecisionEvidenceContract,
    DecisionSpec,
    VerificationRequirements,
)
from eida.core.decision import DraftOutcome, InferenceOutput, ModelCallRecord
from eida.engines.approval import route_approver
from eida.engines.constraints import build_constraint_record
from eida.engines.context import build_operational_context
from eida.engines.evidence import build_historical_evidence
from eida.engines.verification import (
    independent_eligibility_problems,
    verify_constraints,
    verify_decision,
)
from eida.models.client import ModelClientError, OpenAIChatClient
from eida.models.prompts import SYSTEM_PROMPT, build_inference_prompt
from eida.models.response_parser import parse_model_response
from eida.observability.cost_tracker import CostTracker
from eida.observability.metrics import MetricsCollector
from eida.observability.provenance import ProvenanceLogger


class EIDAOrchestrator:
    """One configured EIDA pipeline instance (safe to reuse within a run)."""

    def __init__(
        self,
        config: EIDAConfig | None = None,
        client: Any | None = None,
        provenance_logger: ProvenanceLogger | None = None,
        session_meta: dict[str, Any] | None = None,
    ):
        self.config = config or EIDAConfig.from_env()
        self.client = client if client is not None else OpenAIChatClient(self.config)
        self.provenance = (
            provenance_logger
            if provenance_logger is not None
            else ProvenanceLogger(self.config.provenance_path)
        )
        self.session_meta = session_meta or {}

    def run(self, task: Any, card: Any, history: Any, notes: Any = None) -> dict[str, Any]:
        cfg = self.config
        metrics = MetricsCollector()
        cost = CostTracker(cfg.cost_input_per_mtok, cfg.cost_output_per_mtok)
        started = time.perf_counter()

        # M1 — Decision Interface
        try:
            with metrics.timer("M1"):
                case = ingest_case(task, card, history, notes)
        except SchemaValidationError as exc:
            owner = "staffing_committee"
            if isinstance(card, dict) and isinstance(card.get("escalation_owner"), str):
                owner = card["escalation_owner"].strip() or owner
            plan = escalation_plan(owner)
            record = self._base_record(
                task_id=(task.get("task_id") if isinstance(task, dict) else None),
                desk_id=(task.get("desk_id") if isinstance(task, dict) else None),
                outcome_source="schema_error",
                plan=plan,
                metrics=metrics,
                cost=cost,
                started=started,
                flags={"schema_error": str(exc)},
                repair_reasons=["schema_validation_error"],
            )
            record["error"] = str(exc)
            self.provenance.write(record)
            return plan

        # M4 — Context Engine (structuring only)
        with metrics.timer("M4"):
            op_ctx = build_operational_context(case.request, case.roster, case.maya)

        # M2 — Constraint Authority (eligibility, escalation record, approver rule)
        with metrics.timer("M2"):
            constraint_record, candidate_record = build_constraint_record(
                case.card,
                case.request,
                case.roster,
                op_ctx,
                cfg.context_placement,
                cfg.relaxed_prompt_pool,
            )
        spec = DecisionSpec(
            action="staff_shift",
            role=case.request.role,
            headcount=case.request.headcount,
            objective=(
                f"Select exactly {case.request.headcount} eligible {case.request.role} "
                f"for shift {case.request.shift_start} ({case.request.shift_hours}h) "
                "in a formally valid, institutionally consistent way."
            ),
            shift_start=case.request.shift_start,
            shift_hours=case.request.shift_hours,
            waiver_requested=case.request.waiver_requested,
            note=case.request.note,
        )

        # M3 — Evidence Engine
        with metrics.timer("M3"):
            historical_evidence = build_historical_evidence(
                case, cfg.history_k, cfg.retrieval_strategy
            )

        dec = DecisionEvidenceContract(
            decision_spec=spec,
            constraint_record=constraint_record,
            candidate_record=candidate_record,
            historical_evidence=historical_evidence,
            operational_context=op_ctx,
            verification_requirements=VerificationRequirements(
                validity_checks=[
                    "escalation_matches_m2_authority",
                    "assigned_within_eligible_pool",
                    "unique_person_ids_equal_headcount",
                    "roster_membership",
                    "approver_matches_routing",
                ],
                consistency_checks=[
                    "evidence_refs_resolvable",
                    "inferred_preference_supported_by_history",
                    "selection_matches_evidence_supported_preference",
                ],
                verification_enabled=cfg.verification_enabled,
                consistency_enabled=cfg.consistency_enabled,
                context_placement=cfg.context_placement,
                relaxed_prompt_pool=cfg.relaxed_prompt_pool,
            ),
        )
        dec.validate()

        # Mandatory escalation goes directly from M2 to M7; no model call.
        if constraint_record.escalation.required:
            plan = escalation_plan(constraint_record.escalation.owner)
            if cfg.verification_enabled:
                with metrics.timer("M6"):
                    verify = verify_constraints(
                        case, dec, [], approver=plan["approver"], escalate=True
                    )
                verification = {
                    "verification_enabled": True,
                    "overall_passed": verify["passed"] and not verify["violations"],
                    "constraint": {
                        "passed": verify["passed"],
                        "violations": verify["violations"],
                        "skipped": False,
                    },
                    "consistency": {"status": "skipped", "issues": [], "skipped": True},
                    "rejection_reasons": list(verify["violations"]),
                }
            else:
                verification = {
                    "verification_enabled": False,
                    "overall_passed": True,
                    "constraint": {"passed": True, "violations": [], "skipped": True},
                    "consistency": {"status": "skipped", "issues": [], "skipped": True},
                    "rejection_reasons": [],
                }
            flags = {
                "escalation_required": True,
                "escalation_reason": constraint_record.escalation.reason,
                "escalation_owner": constraint_record.escalation.owner,
                "escalation_verification_passed": verification["constraint"]["passed"],
                "verification_enabled": cfg.verification_enabled,
                "consistency_enabled": cfg.consistency_enabled,
                "parse_failures": 0,
                "verification_detected": False,
                "verification_rejected": False,
                "verification_recovered": False,
                "adaptive_second_pass_used": False,
                "sufficient": None,
                "context_placement": cfg.context_placement,
                "relaxed_prompt_pool": cfg.relaxed_prompt_pool,
                "history_k": cfg.history_k,
                "evidence_format": cfg.evidence_format,
                "human_context_missing": bool(
                    op_ctx.missingness.get("any_human_context_missing")
                ),
                "missingness": op_ctx.missingness,
            }
            plan_errors = validate_plan(plan)
            if plan_errors:
                flags["plan_schema_errors"] = plan_errors
            record = self._build_record(
                case=case,
                dec=dec,
                plan=plan,
                outcome_source="escalation_m2",
                inference=None,
                verification=verification,
                flags=flags,
                repair_reasons=[],
                model_calls=[],
                metrics=metrics,
                cost=cost,
                started=started,
            )
            self.provenance.write(record)
            return plan

        # Non-escalated path: M5 inference + M6 verification + bounded repair loop.
        strict_eligible_ids = set(constraint_record.eligible_ids)
        prompt_pool = list(candidate_record.prompt_pool)
        valid_evidence_refs = historical_evidence.selected_refs
        banned_ids: set[str] = set()
        feedback: dict[str, Any] | None = None
        prior_output_dict: dict[str, Any] | None = None
        prior_prompt_reason = "initial"
        parse_repairs = 0
        verify_repairs = 0
        adaptive_used = 0
        parse_failures = 0
        detected_count = 0
        rejected_count = 0
        repair_reasons: list[str] = []
        model_calls: list[ModelCallRecord] = []
        outcome_source = "model_only"
        accepted: InferenceOutput | None = None
        last_rejected_output: dict[str, Any] | None = None
        last_verification: dict[str, Any] = {}
        last_approver_details: dict[str, Any] = {}
        last_plan: dict[str, Any] | None = None

        while True:
            if len(model_calls) >= cfg.max_total_model_calls:
                repair_reasons.append("max_total_model_calls_reached")
                break
            attempt_pool = [c for c in prompt_pool if c.person_id not in banned_ids]
            if len(attempt_pool) < case.request.headcount:
                repair_reasons.append("insufficient_prompt_pool_after_verification")
                break
            if cfg.dry:
                repair_reasons.append("dry_mode_no_model_call")
                break
            with metrics.timer("M5_prompt"):
                prompt = build_inference_prompt(
                    dec,
                    cfg,
                    notes=case.notes,
                    feedback=feedback,
                    prior_output=prior_output_dict,
                    pass_reason=prior_prompt_reason,
                    candidate_pool=attempt_pool,
                )
            try:
                with metrics.timer("M5_model_call"):
                    result = self.client.chat(
                        SYSTEM_PROMPT,
                        prompt,
                        purpose=prior_prompt_reason,
                        max_tokens=cfg.max_tokens,
                    )
            except ModelClientError as exc:
                repair_reasons.append(f"model_client_error: {exc}")
                model_calls.append(
                    ModelCallRecord(
                        call_index=len(model_calls) + 1,
                        purpose=prior_prompt_reason,
                        prompt_chars=len(SYSTEM_PROMPT) + len(prompt),
                        prompt_tokens=0,
                        completion_tokens=0,
                        total_tokens=0,
                        latency_ms=0.0,
                        usage_reported=False,
                        error=str(exc),
                    )
                )
                break
            call_record = ModelCallRecord(
                call_index=len(model_calls) + 1,
                purpose=prior_prompt_reason,
                prompt_chars=len(SYSTEM_PROMPT) + len(prompt),
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
                latency_ms=round(result.latency_ms, 3),
                usage_reported=result.usage_reported,
                response_text=result.text,
            )
            model_calls.append(call_record)
            cost.add_call(
                result.prompt_tokens,
                result.completion_tokens,
                result.total_tokens,
                result.usage_reported,
            )
            allowed_ids = {c.person_id for c in attempt_pool}
            with metrics.timer("M5_parse"):
                parsed, errors = parse_model_response(
                    result.text, allowed_ids, case.request.headcount, valid_evidence_refs
                )
            if errors or parsed is None:
                parse_failures += 1
                repair_reasons.append("parse_error")
                if parse_repairs < cfg.max_parse_repairs:
                    parse_repairs += 1
                    outcome_source = "repaired"
                    feedback = {"type": "parse_error", "errors": errors}
                    prior_output_dict = None
                    prior_prompt_reason = "parse_repair"
                    continue
                break

            # Candidate selection is valid structurally; compute M2 approver and M6 checks.
            chosen_people = [case.roster_by_id[pid] for pid in parsed.assigned if pid in case.roster_by_id]
            if len(chosen_people) == len(parsed.assigned) and chosen_people:
                with metrics.timer("M2_approver"):
                    approver, approver_why, approver_details = route_approver(
                        case.card, case.request, chosen_people, op_ctx
                    )
            else:
                approver, approver_why, approver_details = "", "", {"error": "non_roster_ids"}
            tentative_plan = selection_plan(parsed.assigned, approver)
            last_approver_details = dict(approver_details)
            last_approver_details["approver"] = approver
            last_approver_details["why"] = approver_why

            if cfg.verification_enabled:
                with metrics.timer("M6"):
                    verification = verify_decision(
                        case,
                        dec,
                        parsed,
                        tentative_plan=tentative_plan,
                        verification_enabled=True,
                        consistency_enabled=cfg.consistency_enabled,
                    )
            else:
                verification = verify_decision(
                    case,
                    dec,
                    parsed,
                    tentative_plan=tentative_plan,
                    verification_enabled=False,
                    consistency_enabled=cfg.consistency_enabled,
                )
            last_verification = verification
            constraint_fail = not verification["constraint"].get("passed", True)
            consistency_fail = verification.get("consistency", {}).get("status") == "fail"

            if cfg.verification_enabled and (constraint_fail or consistency_fail):
                detected_count += 1
                rejected_count += 1
                last_rejected_output = parsed.to_dict()
                if constraint_fail:
                    repair_reasons.append("verification_constraint")
                    violations = verification["constraint"].get("violations", [])
                    new_bans = {
                        pid for pid in parsed.assigned
                        if any(
                            v.startswith(pid + " ") or v.startswith(pid + ":")
                            for v in violations
                        )
                    }
                    banned_ids |= new_bans
                if consistency_fail:
                    repair_reasons.append("verification_consistency")
                feedback = {
                    "type": "verification",
                    "details": verification.get("rejection_reasons", []),
                    "banned_ids": sorted(banned_ids),
                }
                prior_output_dict = parsed.to_dict()
                if (
                    verify_repairs < cfg.max_verification_repairs
                    and len(model_calls) < cfg.max_total_model_calls
                ):
                    verify_repairs += 1
                    outcome_source = "repaired"
                    prior_prompt_reason = "verification_repair"
                    continue
                # Budget exhausted: constraint failures must not be emitted;
                # consistency-only findings may not override M5 authority, so
                # accept the model's selection with an explicit warning.
                if not constraint_fail and consistency_fail:
                    accepted = parsed
                    last_plan = tentative_plan
                    outcome_source = outcome_source if outcome_source == "repaired" else "model_only"
                    break
                repair_reasons.append("verification_budget_exhausted_constraint")
                accepted = None
                break

            # Optional E6 conditional second pass on insufficient evidence.
            if (
                cfg.adaptive_mode == "conditional"
                and not parsed.sufficient
                and adaptive_used < cfg.max_adaptive_passes
                and len(model_calls) < cfg.max_total_model_calls
            ):
                adaptive_used += 1
                outcome_source = "repaired"
                repair_reasons.append("adaptive_second_pass")
                prior_output_dict = parsed.to_dict()
                feedback = {
                    "type": "sufficiency",
                    "details": [
                        "previous response marked sufficient=false; re-examine all historical "
                        "evidence and confirm or revise the JSON answer"
                    ],
                }
                prior_prompt_reason = "adaptive_second_pass"
                continue

            accepted = parsed
            last_plan = tentative_plan
            break

        if accepted is None:
            # Transparent deterministic fallback (never preference-ranked):
            # first strict-eligible people in roster order.  Flagged as fallback.
            eligible_people = [
                p for p in case.roster if p.person_id in strict_eligible_ids
            ]
            chosen_fallback = eligible_people[: case.request.headcount]
            if len(chosen_fallback) < case.request.headcount:
                plan = escalation_plan(case.card.escalation_owner)
                outcome_source = "fallback"
                fallback_flag = "fallback_escalation"
            else:
                with metrics.timer("M2_approver"):
                    approver, approver_why, approver_details = route_approver(
                        case.card, case.request, chosen_fallback, op_ctx
                    )
                plan = selection_plan(
                    [p.person_id for p in chosen_fallback], approver
                )
                last_approver_details = dict(approver_details)
                last_approver_details["approver"] = approver
                last_approver_details["why"] = approver_why
                outcome_source = "fallback"
                fallback_flag = "fallback_roster_order"
            inference_out = None
            flags_extra = {
                "fallback_reason": repair_reasons[-1] if repair_reasons else "model_unusable",
                "fallback_strategy": fallback_flag,
            }
        else:
            inference_out = accepted
            plan = last_plan if last_plan is not None else selection_plan(
                accepted.assigned, route_approver(
                    case.card, case.request,
                    [case.roster_by_id[pid] for pid in accepted.assigned if pid in case.roster_by_id],
                    op_ctx,
                )[0]
            )
            flags_extra = {}

        last_consistent = (
            last_verification.get("consistency", {}).get("status")
            if last_verification else "not_run"
        )
        verification_recovered = bool(
            accepted is not None
            and rejected_count > 0
            and outcome_source == "repaired"
            and (
                not cfg.verification_enabled
                or last_verification.get("overall_passed", False)
            )
        )
        flags = {
            "verification_enabled": cfg.verification_enabled,
            "consistency_enabled": cfg.consistency_enabled,
            "parse_failures": parse_failures,
            "parse_repairs_used": parse_repairs,
            "verification_repairs_used": verify_repairs,
            "verification_detected": detected_count > 0,
            "verification_rejected": rejected_count > 0,
            "verification_recovered": verification_recovered,
            "verification_detect_count": detected_count,
            "verification_reject_count": rejected_count,
            "verification_recover_count": 1 if verification_recovered else 0,
            "adaptive_second_pass_used": adaptive_used > 0,
            "adaptive_passes": adaptive_used,
            "sufficient": inference_out.sufficient if inference_out else None,
            "inferred_preference": inference_out.inferred_preference if inference_out else None,
            "preference_confidence": inference_out.confidence if inference_out else None,
            "consistency_status": last_consistent,
            "consistency_unresolved_failure": last_consistent == "fail",
            "context_placement": cfg.context_placement,
            "relaxed_prompt_pool": cfg.relaxed_prompt_pool,
            "history_k": cfg.history_k,
            "evidence_format": cfg.evidence_format,
            "human_context_missing": bool(
                op_ctx.missingness.get("any_human_context_missing")
            ),
            "missingness": op_ctx.missingness,
            "rejected_output": last_rejected_output,
            "approver_diagnostics": last_approver_details,
            **flags_extra,
        }
        if outcome_source == "fallback" and last_rejected_output is not None:
            flags["last_rejected_output"] = last_rejected_output
        plan_errors = validate_plan(plan)
        if plan_errors:
            # Hard safety net: never emit a plan that violates the M7 contract.
            flags["plan_schema_errors"] = plan_errors
            flags["plan_schema_safety_escalation"] = True
            plan = escalation_plan(case.card.escalation_owner)
            outcome_source = "fallback"
            flags["fallback_reason"] = "plan_schema_error"
            flags["fallback_strategy"] = "schema_safe_escalation"
        record = self._build_record(
            case=case,
            dec=dec,
            plan=plan,
            outcome_source=outcome_source,
            inference=inference_out,
            verification=last_verification,
            flags=flags,
            repair_reasons=repair_reasons,
            model_calls=model_calls,
            metrics=metrics,
            cost=cost,
            started=started,
        )
        self.provenance.write(record)
        return plan

    def _base_record(
        self,
        task_id: Any,
        desk_id: Any,
        outcome_source: str,
        plan: dict[str, Any],
        metrics: MetricsCollector,
        cost: CostTracker,
        started: float,
        flags: dict[str, Any],
        repair_reasons: list[str],
    ) -> dict[str, Any]:
        total_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return {
            "schema": "eida.provenance.v1",
            "task_id": task_id,
            "desk_id": desk_id,
            "session": self.session_meta,
            "config": self.config.to_dict(),
            "outcome_source": outcome_source,
            "plan": plan,
            "inference": None,
            "verification": {},
            "flags": flags,
            "repair_reasons": repair_reasons,
            "dec": None,
            "model_calls": [],
            "metrics": {
                "modules": metrics.snapshot(),
                "tokens": cost.snapshot(),
                "total_latency_ms": total_latency_ms,
            },
            "total_latency_ms": total_latency_ms,
        }

    def _build_record(
        self,
        case: Any,
        dec: DecisionEvidenceContract,
        plan: dict[str, Any],
        outcome_source: str,
        inference: InferenceOutput | None,
        verification: dict[str, Any],
        flags: dict[str, Any],
        repair_reasons: list[str],
        model_calls: list[ModelCallRecord],
        metrics: MetricsCollector,
        cost: CostTracker,
        started: float,
    ) -> dict[str, Any]:
        m7_started = time.perf_counter()
        # M7 serialization/audit record assembly; plan already validated.
        total_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
        modules = metrics.snapshot()
        m7_elapsed = round((time.perf_counter() - m7_started) * 1000.0, 3)
        modules["M7"] = {"latency_ms": m7_elapsed, "calls": 1}
        record = {
            "schema": "eida.provenance.v1",
            "task_id": case.task_id,
            "desk_id": case.desk_id,
            "session": self.session_meta,
            "config": self.config.to_dict(),
            "outcome_source": outcome_source,
            "plan": plan,
            "inference": inference.to_dict() if inference is not None else None,
            "verification": verification,
            "flags": flags,
            "repair_reasons": repair_reasons,
            "dec": dec.to_dict(),
            "model_calls": [
                {
                    "call_index": c.call_index,
                    "purpose": c.purpose,
                    "prompt_chars": c.prompt_chars,
                    "prompt_tokens": c.prompt_tokens,
                    "completion_tokens": c.completion_tokens,
                    "total_tokens": c.total_tokens,
                    "latency_ms": c.latency_ms,
                    "usage_reported": c.usage_reported,
                    "error": c.error,
                    "response_text": c.response_text,
                }
                for c in model_calls
            ],
            "metrics": {
                "modules": modules,
                "tokens": cost.snapshot(),
                "total_latency_ms": total_latency_ms,
            },
            "total_latency_ms": total_latency_ms,
        }
        return record
