"""M3 — Evidence Engine.

Retrieves historical approved plans, preserves all five preference-relevant
attributes plus provenance references, and renders evidence in raw, compact or
structured formats for the inference prompt.
"""
from __future__ import annotations

import json
from typing import Any

from eida.adapters.challenge_input import NormalizedCase, NormalizedHistoryItem
from eida.core.contracts import (
    Candidate,
    EvidenceCandidate,
    HistoricalEvidence,
    HistoricalExample,
)
from eida.engines.constraints import evaluate_roster
from eida.engines.context import (
    build_operational_context,
    effective_person_context,
    rest_hours,
)

ATTR_COLS = "person_id | confirmed_hours | hourly_rate | rest_hours | grade | task_fit | chosen | eligible"
CANDIDATE_COLS = "person_id | confirmed_hours | hourly_rate | rest_hours | grade | task_fit"


def _fmt_num(value: Any) -> str:
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return f"{value:g}"
    return str(value)


def _raw_history_record(item: NormalizedHistoryItem) -> dict[str, Any]:
    request = {
        "role": item.request.role,
        "shift_start": item.request.shift_start,
        "shift_hours": item.request.shift_hours,
        "headcount": item.request.headcount,
        "note": item.request.note,
        "waiver_requested": item.request.waiver_requested,
    }
    roster = []
    for p in item.roster:
        row: dict[str, Any] = {
            "person_id": p.person_id,
            "name": p.name,
            "grade": p.grade,
            "clearance": p.clearance,
            "certificates": dict(p.certificates),
            "hours_this_week": p.hours_this_week,
            "last_shift_end": p.last_shift_end,
            "hourly_rate": p.hourly_rate,
            "on_leave": p.on_leave,
        }
        if p.deployable is not None:
            row["deployable"] = p.deployable
        roster.append(row)
    record: dict[str, Any] = {"task_id": item.task_id, "request": request, "roster": roster}
    if item.maya.present:
        maya: dict[str, Any] = {}
        if item.maya.people_present:
            maya["people"] = {
                pid: {
                    "confirmed_hours": ctx.confirmed_hours,
                    "andon_open": ctx.andon_open,
                    "task_fit": ctx.task_fit,
                    "consult": ctx.consult,
                }
                for pid, ctx in item.maya.people.items()
            }
        if item.maya.approver_present:
            maya["approver"] = dict(item.maya.approver or {})
        record["maya"] = maya
    record["approved_plan"] = {
        "assigned": sorted(item.answer.assigned),
        "approver": item.answer.approver,
        "escalate": item.answer.escalate,
    }
    return record


def _build_example(
    case: NormalizedCase,
    item: NormalizedHistoryItem,
) -> tuple[HistoricalExample | None, str | None, dict[str, Any]]:
    if item.answer.escalate:
        return None, "escalated_history", {"task_id": item.task_id}
    if item.request.waiver_requested:
        return None, "waiver_history", {"task_id": item.task_id}
    hist_ctx = build_operational_context(item.request, item.roster, item.maya)
    _, eligible_ids = evaluate_roster(
        case.card, item.request, item.roster, hist_ctx, use_human_context_gates=True
    )
    if len(eligible_ids) < item.request.headcount:
        return None, "insufficient_eligible_history", {"task_id": item.task_id}
    if not item.answer.assigned:
        return None, "empty_approved_plan", {"task_id": item.task_id}
    eligible_set = set(eligible_ids)
    chosen_set = set(item.answer.assigned)
    roster_ids = {p.person_id for p in item.roster}
    outside_roster = sorted(chosen_set - roster_ids)
    include_ids = eligible_set | (chosen_set & roster_ids)
    candidates: list[EvidenceCandidate] = []
    for person in item.roster:
        if person.person_id not in include_ids:
            continue
        eff = effective_person_context(hist_ctx, person.person_id)
        candidates.append(
            EvidenceCandidate(
                person_id=person.person_id,
                confirmed_hours=eff["confirmed_hours"],
                hourly_rate=person.hourly_rate,
                rest_hours=round(rest_hours(item.request, person), 4),
                grade=person.grade,
                task_fit=eff["task_fit"],
                chosen=person.person_id in chosen_set,
                eligible=person.person_id in eligible_set,
                attribute_sources={
                    "confirmed_hours": eff["confirmed_hours_source"],
                    "task_fit": eff["task_fit_source"],
                    "rest_hours": "computed_from_last_shift_end",
                    "hourly_rate": "roster",
                    "grade": "roster",
                },
            )
        )
    ref = f"history:{item.desk_id}:{item.task_id}#{item.source_index}"
    provenance = {
        "source": "desk_history",
        "desk_id": item.desk_id,
        "task_id": item.task_id,
        "history_index": item.source_index,
        "approved_plan_ref": f"{item.task_id}:answer",
        "approved_outside_roster": outside_roster,
        "approved_outside_visible_eligible": sorted(chosen_set - eligible_set),
    }
    request = {
        "role": item.request.role,
        "shift_start": item.request.shift_start,
        "shift_hours": item.request.shift_hours,
        "headcount": item.request.headcount,
    }
    if item.request.note:
        request["note"] = item.request.note
    example = HistoricalExample(
        evidence_ref=ref,
        desk_id=item.desk_id,
        task_id=item.task_id,
        request=request,
        candidates=candidates,
        approved_assigned=sorted(item.answer.assigned),
        provenance=provenance,
        raw_record=_raw_history_record(item),
    )
    return example, None, {}


def build_historical_evidence(
    case: NormalizedCase,
    budget: int,
    strategy: str = "first_non_escalated",
) -> HistoricalEvidence:
    """Retrieve up to ``budget`` approved non-escalated historical plans."""
    valid: list[HistoricalExample] = []
    skipped: list[dict[str, Any]] = []
    for item in case.history:
        example, reason, detail = _build_example(case, item)
        if example is None:
            skipped.append({"task_id": item.task_id, "reason": reason, **detail})
        else:
            valid.append(example)
    selected = valid[: max(0, budget)]
    for example in valid[max(0, budget):]:
        skipped.append({"evidence_ref": example.evidence_ref, "reason": "beyond_budget"})
    return HistoricalEvidence(
        examples=selected,
        budget=max(0, budget),
        total_available=len(valid),
        selected_refs=[e.evidence_ref for e in selected],
        skipped_refs=skipped,
        retrieval_strategy=strategy,
    )


def render_candidate_table(candidates: list[Candidate]) -> str:
    """Compact candidate table with all five preference attributes."""
    lines = [CANDIDATE_COLS]
    for c in candidates:
        lines.append(
            " | ".join([
                c.person_id,
                _fmt_num(c.confirmed_hours),
                _fmt_num(c.hourly_rate),
                f"{c.rest_hours:.2f}",
                _fmt_num(c.grade),
                f"{c.task_fit:.2f}" if isinstance(c.task_fit, float) else str(c.task_fit),
            ])
        )
    return "\n".join(lines)


def render_evidence_compact(examples: list[HistoricalExample]) -> str:
    if not examples:
        return "(no historical examples available)"
    blocks: list[str] = []
    for ex in examples:
        req = ex.request
        lines = [
            f'PAST REQUEST [{ex.evidence_ref}]: role {req["role"]}, start {req["shift_start"]}, '
            f'{req["shift_hours"]} hours, headcount {req["headcount"]}',
            ATTR_COLS,
        ]
        for c in ex.candidates:
            lines.append(
                " | ".join([
                    c.person_id,
                    _fmt_num(c.confirmed_hours),
                    _fmt_num(c.hourly_rate),
                    f"{c.rest_hours:.2f}",
                    _fmt_num(c.grade),
                    f"{c.task_fit:.2f}" if isinstance(c.task_fit, float) else str(c.task_fit),
                    "yes" if c.chosen else "no",
                    "yes" if c.eligible else "no",
                ])
            )
        lines.append(f'DESK APPROVED: {json.dumps(ex.approved_assigned)}')
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def render_evidence_structured(examples: list[HistoricalExample]) -> str:
    if not examples:
        return "(no historical examples available)"
    payload = []
    for ex in examples:
        payload.append({
            "evidence_ref": ex.evidence_ref,
            "request": ex.request,
            "candidates": [
                {
                    "person_id": c.person_id,
                    "confirmed_hours": c.confirmed_hours,
                    "hourly_rate": c.hourly_rate,
                    "rest_hours": c.rest_hours,
                    "grade": c.grade,
                    "task_fit": c.task_fit,
                    "chosen": c.chosen,
                    "eligible": c.eligible,
                }
                for c in ex.candidates
            ],
            "approved_assigned": ex.approved_assigned,
        })
    return json.dumps(payload, separators=(",", ":"))


def render_evidence_raw(examples: list[HistoricalExample]) -> str:
    if not examples:
        return "(no historical examples available)"
    payload = []
    for ex in examples:
        record = dict(ex.raw_record)
        record["evidence_ref"] = ex.evidence_ref
        payload.append(record)
    return json.dumps(payload, separators=(",", ":"))


def render_evidence(examples: list[HistoricalExample], evidence_format: str) -> str:
    if evidence_format == "raw":
        return render_evidence_raw(examples)
    if evidence_format == "structured":
        return render_evidence_structured(examples)
    return render_evidence_compact(examples)
