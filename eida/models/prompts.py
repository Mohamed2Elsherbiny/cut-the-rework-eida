"""Prompt construction for M5 from the six-section DEC."""
from __future__ import annotations

import json
from typing import Any

from eida.core.configuration import EIDAConfig
from eida.core.contracts import Candidate, DecisionEvidenceContract
from eida.engines.evidence import render_candidate_table, render_evidence

SYSTEM_PROMPT = (
    "You are an institutional staffing decision engine. Deterministic tools have already decided "
    "eligibility, escalation, and approval routing; do not re-decide those. Your job is to infer "
    "the desk's unwritten selection habit from its past approved plans and choose exactly the "
    "requested number of people from the CANDIDATE list the way this desk does.\n"
    "Compare candidates using the five available attributes: confirmed_hours, hourly_rate, "
    "rest_hours, grade, task_fit. Infer whichever attribute, direction, and tie-breaks the "
    "historical approved plans consistently show; do not assume a habit when evidence is weak.\n"
    "Return ONLY one JSON object (no markdown fences, no extra text) with exactly these keys:\n"
    '{"inferred_preference": "one short label (e.g. fewest_confirmed_hours, lowest_hourly_rate, '
    'most_rested, highest_grade, best_task_fit, other, unknown)", "evidence_refs": ["shown refs"], '
    '"assigned": ["person_id", ...], "rationale": "brief evidence-based reason", '
    '"sufficient": true|false, "confidence": 0.0}\n'
    "Requirements: assigned must contain exactly the requested number of unique person_ids taken "
    "ONLY from the CANDIDATE list. Historical person IDs that are not in CANDIDATE are forbidden in "
    "assigned; do not copy the DESK APPROVED list. Never write the literal word person_id. "
    "evidence_refs must only cite shown evidence_ref values (strings such as "
    "'history:D037-T001#0'), never candidate person_ids. Choose one inferred_preference label, not "
    "a combined string with '|'. confidence must be a JSON number between 0 and 1 (not a string). "
    "inferred_preference, rationale, sufficient and confidence are diagnostic outputs and never "
    "override deterministic authority. If evidence is insufficient, set sufficient to false but "
    "still return your best valid selection."
)


def _candidate_table_with_signals(candidates: list[Candidate]) -> str:
    lines = [
        f"CANDIDATE list ({len(candidates)} people; choose exactly the requested headcount; "
        "order is roster order, not a ranking). Valid assignment IDs are the person_id values in column 1:",
        render_candidate_table(candidates),
    ]
    return "\n".join(lines)


def _operational_context_lines(
    dec: DecisionEvidenceContract,
    config: EIDAConfig,
    candidates: list[Candidate],
) -> list[str]:
    missing = dec.operational_context.missingness
    lines: list[str] = []
    if config.context_placement == "post_validation":
        # Post-validation arm withholds explicit operational flags from the prompt;
        # preference-relevant numeric attributes remain in the candidate table.
        return lines
    if config.context_placement == "in_prompt":
        lines.append("OPERATIONAL CONTEXT (human context supplied in prompt; some candidates may fail context gates):")
        lines.append(
            "RULES: max_hours_per_week="
            f'{dec.constraint_record.hard_rules.get("max_hours_per_week")}, '
            "min_rest_hours_between_shifts="
            f'{dec.constraint_record.hard_rules.get("min_rest_hours_between_shifts")}; '
            "never choose anyone with andon=yes or whose confirmed_hours + shift_hours exceeds the cap."
        )
        for c in candidates:
            sig = dec.operational_context.person_signals.get(c.person_id)
            if sig is None:
                continue
            lines.append(
                f'{c.person_id}: andon={"yes" if sig.andon_open else "no"}, '
                f'consult={"yes" if sig.consult else "no"}, '
                f'confirmed_hours_source={sig.confirmed_hours_source}'
            )
    else:
        # pre_filter: human context gates already applied by M2; surface missingness honestly.
        if missing.get("any_human_context_missing"):
            lines.append(
                "CONTEXT NOTE: some human context is missing "
                f"(maya_block={missing.get('maya_block_present')}, "
                f"people={missing.get('people_context_present')}, "
                f"approver={missing.get('approver_context_present')}); fallback HR/default values "
                "are shown and may reduce certainty."
            )
    return lines


def build_inference_prompt(
    dec: DecisionEvidenceContract,
    config: EIDAConfig,
    notes: list[str] | None = None,
    feedback: dict[str, Any] | None = None,
    prior_output: dict[str, Any] | None = None,
    pass_reason: str = "initial",
    candidate_pool: list[Candidate] | None = None,
) -> str:
    """Build the user prompt for M5 from the DEC."""
    candidates = candidate_pool if candidate_pool is not None else dec.candidate_record.prompt_pool
    spec = dec.decision_spec
    n = spec.headcount
    parts: list[str] = []
    parts.append(
        f"DESK: {dec.constraint_record.hard_rules.get('role', spec.role)} | action: {spec.action}\n"
        f"NEW REQUEST: role {spec.role}, start {spec.shift_start}, {spec.shift_hours} hours, "
        f"headcount {n}" + (f", note: {spec.note}" if spec.note else "")
    )
    parts.append(_candidate_table_with_signals(candidates))
    ctx_lines = _operational_context_lines(dec, config, candidates)
    if ctx_lines:
        parts.append("\n".join(ctx_lines))
    hist = dec.historical_evidence
    hist_block = (
        f"HISTORICAL APPROVED PLANS ({len(hist.examples)} of {hist.total_available} available, "
        f"format={config.evidence_format}). Study all five attributes and who was chosen:"
    )
    parts.append(hist_block + "\n" + render_evidence(hist.examples, config.evidence_format))
    if dec.historical_evidence.examples:
        refs = ", ".join(dec.historical_evidence.selected_refs)
        parts.append(
            f"VALID EVIDENCE REFS (copy these exact strings into evidence_refs; never use person IDs): {refs}"
        )
    else:
        parts.append("VALID EVIDENCE REFS: none (set sufficient=false and evidence_refs=[])")
    if notes:
        parts.append("YOUR LAST PLAN WAS SENT BACK. REVIEWER NOTES:\n- " + "\n- ".join(notes))
    if prior_output is not None:
        parts.append("PRIOR ATTEMPT JSON: " + json.dumps(prior_output, separators=(",", ":")))
    if feedback:
        ftype = feedback.get("type", "repair")
        details = feedback.get("details") or feedback.get("errors") or []
        if isinstance(details, str):
            details = [details]
        if ftype == "parse_error":
            header = "YOUR PREVIOUS RESPONSE FAILED STRICT PARSING. Return only valid JSON. Problems:"
        elif ftype == "verification":
            header = (
                "INDEPENDENT VERIFICATION REJECTED YOUR PREVIOUS SELECTION. "
                "Fix every problem and return a new valid JSON object. Problems:"
            )
        elif ftype == "sufficiency":
            header = (
                "YOU FLAGGED INSUFFICIENT EVIDENCE ON THE PREVIOUS PASS. "
                "Re-examine the historical approved plans carefully, then confirm or revise your "
                "JSON answer (set sufficient accordingly). Details:"
            )
        else:
            header = "REPAIR REQUIRED. Problems:"
        parts.append(header + "\n- " + "\n- ".join(str(d) for d in details))
        if feedback.get("banned_ids"):
            parts.append(
                "Do not select these previously verified-ineligible IDs: "
                + ", ".join(str(x) for x in feedback["banned_ids"])
            )
    allowed_now = [c.person_id for c in candidates]
    parts.append(
        f"Return JSON only. Choose exactly {n} unique person_id(s), ONLY from this exact list: "
        f"{json.dumps(allowed_now)}. Do NOT output any ID outside this list. "
        f"pass={pass_reason}; max 80 words rationale; confidence must be a number 0.0-1.0."
    )
    return "\n\n".join(parts)
