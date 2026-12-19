"""Typed internal contracts for EIDA.

The Decision Evidence Contract (DEC) is the central internal abstraction.  It is
NOT a replacement for the challenge's input/output schemas; it is the structured
view that EIDA modules exchange.  A DEC has exactly six sections:

1. decision_spec
2. constraint_record
3. candidate_record
4. historical_evidence
5. operational_context
6. verification_requirements
"""
from __future__ import annotations

from dataclasses import dataclass, field, is_dataclass
from typing import Any


PREFERENCE_ATTRIBUTES = [
    "confirmed_hours",
    "hourly_rate",
    "rest_hours",
    "grade",
    "task_fit",
]


def _jsonable(value: Any) -> Any:
    """Recursively convert dataclasses/tuples into JSON-compatible values."""
    if is_dataclass(value):
        return {k: _jsonable(v) for k, v in value.__dict__.items()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


@dataclass
class DecisionSpec:
    """What is being decided."""

    action: str
    role: str
    headcount: int
    objective: str
    shift_start: str = ""
    shift_hours: int = 0
    waiver_requested: bool = False
    note: str = ""


@dataclass
class PersonConstraintOutcome:
    """Formal eligibility outcome for one roster member."""

    person_id: str
    eligible: bool
    problems: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)


@dataclass
class EscalationDecision:
    """Deterministic escalation outcome owned by M2."""

    required: bool
    reason: str | None
    owner: str
    eligible_count: int
    headcount: int


@dataclass
class ConstraintRecord:
    """Hard rules and their deterministic evaluation outcomes."""

    hard_rules: dict[str, Any]
    evaluation_outcomes: dict[str, PersonConstraintOutcome]
    eligible_ids: list[str]
    escalation: EscalationDecision
    approver_rule: dict[str, Any]


@dataclass
class Candidate:
    """One candidate with all preference-relevant attributes preserved."""

    person_id: str
    grade: Any
    clearance: Any
    hourly_rate: Any
    hours_this_week: Any
    confirmed_hours: Any
    rest_hours: float
    task_fit: Any
    on_leave: bool
    deployable: bool
    andon_open: bool
    consult: bool
    certificates: dict[str, str]
    attribute_sources: dict[str, str] = field(default_factory=dict)


@dataclass
class CandidateRecord:
    """Eligible pool and candidate attributes.  ``prompt_pool`` equals the
    eligible pool by default; context-placement ablations may deliberately
    expose a wider pool to M5 while ``eligible_pool`` remains the M2 authority."""

    eligible_ids: list[str]
    excluded_ids: list[str]
    eligible_pool: list[Candidate]
    prompt_pool: list[Candidate]
    preference_attributes: list[str] = field(
        default_factory=lambda: list(PREFERENCE_ATTRIBUTES)
    )


@dataclass
class EvidenceCandidate:
    """A historical roster member with all five preference attributes."""

    person_id: str
    confirmed_hours: Any
    hourly_rate: Any
    rest_hours: float
    grade: Any
    task_fit: Any
    chosen: bool
    eligible: bool
    attribute_sources: dict[str, str] = field(default_factory=dict)


@dataclass
class HistoricalExample:
    """One approved past plan and its provenance reference."""

    evidence_ref: str
    desk_id: str
    task_id: str
    request: dict[str, Any]
    candidates: list[EvidenceCandidate]
    approved_assigned: list[str]
    provenance: dict[str, Any]
    raw_record: dict[str, Any] = field(default_factory=dict)


@dataclass
class HistoricalEvidence:
    """Retrieved historical approved plans."""

    examples: list[HistoricalExample]
    budget: int
    total_available: int
    selected_refs: list[str]
    skipped_refs: list[dict[str, Any]]
    retrieval_strategy: str


@dataclass
class PersonSignals:
    """Structured operational signals for one person, with explicit sources."""

    person_id: str
    confirmed_hours: Any
    confirmed_hours_source: str
    andon_open: bool
    andon_source: str
    task_fit: Any
    task_fit_source: str
    consult: bool
    consult_source: str
    rest_hours: float
    on_leave: bool
    deployable: bool


@dataclass
class DeskSignals:
    """Approver-side operational signals; values stay None when unavailable."""

    team_lead_out_of_hours: bool | None = None
    team_lead_max_headcount: int | None = None
    source: str = "missing"


@dataclass
class OperationalContext:
    """Current operational context plus explicit missingness flags."""

    person_signals: dict[str, PersonSignals]
    desk_signals: DeskSignals
    availability: dict[str, dict[str, Any]]
    missingness: dict[str, Any]
    notes: list[str] = field(default_factory=list)


@dataclass
class VerificationRequirements:
    """What M6 must independently check before M7 emits a plan."""

    validity_checks: list[str]
    consistency_checks: list[str]
    verification_enabled: bool = True
    consistency_enabled: bool = True
    context_placement: str = "pre_filter"
    relaxed_prompt_pool: bool = False


@dataclass
class DecisionEvidenceContract:
    """The six-section Decision Evidence Contract."""

    decision_spec: DecisionSpec
    constraint_record: ConstraintRecord
    candidate_record: CandidateRecord
    historical_evidence: HistoricalEvidence
    operational_context: OperationalContext
    verification_requirements: VerificationRequirements

    SECTION_NAMES = (
        "decision_spec",
        "constraint_record",
        "candidate_record",
        "historical_evidence",
        "operational_context",
        "verification_requirements",
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize exactly the six DEC sections (no implicit extras)."""
        return {
            "decision_spec": _jsonable(self.decision_spec),
            "constraint_record": _jsonable(self.constraint_record),
            "candidate_record": _jsonable(self.candidate_record),
            "historical_evidence": _jsonable(self.historical_evidence),
            "operational_context": _jsonable(self.operational_context),
            "verification_requirements": _jsonable(self.verification_requirements),
        }

    def validate(self) -> None:
        """Light structural validation for tests and provenance integrity."""
        if set(self.to_dict()) != set(self.SECTION_NAMES):
            raise ValueError("DEC must contain exactly the six defined sections")
        if not self.decision_spec.action or not self.decision_spec.role:
            raise ValueError("DEC decision_spec requires action and role")
        if self.decision_spec.headcount < 1:
            raise ValueError("DEC decision_spec headcount must be >= 1")
        if self.decision_spec.headcount != self.constraint_record.escalation.headcount:
            raise ValueError("DEC headcount mismatch between spec and constraints")
