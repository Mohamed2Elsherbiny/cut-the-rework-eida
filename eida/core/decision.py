"""Decision and inference result records used by EIDA orchestration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class InferenceOutput:
    """Structured diagnostic output from M5 (never an authority for M2)."""

    inferred_preference: str
    evidence_refs: list[str]
    assigned: list[str]
    rationale: str
    sufficient: bool
    confidence: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "inferred_preference": self.inferred_preference,
            "evidence_refs": list(self.evidence_refs),
            "assigned": list(self.assigned),
            "rationale": self.rationale,
            "sufficient": self.sufficient,
        }
        if self.confidence is not None:
            data["confidence"] = self.confidence
        return data


@dataclass
class ModelCallRecord:
    """One physical model HTTP call with token and latency accounting."""

    call_index: int
    purpose: str
    prompt_chars: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    usage_reported: bool
    response_text: str = ""
    error: str | None = None


@dataclass
class DraftOutcome:
    """Final internal decision plus provenance diagnostics for one draft call."""

    plan: dict[str, Any]
    outcome_source: str  # model_only | repaired | fallback | escalation_m2 | schema_error
    inference: InferenceOutput | None = None
    verification: dict[str, Any] = field(default_factory=dict)
    repair_reasons: list[str] = field(default_factory=list)
    model_calls: list[ModelCallRecord] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)
