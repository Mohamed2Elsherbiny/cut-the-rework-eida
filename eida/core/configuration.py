"""Environment-driven configuration for EIDA.

All challenge-critical model wiring stays on the original ``CTR_BASE_URL`` /
``CTR_MODEL`` / ``CTR_API_KEY`` interface so the organiser can rerun the entry
and count tokens.  Ablation switches use ``EIDA_*`` variables.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Any


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int | None = None) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        value = default
    else:
        value = int(raw)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    value = (os.environ.get(name) or default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return value


@dataclass(frozen=True)
class EIDAConfig:
    """Immutable configuration snapshot for one EIDA pipeline construction."""

    base_url: str = "http://localhost:8000/v1"
    model: str = "model"
    api_key: str = "none"
    history_k: int = 2
    evidence_format: str = "compact"          # raw | compact | structured
    context_placement: str = "pre_filter"     # pre_filter | in_prompt | post_validation
    relaxed_prompt_pool: bool = False          # E4 ablation: wider prompt pool, M2 still strict
    verification_enabled: bool = True
    consistency_enabled: bool = True
    adaptive_mode: str = "single"             # single | conditional
    max_parse_repairs: int = 1
    max_verification_repairs: int = 1
    max_adaptive_passes: int = 1
    max_total_model_calls: int = 2
    max_tokens: int = 600
    temperature: float = 0.0
    request_timeout: int = 300
    dry: bool = False
    provenance_path: str | None = "runs/eida_provenance.jsonl"
    cost_input_per_mtok: float = 0.0
    cost_output_per_mtok: float = 0.0
    retrieval_strategy: str = "first_non_escalated"

    @classmethod
    def from_env(cls) -> "EIDAConfig":
        provenance_raw = os.environ.get("EIDA_PROVENANCE_PATH", "runs/eida_provenance.jsonl")
        provenance = None if provenance_raw.strip().lower() in {"", "none", "off", "-"} else provenance_raw
        return cls(
            base_url=(os.environ.get("CTR_BASE_URL", "http://localhost:8000/v1")).rstrip("/"),
            model=os.environ.get("CTR_MODEL", "model"),
            api_key=os.environ.get("CTR_API_KEY", "none"),
            history_k=_env_int("CTR_HISTORY", 2, minimum=0),
            evidence_format=_env_choice("EIDA_EVIDENCE_FORMAT", "compact", ("raw", "compact", "structured")),
            context_placement=_env_choice(
                "EIDA_CONTEXT_PLACEMENT", "pre_filter",
                ("pre_filter", "in_prompt", "post_validation"),
            ),
            relaxed_prompt_pool=_env_bool("EIDA_RELAXED_PROMPT_POOL", False),
            verification_enabled=_env_bool("EIDA_VERIFICATION", True),
            consistency_enabled=_env_bool("EIDA_CONSISTENCY_VERIFICATION", True),
            adaptive_mode=_env_choice("EIDA_ADAPTIVE", "single", ("single", "conditional")),
            max_parse_repairs=_env_int("EIDA_MAX_PARSE_REPAIRS", 1, minimum=0),
            max_verification_repairs=_env_int("EIDA_MAX_VERIFICATION_REPAIRS", 1, minimum=0),
            max_adaptive_passes=_env_int("EIDA_MAX_ADAPTIVE_PASSES", 1, minimum=0),
            max_total_model_calls=_env_int("EIDA_MAX_TOTAL_MODEL_CALLS", 2, minimum=1),
            max_tokens=_env_int("CTR_MAX_TOKENS", 600, minimum=16),
            temperature=_env_float("CTR_TEMPERATURE", 0.0),
            request_timeout=_env_int("CTR_TIMEOUT", 300, minimum=1),
            dry=_env_bool("CTR_DRY", False) or _env_bool("EIDA_DRY", False),
            provenance_path=provenance,
            cost_input_per_mtok=_env_float("EIDA_COST_INPUT_PER_MTOK", 0.0),
            cost_output_per_mtok=_env_float("EIDA_COST_OUTPUT_PER_MTOK", 0.0),
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe snapshot for provenance (never logs the API key)."""
        data = asdict(self)
        data["api_key"] = "***" if self.api_key else ""
        return data
