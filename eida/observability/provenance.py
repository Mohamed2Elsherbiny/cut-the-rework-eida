"""Structured JSONL provenance log and summary helpers."""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Iterable


class ProvenanceLogger:
    """Append episode provenance records as JSONL.  ``path=None`` disables I/O."""

    def __init__(self, path: str | None):
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            return
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def summarize_provenance(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate provenance records into outcome / cost / verification metrics."""
    source_counts: dict[str, int] = {}
    total = 0
    model_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    latency_ms = 0.0
    verification_detected = 0
    verification_rejected = 0
    verification_recovered = 0
    parse_failures = 0
    adaptive_second_passes = 0
    consistency_status: dict[str, int] = {}
    sufficient_false = 0
    escalated = 0
    by_module_latency: dict[str, float] = {}
    model_only_tokens = 0
    repaired_tokens = 0
    fallback_tokens = 0
    escalation_tokens = 0
    fallback_tasks = 0
    for rec in records:
        total += 1
        source = rec.get("outcome_source", "unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
        if source == "fallback":
            fallback_tasks += 1
        metrics = rec.get("metrics", {})
        tokens = metrics.get("tokens", {})
        calls = int(tokens.get("model_calls", 0))
        t_tok = int(tokens.get("total_tokens", 0))
        model_calls += calls
        prompt_tokens += int(tokens.get("prompt_tokens", 0))
        completion_tokens += int(tokens.get("completion_tokens", 0))
        total_tokens += t_tok
        latency_ms += float(rec.get("total_latency_ms", 0.0))
        if source == "model_only":
            model_only_tokens += t_tok
        elif source == "repaired":
            repaired_tokens += t_tok
        elif source == "fallback":
            fallback_tokens += t_tok
        elif source == "escalation_m2":
            escalation_tokens += t_tok
        flags = rec.get("flags", {})
        verification_detected += int(bool(flags.get("verification_detected")))
        verification_rejected += int(bool(flags.get("verification_rejected")))
        verification_recovered += int(bool(flags.get("verification_recovered")))
        parse_failures += int(flags.get("parse_failures", 0) or 0)
        adaptive_second_passes += int(bool(flags.get("adaptive_second_pass_used")))
        if flags.get("sufficient") is False:
            sufficient_false += 1
        if source == "escalation_m2":
            escalated += 1
        ver = rec.get("verification", {}) or {}
        cons = (ver.get("consistency") or {}).get("status", "not_run")
        consistency_status[cons] = consistency_status.get(cons, 0) + 1
        mods = metrics.get("modules", {}) or {}
        for name, mod in mods.items():
            by_module_latency[name] = round(
                by_module_latency.get(name, 0.0) + float(mod.get("latency_ms", 0.0)), 3
            )
    n = total or 1
    return {
        "records": total,
        "outcome_sources": source_counts,
        "escalation_records": escalated,
        "fallback_records": fallback_tasks,
        "model_calls": model_calls,
        "model_calls_per_record": round(model_calls / n, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tokens_per_record": round(total_tokens / n, 2),
        "model_only_tokens": model_only_tokens,
        "repaired_tokens": repaired_tokens,
        "fallback_tokens": fallback_tokens,
        "escalation_tokens": escalation_tokens,
        "mean_latency_ms": round(latency_ms / n, 2),
        "total_latency_ms": round(latency_ms, 2),
        "by_module_latency_ms": by_module_latency,
        "parse_failures": parse_failures,
        "verification_detected": verification_detected,
        "verification_rejected": verification_rejected,
        "verification_recovered": verification_recovered,
        "adaptive_second_passes": adaptive_second_passes,
        "sufficient_false": sufficient_false,
        "consistency_status": consistency_status,
    }
