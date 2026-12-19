"""Phase 3 matched-split ablation harness for EIDA.

Runs the same visible tasks through the EIDA orchestrator under E1-E6
configuration variants and records selection correctness, outcome source,
verification events, token usage and latency.  Results are written as JSON so
model-only, repaired and fallback behaviour stay clearly separated.

Example (local OpenAI-compatible server):
    CTR_BASE_URL=http://localhost:11434/v1 CTR_MODEL=qwen2.5:1.5b \
      python3 -m eida.experiments.run_ablations --tag qwen15-pilot \
      --task-ids D037-T014,D038-T013,D043-T024,D044-T013 --max-total-calls 1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from ctr.score import load_split, review, view
from eida.core.configuration import EIDAConfig
from eida.core.orchestration import EIDAOrchestrator
from eida.observability.provenance import ProvenanceLogger, load_records


CONDITIONS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "E1_raw": {"evidence_format": "raw"},
    "E1_structured": {"evidence_format": "structured"},
    "E2_k0": {"history_k": 0},
    "E3_in_prompt": {"context_placement": "in_prompt"},
    "E3_post_validation": {"context_placement": "post_validation"},
    "E4_relaxed_pool": {"relaxed_prompt_pool": True},
    "E5_constraint_only": {"consistency_enabled": False},
    "E5_off": {"verification_enabled": False, "consistency_enabled": False},
    "E6_conditional": {"adaptive_mode": "conditional", "max_total_model_calls": 2},
    "repair_pilot": {"max_total_model_calls": 2},
}


def _base_config(args: argparse.Namespace, provenance_path: str) -> EIDAConfig:
    return EIDAConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        history_k=2,
        evidence_format="compact",
        context_placement="pre_filter",
        relaxed_prompt_pool=False,
        verification_enabled=True,
        consistency_enabled=True,
        adaptive_mode="single",
        max_parse_repairs=1,
        max_verification_repairs=1,
        max_adaptive_passes=1,
        max_total_model_calls=args.max_total_calls,
        max_tokens=args.max_tokens,
        temperature=0.0,
        request_timeout=args.timeout,
        dry=args.dry,
        provenance_path=provenance_path,
    )


def _replace_config(cfg: EIDAConfig, overrides: dict[str, Any]) -> EIDAConfig:
    from dataclasses import replace
    return replace(cfg, **overrides)


def _select_tasks(tasks: list[dict], task_ids: list[str]) -> list[dict]:
    by_id = {t["task_id"]: t for t in tasks}
    missing = [tid for tid in task_ids if tid not in by_id]
    if missing:
        raise SystemExit(f"Unknown task ids: {missing}")
    return [by_id[tid] for tid in task_ids]


def run_condition(
    condition: str,
    tasks: list[dict],
    cards: dict,
    history: dict,
    args: argparse.Namespace,
    out_dir: Path,
    arm: str,
) -> dict[str, Any]:
    prov_dir = out_dir / "provenance"
    prov_dir.mkdir(parents=True, exist_ok=True)
    prov_path = prov_dir / f"{condition}.jsonl"
    if prov_path.exists():
        prov_path.unlink()
    overrides = dict(CONDITIONS[condition])
    if condition != "repair_pilot" and "max_total_model_calls" not in overrides:
        overrides["max_total_model_calls"] = args.max_total_calls
    if condition == "repair_pilot":
        overrides["max_total_model_calls"] = max(2, args.max_total_calls)
    cfg = _replace_config(_base_config(args, str(prov_path)), overrides)
    logger = ProvenanceLogger(str(prov_path))
    orchestrator = EIDAOrchestrator(
        config=cfg,
        provenance_logger=logger,
        session_meta={"experiment": "phase3_ablations", "condition": condition},
    )
    started = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for task in tasks:
        card = cards[task["desk_id"]]
        vis = view(task, arm)
        desk_hist = [view(h, arm, keep_answer=True) for h in history[task["desk_id"]]]
        t0 = time.perf_counter()
        plan = orchestrator.run(vis, card, desk_hist, [])
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        ok, notes = review(task, card, plan)
        rows.append({
            "task_id": task["task_id"],
            "desk_id": task["desk_id"],
            "family": card.get("family"),
            "plan": plan,
            "answer": task["answer"],
            "correct": bool(ok),
            "reviewer_notes": notes,
            "wall_ms": elapsed_ms,
            "escalated_answer": task["answer"].get("escalate"),
        })
        print(
            f"[{condition}] {task['task_id']} correct={ok} plan={plan['assigned']} "
            f"source_pending wall={elapsed_ms/1000:.1f}s",
            flush=True,
        )
    records = load_records(prov_path) if prov_path.exists() else []
    source_by_task = {r.get("task_id"): r for r in records}
    for row in rows:
        rec = source_by_task.get(row["task_id"], {})
        flags = rec.get("flags", {}) or {}
        row["outcome_source"] = rec.get("outcome_source", "missing")
        row["model_calls"] = int(rec.get("metrics", {}).get("tokens", {}).get("model_calls", 0))
        row["tokens"] = int(rec.get("metrics", {}).get("tokens", {}).get("total_tokens", 0))
        row["latency_ms"] = float(rec.get("total_latency_ms", row["wall_ms"]))
        row["parse_failures"] = int(flags.get("parse_failures", 0) or 0)
        row["verification_detected"] = bool(flags.get("verification_detected"))
        row["verification_rejected"] = bool(flags.get("verification_rejected"))
        row["verification_recovered"] = bool(flags.get("verification_recovered"))
        row["consistency_status"] = (
            (rec.get("verification", {}) or {}).get("consistency", {}) or {}
        ).get("status", "not_run")
        row["inferred_preference"] = flags.get("inferred_preference")
        row["sufficient"] = flags.get("sufficient")
        row["fallback_reason"] = flags.get("fallback_reason")
    source_counts: dict[str, int] = {}
    for row in rows:
        source_counts[row["outcome_source"]] = source_counts.get(row["outcome_source"], 0) + 1
    model_rows = [r for r in rows if r["outcome_source"] in {"model_only", "repaired"}]
    fallback_rows = [r for r in rows if r["outcome_source"] == "fallback"]
    consistency_counts: dict[str, int] = {}
    for row in rows:
        consistency_counts[row["consistency_status"]] = consistency_counts.get(row["consistency_status"], 0) + 1
    summary = {
        "condition": condition,
        "overrides": overrides,
        "tasks": len(rows),
        "correct": sum(1 for r in rows if r["correct"]),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
        "outcome_sources": source_counts,
        "model_valid_n": len(model_rows),
        "model_valid_correct": sum(1 for r in model_rows if r["correct"]),
        "fallback_n": len(fallback_rows),
        "fallback_correct": sum(1 for r in fallback_rows if r["correct"]),
        "mean_model_calls": round(sum(r["model_calls"] for r in rows) / max(1, len(rows)), 3),
        "total_tokens": sum(r["tokens"] for r in rows),
        "mean_tokens": round(sum(r["tokens"] for r in rows) / max(1, len(rows)), 2),
        "mean_latency_ms": round(sum(r["latency_ms"] for r in rows) / max(1, len(rows)), 2),
        "parse_failures": sum(r["parse_failures"] for r in rows),
        "verification_detected": sum(1 for r in rows if r["verification_detected"]),
        "verification_rejected": sum(1 for r in rows if r["verification_rejected"]),
        "verification_recovered": sum(1 for r in rows if r["verification_recovered"]),
        "consistency_status": consistency_counts,
        "wall_seconds": round(time.perf_counter() - started, 2),
        "config_model": cfg.model,
        "config_base_url": cfg.base_url,
        "provenance_path": str(prov_path),
        "rows": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="dev", choices=["dev", "train"])
    parser.add_argument("--arm", default="full", choices=["off", "on", "full"])
    parser.add_argument("--tag", default="pilot")
    parser.add_argument(
        "--task-ids",
        default="D037-T014,D038-T013,D043-T024,D044-T013",
        help="comma-separated task ids (default: 4-desk stratified dev pilot)",
    )
    parser.add_argument(
        "--conditions",
        default="baseline,E1_raw,E1_structured,E2_k0,E3_in_prompt,E3_post_validation,"
                    "E4_relaxed_pool,E5_constraint_only,E5_off,E6_conditional,repair_pilot",
    )
    parser.add_argument("--max-total-calls", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--base-url", default=os.environ.get("CTR_BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--model", default=os.environ.get("CTR_MODEL", "qwen2.5:1.5b"))
    parser.add_argument("--api-key", default=os.environ.get("CTR_API_KEY", "none"))
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args()

    tasks_all, cards, history = load_split(Path("data"), args.split)
    task_ids = [x.strip() for x in args.task_ids.split(",") if x.strip()]
    tasks = _select_tasks(tasks_all, task_ids)
    conditions = [x.strip() for x in args.conditions.split(",") if x.strip()]
    out_dir = Path("runs") / f"eida-ablation-{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    results: dict[str, Any] = {
        "schema": "eida.ablation.v1",
        "split": args.split,
        "arm": args.arm,
        "task_ids": task_ids,
        "base_url": args.base_url,
        "model": args.model,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "conditions": {},
    }
    for condition in conditions:
        if condition not in CONDITIONS:
            raise SystemExit(f"Unknown condition {condition!r}; choose from {sorted(CONDITIONS)}")
        # Resume support: skip conditions already present unless summary is empty.
        if condition in results["conditions"]:
            continue
        print(f"=== Condition {condition} ===", flush=True)
        summary = run_condition(condition, tasks, cards, history, args, out_dir, args.arm)
        results["conditions"][condition] = summary
        results["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(
            f"=== {condition}: acc={summary['accuracy']} sources={summary['outcome_sources']} "
            f"calls={summary['mean_model_calls']} tokens={summary['mean_tokens']} "
            f"latency_ms={summary['mean_latency_ms']} wall_s={summary['wall_seconds']} ===",
            flush=True,
        )
    results["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    summary_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
