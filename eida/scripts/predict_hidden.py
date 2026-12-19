"""Produce one-shot hidden predictions for the Cut the Rework Stream 2 entry.

Usage (after hidden files are released; run ONCE):

    CTR_BASE_URL=http://<organiser-model>/v1 CTR_MODEL=<fixed-model> \
      python3 -m eida.scripts.predict_hidden \
        --tasks data/tasks_hidden.jsonl \
        --desks data/desks_hidden.jsonl \
        --history data/history_hidden.jsonl \
        --out predictions_hidden.jsonl

By default the script refuses to overwrite an existing predictions file so the
single allowed hidden run cannot be repeated accidentally.  It calls the EIDA
orchestrator once per task (no challenge correction-loop feedback) and writes
matching keys only: task_id, assigned, approver, escalate.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from ctr.score import view
from eida.adapters.challenge_output import validate_plan
from eida.core.configuration import EIDAConfig
from eida.core.orchestration import EIDAOrchestrator
from eida.observability.provenance import ProvenanceLogger, summarize_provenance


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class _CaptureLogger:
    def __init__(self, path: str | None):
        self.inner = ProvenanceLogger(path)
        self.records: list[dict[str, Any]] = []

    def write(self, record: dict[str, Any]) -> None:
        self.records.append(record)
        self.inner.write(record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", default="data/tasks_hidden.jsonl")
    parser.add_argument("--desks", default="data/desks_hidden.jsonl")
    parser.add_argument("--history", default="data/history_hidden.jsonl")
    parser.add_argument("--out", default="predictions_hidden.jsonl")
    parser.add_argument("--run-config", default="run.json",
                        help="optional run.json supplying maya arm and history budget")
    parser.add_argument("--arm", default="", choices=["", "off", "on", "full"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry", action="store_true", help="smoke test without model calls")
    parser.add_argument("--force", action="store_true",
                        help="explicitly allow overwriting an existing output file")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        raise SystemExit(
            f"{out_path} already exists. Hidden predictions must be produced once; "
            "pass --force only if this is an intentional separate smoke file."
        )

    run_cfg: dict[str, Any] = {}
    if args.run_config and Path(args.run_config).exists():
        run_cfg = json.loads(Path(args.run_config).read_text(encoding="utf-8"))
    if args.arm:
        arm = args.arm
    else:
        arm = str(run_cfg.get("maya", "full"))
    history_budget = run_cfg.get("history")
    if history_budget is not None and "CTR_HISTORY" not in os.environ:
        os.environ["CTR_HISTORY"] = str(history_budget)
    if args.dry:
        os.environ["CTR_DRY"] = "1"
    if "EIDA_PROVENANCE_PATH" not in os.environ:
        os.environ["EIDA_PROVENANCE_PATH"] = "runs/eida_provenance_hidden.jsonl"

    tasks = load_jsonl(args.tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    cards = {c["desk_id"]: c for c in load_jsonl(args.desks)}
    history: dict[str, list[dict[str, Any]]] = {}
    for item in load_jsonl(args.history):
        history.setdefault(item["desk_id"], []).append(item)

    config = EIDAConfig.from_env()
    capture = _CaptureLogger(config.provenance_path)
    orchestrator = EIDAOrchestrator(
        config=config,
        provenance_logger=capture,
        session_meta={
            "script": "eida.scripts.predict_hidden",
            "tasks_file": str(args.tasks),
            "arm": arm,
            "task_count": len(tasks),
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    plans: list[dict[str, Any]] = []
    with open(out_path, "w", encoding="utf-8") as handle:
        for index, task in enumerate(tasks, 1):
            desk_id = task.get("desk_id")
            if desk_id not in cards:
                raise SystemExit(f"Task {task.get('task_id')} references unknown desk {desk_id!r}")
            card = cards[desk_id]
            visible_task = view(task, arm)
            desk_history = [view(h, arm, keep_answer=True) for h in history.get(desk_id, [])]
            try:
                plan = orchestrator.run(visible_task, card, desk_history, [])
            except Exception as exc:
                # Last-resort contract safety so a single hidden run cannot crash.
                owner = "staffing_committee"
                if isinstance(card, dict) and isinstance(card.get("escalation_owner"), str):
                    owner = card["escalation_owner"].strip() or owner
                plan = {"assigned": [], "approver": owner, "escalate": True}
                print(
                    f"warning: task {task.get('task_id')} fell back to safe escalation: "
                    f"{type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            errors = validate_plan(plan)
            if errors:
                raise SystemExit(f"Invalid plan for {task.get('task_id')}: {errors}")
            line = {
                "task_id": task["task_id"],
                "assigned": plan["assigned"],
                "approver": plan["approver"],
                "escalate": plan["escalate"],
            }
            handle.write(json.dumps(line, ensure_ascii=False) + "\n")
            handle.flush()
            plans.append(line)
            if index % 10 == 0 or index == len(tasks):
                print(f"processed {index}/{len(tasks)} tasks", file=sys.stderr, flush=True)

    elapsed = time.perf_counter() - started
    summary = summarize_provenance(capture.records)
    summary.update({
        "tasks": len(plans),
        "arm": arm,
        "model": config.model,
        "history_k": config.history_k,
        "output": str(out_path),
        "wall_seconds": round(elapsed, 2),
        "seconds_per_task": round(elapsed / max(1, len(plans)), 3),
    })
    summary_path = Path("runs") / "eida_hidden_run_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
