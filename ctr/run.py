"""Run a drafter through the correction loop and write a scored run.

    python -m ctr.run --split dev --drafter baselines.policy_only:draft --name rules-only --maya off
    python -m ctr.run --split dev --drafter baselines.maya_staffing:draft --name maya-start
    python -m ctr.run --split dev --drafter baselines.llm_drafter:draft --name my-model --limit 50

The drafter is any function draft(task, desk_card, desk_history, notes) -> plan.
Writes runs/<name>/rows.jsonl and runs/<name>/summary.json (include it in your submission).
"""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import time
from pathlib import Path

from .score import load_split, run

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--drafter", required=True, help="module:function")
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--desks", default="", help="comma-separated desk ids to run")
    ap.add_argument("--gpu", default="none", help="GPU type used, for the compute log, e.g. T4, A100-40GB")
    ap.add_argument("--maya", default="full", choices=["off", "on", "full"],
                    help="human context the drafter sees: off = HR record only, on = plus people context, "
                         "full = plus approver context (default)")
    args = ap.parse_args()

    mod, fn = args.drafter.split(":")
    drafter = getattr(importlib.import_module(mod), fn)
    tasks, cards, history = load_split(ROOT / "data", args.split)
    if args.desks:
        keep = set(args.desks.split(","))
        tasks = [t for t in tasks if t["desk_id"] in keep]
    if args.limit:
        tasks = tasks[: args.limit]
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / "rows.jsonl", "w") as log:
        rows, summary = run(tasks, cards, history, drafter, log=log, arm=args.maya)
    wall = time.time() - t0
    summary.update({"run": args.name, "split": args.split, "drafter": args.drafter, "maya_arm": args.maya,
                    "wall_clock_hours": round(wall / 3600, 4), "gpu": args.gpu,
                    "gpu_hours": round(wall / 3600, 4) if args.gpu != "none" else 0.0,
                    "machine": platform.platform()})
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
