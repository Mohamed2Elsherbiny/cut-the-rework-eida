"""Stream 3 scorer: how good is your reviewer?

Your reviewer reads a request, the roster and a proposed plan, and says
"approve" or "send_back". Some plans are right; some carry one planted error.

    python -m ctr.score_reviewer --split dev --predictions my_reviewer_dev.jsonl

predictions file: one JSON per line: {"item_id": "...", "verdict": "approve" | "send_back"}

Accuracy check (the bar a reviewer must pass to become the second scorer):
  - agreement with the desk's verdict at least 0.95, and
  - catches at least 0.90 of planted errors, and
  - wrongly sends back at most 0.05 of correct plans.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .score import load_jsonl

ROOT = Path(__file__).resolve().parent.parent


def score(items, preds):
    agree, caught, wrong_sendback = 0, Counter(), 0
    planted, correct = Counter(), 0
    for it in items:
        v = (preds.get(it["item_id"]) or {}).get("verdict")
        agree += v == it["verdict"]
        if it["verdict"] == "send_back":
            planted[it["error_type"]] += 1
            caught[it["error_type"]] += v == "send_back"
        else:
            correct += 1
            wrong_sendback += v != "approve"
    n_err = sum(planted.values())
    res = {
        "items": len(items),
        "agreement": round(agree / max(1, len(items)), 4),
        "planted_errors_caught": round(sum(caught.values()) / max(1, n_err), 4),
        "correct_plans_sent_back": round(wrong_sendback / max(1, correct), 4),
        "caught_by_error_type": {k: f"{caught[k]}/{planted[k]}" for k in sorted(planted)},
    }
    res["passes_accuracy_check"] = (res["agreement"] >= 0.95 and res["planted_errors_caught"] >= 0.90
                                    and res["correct_plans_sent_back"] <= 0.05)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--predictions", required=True)
    a = ap.parse_args()
    items = load_jsonl(ROOT / "data" / f"reviewer_{a.split}.jsonl")
    preds = {p["item_id"]: p for p in load_jsonl(a.predictions)}
    print(json.dumps(score(items, preds), indent=2))


if __name__ == "__main__":
    main()
