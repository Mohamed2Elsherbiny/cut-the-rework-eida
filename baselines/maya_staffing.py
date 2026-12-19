"""Starting point: the Maya staffing baseline. Start here, not from zero.

It does what the Maya staffing model does before any learning:
  1. Gates first. A person who fails a gate is out, whatever their score. It uses the
     confirmed hours and the open-Andon flag from the human context, not the HR record.
  2. Ranks the eligible by task fit.
  3. Routes the plan to the right approver using the approver context.

What it does not know is the desk's unwritten habit for choosing between eligible
people. That is only in the desk's past approved plans, and closing that gap is the
challenge. With the human context switched off it falls back to the rules-only floor.
"""
from __future__ import annotations

import datetime as dt

from ctr.score import _problems, context_for, required_approver
from . import policy_only


def draft(task, card, history, notes):
    if not task.get("maya"):
        return policy_only.draft(task, card, history, notes)
    req = task["request"]
    owner = card["escalation_owner"]
    if req.get("waiver_requested"):
        return {"assigned": [], "approver": owner, "escalate": True}
    role = next(r for r in card["roles"] if r["name"] == req["role"])
    start = dt.datetime.fromisoformat(req["shift_start"])
    ok = [p for p in task["roster"]
          if not _problems(card, role, p, start, req["shift_hours"], context_for(task, p))]
    if len(ok) < req["headcount"]:
        return {"assigned": [], "approver": owner, "escalate": True}
    chosen = sorted(ok, key=lambda p: (-context_for(task, p)["task_fit"], p["person_id"]))[: req["headcount"]]
    approver, _ = required_approver(card, req, chosen, task)
    return {"assigned": sorted(p["person_id"] for p in chosen), "approver": approver, "escalate": False}
