"""M7 — Challenge-compatible output adapter."""
from __future__ import annotations

from typing import Any


def selection_plan(assigned_ids: list[str], approver: str) -> dict[str, Any]:
    return {
        "assigned": sorted(str(x) for x in assigned_ids),
        "approver": str(approver).strip(),
        "escalate": False,
    }


def escalation_plan(owner: str) -> dict[str, Any]:
    return {
        "assigned": [],
        "approver": str(owner).strip(),
        "escalate": True,
    }


def validate_plan(plan: Any) -> list[str]:
    """Validate the challenge plan contract used by ctr.score.normalise/review."""
    errors: list[str] = []
    if not isinstance(plan, dict):
        return ["plan must be a dict"]
    expected = {"assigned", "approver", "escalate"}
    if set(plan.keys()) != expected:
        errors.append(f"plan keys must be exactly {sorted(expected)}; got {sorted(plan.keys())}")
    assigned = plan.get("assigned")
    if not isinstance(assigned, list) or any(not isinstance(x, str) for x in assigned):
        errors.append("assigned must be a list of strings")
    elif assigned != sorted(assigned):
        errors.append("assigned must be sorted")
    approver = plan.get("approver")
    if not isinstance(approver, str) or not approver.strip():
        errors.append("approver must be a non-empty string")
    if not isinstance(plan.get("escalate"), bool):
        errors.append("escalate must be boolean")
    if plan.get("escalate") is True and assigned:
        errors.append("escalated plan must assign nobody")
    return errors
