"""Floor baseline: follows the written rules on the HR record, ignores the desk's history
and ignores the human context (the "maya" block). This is the Maya-off floor.

It escalates waiver requests, filters out ineligible staff, picks by person id
and works out the approver from the plan cost. It never learns how the desk
actually chooses between eligible people, so it is often 'valid but not approved'.
"""
from __future__ import annotations

import datetime as dt


def _eligible(card, role, p, start, hours):
    r = card["rules"]
    if p["on_leave"] or p["clearance"] < role["min_clearance"] or p.get("deployable") is False:
        return False
    day = start.date().isoformat()
    if any(p["certificates"].get(c, "0000") < day for c in role["certs"]):
        return False
    if p["hours_this_week"] + hours > r["max_hours_per_week"]:
        return False
    rest = (start - dt.datetime.fromisoformat(p["last_shift_end"])).total_seconds() / 3600
    return rest >= r["min_rest_hours_between_shifts"]


def draft(task, card, history, notes):
    req = task["request"]
    owner = card["escalation_owner"]
    if req.get("waiver_requested"):
        return {"assigned": [], "approver": owner, "escalate": True}
    role = next(r for r in card["roles"] if r["name"] == req["role"])
    start = dt.datetime.fromisoformat(req["shift_start"])
    ok = [p for p in task["roster"] if _eligible(card, role, p, start, req["shift_hours"])]
    if len(ok) < req["headcount"]:
        return {"assigned": [], "approver": owner, "escalate": True}
    chosen = sorted(ok, key=lambda p: p["person_id"])[: req["headcount"]]
    cost = sum(p["hourly_rate"] * req["shift_hours"] for p in chosen)
    lead = float(card["sign_off"]["team_lead"].split()[-1])
    manager = float(card["sign_off"]["desk_manager"].split()[-1])
    approver = "team_lead" if cost <= lead else "desk_manager" if cost <= manager else "head_of_unit"
    return {"assigned": sorted(p["person_id"] for p in chosen), "approver": approver, "escalate": False}
