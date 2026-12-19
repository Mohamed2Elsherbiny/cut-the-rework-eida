"""Stream 1 starting point: Maya plus your model. You start at the Maya score, not at zero.

Maya does the part that is already solved, as declared tools:
  1. The gates: the written rules plus the human context (confirmed hours, open Andon,
     deployable). Anyone who fails a gate is off the shortlist.
  2. Escalation: a waiver request, or too few eligible people, goes to the escalation owner.
  3. A ranked shortlist of everyone eligible (by task fit), with Maya's suggested pick.
  4. The approver for whatever team is finally picked (cost ladder plus approver context).

Your model does the part that is not solved: choosing between eligible people the way
this desk does. That habit is only in the desk's past approved plans, so the prompt shows
each past request as the shortlist Maya would have built, plus who the desk approved.

If the model's answer is unusable (bad JSON, wrong headcount, someone not on the
shortlist), Maya's own pick goes in. An untrained model that copies Maya's suggestion
scores the Maya start (46.3% on dev); every point above that is what your model adds.

    export CTR_BASE_URL=http://localhost:8000/v1 CTR_MODEL=mine CTR_HISTORY=6
    python -m ctr.run --split dev --drafter baselines.maya_llm:draft --name maya-plus-mine

Set CTR_DRY=1 to run without a model server (Maya's pick every time) and check plumbing.
Only the Python standard library is used.
"""
from __future__ import annotations

import datetime as dt
import json
import os

from ctr.score import _problems, context_for, required_approver

N_HIST = int(os.environ.get("CTR_HISTORY", "6"))
DRY = os.environ.get("CTR_DRY") == "1"

SYSTEM = (
    "You staff shifts for one desk. Maya has already applied the desk's rules and the human context, "
    "so everyone on the shortlist may be assigned. Your job is to choose between them the way this desk "
    "does: study who the desk approved in its past plans and copy its habit. Maya's suggestion ranks by "
    "task fit only and is often not the desk's choice. Answer with JSON only: "
    '{"assigned": ["person_id", ...]} with exactly the number of people requested, all from the shortlist.'
)

COLS = "person_id | confirmed_hours | grade | hourly_rate | rest_hours | task_fit"


def shortlist(task: dict, card: dict, req: dict | None = None):
    """Maya's tools. Returns (escalate_plan or None, ranked eligible people, Maya's pick)."""
    req = req or task["request"]
    owner = card["escalation_owner"]
    if req.get("waiver_requested"):
        return {"assigned": [], "approver": owner, "escalate": True}, [], []
    role = next(r for r in card["roles"] if r["name"] == req["role"])
    start = dt.datetime.fromisoformat(req["shift_start"])
    ok = [p for p in task["roster"]
          if not _problems(card, role, p, start, req["shift_hours"], context_for(task, p))]
    if len(ok) < req["headcount"]:
        return {"assigned": [], "approver": owner, "escalate": True}, [], []
    ranked = sorted(ok, key=lambda p: (-context_for(task, p)["task_fit"], p["person_id"]))
    return None, ranked, ranked[: req["headcount"]]


def _rows(task, ranked):
    start = dt.datetime.fromisoformat(task["request"]["shift_start"])
    out = [COLS]
    for p in ranked:
        m = context_for(task, p)
        rest = (start - dt.datetime.fromisoformat(p["last_shift_end"])).total_seconds() / 3600
        out.append(f'{p["person_id"]} | {m["confirmed_hours"]} | {p["grade"]} | {p["hourly_rate"]:g} | '
                   f'{rest:.0f} | {m["task_fit"]:.2f}')
    return "\n".join(out)


def _req(r):
    return f'role {r["role"]}, start {r["shift_start"]}, {r["shift_hours"]} hours, headcount {r["headcount"]}'


def build_prompt(task, card, history, notes, ranked=None, pick=None):
    if ranked is None:
        _, ranked, pick = shortlist(task, card)
    parts = [f'DESK: {card["name"]} ({card["sector"]})']
    shown = 0
    for h in history:
        if shown >= N_HIST:
            break
        ans = h.get("answer") or {}
        if ans.get("escalate") or not ans.get("assigned"):
            continue
        esc, h_ranked, _ = shortlist(h, card)
        if esc:
            continue
        parts.append(f"PAST REQUEST: {_req(h['request'])}\nSHORTLIST:\n{_rows(h, h_ranked)}\n"
                     f"DESK APPROVED: {json.dumps(sorted(ans['assigned']))}")
        shown += 1
    parts.append(f"NEW REQUEST: {_req(task['request'])}\nSHORTLIST:\n{_rows(task, ranked)}\n"
                 f"MAYA SUGGESTS: {json.dumps(sorted(p['person_id'] for p in pick))}")
    if notes:
        parts.append("YOUR LAST PLAN WAS SENT BACK. REVIEWER NOTES:\n- " + "\n- ".join(notes))
    parts.append("PLAN (JSON only):")
    return "\n\n".join(parts)


def _plan(task, card, chosen):
    approver, _ = required_approver(card, task["request"], chosen, task)
    return {"assigned": sorted(p["person_id"] for p in chosen), "approver": approver, "escalate": False}


def draft(task, card, history, notes):
    esc, ranked, pick = shortlist(task, card)
    if esc:
        return esc
    if DRY:
        return _plan(task, card, pick)
    from baselines.llm_drafter import _chat_with, parse
    reply = parse(_chat_with(SYSTEM, build_prompt(task, card, history, notes, ranked, pick)))
    by_id = {p["person_id"]: p for p in ranked}
    ids = reply.get("assigned") if isinstance(reply, dict) else None
    if (isinstance(ids, list) and len(set(map(str, ids))) == task["request"]["headcount"]
            and all(str(i) in by_id for i in ids)):
        return _plan(task, card, [by_id[str(i)] for i in ids])
    return _plan(task, card, pick)  # unusable answer: Maya's pick goes in
