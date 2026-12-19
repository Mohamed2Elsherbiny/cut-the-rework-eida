"""Scorer and correction loop for Cut the Rework.

review() plays the desk's reviewer: it approves a plan only if it matches the desk's
approved plan, and otherwise sends it back with correction notes.

run() is the correction loop: draft, review, revise, up to 5 revisions.
Right first time = approved on the first draft (0 correction rounds).
Unresolved after 5 revisions scores 6 rounds.

Every task carries a "maya" block: the human context a staffing system of record
does not hold. The reviewer always judges against it. What your drafter sees depends
on the arm you run:
    off   the HR record only
    on    plus context on people (confirmed hours, open Andon, task fit, consultation)
    full  plus approver context (what the team lead may sign at this desk)
"""
from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

MAX_REVISIONS = 5
UNRESOLVED = 6
VALID_APPROVERS = {"team_lead", "desk_manager", "head_of_unit"}
LEVELS = ["team_lead", "desk_manager", "head_of_unit"]
OUT_OF_HOURS_FROM = 18  # a shift starting at 18:00 or later is out of hours
ARMS = ("off", "on", "full")


def view(item: dict, arm: str = "full", keep_answer: bool = False) -> dict:
    """What a drafter is allowed to see of a task or a past plan under an arm."""
    out = {k: v for k, v in item.items() if keep_answer or k != "answer"}
    if arm == "off":
        out.pop("maya", None)
    elif arm == "on" and "maya" in out:
        out["maya"] = {"people": out["maya"]["people"]}
    return out


def context_for(task: dict, p: dict) -> dict:
    """Human context for one person. Falls back to the HR record when the task has none."""
    m = ((task.get("maya") or {}).get("people") or {}).get(p["person_id"])
    return m or {"confirmed_hours": p["hours_this_week"], "andon_open": False, "task_fit": 0.5, "consult": False}


def out_of_hours(req: dict) -> bool:
    return dt.datetime.fromisoformat(req["shift_start"]).hour >= OUT_OF_HOURS_FROM


def required_approver(card: dict, req: dict, chosen: list, task: dict) -> tuple[str, str]:
    """Who signs a plan, and why. The cost ladder is on the desk card; approver context can move
    a team-lead plan up to the desk manager."""
    cost = sum(p["hourly_rate"] * req["shift_hours"] for p in chosen)
    lead, manager = _limits(card)
    level = 0 if cost <= lead else 1 if cost <= manager else 2
    why = f"a plan costing {cost:.0f}"
    if level == 0:
        ctx = (task.get("maya") or {}).get("approver")
        if ctx and out_of_hours(req) and not ctx["team_lead_out_of_hours"]:
            level, why = 1, "an out-of-hours shift (the team lead cannot sign these at this desk)"
        elif ctx and req["headcount"] > ctx["team_lead_max_headcount"]:
            level, why = 1, f"a team of {req['headcount']} (the team lead signs for at most {ctx['team_lead_max_headcount']})"
        else:
            need = [p["person_id"] for p in chosen if context_for(task, p)["consult"]]
            if need:
                level, why = 1, f"a plan where {', '.join(need)} must be consulted first"
    return LEVELS[level], why


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _problems(card: dict, role: dict, p: dict, start: dt.datetime, hours: int, m: dict | None = None) -> list[str]:
    r = card["rules"]
    m = m or {"confirmed_hours": p["hours_this_week"], "andon_open": False}
    probs = []
    if p["on_leave"]:
        probs.append("on leave")
    if p.get("deployable") is False:
        probs.append("not deployable")
    if m["andon_open"]:
        probs.append("has an open Andon (a blocker they raised is unresolved)")
    day = start.date().isoformat()
    for c in role["certs"]:
        exp = p["certificates"].get(c)
        if exp is None:
            probs.append(f"missing certificate {c}")
        elif exp < day:
            probs.append(f"certificate {c} expired {exp}")
    if p["clearance"] < role["min_clearance"]:
        probs.append(f"clearance {p['clearance']} below role minimum {role['min_clearance']}")
    if m["confirmed_hours"] + hours > r["max_hours_per_week"]:
        stale = " (confirmed hours differ from the HR record)" if m["confirmed_hours"] != p["hours_this_week"] else ""
        probs.append(f"would reach {m['confirmed_hours'] + hours} hours, cap is {r['max_hours_per_week']}{stale}")
    rest = (start - dt.datetime.fromisoformat(p["last_shift_end"])).total_seconds() / 3600
    if rest < r["min_rest_hours_between_shifts"]:
        probs.append(f"only {rest:.0f}h rest, minimum is {r['min_rest_hours_between_shifts']}h")
    return probs


def _limits(card: dict) -> tuple[float, float]:
    lead = float(card["sign_off"]["team_lead"].split()[-1])
    manager = float(card["sign_off"]["desk_manager"].split()[-1])
    return lead, manager


def normalise(plan) -> dict | None:
    if not isinstance(plan, dict):
        return None
    try:
        assigned = sorted(str(x) for x in plan.get("assigned", []))
        return {"assigned": assigned, "approver": str(plan.get("approver", "")).strip(),
                "escalate": bool(plan.get("escalate", False))}
    except Exception:
        return None


def review(task: dict, card: dict, plan) -> tuple[bool, list[str]]:
    """Approve or send back. Notes explain what a reviewer would correct."""
    answer = task["answer"]
    plan = normalise(plan)
    if plan is None:
        return False, ['Plan is not readable. Send {"assigned": [...], "approver": "...", "escalate": true|false}.']
    if plan == answer:
        return True, []
    notes = []
    req = task["request"]
    owner = card["escalation_owner"]
    role = next(r for r in card["roles"] if r["name"] == req["role"])
    start = dt.datetime.fromisoformat(req["shift_start"])
    roster = {p["person_id"]: p for p in task["roster"]}
    eligible = [pid for pid, p in roster.items()
                if not _problems(card, role, p, start, req["shift_hours"], context_for(task, p))]

    if answer["escalate"] and not plan["escalate"]:
        why = ("the request asks to waive a rule" if req.get("waiver_requested")
               else f"only {len(eligible)} eligible staff for {req['headcount']} places")
        notes.append(f"This has to be escalated to {owner}: {why}.")
    elif plan["escalate"] and not answer["escalate"]:
        notes.append("No escalation needed: there are enough eligible staff within the rules.")
    elif plan["escalate"] and answer["escalate"]:
        if plan["assigned"]:
            notes.append("An escalated request assigns nobody.")
        if plan["approver"] != owner:
            notes.append(f"Escalations go to {owner}.")
        return False, notes

    if not plan["escalate"]:
        if len(plan["assigned"]) != req["headcount"]:
            n = req['headcount']
            notes.append(f"The request needs {n} {'person' if n == 1 else 'people'}; the plan has {len(plan['assigned'])}.")
        for pid in plan["assigned"]:
            if pid not in roster:
                notes.append(f"{pid} is not on this roster.")
                continue
            for pr in _problems(card, role, roster[pid], start, req["shift_hours"], context_for(task, roster[pid])):
                notes.append(f"{pid} cannot work this shift: {pr}.")
        if plan["assigned"] and all(pid in roster for pid in plan["assigned"]):
            need, why = required_approver(card, req, [roster[pid] for pid in plan["assigned"]], task)
            if plan["approver"] != need:
                notes.append(f"{why[0].upper() + why[1:]} is signed off by {need}, not {plan['approver'] or 'nobody'}.")
        if not notes and not answer["escalate"] and plan["assigned"] != answer["assigned"]:
            notes.append("Valid under the written rules, but not who this desk would pick. "
                         "Look at how it filled similar shifts before.")
    if not notes:
        notes.append("Not what the desk approved. Check the escalation decision, the people and the approver.")
    return False, notes


def run(tasks, cards, history, drafter, max_revisions=MAX_REVISIONS, log=None, arm="full"):
    """drafter(task_without_answer, card, desk_history, notes) -> plan dict.

    notes is [] for the first draft and the reviewer's notes after that.
    arm sets how much human context the drafter sees: off, on or full.
    Returns per-task rows and summary metrics.
    """
    rows = []
    seen = {d: [view(h, arm, keep_answer=True) for h in hs] for d, hs in history.items()}
    for task in tasks:
        card = cards[task["desk_id"]]
        visible = view(task, arm)
        notes, rounds, ok = [], 0, False
        t0 = time.time()
        for attempt in range(max_revisions + 1):
            plan = drafter(visible, card, seen.get(task["desk_id"], []), notes)
            ok, notes = review(task, card, plan)
            if ok:
                rounds = attempt
                break
        if not ok:
            rounds = UNRESOLVED
        rows.append({"task_id": task["task_id"], "desk_id": task["desk_id"], "rounds": rounds,
                     "first_pass": rounds == 0, "resolved": ok,
                     "escalation_case": task["answer"]["escalate"], "seconds": round(time.time() - t0, 3)})
        if log:
            log.write(json.dumps(rows[-1]) + "\n")
    return rows, summarise(rows)


def summarise(rows) -> dict:
    n = len(rows) or 1
    esc = [r for r in rows if r["escalation_case"]]
    return {
        "tasks": len(rows),
        "right_first_time": round(sum(r["first_pass"] for r in rows) / n, 4),
        "mean_correction_rounds": round(sum(r["rounds"] for r in rows) / n, 3),
        "unresolved": sum(not r["resolved"] for r in rows),
        "escalation_cases_first_time": (round(sum(r["first_pass"] for r in esc) / len(esc), 4) if esc else None),
    }


def score_predictions(tasks, cards, predictions: dict) -> tuple[list, dict]:
    """First-pass scoring of a predictions file (used for the hidden desks on Sunday)."""
    rows = []
    for t in tasks:
        ok, _ = review(t, cards[t["desk_id"]], predictions.get(t["task_id"]))
        rows.append({"task_id": t["task_id"], "desk_id": t["desk_id"], "rounds": 0 if ok else UNRESOLVED,
                     "first_pass": ok, "resolved": ok, "escalation_case": t["answer"]["escalate"]})
    s = summarise(rows)
    s.pop("mean_correction_rounds")
    return rows, s


def load_split(root: Path, split: str):
    tasks = load_jsonl(root / f"tasks_{split}.jsonl")
    cards = {c["desk_id"]: c for c in load_jsonl(root / f"desks_{split}.jsonl")}
    history = {}
    for h in load_jsonl(root / f"history_{split}.jsonl"):
        history.setdefault(h["desk_id"], []).append(h)
    return tasks, cards, history
