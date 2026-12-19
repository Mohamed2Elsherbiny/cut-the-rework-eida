"""Model baseline: an open model drafts the plan from the desk card, the desk's
past approved plans and the roster, then revises on the reviewer's notes.

Works with any OpenAI-compatible endpoint (vLLM, Ollama, LM Studio, a hosted service):

    export CTR_BASE_URL=http://localhost:8000/v1
    export CTR_MODEL=your-model-name
    export CTR_API_KEY=anything            # if your server needs one
    export CTR_HISTORY=3                   # past plans shown per desk (0-12)
    python -m ctr.run --split dev --drafter baselines.llm_drafter:draft --name my-run --limit 40

Only the Python standard library is used.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

BASE = os.environ.get("CTR_BASE_URL", "http://localhost:8000/v1").rstrip("/")
MODEL = os.environ.get("CTR_MODEL", "model")
KEY = os.environ.get("CTR_API_KEY", "none")
N_HIST = int(os.environ.get("CTR_HISTORY", "3"))
MAX_TOKENS = int(os.environ.get("CTR_MAX_TOKENS", "600"))

SYSTEM = (
    "You staff shifts for one desk. Follow the desk's written rules exactly, and copy how the desk "
    "chose between eligible people in its past approved plans. Answer with JSON only: "
    '{"assigned": ["person_id", ...], "approver": "team_lead|desk_manager|head_of_unit|<escalation owner>", '
    '"escalate": true|false}. If the request asks to waive a rule, or there are not enough eligible people, '
    "escalate to the escalation owner and assign nobody. When Maya columns are shown they are confirmed "
    "facts: count confirmed_hours against the weekly cap, and never assign anyone with andon yes. "
    "When Maya approver context is shown, it can move a team_lead plan up to desk_manager."
)


def _role_certs(card, role):
    for r in card.get("roles", []):
        if r["name"] == role:
            return r["certs"]
    return []


def _yn(v):
    return "yes" if v else "no"


def _roster_lines(roster, certs, people=None):
    """One compact row per person. Only the certificates the requested role needs are shown.
    With Maya context, confirmed_hours replaces hours_this_week and three columns are added."""
    dep = any("deployable" in p for p in roster)
    head = ["person_id", "grade", "clearance", "confirmed_hours" if people else "hours_this_week",
            "last_shift_end", "hourly_rate", "on_leave"]
    head += ["deployable"] if dep else []
    head += [f"{c} expires" for c in certs]
    head += ["andon", "task_fit", "consult"] if people else []
    rows = [" | ".join(head)]
    for p in roster:
        m = (people or {}).get(p["person_id"])
        cells = [p["person_id"], str(p["grade"]), str(p["clearance"]),
                 str(m["confirmed_hours"] if m else p["hours_this_week"]),
                 p["last_shift_end"], f'{p["hourly_rate"]:g}', _yn(p["on_leave"])]
        cells += [_yn(p.get("deployable", True))] if dep else []
        cells += [p["certificates"].get(c, "none") for c in certs]
        cells += [_yn(m["andon_open"]), f'{m["task_fit"]:.2f}', _yn(m["consult"])] if m else []
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def _maya(item):
    m = item.get("maya") or {}
    return m.get("people"), m.get("approver")


def _approver_text(ctx):
    return ("MAYA APPROVER CONTEXT: team_lead may sign out-of-hours shifts (start 18:00 or later): "
            f'{_yn(ctx["team_lead_out_of_hours"])}; team_lead signs for at most {ctx["team_lead_max_headcount"]} '
            "people; if anyone assigned has consult yes, desk_manager signs.")


def _card_text(card):
    lines = [f'{card["name"]} ({card["sector"]})']
    for k, v in card["rules"].items():
        lines.append(f"- {k.replace('_', ' ')}: {v}")
    for r in card["roles"]:
        lines.append(f'- role {r["name"]}: certificates {", ".join(r["certs"])}; minimum clearance {r["min_clearance"]}')
    for k, v in card["sign_off"].items():
        lines.append(f"- sign-off {k}: {v}")
    lines.append(f'- escalation owner: {card["escalation_owner"]}')
    return "\n".join(lines)


def _req(r):
    s = f'role {r["role"]}, start {r["shift_start"]}, {r["shift_hours"]} hours, headcount {r["headcount"]}'
    if r.get("waiver_requested"):
        s += ", waiver requested"
    if r.get("note"):
        s += f', note: {r["note"]}'
    return s


def build_prompt(task, card, history, notes):
    parts = [f"DESK CARD\n{_card_text(card)}"]
    people, ctx = _maya(task)
    if ctx:
        parts.append(_approver_text(ctx))
    for h in history[:N_HIST]:
        certs = _role_certs(card, h["request"]["role"])
        parts.append(f"PAST REQUEST: {_req(h['request'])}\n{_roster_lines(h['roster'], certs, _maya(h)[0])}\n"
                     f"APPROVED PLAN: {json.dumps(h['answer'])}")
    certs = _role_certs(card, task["request"]["role"])
    parts.append(f"NEW REQUEST: {_req(task['request'])}\n{_roster_lines(task['roster'], certs, people)}")
    if notes:
        parts.append("YOUR LAST PLAN WAS SENT BACK. REVIEWER NOTES:\n- " + "\n- ".join(notes))
    parts.append("PLAN (JSON only):")
    return "\n\n".join(parts)


def _chat(prompt):
    return _chat_with(SYSTEM, prompt)


def _chat_with(system, prompt):
    body = json.dumps({"model": MODEL, "temperature": 0, "max_tokens": MAX_TOKENS,
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]})
    req = urllib.request.Request(f"{BASE}/chat/completions", data=body.encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        raise SystemExit(f"The model server at {BASE} answered {e.code}: {e.read()[:300]!r}. "
                         f"Check CTR_MODEL ({MODEL!r}) matches a model the server is serving.")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
        raise SystemExit(f"Could not reach a model server at {BASE} ({e}). Start one first (see README, "
                         "'Free GPUs'), or set CTR_BASE_URL to where yours is running.")


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def draft(task, card, history, notes):
    return parse(_chat(build_prompt(task, card, history, notes)))
