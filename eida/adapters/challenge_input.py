"""M1 — Decision Interface adapter for the Cut the Rework challenge.

Validates and normalizes the visible task, desk card and history into internal
records.  It never reads or mutates an answer on the current task: if a caller
accidentally passes a task containing ``answer`` the adapter refuses it so the
hidden oracle cannot leak into inference.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any


class SchemaValidationError(ValueError):
    """Raised when a challenge input fails strict M1 validation."""


def _norm_key(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SchemaValidationError(f"{name} must be a non-empty string")
    return value.strip().lower()


def _req_str(value: Any, name: str, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise SchemaValidationError(f"{name} must be a string")
    text = value.strip()
    if not allow_empty and not text:
        raise SchemaValidationError(f"{name} must be non-empty")
    return text


def _number(value: Any, name: str, minimum: float | None = None) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaValidationError(f"{name} must be numeric")
    if minimum is not None and value < minimum:
        raise SchemaValidationError(f"{name} must be >= {minimum}")
    return value


def _int(value: Any, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaValidationError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise SchemaValidationError(f"{name} must be >= {minimum}")
    return value


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaValidationError(f"{name} must be boolean")
    return value


def _parse_dt(value: Any, name: str) -> dt.datetime:
    text = _req_str(value, name)
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError as exc:
        raise SchemaValidationError(f"{name} is not an ISO datetime: {text!r}") from exc


def _parse_date(value: Any, name: str) -> str:
    text = _req_str(value, name)
    try:
        if "T" in text:
            return dt.date.fromisoformat(text.split("T", 1)[0]).isoformat()
        return dt.date.fromisoformat(text).isoformat()
    except ValueError as exc:
        raise SchemaValidationError(f"{name} is not an ISO date: {text!r}") from exc


@dataclass
class NormalizedRequest:
    role: str
    shift_start: str
    shift_dt: dt.datetime
    shift_hours: int | float
    headcount: int
    waiver_requested: bool = False
    note: str = ""


@dataclass
class NormalizedRole:
    name: str
    certs: list[str]
    min_clearance: int | float


@dataclass
class NormalizedCard:
    desk_id: str
    name: str
    family: str
    sector: str
    rules: dict[str, Any]
    roles: dict[str, NormalizedRole]
    role_order: list[str]
    sign_off: dict[str, Any]
    escalation_owner: str

    def role(self, name: str) -> NormalizedRole:
        key = name.strip().lower()
        if key not in self.roles:
            raise SchemaValidationError(f"role {name!r} is not on desk card {self.desk_id}")
        return self.roles[key]


@dataclass
class NormalizedPerson:
    person_id: str
    name: str
    grade: int | float
    clearance: int | float
    certificates: dict[str, str]
    hours_this_week: int | float
    last_shift_end: str
    last_shift_dt: dt.datetime
    hourly_rate: int | float
    on_leave: bool
    deployable: bool | None = None


@dataclass
class NormalizedMayaPerson:
    confirmed_hours: int | float | None = None
    andon_open: bool | None = None
    task_fit: int | float | None = None
    consult: bool | None = None
    fields_present: dict[str, bool] = field(default_factory=dict)


@dataclass
class NormalizedMayaContext:
    present: bool = False
    people_present: bool = False
    people: dict[str, NormalizedMayaPerson] = field(default_factory=dict)
    approver_present: bool = False
    approver: dict[str, Any] | None = None


@dataclass
class NormalizedAnswer:
    assigned: list[str]
    approver: str
    escalate: bool


@dataclass
class NormalizedHistoryItem:
    task_id: str
    desk_id: str
    request: NormalizedRequest
    roster: list[NormalizedPerson]
    maya: NormalizedMayaContext
    answer: NormalizedAnswer
    source_index: int


@dataclass
class NormalizedCase:
    task_id: str
    desk_id: str
    request: NormalizedRequest
    roster: list[NormalizedPerson]
    roster_by_id: dict[str, NormalizedPerson]
    card: NormalizedCard
    maya: NormalizedMayaContext
    history: list[NormalizedHistoryItem]
    history_warnings: list[str]
    notes: list[str]
    warnings: list[str]


def normalize_request(raw: Any) -> NormalizedRequest:
    if not isinstance(raw, dict):
        raise SchemaValidationError("request must be an object")
    role = _norm_key(raw.get("role"), "request.role")
    shift_start = _req_str(raw.get("shift_start"), "request.shift_start")
    shift_dt = _parse_dt(shift_start, "request.shift_start")
    shift_hours = _number(raw.get("shift_hours"), "request.shift_hours", minimum=0)
    if shift_hours <= 0:
        raise SchemaValidationError("request.shift_hours must be > 0")
    headcount = _int(raw.get("headcount"), "request.headcount", minimum=1)
    waiver = raw.get("waiver_requested", False)
    if not isinstance(waiver, bool):
        raise SchemaValidationError("request.waiver_requested must be boolean")
    note = raw.get("note", "")
    if note is None:
        note = ""
    if not isinstance(note, str):
        raise SchemaValidationError("request.note must be a string")
    return NormalizedRequest(
        role=role,
        shift_start=shift_start,
        shift_dt=shift_dt,
        shift_hours=shift_hours,
        headcount=headcount,
        waiver_requested=waiver,
        note=note.strip(),
    )


def normalize_person(raw: Any, index: int) -> NormalizedPerson:
    if not isinstance(raw, dict):
        raise SchemaValidationError(f"roster[{index}] must be an object")
    pid = _req_str(raw.get("person_id"), f"roster[{index}].person_id")
    name = raw.get("name", "")
    if not isinstance(name, str):
        raise SchemaValidationError(f"roster[{index}].name must be a string")
    certs_raw = raw.get("certificates")
    if not isinstance(certs_raw, dict):
        raise SchemaValidationError(f"roster[{index}].certificates must be an object")
    certs: dict[str, str] = {}
    for cert_name, expiry in certs_raw.items():
        key = _norm_key(cert_name, "certificate name")
        certs[key] = _parse_date(expiry, f"roster[{index}].certificates[{cert_name}]")
    last_end = _req_str(raw.get("last_shift_end"), f"roster[{index}].last_shift_end")
    last_dt = _parse_dt(last_end, f"roster[{index}].last_shift_end")
    deployable = raw.get("deployable")
    if deployable is not None:
        deployable = _bool(deployable, f"roster[{index}].deployable")
    return NormalizedPerson(
        person_id=pid,
        name=name.strip(),
        grade=_number(raw.get("grade"), f"roster[{index}].grade"),
        clearance=_number(raw.get("clearance"), f"roster[{index}].clearance"),
        certificates=certs,
        hours_this_week=_number(raw.get("hours_this_week"), f"roster[{index}].hours_this_week", minimum=0),
        last_shift_end=last_end,
        last_shift_dt=last_dt,
        hourly_rate=_number(raw.get("hourly_rate"), f"roster[{index}].hourly_rate", minimum=0),
        on_leave=_bool(raw.get("on_leave"), f"roster[{index}].on_leave"),
        deployable=deployable,
    )


def normalize_maya(raw: Any) -> NormalizedMayaContext:
    if raw is None:
        return NormalizedMayaContext(present=False)
    if not isinstance(raw, dict):
        raise SchemaValidationError("maya must be an object when present")
    out = NormalizedMayaContext(present=True)
    people_raw = raw.get("people")
    if people_raw is not None:
        if not isinstance(people_raw, dict):
            raise SchemaValidationError("maya.people must be an object")
        out.people_present = True
        for pid_raw, ctx_raw in people_raw.items():
            pid = _req_str(pid_raw, "maya.people key")
            if not isinstance(ctx_raw, dict):
                raise SchemaValidationError(f"maya.people[{pid}] must be an object")
            fields = {}
            confirmed = ctx_raw.get("confirmed_hours")
            if confirmed is not None:
                confirmed = _number(confirmed, f"maya.people[{pid}].confirmed_hours", minimum=0)
            fields["confirmed_hours"] = confirmed is not None
            andon = ctx_raw.get("andon_open")
            if andon is not None:
                andon = _bool(andon, f"maya.people[{pid}].andon_open")
            fields["andon_open"] = andon is not None
            fit = ctx_raw.get("task_fit")
            if fit is not None:
                fit = _number(fit, f"maya.people[{pid}].task_fit")
            fields["task_fit"] = fit is not None
            consult = ctx_raw.get("consult")
            if consult is not None:
                consult = _bool(consult, f"maya.people[{pid}].consult")
            fields["consult"] = consult is not None
            out.people[pid] = NormalizedMayaPerson(
                confirmed_hours=confirmed, andon_open=andon, task_fit=fit,
                consult=consult, fields_present=fields,
            )
    approver_raw = raw.get("approver")
    if approver_raw is not None:
        if not isinstance(approver_raw, dict):
            raise SchemaValidationError("maya.approver must be an object")
        out.approver_present = True
        approver: dict[str, Any] = {}
        if "team_lead_out_of_hours" in approver_raw:
            approver["team_lead_out_of_hours"] = _bool(
                approver_raw["team_lead_out_of_hours"], "maya.approver.team_lead_out_of_hours"
            )
        if "team_lead_max_headcount" in approver_raw:
            approver["team_lead_max_headcount"] = _int(
                approver_raw["team_lead_max_headcount"], "maya.approver.team_lead_max_headcount", minimum=0
            )
        out.approver = approver
    return out


def normalize_card(raw: Any) -> NormalizedCard:
    if not isinstance(raw, dict):
        raise SchemaValidationError("desk card must be an object")
    desk_id = _req_str(raw.get("desk_id", ""), "card.desk_id", allow_empty=True)
    name = _req_str(raw.get("name", ""), "card.name", allow_empty=True)
    rules_raw = raw.get("rules")
    if not isinstance(rules_raw, dict):
        raise SchemaValidationError("card.rules must be an object")
    rules = dict(rules_raw)
    _number(rules.get("min_rest_hours_between_shifts"), "card.rules.min_rest_hours_between_shifts", minimum=0)
    _number(rules.get("max_hours_per_week"), "card.rules.max_hours_per_week", minimum=0)
    roles_raw = raw.get("roles")
    if not isinstance(roles_raw, list) or not roles_raw:
        raise SchemaValidationError("card.roles must be a non-empty list")
    roles: dict[str, NormalizedRole] = {}
    order: list[str] = []
    for idx, role_raw in enumerate(roles_raw):
        if not isinstance(role_raw, dict):
            raise SchemaValidationError(f"card.roles[{idx}] must be an object")
        role_name = _norm_key(role_raw.get("name"), f"card.roles[{idx}].name")
        if role_name in roles:
            raise SchemaValidationError(f"duplicate card role {role_name!r}")
        certs_raw = role_raw.get("certs")
        if not isinstance(certs_raw, list):
            raise SchemaValidationError(f"card.roles[{idx}].certs must be a list")
        certs = [_norm_key(c, f"card.roles[{idx}].certs item") for c in certs_raw]
        roles[role_name] = NormalizedRole(
            name=role_name,
            certs=certs,
            min_clearance=_number(role_raw.get("min_clearance"), f"card.roles[{idx}].min_clearance"),
        )
        order.append(role_name)
    sign_off = raw.get("sign_off")
    if not isinstance(sign_off, dict):
        raise SchemaValidationError("card.sign_off must be an object")
    for key in ("team_lead", "desk_manager"):
        if key not in sign_off or not isinstance(sign_off[key], str):
            raise SchemaValidationError(f"card.sign_off.{key} must be a string")
        try:
            float(sign_off[key].split()[-1])
        except (ValueError, IndexError) as exc:
            raise SchemaValidationError(f"card.sign_off.{key} must end in a numeric limit") from exc
    owner = _req_str(raw.get("escalation_owner"), "card.escalation_owner")
    return NormalizedCard(
        desk_id=desk_id,
        name=name,
        family=_req_str(raw.get("family", ""), "card.family", allow_empty=True),
        sector=_req_str(raw.get("sector", ""), "card.sector", allow_empty=True),
        rules=rules,
        roles=roles,
        role_order=order,
        sign_off=dict(sign_off),
        escalation_owner=owner,
    )


def normalize_answer(raw: Any) -> NormalizedAnswer:
    if not isinstance(raw, dict):
        raise SchemaValidationError("history answer must be an object")
    assigned_raw = raw.get("assigned")
    if not isinstance(assigned_raw, list):
        raise SchemaValidationError("history answer.assigned must be a list")
    assigned = [_req_str(x, "history answer.assigned item") for x in assigned_raw]
    return NormalizedAnswer(
        assigned=assigned,
        approver=_req_str(raw.get("approver", ""), "history answer.approver", allow_empty=True),
        escalate=_bool(raw.get("escalate"), "history answer.escalate"),
    )


def normalize_history_item(raw: Any, index: int, desk_id: str, card: NormalizedCard) -> NormalizedHistoryItem:
    if not isinstance(raw, dict):
        raise SchemaValidationError("history item must be an object")
    item_desk = raw.get("desk_id")
    if item_desk is not None and str(item_desk) != desk_id:
        raise SchemaValidationError(f"history desk_id {item_desk!r} does not match {desk_id!r}")
    task_id = _req_str(raw.get("task_id", f"history-{index}"), "history.task_id", allow_empty=True) or f"history-{index}"
    request = normalize_request(raw.get("request"))
    card.role(request.role)
    roster_raw = raw.get("roster")
    if not isinstance(roster_raw, list):
        raise SchemaValidationError("history.roster must be a list")
    roster = [normalize_person(p, i) for i, p in enumerate(roster_raw)]
    ids = [p.person_id for p in roster]
    if len(ids) != len(set(ids)):
        raise SchemaValidationError("history.roster has duplicate person_id values")
    return NormalizedHistoryItem(
        task_id=task_id,
        desk_id=desk_id,
        request=request,
        roster=roster,
        maya=normalize_maya(raw.get("maya")),
        answer=normalize_answer(raw.get("answer")),
        source_index=index,
    )


def ingest_case(task: Any, card: Any, history: Any, notes: Any = None) -> NormalizedCase:
    """Validate and normalize one visible challenge case.

    Raises SchemaValidationError for malformed current inputs.  Malformed
    history entries are skipped with explicit warnings so one bad historical
    record cannot crash a live decision.
    """
    if not isinstance(task, dict):
        raise SchemaValidationError("task must be an object")
    if "answer" in task:
        raise SchemaValidationError("task contains an answer field; refusing possible leakage")
    card_norm = normalize_card(card)
    desk_id = _req_str(task.get("desk_id"), "task.desk_id")
    if card_norm.desk_id and card_norm.desk_id != desk_id:
        raise SchemaValidationError("task.desk_id does not match desk card desk_id")
    task_id = _req_str(task.get("task_id"), "task.task_id")
    request = normalize_request(task.get("request"))
    card_norm.role(request.role)
    roster_raw = task.get("roster")
    if not isinstance(roster_raw, list):
        raise SchemaValidationError("task.roster must be a list")
    roster = [normalize_person(p, i) for i, p in enumerate(roster_raw)]
    roster_by_id: dict[str, NormalizedPerson] = {}
    for person in roster:
        if person.person_id in roster_by_id:
            raise SchemaValidationError(f"duplicate roster person_id {person.person_id!r}")
        roster_by_id[person.person_id] = person

    warnings: list[str] = []
    maya = normalize_maya(task.get("maya"))
    if not maya.present:
        warnings.append("maya block absent: human context missing")
    elif not maya.people_present:
        warnings.append("maya.people absent: people context missing")
    if maya.present and not maya.approver_present:
        warnings.append("maya.approver absent: approver context missing")

    if history is None:
        history = []
    if not isinstance(history, list):
        raise SchemaValidationError("history must be a list")
    norm_history: list[NormalizedHistoryItem] = []
    history_warnings: list[str] = []
    for idx, item in enumerate(history):
        try:
            norm_history.append(normalize_history_item(item, idx, desk_id, card_norm))
        except SchemaValidationError as exc:
            history_warnings.append(f"history[{idx}] skipped: {exc}")

    if notes is None:
        note_list: list[str] = []
    elif isinstance(notes, str):
        note_list = [notes] if notes.strip() else []
    elif isinstance(notes, (list, tuple)):
        note_list = [str(n) for n in notes if str(n).strip()]
    else:
        raise SchemaValidationError("notes must be a list of strings or empty")

    return NormalizedCase(
        task_id=task_id,
        desk_id=desk_id,
        request=request,
        roster=roster,
        roster_by_id=roster_by_id,
        card=card_norm,
        maya=maya,
        history=norm_history,
        history_warnings=history_warnings,
        notes=note_list,
        warnings=warnings,
    )
