"""M4 — Context Engine.

Structures current operational signals and makes missingness explicit.  It does
not rank candidates, evaluate eligibility, or route approvals.
"""
from __future__ import annotations

from typing import Any

from eida.adapters.challenge_input import NormalizedMayaContext, NormalizedPerson, NormalizedRequest
from eida.core.contracts import (
    Candidate,
    DeskSignals,
    OperationalContext,
    PersonSignals,
)


def rest_hours(request: NormalizedRequest, person: NormalizedPerson) -> float:
    return (request.shift_dt - person.last_shift_dt).total_seconds() / 3600.0


def build_operational_context(
    request: NormalizedRequest,
    roster: list[NormalizedPerson],
    maya: NormalizedMayaContext,
) -> OperationalContext:
    """Build explicit signals with provenance-style sources for every field."""
    person_signals: dict[str, PersonSignals] = {}
    availability: dict[str, dict[str, Any]] = {}
    person_missing_ids: list[str] = []
    missing_fields: list[str] = []
    confirmed_fallback: list[str] = []
    fit_default: list[str] = []
    andon_default: list[str] = []
    consult_default: list[str] = []

    for person in roster:
        ctx = maya.people.get(person.person_id) if maya.people_present else None
        if ctx is None:
            person_missing_ids.append(person.person_id)

        if ctx is not None and ctx.confirmed_hours is not None:
            confirmed, confirmed_src = ctx.confirmed_hours, "maya_people"
        else:
            confirmed, confirmed_src = person.hours_this_week, "hr_fallback"
            confirmed_fallback.append(person.person_id)
            if ctx is not None:
                missing_fields.append(f"people.{person.person_id}.confirmed_hours")

        if ctx is not None and ctx.andon_open is not None:
            andon, andon_src = ctx.andon_open, "maya_people"
        else:
            andon, andon_src = False, "default_false"
            andon_default.append(person.person_id)
            if ctx is not None:
                missing_fields.append(f"people.{person.person_id}.andon_open")

        if ctx is not None and ctx.task_fit is not None:
            fit, fit_src = ctx.task_fit, "maya_people"
        else:
            fit, fit_src = 0.5, "default_0.5"
            fit_default.append(person.person_id)
            if ctx is not None:
                missing_fields.append(f"people.{person.person_id}.task_fit")

        if ctx is not None and ctx.consult is not None:
            consult, consult_src = ctx.consult, "maya_people"
        else:
            consult, consult_src = False, "default_false"
            consult_default.append(person.person_id)
            if ctx is not None:
                missing_fields.append(f"people.{person.person_id}.consult")

        rest = rest_hours(request, person)
        deployable = person.deployable is not False
        person_signals[person.person_id] = PersonSignals(
            person_id=person.person_id,
            confirmed_hours=confirmed,
            confirmed_hours_source=confirmed_src,
            andon_open=andon,
            andon_source=andon_src,
            task_fit=fit,
            task_fit_source=fit_src,
            consult=consult,
            consult_source=consult_src,
            rest_hours=rest,
            on_leave=person.on_leave,
            deployable=deployable,
        )
        availability[person.person_id] = {
            "on_leave": person.on_leave,
            "deployable": deployable,
            "deployable_declared": person.deployable is not None,
            "hours_this_week": person.hours_this_week,
            "last_shift_end": person.last_shift_end,
            "rest_hours": rest,
        }

    approver = maya.approver if maya.approver_present and isinstance(maya.approver, dict) else None
    desk_signals = DeskSignals(
        team_lead_out_of_hours=(approver or {}).get("team_lead_out_of_hours"),
        team_lead_max_headcount=(approver or {}).get("team_lead_max_headcount"),
        source="maya_approver" if approver is not None else "missing",
    )
    approver_missing_fields: list[str] = []
    if approver is not None:
        for key in ("team_lead_out_of_hours", "team_lead_max_headcount"):
            if key not in approver:
                approver_missing_fields.append(f"approver.{key}")

    missingness: dict[str, Any] = {
        "maya_block_present": maya.present,
        "people_context_present": maya.people_present,
        "approver_context_present": maya.approver_present,
        "person_context_missing_ids": person_missing_ids,
        "missing_fields": missing_fields + approver_missing_fields,
        "confirmed_hours_fallback_ids": confirmed_fallback,
        "task_fit_default_ids": fit_default,
        "andon_default_ids": andon_default,
        "consult_default_ids": consult_default,
        "any_human_context_missing": bool(
            not maya.present or not maya.people_present or not maya.approver_present
            or person_missing_ids or missing_fields or approver_missing_fields
        ),
    }
    notes: list[str] = []
    if not maya.present:
        notes.append("maya block absent; using HR fallback hours and default flags")
    elif not maya.people_present:
        notes.append("maya.people absent; using HR fallback hours and default flags")
    if not maya.approver_present:
        notes.append("maya.approver absent; approver routing uses cost ladder only")
    if request.note:
        notes.append(f"request note: {request.note}")

    return OperationalContext(
        person_signals=person_signals,
        desk_signals=desk_signals,
        availability=availability,
        missingness=missingness,
        notes=notes,
    )


def effective_person_context(ctx: OperationalContext, person_id: str) -> dict[str, Any]:
    """Return the effective person context used for deterministic gates/routing."""
    sig = ctx.person_signals[person_id]
    return {
        "confirmed_hours": sig.confirmed_hours,
        "andon_open": sig.andon_open,
        "task_fit": sig.task_fit,
        "consult": sig.consult,
        "confirmed_hours_source": sig.confirmed_hours_source,
        "andon_source": sig.andon_source,
        "task_fit_source": sig.task_fit_source,
        "consult_source": sig.consult_source,
    }


def build_candidate(person: NormalizedPerson, ctx: OperationalContext) -> Candidate:
    sig = ctx.person_signals[person.person_id]
    return Candidate(
        person_id=person.person_id,
        grade=person.grade,
        clearance=person.clearance,
        hourly_rate=person.hourly_rate,
        hours_this_week=person.hours_this_week,
        confirmed_hours=sig.confirmed_hours,
        rest_hours=sig.rest_hours,
        task_fit=sig.task_fit,
        on_leave=person.on_leave,
        deployable=person.deployable is not False,
        andon_open=sig.andon_open,
        consult=sig.consult,
        certificates=dict(person.certificates),
        attribute_sources={
            "confirmed_hours": sig.confirmed_hours_source,
            "andon_open": sig.andon_source,
            "task_fit": sig.task_fit_source,
            "consult": sig.consult_source,
            "rest_hours": "computed_from_last_shift_end",
            "hourly_rate": "roster",
            "grade": "roster",
            "certificates": "roster",
            "clearance": "roster",
            "hours_this_week": "roster",
            "on_leave": "roster",
            "deployable": "roster" if person.deployable is not None else "default_true",
        },
    )
