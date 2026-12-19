"""Strict parser and validator for M5 model responses."""
from __future__ import annotations

import json
from typing import Any

from eida.core.decision import InferenceOutput

REQUIRED_KEYS = {"inferred_preference", "evidence_refs", "assigned", "rationale", "sufficient"}
OPTIONAL_KEYS = {"confidence"}
ALLOWED_KEYS = REQUIRED_KEYS | OPTIONAL_KEYS


def _iter_json_objects(text: str):
    """Yield candidate balanced-brace substrings, respecting JSON strings."""
    start_positions = [i for i, ch in enumerate(text) if ch == "{"]
    for start in start_positions:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    yield text[start:idx + 1]
                    break


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(text, str) or not text.strip():
        return None, "empty response"
    cleaned = text.strip()
    # Strip markdown fence markers without dropping inline content on the same line.
    cleaned = cleaned.replace("```json", "").replace("```JSON", "").replace("```", "").strip()
    last_err = "no JSON object found"
    for candidate in _iter_json_objects(cleaned):
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_err = f"invalid JSON: {exc.msg}"
            continue
        if isinstance(value, dict):
            return value, None
        last_err = "JSON value is not an object"
    return None, last_err


def parse_model_response(
    text: str,
    allowed_ids: set[str] | list[str],
    headcount: int,
    valid_evidence_refs: list[str] | set[str],
) -> tuple[InferenceOutput | None, list[str]]:
    """Strictly validate parsed model output.  Returns (output, errors)."""
    payload, err = extract_json_object(text)
    if err or payload is None:
        return None, [err or "no JSON object found"]
    errors: list[str] = []
    keys = set(payload.keys())
    missing = sorted(REQUIRED_KEYS - keys)
    extra = sorted(keys - ALLOWED_KEYS)
    if missing:
        errors.append(f"missing keys: {', '.join(missing)}")
    if extra:
        errors.append(f"unexpected keys: {', '.join(extra)}")

    pref = payload.get("inferred_preference")
    if not isinstance(pref, str) or not pref.strip() or len(pref) > 200:
        errors.append("inferred_preference must be a non-empty string (<=200 chars)")

    refs = payload.get("evidence_refs")
    valid_refs = set(valid_evidence_refs)
    if not isinstance(refs, list) or any(not isinstance(r, str) for r in refs):
        errors.append("evidence_refs must be a list of strings")
    else:
        unknown = [r for r in refs if r not in valid_refs]
        if unknown:
            errors.append(f"unknown evidence_refs: {', '.join(unknown[:5])}")

    allowed = set(allowed_ids)
    assigned = payload.get("assigned")
    if not isinstance(assigned, list) or any(not isinstance(x, str) for x in assigned):
        errors.append("assigned must be a list of person_id strings")
    else:
        if len(assigned) != headcount:
            errors.append(f"assigned must contain exactly {headcount} IDs, got {len(assigned)}")
        if len(set(assigned)) != len(assigned):
            errors.append("assigned contains duplicate person_ids")
        outside = [x for x in assigned if x not in allowed]
        if outside:
            errors.append(f"assigned IDs not in CANDIDATE list: {', '.join(outside[:5])}")

    rationale = payload.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 2000:
        errors.append("rationale must be a non-empty string (<=2000 chars)")

    sufficient = payload.get("sufficient")
    if not isinstance(sufficient, bool):
        errors.append("sufficient must be a boolean")

    confidence = payload.get("confidence")
    if "confidence" in payload:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            errors.append("confidence must be a number between 0 and 1")
        elif confidence < 0 or confidence > 1:
            errors.append("confidence must be between 0 and 1")

    if errors:
        return None, errors
    return InferenceOutput(
        inferred_preference=pref.strip(),
        evidence_refs=list(refs),
        assigned=list(assigned),
        rationale=rationale.strip(),
        sufficient=sufficient,
        confidence=float(confidence) if confidence is not None else None,
    ), []
