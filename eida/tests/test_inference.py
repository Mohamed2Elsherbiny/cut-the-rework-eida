"""Tests for M5 response parsing, bounded repair, adaptive pass, fallback and CTR_BASE_URL client."""
from __future__ import annotations

import http.server
import json
import threading

import pytest

from eida.core.configuration import EIDAConfig
from eida.models.client import ModelClientError, OpenAIChatClient, estimate_tokens
from eida.models.response_parser import extract_json_object, parse_model_response
from eida.observability.provenance import load_records, summarize_provenance
from eida.tests.helpers import (
    ScriptedClient,
    config,
    first_open_task,
    load_dev,
    make_orchestrator,
    valid_response,
)


def _setup_fixture():
    tasks, cards, history = load_dev()
    return first_open_task(tasks, cards, history, min_eligible_extra=1)


def test_parser_accepts_valid_json_and_fenced_json():
    text = valid_response(["A", "B"], preference="fewest_confirmed_hours",
                          evidence_refs=["history:D:X#0"])
    parsed, errors = parse_model_response(text, {"A", "B", "C"}, 2, ["history:D:X#0"])
    assert not errors and parsed is not None
    assert parsed.assigned == ["A", "B"]
    assert parsed.inferred_preference == "fewest_confirmed_hours"
    assert parsed.sufficient is True and parsed.confidence == 0.5
    fenced = "```json\n" + text + "\n```"
    parsed2, errors2 = parse_model_response(fenced, {"A", "B", "C"}, 2, ["history:D:X#0"])
    assert not errors2 and parsed2 is not None and parsed2.assigned == ["A", "B"]
    inline_fenced = "Here is JSON: ```json " + text + " ``` done"
    parsed3, errors3 = parse_model_response(inline_fenced, {"A", "B", "C"}, 2, ["history:D:X#0"])
    assert not errors3 and parsed3 is not None


@pytest.mark.parametrize(
    "text,expected_fragment",
    [
        ("not json at all", "no JSON object"),
        ("", "empty response"),
        ('{"inferred_preference":"x"}', "missing keys"),
        (json.dumps({"inferred_preference": "x", "evidence_refs": [], "assigned": ["A"], "rationale": "r", "sufficient": True, "extra": 1}), "unexpected keys"),
        (valid_response(["A"], evidence_refs=[]), "exactly 2"),
        (valid_response(["A", "A"], evidence_refs=[]), "duplicate"),
        (valid_response(["A", "Z"], evidence_refs=[]), "not in CANDIDATE"),
        (valid_response(["A", "B"], evidence_refs=["history:wrong"]), "unknown evidence_refs"),
        (json.dumps({"inferred_preference": "x", "evidence_refs": [], "assigned": ["A", "B"], "rationale": "r", "sufficient": "true"}), "boolean"),
        (json.dumps({"inferred_preference": "x", "evidence_refs": [], "assigned": ["A", "B"], "rationale": "r", "sufficient": True, "confidence": 2}), "between 0 and 1"),
        (json.dumps({"inferred_preference": "", "evidence_refs": [], "assigned": ["A", "B"], "rationale": "r", "sufficient": True}), "non-empty string"),
    ],
)
def test_parser_rejects_invalid_responses(text, expected_fragment):
    parsed, errors = parse_model_response(text, {"A", "B", "C"}, 2, ["history:D:X#0"])
    assert parsed is None
    assert any(expected_fragment in e for e in errors)


def test_parser_accepts_unknown_or_other_preference_labels():
    for label in ("unknown", "other", "custom_unobserved_habit"):
        parsed, errors = parse_model_response(
            valid_response(["A"], preference=label), {"A", "B"}, 1, []
        )
        assert not errors and parsed is not None
        assert parsed.inferred_preference == label


def visible_task(task):
    from ctr.score import view
    return view(task, "full")


def visible_history_for(task, card, history_by_desk):
    from ctr.score import view
    return [view(h, "full", keep_answer=True) for h in history_by_desk[task["desk_id"]]]


def test_repair_loop_with_real_history(tmp_path):
    tasks, cards, history = load_dev()
    task, card, visible, case, dec, ctx, ev, cr, cand = first_open_task(tasks, cards, history, 1)
    n = task["request"]["headcount"]
    assigned = cr.eligible_ids[:n]
    ref = ev.selected_refs[0]
    good = valid_response(assigned, preference="unknown", evidence_refs=[ref], sufficient=True)
    bad = "not valid json"
    cfg = config(max_parse_repairs=1, verification_enabled=True)
    orch, client, prov_path = make_orchestrator(cfg, [bad, good], tmp_path)
    plan = orch.run(visible, card, visible_history_for(task, card, history), [])
    assert client.calls == 2
    assert plan["assigned"] == sorted(assigned)
    assert plan["escalate"] is False
    records = load_records(prov_path)
    assert len(records) == 1
    rec = records[0]
    assert rec["outcome_source"] == "repaired"
    assert rec["flags"]["parse_failures"] == 1
    assert rec["flags"]["parse_repairs_used"] == 1
    assert len(rec["model_calls"]) == 2
    assert rec["model_calls"][0]["response_text"] == bad
    assert rec["dec"] is not None and len(rec["dec"]) == 6
    assert rec["metrics"]["tokens"]["model_calls"] == 2
    assert "M5_model_call" in rec["metrics"]["modules"]
    summary = summarize_provenance(records)
    assert summary["parse_failures"] == 1
    assert summary["outcome_sources"]["repaired"] == 1


def test_persistent_malformed_response_triggers_flagged_fallback(tmp_path):
    tasks, cards, history = load_dev()
    task, card, visible, case, dec, ctx, ev, cr, cand = first_open_task(tasks, cards, history, 1)
    cfg = config(max_parse_repairs=1)
    orch, client, prov_path = make_orchestrator(cfg, ["bad", "still bad"], tmp_path)
    plan = orch.run(visible, card, visible_history_for(task, card, history), [])
    assert client.calls == 2
    assert plan["escalate"] is False
    # Fallback is first eligible in roster order, not a preference ranking.
    expected = cr.eligible_ids[: task["request"]["headcount"]]
    assert plan["assigned"] == sorted(expected)
    rec = load_records(prov_path)[0]
    assert rec["outcome_source"] == "fallback"
    assert rec["flags"]["fallback_reason"] == "parse_error"
    assert rec["inference"] is None
    assert rec["flags"]["fallback_strategy"] == "fallback_roster_order"


def test_adaptive_conditional_second_pass_only_triggers_on_insufficient(tmp_path):
    tasks, cards, history = load_dev()
    task, card, visible, case, dec, ctx, ev, cr, cand = first_open_task(tasks, cards, history, 1)
    n = task["request"]["headcount"]
    assigned = cr.eligible_ids[:n]
    ref = ev.selected_refs[0]
    first = valid_response(assigned, preference="unknown", evidence_refs=[ref], sufficient=False)
    second = valid_response(assigned, preference="unknown", evidence_refs=[ref], sufficient=True)
    vis_hist = visible_history_for(task, card, history)

    orch_single, client_single, prov_single = make_orchestrator(
        config(adaptive_mode="single", verification_enabled=False), [first], tmp_path / "single"
    )
    plan_single = orch_single.run(visible, card, vis_hist, [])
    assert client_single.calls == 1
    rec_single = load_records(prov_single)[0]
    assert rec_single["outcome_source"] == "model_only"
    assert rec_single["flags"]["adaptive_second_pass_used"] is False
    assert rec_single["flags"]["sufficient"] is False

    (tmp_path / "cond").mkdir(parents=True, exist_ok=True)
    orch_cond, client_cond, prov_cond = make_orchestrator(
        config(adaptive_mode="conditional", verification_enabled=False), [first, second],
        tmp_path / "cond",
    )
    plan_cond = orch_cond.run(visible, card, vis_hist, [])
    assert client_cond.calls == 2
    assert plan_cond["assigned"] == plan_single["assigned"]
    rec_cond = load_records(prov_cond)[0]
    assert rec_cond["outcome_source"] == "repaired"
    assert rec_cond["flags"]["adaptive_second_pass_used"] is True
    assert rec_cond["flags"]["sufficient"] is True


def test_dry_mode_skips_model_and_flags_fallback(tmp_path):
    tasks, cards, history = load_dev()
    task, card, visible, case, dec, ctx, ev, cr, cand = first_open_task(tasks, cards, history, 1)
    orch, client, prov_path = make_orchestrator(config(dry=True), [], tmp_path)
    plan = orch.run(visible, card, visible_history_for(task, card, history), [])
    assert client.calls == 0
    assert plan["escalate"] is False
    rec = load_records(prov_path)[0]
    assert rec["outcome_source"] == "fallback"
    assert rec["flags"]["fallback_reason"] == "dry_mode_no_model_call"


def test_escalation_bypasses_model_entirely(tmp_path):
    tasks, cards, history = load_dev()
    task = next(t for t in tasks if t["request"].get("waiver_requested"))
    card = cards[task["desk_id"]]
    cfg = config()
    orch, client, prov_path = make_orchestrator(cfg, [], tmp_path)
    from ctr.score import view
    plan = orch.run(view(task, "full"), card,
                    [view(h, "full", keep_answer=True) for h in history[task["desk_id"]]], [])
    assert client.calls == 0
    assert plan == {"assigned": [], "approver": card["escalation_owner"], "escalate": True}
    rec = load_records(prov_path)[0]
    assert rec["outcome_source"] == "escalation_m2"
    assert rec["metrics"]["tokens"]["model_calls"] == 0
    assert rec["dec"] is not None and len(rec["dec"]) == 6


class _Handler(http.server.BaseHTTPRequestHandler):
    payloads: list[dict] = []
    response_usage = True
    status = 200

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        type(self).payloads.append({
            "path": self.path,
            "auth": self.headers.get("Authorization"),
            "body": body,
        })
        if type(self).status != 200:
            self.send_response(type(self).status)
            self.end_headers()
            self.wfile.write(b"server error")
            return
        content = '{"ok": true}'
        response = {
            "choices": [{"message": {"content": content}}],
        }
        if type(self).response_usage:
            response["usage"] = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
        raw = json.dumps(response).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def test_openai_client_preserves_ctr_base_url_interface_and_usage():
    _Handler.payloads = []
    _Handler.response_usage = True
    _Handler.status = 200
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        cfg = EIDAConfig(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="fixed-open-model",
            api_key="secret",
            temperature=0.0,
            max_tokens=123,
            request_timeout=10,
            provenance_path=None,
        )
        client = OpenAIChatClient(cfg)
        res = client.chat("sys", "hello", purpose="test")
        assert res.text == '{"ok": true}'
        assert (res.prompt_tokens, res.completion_tokens, res.total_tokens) == (11, 7, 18)
        assert res.usage_reported is True
        payload = _Handler.payloads[-1]
        assert payload["path"] == "/v1/chat/completions"
        assert payload["auth"] == "Bearer secret"
        assert payload["body"]["model"] == "fixed-open-model"
        assert payload["body"]["temperature"] == 0.0
        assert payload["body"]["max_tokens"] == 123
        assert payload["body"]["messages"][0]["role"] == "system"

        # Missing usage -> local conservative estimate
        _Handler.response_usage = False
        res2 = client.chat("sys", "hello")
        assert res2.usage_reported is False
        assert res2.prompt_tokens == estimate_tokens("sys\nhello")
        assert res2.total_tokens == res2.prompt_tokens + res2.completion_tokens

        # HTTP error -> typed client error
        _Handler.status = 500
        with pytest.raises(ModelClientError):
            client.chat("sys", "hello")
    finally:
        server.shutdown()
        server.server_close()
