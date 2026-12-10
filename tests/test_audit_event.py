import hashlib

from app.medswin.audit import audit_event


def test_audit_event_carries_release_decision_and_a_hash_of_the_question():
    trace = {
        "trace_id": "t1",
        "user_id": "u1",
        "query": "Does this patient have chest pain?",
        "pipeline": "two-stage",
        "generator_model": "fr-fast",
        "created_at": "2026-12-10T01:00:00",
        "policy_decisions": [{"passed": False, "action": "insufficient_evidence"}],
        "answer_provenance": {"cited_chunk_ids": ["a#0"]},
        "release": {"git_sha": "abc", "prompt_hash": "p1", "gate_hash": "g1"},
        "degraded_mode": {"grounding": True, "calibration": False},
    }
    event = audit_event(trace)
    detail = {d["type"]: d["valueString"] for d in event["entity"][0]["detail"]}
    assert event["resourceType"] == "AuditEvent" and event["outcome"] == "0"
    assert event["agent"][0]["requestor"] is True
    assert detail["decision"] == "withheld" and detail["git_sha"] == "abc" and detail["degraded"] == "grounding"
    assert detail["input_sha256"] == hashlib.sha256(trace["query"].encode()).hexdigest()
    assert "chest pain" not in str(event)


def test_audit_event_marks_an_errored_trace():
    assert audit_event({"trace_id": "t", "user_id": "u", "error_type": "TimeoutError"})["outcome"] == "4"
