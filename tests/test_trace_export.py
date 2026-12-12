"""Story S-record-3: a reviewer can read one answer's full record from a file, without the database."""

import json
import subprocess
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from app.medswin.trace_export import export_trace, summarise_export, verify_export

ROOT = Path(__file__).resolve().parents[1]

TRACE = {
    "_id": "mongo-internal",
    "trace_id": "t-42",
    "session_id": "s1",
    "user_id": "clinician-1",
    "org_id": "o",
    "query": "Can metformin continue at eGFR 38? Call 555-234-5678",
    "patient_id": "pt-1",
    "pipeline": "two-stage",
    "generator_model": "medswin-7b",
    "generator_profile": "medswin_local",
    "created_at": "2026-12-12T09:00:00Z",
    "release": {"prompt": "answer-v7", "gate": "g3", "index": "idx-1731", "decision": "fr-decider"},
    "evidence_bundle": {"passages": [
        {"chunk_id": "cpg-1", "source_type": "CPG", "text": "Reduce the metformin dose when eGFR is 30 to 45."},
        {"chunk_id": "lit-2", "source_type": "LIT", "text": "A cohort of 400 patients."},
    ]},
    "tool_calls": [
        {"tool_name": "decision.yes_no", "result": {"verdict": "yes", "probability": 0.91}},
        {"tool_name": "safety.agent_claim_check", "result": {"removed": 0}},
    ],
    "policy_decisions": [{"passed": True, "action": "accept", "reason": "Facets covered"}],
    "answer_provenance": {"cited_chunk_ids": ["cpg-1"], "unsupported_claims": [{"reason": "claim_verifier", "sentence": "Stop at once."}]},
    "final_answer": "Yes. Continue at a reduced dose [cpg-1].",
}


def test_an_export_reconstructs_the_answer_and_detects_edits():
    bundle = export_trace(TRACE, exported_by="operator-1")
    assert verify_export(bundle) and "_id" not in bundle["trace"]
    assert "555-234-5678" not in json.dumps(bundle)  # same PHI redaction as the API
    text = summarise_export(bundle)
    for expected in ("digest matches", "medswin-7b", "prompt=answer-v7", "* [CPG] cpg-1", "decision.yes_no",
                     "claim_verifier: Stop at once.", "Continue at a reduced dose", "accept"):
        assert expected in text, expected
    bundle["trace"]["final_answer"] = "No."
    assert not verify_export(bundle)
    assert "DIGEST DOES NOT MATCH" in summarise_export(bundle)


def test_the_review_script_reads_the_file_alone(tmp_path):
    path = tmp_path / "export.json"
    path.write_text(json.dumps(export_trace(TRACE, exported_by="operator-1")), encoding="utf-8")
    run = subprocess.run([sys.executable, str(ROOT / "scripts/review_trace.py"), str(path)], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0 and "Trace t-42" in run.stdout


def test_the_export_route_is_for_operators_and_names_the_file(monkeypatch):
    from app.api.v1.endpoints import pipelines
    from app.main import app

    class Repo:
        async def get_by_id(self, trace_id, org_id):
            return TRACE if (trace_id, org_id) == ("t-42", "o") else None

    monkeypatch.setattr(pipelines, "TraceRepository", Repo)
    client = TestClient(app)
    resp = client.get("/api/v1/pipelines/traces/t-42/export", params={"org_id": "o"})
    assert resp.status_code == 200 and verify_export(resp.json())
    assert resp.headers["content-disposition"] == 'attachment; filename="medswin-trace-t-42.json"'
    assert client.get("/api/v1/pipelines/traces/nope/export", params={"org_id": "o"}).status_code == 404

    def not_operator(request):
        from fastapi import HTTPException

        raise HTTPException(status_code=403, detail="An operator role is required")

    monkeypatch.setattr(pipelines, "require_operator", not_operator)
    assert client.get("/api/v1/pipelines/traces/t-42/export", params={"org_id": "o"}).status_code == 403


def test_identifiers_survive_and_the_whole_file_is_sealed():
    """Review findings: the broad redaction scrambled IDs, and the digest covered only the trace."""
    trace = dict(TRACE, trace_id="0f8e2a91-1234-5678-9abc-def012345678", user_id="dr-0412345678")
    bundle = export_trace(trace, exported_by="operator-1")
    assert bundle["trace"]["trace_id"] == trace["trace_id"] == bundle["audit_event"]["id"]
    assert bundle["trace"]["user_id"] == "dr-0412345678"
    assert "555-234-5678" not in json.dumps(bundle)
    for field, value in (("exported_by", "someone-else"), ("audit_event", {})):
        edited = dict(bundle, **{field: value})
        assert not verify_export(edited), field


def test_a_signed_export_is_checked_with_the_key(tmp_path):
    key = "export-key-held-by-the-server-only"
    bundle = export_trace(TRACE, exported_by="operator-1", signing_key=key)
    assert verify_export(bundle) and verify_export(bundle, key)
    assert "Signature: valid" in summarise_export(bundle, key)
    forged = json.loads(json.dumps(bundle))
    forged["trace"]["final_answer"] = "No."
    import hashlib

    from app.medswin.trace_export import _sealed

    forged["sha256"] = hashlib.sha256(_sealed(forged)).hexdigest()  # the forger recomputes the digest
    assert verify_export(forged) and not verify_export(forged, key)
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(forged), encoding="utf-8")
    env = {"PATH": "/usr/bin:/bin", "MEDSWIN_EXPORT_KEY": key}
    run = subprocess.run([sys.executable, str(ROOT / "scripts/review_trace.py"), str(path), "--key-env", "MEDSWIN_EXPORT_KEY"],
                         capture_output=True, text=True, cwd=tmp_path, env=env)
    assert run.returncode == 1 and "Signature: DOES NOT MATCH" in run.stdout


def test_the_export_carries_the_audit_chain_entry():
    from app.medswin.trace_chain import record_digest

    entry = {"seq": 7, "record_sha256": record_digest(TRACE), "entry_sha256": "e" * 64}
    bundle = export_trace(TRACE, exported_by="operator-1", chain_entry=entry)
    assert bundle["chain"]["matches_stored_trace"] is True
    assert "the stored trace matched the record chained" in summarise_export(bundle)
    altered = export_trace(dict(TRACE, final_answer="edited in the database"), exported_by="operator-1", chain_entry=entry)
    assert altered["chain"]["matches_stored_trace"] is False and "DID NOT MATCH" in summarise_export(altered)
