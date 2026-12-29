from app.core import telemetry


def test_reasons_collapse_into_a_small_label_set():
    assert telemetry.reason_class("An unresolved caution conflicts with this recommendation.") == "contradiction"
    assert telemetry.reason_class("Evidence remains insufficient for clinician CDS after policy-bounded retrieval.") == "insufficient_evidence"
    assert telemetry.reason_class("The model judged the retrieved evidence insufficient to answer fully.") == "model_insufficient"
    assert telemetry.reason_class("") == "none"


def test_metrics_text_counts_requests_and_latency():
    telemetry.reset()
    telemetry.record("two-stage", "answered", None, 800.0)
    telemetry.record("two-stage", "abstained", "Evidence remains insufficient", 40000.0)
    text = telemetry.render()
    assert 'medswin_requests_total{pipeline="two-stage",outcome="answered",reason="none"} 1' in text
    assert 'outcome="abstained",reason="insufficient_evidence"} 1' in text
    assert 'medswin_request_latency_ms_bucket{pipeline="two-stage",le="1000"} 1' in text
    assert 'medswin_request_latency_ms_bucket{pipeline="two-stage",le="600000"} 2' in text
    assert 'le="+Inf"} 2' in text
    assert 'medswin_request_latency_ms_count{pipeline="two-stage"} 2' in text
    telemetry.reset()


def test_release_stamp_names_code_prompts_and_gate():
    stamp = telemetry.release_stamp()
    assert set(stamp) == {"git_sha", "prompt_hash", "gate_hash", "generator", "models_hash", "calibration", "index", "decision"}
    assert all(isinstance(v, str) and v for v in stamp.values())
    assert len(stamp["prompt_hash"]) == 12 and len(stamp["gate_hash"]) == 12


def test_degraded_flags_are_counted_by_name():
    from app.core import telemetry

    telemetry.reset()
    telemetry.record("two-stage", "abstained", "x", 10.0, degraded={"synthesis": True, "calibration": False})
    telemetry.record("two-stage", "answered", None, 10.0, degraded={"synthesis": True})
    text = telemetry.render()
    assert 'medswin_degraded_total{pipeline="two-stage",flag="synthesis"} 2' in text
    assert 'flag="calibration"' not in text


def test_feedback_counts_use_only_published_labels():
    from app.core import telemetry

    telemetry.reset()
    telemetry.record_feedback("overridden", "monitored")
    telemetry.record_feedback("overridden", "made-up-code")
    telemetry.record_feedback("accepted", None)
    telemetry.record_feedback("weird", None)
    text = telemetry.render()
    assert 'medswin_cds_feedback_total{outcome="overridden",reason="monitored"} 1' in text
    assert 'medswin_cds_feedback_total{outcome="overridden",reason="other"} 1' in text
    assert 'medswin_cds_feedback_total{outcome="accepted",reason="none"} 1' in text
    assert 'medswin_cds_feedback_total{outcome="other",reason="none"} 1' in text
    assert "made-up-code" not in text


def test_drift_signals_count_evidence_strength_and_removed_sentences():
    from app.core import telemetry

    telemetry.reset()
    telemetry.record_quality("two-stage", 0.95, [{"reason": "claim_verifier"}, {"numbers": ["5 mg"]}, {"reason": "made-up"}])
    telemetry.record_quality("two-stage", 0.2, None)
    text = telemetry.render()
    assert 'medswin_top_evidence_score_bucket{pipeline="two-stage",le="0.3"} 1' in text
    assert 'medswin_top_evidence_score_count{pipeline="two-stage"} 2' in text
    assert 'medswin_removed_sentences_total{pipeline="two-stage",reason="claim_verifier"} 1' in text
    assert 'medswin_removed_sentences_total{pipeline="two-stage",reason="unsupported_number_or_drug"} 2' in text
    telemetry.reset()


def test_index_fingerprint_changes_when_the_index_is_rebuilt(tmp_path):
    import os

    from app.core.telemetry import _index_fingerprint

    index = tmp_path / "hnsw_index.bin"
    assert _index_fingerprint((str(index),)) == "none"
    index.write_bytes(b"a" * 10)
    first = _index_fingerprint((str(index),))
    index.write_bytes(b"a" * 20)
    os.utime(index, (1, 1))
    assert _index_fingerprint((str(index),)) != first


def test_the_prompt_hash_covers_the_specialist_prompts(monkeypatch):
    """Agentic audit M3: app/prompts (specialist and critic prompts) was not hashed."""
    from pathlib import Path

    from app.core import telemetry

    telemetry.release_stamp.cache_clear()
    before = telemetry.release_stamp()["prompt_hash"]
    real_read = Path.read_bytes

    def edited(self):
        data = real_read(self)
        return data + b"\n# changed\n" if self.parent.name == "prompts" and self.name == "claims.py" else data

    monkeypatch.setattr(Path, "read_bytes", edited)
    telemetry.release_stamp.cache_clear()
    try:
        assert telemetry.release_stamp()["prompt_hash"] != before
    finally:
        telemetry.release_stamp.cache_clear()


def test_uncommitted_changes_mark_the_sha_dirty(monkeypatch):
    import subprocess

    from app.core import telemetry

    monkeypatch.delenv("GIT_SHA", raising=False)

    def fake_run(args, **kwargs):
        out = "abc123def456\n" if "rev-parse" in args else " M app/main.py\n"
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    monkeypatch.setattr(telemetry.subprocess, "run", fake_run)
    assert telemetry._git_sha() == "abc123def456-dirty"


def test_a_system_failure_is_an_error_with_its_cause():
    from app.core import telemetry

    assert telemetry.reason_class("No evidence has been loaded for this organisation, so nothing was searched.") == "no_evidence_loaded"
    assert telemetry.reason_class("The evidence search failed, so no evidence was read.") == "error"
    assert telemetry.reason_class("The evidence check did not finish within the time allowed, so no answer is given.") == "deadline"


def test_the_last_proven_backup_is_reported(tmp_path, monkeypatch):
    import json as _json

    from app.core import telemetry
    from app.core.config import settings

    status = tmp_path / "last_success.json"
    monkeypatch.setattr(settings, "BACKUP_STATUS_FILE", str(status))
    assert "medswin_backup_last_success" not in telemetry.render()
    status.write_text(_json.dumps({"folder": "backups/medswin-x", "at": "2026-12-12T02:30:05Z"}))
    assert "medswin_backup_last_success_timestamp_seconds 1797042605" in telemetry.render()
