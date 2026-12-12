"""Story S-canary-1: the canary leaves its band, and raises the alert, when the index is swapped."""

import importlib.util
import json
from pathlib import Path

import httpx

from app.core import telemetry
from app.core.config import settings

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("canary", ROOT / "scripts" / "canary.py")
canary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(canary)


def api(index: str, *, abstain: bool = False, fail: bool = False):
    """A fake API whose retrieval answers from one of two indexes."""

    def handler(request: httpx.Request) -> httpx.Response:
        if fail:
            return httpx.Response(500, json={"detail": "down"})
        body = json.loads(request.content)
        if request.url.path.endswith("/retrieval/search"):
            seed = sum(map(ord, body["query"])) % 7
            if index == "original":
                docs = [{"chunk_id": f"cpg-{seed}-{i}", "rerank_score": 0.9 - i * 0.05} for i in range(10)]
            else:
                docs = [{"chunk_id": f"other-{seed}-{i}", "rerank_score": 0.4 - i * 0.03} for i in range(10)]
            return httpx.Response(200, json={"documents": docs})
        artifact = {"abstained": abstain, "decision_check": {"verdict": "yes"}}
        return httpx.Response(200, json={"answer_artifact": artifact, "release": {"generator": "g"}})

    return httpx.MockTransport(handler)


def run(tmp_path, transport, *extra):
    args = ["--org", "o", "--api", "http://test", "--report", str(tmp_path / "latest.json"), *extra]
    return canary.main(args, transport=transport)


def test_a_swapped_index_leaves_the_band_and_raises_the_alert(tmp_path, capsys):
    baseline = str(tmp_path / "baseline.json")
    assert run(tmp_path, api("original"), "--record", baseline) == 0
    assert run(tmp_path, api("original"), "--baseline", baseline) == 0
    assert json.loads((tmp_path / "latest.json").read_text())["in_band"] is True

    assert run(tmp_path, api("swapped"), "--baseline", baseline) == 2
    report = json.loads((tmp_path / "latest.json").read_text())
    assert report["in_band"] is False
    assert set(report["out_of_band"]) == {"evidence_drop", "retrieval_overlap"}
    assert "CANARY ALERT" in capsys.readouterr().err


def test_answers_mode_catches_a_change_in_abstention(tmp_path):
    baseline = str(tmp_path / "baseline.json")
    assert run(tmp_path, api("original"), "--answers", "--record", baseline) == 0
    assert run(tmp_path, api("original", abstain=True), "--answers", "--baseline", baseline) == 2
    report = json.loads((tmp_path / "latest.json").read_text())
    assert report["out_of_band"] == ["abstention_change"] and report["measures"]["abstention_change"] == 1.0


def test_an_unreachable_api_is_reported_as_could_not_run(tmp_path):
    baseline = str(tmp_path / "baseline.json")
    assert run(tmp_path, api("original"), "--record", baseline) == 0
    assert run(tmp_path, api("original", fail=True), "--baseline", baseline) == 1
    assert json.loads((tmp_path / "latest.json").read_text())["could_not_run"] is True
    assert run(tmp_path, api("original", fail=True), "--record", str(tmp_path / "b2.json")) == 1


def test_metrics_report_the_latest_canary(tmp_path, monkeypatch):
    report = tmp_path / "latest.json"
    monkeypatch.setattr(settings, "CANARY_REPORT_FILE", str(report))
    assert "medswin_canary_in_band" not in telemetry.render()
    report.write_text(json.dumps({"at": "2026-12-12T00:00:00+00:00", "in_band": False}), encoding="utf-8")
    text = telemetry.render()
    assert "medswin_canary_in_band 0" in text and "medswin_canary_age_seconds" in text


def test_a_report_without_a_time_zone_does_not_break_the_metrics_page(tmp_path, monkeypatch):
    """Review finding: a naive timestamp raised TypeError outside the try and failed /metrics."""
    from app.core import telemetry
    from app.core.config import settings

    report = tmp_path / "canary.json"
    report.write_text('{"at": "2026-12-12T09:00:00", "in_band": true}', encoding="utf-8")
    monkeypatch.setattr(settings, "CANARY_REPORT_FILE", str(report))
    assert "medswin_canary_in_band 1" in telemetry.render()
