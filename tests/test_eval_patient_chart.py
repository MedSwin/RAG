"""The patient-chart run scores what a response did, and its cases are well formed."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("eval_patient_chart", ROOT / "scripts" / "eval_patient_chart.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
CASES = json.loads((ROOT / "scripts" / "patient_chart_cases.json").read_text(encoding="utf-8"))


def _response(answer, decision="answered", cited=()):
    return {"answer": answer, "basis": {"decision": decision}, "answer_provenance": {"cited_chunk_ids": list(cited)}}


def test_an_answer_with_the_alert_and_the_expected_passage_scores_clean():
    case = {"id": "c", "decision": "answer", "alert": "fluoxetine", "cite_any": ["maoi-serotonin"]}
    row = runner.score(case, _response("Medication rule alert: do not co-prescribe fluoxetine with phenelzine.\nNo.", cited=["maoi-serotonin"]))
    assert (row["decision_ok"], row["alert_ok"], row["cite_ok"]) == (True, True, True)


def test_a_wrong_decision_and_a_missing_alert_are_counted():
    case = {"id": "c", "decision": "answer", "alert": "fluoxetine", "cite_any": ["x"]}
    row = runner.score(case, _response("The evidence is insufficient about fluoxetine.", decision="withheld"))
    assert (row["got"], row["decision_ok"], row["alert_ok"], row["cite_ok"]) == ("withhold", False, False, None)
    summary = runner.summarise([row | {"leaked": []}])
    assert summary["wrongly_withheld"] == ["c"] and summary["medication_alert"] == {"ok": 0, "of": 1}


def test_every_case_names_a_known_patient_passage_and_earlier_case():
    patients = {p["id"] for p in CASES["patients"]}
    passages = {p["id"] for p in CASES["passages"]}
    seen = {}
    for case in CASES["cases"]:
        assert case["patient"] in patients and case["decision"] in {"answer", "withhold", "either"}
        assert set(case.get("cite_any", [])) <= passages
        if case.get("after"):
            assert seen[case["after"]] == case["patient"]
        seen[case["id"]] = case["patient"]
    assert CASES["clinician_confirmed"] is False
