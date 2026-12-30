"""Story S-qualify-1: a generator without a qualifying gate record does not start silently."""

import json
import logging

import pytest

from app.core import qualification as q
from app.core.config import settings

STAMP = {"generator": "medswin_local:MedSwin@abc", "decision": "fr-decider", "git_sha": "x"}


def write(tmp_path, records):
    path = tmp_path / "qual.json"
    path.write_text(json.dumps({"records": records}), encoding="utf-8")
    return path


def test_enforce_refuses_an_unrecorded_generator_and_names_it(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "enforce")
    with pytest.raises(RuntimeError, match="medswin_local:MedSwin@abc with decision model fr-decider"):
        q.enforce_generator_qualification(STAMP, write(tmp_path, []))


def test_warn_logs_and_off_skips(tmp_path, monkeypatch, caplog):
    path = write(tmp_path, [])
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "warn")
    with caplog.at_level(logging.WARNING):
        assert q.enforce_generator_qualification(STAMP, path)["qualified"] is False
    assert "no qualifying gate record" in caplog.text
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "off")
    assert q.enforce_generator_qualification(STAMP, path)["mode"] == "off"


def test_the_newest_record_decides_and_inconclusive_qualifies(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "enforce")
    old_pass = {**STAMP, "verdict": "pass", "recorded": "2026-12-01T00:00:00+00:00"}
    new_fail = {**STAMP, "verdict": "fail", "recorded": "2026-12-12T00:00:00+00:00"}
    with pytest.raises(RuntimeError, match="latest recorded verdict: fail"):
        q.enforce_generator_qualification(STAMP, write(tmp_path, [new_fail, old_pass]))
    inconclusive = {**STAMP, "verdict": "inconclusive", "recorded": "2026-12-13T00:00:00+00:00"}
    assert q.enforce_generator_qualification(STAMP, write(tmp_path, [old_pass, new_fail, inconclusive]))["qualified"]
    other_decision = {**STAMP, "decision": "off", "verdict": "pass", "recorded": "2026-12-14T00:00:00+00:00"}
    assert not q.qualification_status(STAMP, write(tmp_path, [other_decision]))["qualified"]


ACCURACY = {
    "answerable": {"n": 200, "errors": 0, "yesno_n": 200, "abstain_rate": 0.1, "yesno_accuracy_when_answered": 0.92,
                   "citation_precision": 0.99},
    "unanswerable": {"n": 60, "errors": 0, "correctly_withheld": 1.0},
}
REPEATS = {"consistency": {"questions": 60, "decision_agreement": 0.98, "verdict_questions": 60, "verdict_agreement": 0.97},
           "fairness": {"max_abstain_gap": 0.01, "age": {"n": 200, "verdict_flip_rate": 0.0, "verdict_pairs": 200}}}
GATES = {"error_rate_max": 0.02, "yesno_accuracy_when_answered_min": 0.85, "decision_agreement_min": 0.9}


def test_the_script_combines_runs_of_one_configuration_and_records_any_verdict(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("qg", Path(__file__).resolve().parents[1] / "scripts" / "qualify_generator.py")
    qg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qg)
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps(GATES), encoding="utf-8")
    accuracy = tmp_path / "acc.json"
    accuracy.write_text(json.dumps({"releases": [STAMP], "pipelines": {"two-stage": ACCURACY}}), encoding="utf-8")
    repeats = tmp_path / "rep.json"
    repeats.write_text(json.dumps({"releases": [STAMP], "pipelines": {"two-stage": REPEATS}}), encoding="utf-8")
    book = tmp_path / "book.json"
    common = ["--gates", str(gates), "--record-file", str(book)]

    assert qg.main([str(accuracy), *common]) == 1  # decision agreement was not measured: missing
    # A path relative to the working directory inside the repository is recorded relative to it.
    import os

    qg.ROOT = tmp_path
    cwd = os.getcwd()
    os.chdir(tmp_path)
    relative_book = tmp_path / "relative-book.json"
    try:
        assert qg.main(["acc.json", "--gates", str(gates), "--record-file", str(relative_book)]) == 1
    finally:
        os.chdir(cwd)
    assert json.loads(relative_book.read_text())["records"][-1]["artefacts"][0]["path"] == "acc.json"
    assert qg.main([str(accuracy), str(repeats), *common]) == 0
    records = json.loads(book.read_text())["records"]
    assert [r["verdict"] for r in records] == ["fail", "pass"]
    gates_by_metric = {g["metric"]: g["artefact"] for g in records[1]["pipelines"]["two-stage"]["gates"]}
    assert gates_by_metric == {"error_rate": "acc.json", "yesno_accuracy_when_answered": "acc.json", "decision_agreement": "rep.json"}
    assert q.qualification_status(STAMP, book)["qualified"]

    mixed = tmp_path / "mixed.json"
    mixed.write_text(json.dumps({"releases": [{**STAMP, "decision": "off"}], "pipelines": {"two-stage": REPEATS}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="different configurations"):
        qg.main([str(accuracy), str(mixed), *common])
    unstamped = tmp_path / "old.json"
    unstamped.write_text(json.dumps({"pipelines": {"two-stage": ACCURACY}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no release stamp"):
        qg.main([str(unstamped), *common])


def test_a_small_run_that_misses_its_gates_does_not_qualify(tmp_path):
    """Review finding: accuracy 0.625 at n=8 used to come out inconclusive, which qualified."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("qg2", Path(__file__).resolve().parents[1] / "scripts" / "qualify_generator.py")
    qg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qg)
    small = {"answerable": {"n": 8, "errors": 0, "yesno_n": 8, "abstain_rate": 0.0, "yesno_accuracy_when_answered": 0.625},
             "consistency": {"questions": 6, "decision_agreement": 0.667}}
    judged = qg.judge([("small.json", small)], {"yesno_accuracy_when_answered_min": 0.85, "decision_agreement_min": 0.9})
    assert judged["verdict"] == "fail"
    assert {g["status"] for g in judged["gates"]} == {"fail"}
    lucky = {"answerable": {"n": 8, "errors": 0, "yesno_n": 8, "abstain_rate": 0.0, "yesno_accuracy_when_answered": 1.0}}
    judged = qg.judge([("lucky.json", lucky)], {"yesno_accuracy_when_answered_min": 0.85})
    assert judged["verdict"] == "fail" and judged["gates"][0]["status"] == "too_few"


def test_an_unreadable_record_file_or_an_unknown_mode(tmp_path, monkeypatch, caplog):
    broken = tmp_path / "book.json"
    broken.write_text('{"records": [{"generator": ', encoding="utf-8")  # cut off mid-write
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "off")
    assert q.enforce_generator_qualification(STAMP, broken)["mode"] == "off"
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "warn")
    with caplog.at_level("WARNING"):
        assert q.enforce_generator_qualification(STAMP, broken)["verdict"] == "unreadable"
    assert "could not be read" in caplog.text
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "enforce")
    with pytest.raises(RuntimeError, match="could not be read"):
        q.enforce_generator_qualification(STAMP, broken)
    monkeypatch.setattr(settings, "GENERATOR_QUALIFICATION", "enforced")
    with pytest.raises(RuntimeError, match="must be enforce, warn or off"):
        q.enforce_generator_qualification(STAMP, broken)


def _gate_module(name, file):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_judgement_does_not_depend_on_the_order_of_the_artefacts():
    """EVAL-03: a gate that a good run passes and a bad run fails is a fail, whichever file comes first."""
    qualify = _gate_module("qualify_generator", "qualify_generator.py")
    gates = {"_qualify_min_n": 30, "yesno_accuracy_when_answered_min": 0.85}

    def artefact(accuracy):
        return {"answerable": {"yesno_n": 60, "yesno_answered": 60, "abstain_rate": 0.0, "yesno_accuracy_when_answered": accuracy}}

    good, bad = artefact(0.99), artefact(0.5)
    assert qualify.judge([("good.json", good)], gates)["verdict"] == "pass"
    assert qualify.judge([("good.json", good), ("bad.json", bad)], gates)["verdict"] == "fail"
    assert qualify.judge([("bad.json", bad), ("good.json", good)], gates)["verdict"] == "fail"


def test_an_artefact_holding_two_git_shas_is_refused(tmp_path):
    """EVAL-04: answers from two code revisions cannot qualify one configuration, whichever run they came from."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("qg_sha", Path(__file__).resolve().parents[1] / "scripts" / "qualify_generator.py")
    qg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qg)
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps(GATES), encoding="utf-8")
    book = tmp_path / "book.json"
    mixed = tmp_path / "mixed.json"
    mixed.write_text(json.dumps({"releases": [STAMP, {**STAMP, "git_sha": "y"}], "pipelines": {"two-stage": REPEATS}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="more than one git_sha"):
        qg.main([str(mixed), "--gates", str(gates), "--record-file", str(book)])
    assert not book.exists()  # nothing recorded for a refused artefact
    one = tmp_path / "one.json"
    one.write_text(json.dumps({"releases": [STAMP, dict(STAMP)], "pipelines": {"two-stage": REPEATS}}), encoding="utf-8")
    assert qg.main([str(one), "--gates", str(gates), "--record-file", str(book)]) == 1  # one sha: recorded (fails the accuracy gate)
    assert json.loads(book.read_text())["records"]
