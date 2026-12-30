"""Story S-gate-1: a change fails when it shows clinicians more wrong verdicts on the same questions."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("compare_runs", ROOT / "scripts" / "compare_runs.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)
BANDS = {"abstention_change_max": 0.15, "verdict_agreement_min": 0.85}


def run(answers, withheld_unanswerable=2):
    """answers: {query: (truth, pred or None for withheld)}"""
    rows = [{"query": q, "truth": t, "pred": p, "abstained": p is None} for q, (t, p) in answers.items()]
    un = [{"query": f"u{i}", "abstained": i < withheld_unanswerable} for i in range(2)]
    return {"pipelines": {"two-stage": {"rows": {"answerable": rows, "unanswerable": un}}}}


BASE = {"q1": ("yes", "yes"), "q2": ("no", "yes"), "q3": ("no", None), "q4": ("yes", "yes")}


def test_a_change_that_removes_a_wrong_verdict_passes_and_is_listed():
    better = {**BASE, "q2": ("no", "no")}
    result = cr.compare(run(BASE), run(better), "two-stage", BANDS)
    assert result["failures"] == [] and result["removed_wrong"] == ["q2"]
    assert result["measures"]["wrong_verdicts"] == "1 -> 0"


def test_a_new_wrong_verdict_or_a_lost_unanswerable_withholding_fails():
    worse = {**BASE, "q3": ("no", "yes")}
    result = cr.compare(run(BASE), run(worse), "two-stage", BANDS)
    assert result["failures"] == ["wrong_verdicts"] and result["new_wrong"] == ["q3"]
    leaky = cr.compare(run(BASE), run(BASE, withheld_unanswerable=1), "two-stage", BANDS)
    assert leaky["failures"] == ["unanswerable_withheld"]


def test_movement_alone_is_for_review_not_a_failure(tmp_path):
    cautious = {**BASE, "q1": ("yes", None), "q4": ("yes", None)}
    result = cr.compare(run(BASE), run(cautious), "two-stage", BANDS)
    assert result["failures"] == [] and "abstention_change" in result["review"]
    assert sorted(result["lost_right"]) == ["q1", "q4"]
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run(BASE)))
    b.write_text(json.dumps(run({**BASE, "q3": ("no", "yes")})))
    assert cr.main([str(a), str(a)]) == 0
    assert cr.main([str(a), str(b)]) == 2


def with_repeats(first, *repeats):
    artefact = run(first)
    artefact["pipelines"]["two-stage"]["rows"]["repeats"] = [
        [{"query": q, "pred": p, "abstained": p is None} for q, (_, p) in answers.items()] for answers in repeats
    ]
    return artefact


def test_with_several_baseline_runs_a_wrong_verdict_the_baseline_already_showed_is_not_new():
    """q3 was withheld in the first baseline run and answered wrongly in the second: run-to-run variation."""
    noisy = {**BASE, "q3": ("no", "yes")}
    baseline = with_repeats(BASE, noisy)
    result = cr.compare(baseline, run(noisy), "two-stage", BANDS)
    assert result["failures"] == [] and result["new_wrong"] == []
    assert result["measures"]["wrong_verdicts"] == "1/2 -> 2" and result["measures"]["baseline_runs"] == 2
    # A wrong verdict no baseline run showed still fails the change.
    worse = {**BASE, "q1": ("yes", "no")}
    assert cr.compare(baseline, run(worse), "two-stage", BANDS)["failures"] == ["wrong_verdicts"]
    # A wrong verdict is removed only when every baseline run showed it.
    fixed = {**BASE, "q2": ("no", "no")}
    assert cr.compare(with_repeats(BASE, fixed), run(fixed), "two-stage", BANDS)["removed_wrong"] == []
    assert cr.compare(with_repeats(BASE, BASE), run(fixed), "two-stage", BANDS)["removed_wrong"] == ["q2"]


def test_a_run_whose_decisions_errored_cannot_pass():
    """With the decider down, the written verdicts go through unchecked while every request still succeeds."""
    unchecked = run(BASE)
    for index, row in enumerate(unchecked["pipelines"]["two-stage"]["rows"]["answerable"]):
        row["decision"] = {"status": "error" if index else "decided"}
    result = cr.compare(run(BASE), unchecked, "two-stage", BANDS)
    assert result["failures"] == ["errored_decisions"]
    assert result["measures"]["errored_decisions"] == "3 of 4"


def test_a_run_whose_requests_errored_cannot_pass():
    """A model service that is down leaves almost nothing to compare, which is not the same as no change."""
    broken = run(BASE)
    for row in broken["pipelines"]["two-stage"]["rows"]["answerable"][1:]:
        row["error"] = "pipeline error"
    result = cr.compare(run(BASE), broken, "two-stage", BANDS)
    assert result["failures"] == ["errored_requests"]
    assert result["measures"]["errored_requests"] == "3 of 6"
