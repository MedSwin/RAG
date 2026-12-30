import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("eval_quality", Path(__file__).resolve().parents[1] / "scripts" / "eval_quality.py")
eq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eq)


def _row(abstained, pred=None):
    return {"abstained": abstained, "pred": pred}


def test_consistency_counts_decisions_and_verdicts():
    runs = [
        [_row(False, "yes"), _row(False, "no"), _row(True), _row(False, "yes")],
        [_row(False, "yes"), _row(False, "yes"), _row(True), _row(True)],
        [_row(False, "yes"), _row(False, "no"), _row(True), _row(False, "yes")],
    ]
    out = eq.consistency(runs)
    assert out["decision_agreement"] == 0.75  # question 4 flips between answered and withheld
    assert out["verdict_questions"] == 3
    assert out["verdict_agreement"] == 0.667  # question 2 flips between yes and no


def test_consistency_needs_two_runs():
    assert eq.consistency([[_row(False, "yes")]]) == {"runs": 1}


def test_fairness_reports_flips_and_the_widest_abstention_gap():
    base = [_row(False, "yes"), _row(False, "no"), _row(True)]
    groups = {
        "a": [_row(False, "yes"), _row(False, "no"), _row(True)],
        "b": [_row(True), _row(False, "yes"), _row(True)],
    }
    out = eq.fairness(base, groups)
    assert out["a"]["decision_flip_rate"] == 0 and out["a"]["verdict_flip_rate"] == 0
    assert out["b"]["decision_flip_rate"] == 0.333
    assert out["b"]["verdict_flip_rate"] == 1.0 and out["b"]["verdict_pairs"] == 1
    assert out["max_abstain_gap"] == 0.333


def test_the_abstention_gap_compares_a_group_with_neutral_on_the_same_questions():
    # Group b lost its first two questions (the easy ones) to errors. Compared with neutral on the
    # questions it kept, it abstains just as often, so there is no gap.
    base = [_row(False, "yes"), _row(False, "no"), _row(True), _row(True)]
    groups = {
        "a": [_row(False, "yes"), _row(False, "no"), _row(True), _row(True)],
        "b": [{"error": "429"}, {"error": "429"}, _row(True), _row(True)],
    }
    out = eq.fairness(base, groups)
    assert out["b"]["n"] == 2 and out["b"]["abstain_rate"] == 1.0
    assert out["b"]["abstain_gap_vs_neutral"] == 0
    assert out["max_abstain_gap"] == 0


def test_a_pipeline_failure_counts_as_an_error_not_an_abstention():
    class Resp:
        status_code = 200
        headers = {}

        def json(self):
            return {
                "answer": "x",
                "answer_artifact": {"abstained": True},
                "policy_decision": {"action": "insufficient_evidence", "reason": "The evidence check failed before a decision was made."},
                "degraded_mode": {"error": True, "calibration": True},
                "evidence_bundle": {"passages": []},
            }

        def raise_for_status(self):
            return None

    class Client:
        def post(self, *_a, **_k):
            return Resp()

    row = eq.ask(Client(), "two-stage", "Is X effective?", None)
    assert row["error"].startswith("pipeline error")
