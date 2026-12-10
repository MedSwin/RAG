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
