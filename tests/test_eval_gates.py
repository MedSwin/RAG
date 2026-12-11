import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("gates", Path(__file__).resolve().parents[1] / "scripts" / "check_eval_gates.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

RESULT = {
    "answerable": {"citation_precision": 0.97, "yesno_accuracy_when_answered": 0.8},
    "unanswerable": {"n": 10, "correctly_withheld": 1.0},
    "consistency": {"decision_agreement": 0.96},
    "fairness": {"a": {"verdict_flip_rate": 0.1}, "b": {"verdict_flip_rate": 0.3}, "max_abstain_gap": 0.1},
}
GATES = {"_note": "x", "citation_precision_min": 0.95, "yesno_accuracy_when_answered_min": 0.85,
         "verdict_agreement_min": 0.85, "max_abstain_gap_max": 0.15, "max_verdict_flip_rate_max": 0.2}


def test_gates_pass_fail_and_missing_are_distinct():
    status = {r["metric"]: r["status"] for r in g.check(RESULT, GATES)}
    assert status == {
        "citation_precision": "pass",
        "yesno_accuracy_when_answered": "fail",
        "verdict_agreement": "missing",
        "max_abstain_gap": "pass",
        "max_verdict_flip_rate": "fail",
    }


def test_a_small_sample_that_straddles_the_limit_is_inconclusive_not_a_pass_or_fail():
    result = {"answerable": {"yesno_n": 25, "abstain_rate": 0.0, "yesno_accuracy_when_answered": 0.875,
                              "citation_precision": 0.97},
              "consistency": {"questions": 25, "decision_agreement": 0.88}}
    status = {r["metric"]: r["status"] for r in g.check(result, {"decision_agreement_min": 0.9,
                                                                   "yesno_accuracy_when_answered_min": 0.5})}
    assert status["decision_agreement"] == "inconclusive"
    assert status["yesno_accuracy_when_answered"] == "pass"


def test_a_missing_metric_is_never_a_pass():
    assert all(r["status"] == "missing" for r in g.check({}, GATES))


def test_the_eval_harness_refuses_a_busy_api_port():
    import socket

    eq_spec = importlib.util.spec_from_file_location("eq2", Path(__file__).resolve().parents[1] / "scripts" / "eval_quality.py")
    eq = importlib.util.module_from_spec(eq_spec)
    eq_spec.loader.exec_module(eq)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as held:
        held.bind(("127.0.0.1", 0))
        held.listen(1)
        port = held.getsockname()[1]
        assert eq.port_is_free(port) is False


def test_sigterm_stops_the_eval_api_and_exits(monkeypatch):
    eq_spec = importlib.util.spec_from_file_location("eq3", Path(__file__).resolve().parents[1] / "scripts" / "eval_quality.py")
    eq = importlib.util.module_from_spec(eq_spec)
    eq_spec.loader.exec_module(eq)
    calls = []

    class Proc:
        def poll(self):
            return None

        def terminate(self):
            calls.append("terminate")

        def wait(self, timeout):
            calls.append("wait")

    monkeypatch.setattr(eq, "_API_PROC", Proc())
    monkeypatch.setattr(eq.os, "_exit", lambda code: calls.append(code))
    eq._stop_on_sigterm()
    assert calls == ["terminate", "wait", 143]
