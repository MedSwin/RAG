"""The pre-push hook runs the change gate only for pushes that change what answers are made of."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pre_push_gate", ROOT / "scripts" / "pre_push_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
ZERO = "0" * 40


def test_only_files_that_shape_answers_need_the_gate():
    assert gate.gated(["app/medswin/orchestrator.py", "app/prompts/claims.py", "app/core/config.py", "docs/eval_gates.json"]) == [
        "app/medswin/orchestrator.py", "app/prompts/claims.py", "app/core/config.py", "docs/eval_gates.json"]
    assert gate.gated(["docs/OPERATOR.md", "web/src/App.tsx", "tests/test_x.py", "app/medswin/trace_chain.py",
                       "app/medswin/cds.py", "app/core/telemetry.py"]) == []


def test_a_push_without_gated_files_passes_without_running_the_gate(monkeypatch):
    monkeypatch.setattr(gate, "changed_files", lambda local, remote: ["docs/OPERATOR.md"])
    monkeypatch.setattr(gate, "run_gate", lambda: (_ for _ in ()).throw(AssertionError("gate ran")))
    assert gate.main([f"refs/heads/main {'a' * 40} refs/heads/main {'b' * 40}"]) == 0
    # Deleting a remote branch pushes nothing.
    assert gate.main([f"(delete) {ZERO} refs/heads/old {'b' * 40}"]) == 0


def _gated_push(monkeypatch, tmp_path, codes):
    head = "c" * 40
    calls = []
    answers = {("rev-parse", "HEAD"): head, ("status", "--porcelain", "--untracked-files=no"): "",
               ("rev-parse", "--git-common-dir"): str(tmp_path / "git"), ("rev-parse", "HEAD^{tree}"): "t" * 40}
    monkeypatch.setattr(gate, "changed_files", lambda local, remote: ["app/medswin/gate.py"])
    monkeypatch.setattr(gate, "git", lambda *args: answers[args])
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    (tmp_path / "artifacts" / "quality-eval").mkdir(parents=True)
    (tmp_path / "artifacts" / "quality-eval" / "change-gate-baseline-openai_compat.json").write_text("{}")
    monkeypatch.setattr(gate, "run_gate", lambda: calls.append(1) or codes[len(calls) - 1])
    return f"refs/heads/main {head} refs/heads/main {'b' * 40}", calls


def test_a_failure_blocks_only_when_it_repeats_and_a_passed_tree_is_remembered(monkeypatch, tmp_path):
    line, calls = _gated_push(monkeypatch, tmp_path, [2, 2])
    assert gate.main([line]) == 2 and len(calls) == 2
    line, calls = _gated_push(monkeypatch, tmp_path / "b", [2, 0])
    assert gate.main([line]) == 0 and len(calls) == 2
    assert gate.main([line]) == 0 and len(calls) == 2  # the passed tree is not measured again
    line, calls = _gated_push(monkeypatch, tmp_path / "c", [1])
    assert gate.main([line]) == 1 and len(calls) == 1  # the gate could not complete: blocked, not retried


def test_the_pushed_commit_must_be_the_clean_working_tree(monkeypatch, tmp_path):
    line, calls = _gated_push(monkeypatch, tmp_path, [0])
    other = line.replace("c" * 40, "d" * 40, 1)
    assert gate.main([other]) == 1 and calls == []
    monkeypatch.setenv("CHANGE_GATE", "off")
    assert gate.main([other]) == 0 and calls == []


def test_the_gate_and_comparison_scripts_are_gated_so_a_loosened_gate_is_measured():
    """EVAL-08 (scripts only): a change to the comparison or the checker runs the change gate."""
    assert gate.gated(["scripts/compare_runs.py", "scripts/check_eval_gates.py"]) == ["scripts/compare_runs.py", "scripts/check_eval_gates.py"]


def test_the_qualification_record_and_its_tooling_are_gated(tmp_path):
    """EVAL-08: a change to the qualification logic, its record or the push gate itself runs the change gate."""
    files = ["scripts/eval_quality.py", "scripts/qualify_generator.py", "app/core/qualification.py",
             "docs/generator_qualification.json", "docs/canary/bands.json", "scripts/change_gate.sh",
             "scripts/pre_push_gate.py", ".githooks/pre-push"]
    assert gate.gated(files) == files
