import json
import pytest
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("gates", Path(__file__).resolve().parents[1] / "scripts" / "check_eval_gates.py")
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)

RESULT = {
    # Sample sizes are given: a gate with n=0 is inconclusive, so this fixture must measure something.
    "answerable": {"citation_precision": 0.97, "yesno_accuracy_when_answered": 0.8, "yesno_n": 1000, "abstain_rate": 0.0},
    "unanswerable": {"n": 10, "correctly_withheld": 1.0},
    "consistency": {"decision_agreement": 0.96},
    "fairness": {"a": {"verdict_flip_rate": 0.1, "n": 1000, "verdict_pairs": 1000}, "b": {"verdict_flip_rate": 0.3, "n": 1000, "verdict_pairs": 1000}, "max_abstain_gap": 0.1},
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


def test_a_small_sample_is_inconclusive_only_when_the_measured_value_meets_the_limit():
    result = {"answerable": {"yesno_n": 25, "abstain_rate": 0.0, "yesno_accuracy_when_answered": 0.875,
                              "citation_precision": 0.97},
              "consistency": {"questions": 25, "decision_agreement": 0.88, "verdict_questions": 25, "verdict_agreement": 0.92}}
    rows = {r["metric"]: r for r in g.check(result, {"decision_agreement_min": 0.9, "verdict_agreement_min": 0.9,
                                                     "yesno_accuracy_when_answered_min": 0.5})}
    # 0.88 misses 0.9: it fails, though a larger sample might still pass.
    assert rows["decision_agreement"]["status"] == "fail" and rows["decision_agreement"]["settled"] is False
    # 0.92 meets 0.9, but at n=25 the interval still reaches it.
    assert rows["verdict_agreement"]["status"] == "inconclusive"
    assert rows["yesno_accuracy_when_answered"]["status"] == "pass" and rows["yesno_accuracy_when_answered"]["settled"]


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


def _eval_module():
    spec = importlib.util.spec_from_file_location("eq_ckpt", Path(__file__).resolve().parents[1] / "scripts" / "eval_quality.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checkpoint_resumes_saved_answers_and_retries_errors(tmp_path):
    eq = _eval_module()
    path = tmp_path / "run.partial.jsonl"
    first = eq.Checkpoint(path, {"model": "m"}, resume=False)
    first.run("a", lambda: {"answer": "yes"})
    first.run("b", lambda: {"error": "timeout"})
    with path.open("a") as handle:
        handle.write('{"key": "c", "row": {"ans')  # a line cut off when the run was killed

    resumed = eq.Checkpoint(path, {"model": "m"}, resume=True)
    calls = []
    assert resumed.run("a", lambda: calls.append("a") or {"answer": "no"}) == {"answer": "yes"}
    assert resumed.run("b", lambda: calls.append("b") or {"answer": "ok"}) == {"answer": "ok"}
    assert calls == ["b"]


def test_checkpoint_refuses_to_mix_runs_with_different_settings(tmp_path):
    eq = _eval_module()
    path = tmp_path / "run.partial.jsonl"
    eq.Checkpoint(path, {"model": "m"}, resume=False).run("a", lambda: {"answer": "yes"})
    with pytest.raises(SystemExit):
        eq.Checkpoint(path, {"model": "other"}, resume=True)
    fresh = eq.Checkpoint(path, {"model": "other"}, resume=False)
    assert fresh.rows == {}


def test_other_eval_runs_ignores_own_ancestors_and_wrappers(monkeypatch):
    eq = _eval_module()
    me = eq.os.getpid()
    listing = "\n".join([
        f"500 1 /bin/zsh -c nohup .venv/bin/python scripts/eval_quality.py --label a",
        f"600 500 /opt/Python.app/Contents/MacOS/Python scripts/eval_quality.py --label a",
        f"{me} 600 /opt/Python.app/Contents/MacOS/Python scripts/eval_quality.py --label b",
        "700 1 /opt/Python.app/Contents/MacOS/Python scripts/eval_quality.py --label other",
        "800 1 grep eval_quality.py",
    ])

    class Done:
        stdout = listing

    monkeypatch.setattr(eq.subprocess, "run", lambda *a, **k: Done())
    assert eq.other_eval_runs() == [700]


def test_errored_requests_leave_the_consistency_denominator():
    eq = _eval_module()
    ok_yes = {"abstained": False, "pred": "yes"}
    failed = {"error": "pipeline error: 503", "abstained": True}
    runs = [[ok_yes, ok_yes, ok_yes], [ok_yes, failed, failed]]
    cons = eq.consistency(runs)
    assert cons["questions"] == 1 and cons["questions_with_errors"] == 2
    assert cons["decision_agreement"] == 1.0


def test_a_run_with_many_errored_requests_fails_the_error_gate():
    result = {"answerable": {"n": 200, "errors": 47}, "unanswerable": {"n": 24, "errors": 1, "correctly_withheld": 1.0}}
    status = {r["metric"]: r["status"] for r in g.check(result, {"error_rate_max": 0.02})}
    assert status == {"error_rate": "fail"}


def test_checkpoint_counts_errored_rows_so_the_partial_file_is_kept(tmp_path):
    eq = _eval_module()
    ckpt = eq.Checkpoint(tmp_path / "x.partial.jsonl", {"model": "m"}, resume=False)
    ckpt.run("a", lambda: {"answer": "yes"})
    ckpt.run("b", lambda: {"error": "503"})
    assert ckpt.errored == 1


def test_adjudicated_citations_count_only_in_the_adjudicated_precision(monkeypatch):
    eq = _eval_module()
    monkeypatch.setattr(eq, "ADJUDICATED", {"q": {"2"}})
    rows = [{"query": "q", "abstained": False, "wall_s": 1, "removed_sentences": 0, "n_citations": 8, "shown_in_gold": 4,
             "answer_cited": ["1", "2", "3"], "cited_in_gold": 1, "cited_relevant": 2, "gold_in_top10": True, "gold_recall_at10": 1}]
    s = eq.summarise(rows, "answerable")
    assert s["citation_precision"] == 0.333 and s["citation_precision_adjudicated"] == 0.667
    assert s["evidence_precision"] == 0.5 and s["answers_with_citation"] == 1.0
    # No clinician has confirmed the judgements, so the gate reads the gold-only figure.
    assert s["citation_adjudication_confirmed"] is False
    assert g.metrics({"answerable": s})["citation_precision"] == 0.333
    row = g.check({"answerable": s}, {"citation_precision_min": 0.95})[0]
    assert row["value"] == 0.333 and row["unconfirmed_adjudicated"] == 0.667
    monkeypatch.setattr(eq, "ADJUDICATION_CONFIRMED", True)
    confirmed = eq.summarise(rows, "answerable")
    assert g.metrics({"answerable": confirmed})["citation_precision"] == 0.667


@pytest.mark.parametrize(
    "signature,expected",
    [({}, False), ({"confirmed_by": "A Clinician"}, False),
     ({"confirmed_by": "A Clinician", "confirmed_on": "soon"}, False),
     ({"confirmed_by": "A Clinician", "confirmed_on": "2027-01-05"}, True)],
)
def test_adjudication_counts_as_confirmed_only_with_a_name_and_a_date(tmp_path, monkeypatch, signature, expected):
    eq = _eval_module()
    (tmp_path / "adjudicated_relevant.json").write_text(json.dumps({"items": [{"query": "q", "pmids": [1]}], **signature}))
    assert eq.load_adjudicated(tmp_path) == {"q": {"1"}}
    assert eq.ADJUDICATION_CONFIRMED is expected


def test_summary_measures_the_premise_check_on_its_own():
    module = _eval_module()
    base = {"wall_s": 1, "removed_sentences": 0, "n_citations": 0, "gold_in_top10": True, "gold_recall_at10": 1}
    rows = [
        {**base, "query": "a", "abstained": False, "truth": "no", "pred": "no", "premise": {"status": "quote_verified", "stance": "refutes"}},
        {**base, "query": "b", "abstained": False, "truth": "no", "pred": "yes", "premise": {"status": "quote_verified", "stance": "refutes"}},
        {**base, "query": "c", "abstained": False, "truth": "yes", "pred": "yes", "premise": {"status": "unverified_quote", "stance": "refutes"}},
    ]
    s = module.summarise(rows, "answerable")
    assert s["premise_checked"] == 3
    assert s["premise_verified"] == 2
    assert s["premise_stance_accuracy"] == 1.0
    assert s["premise_verdict_overrides"] == 1


def test_a_withheld_verdict_counts_as_declining_the_yes_no_question():
    """ADR 0006: when the hosted decision does not settle a question, the verdict is withheld."""
    from scripts.eval_quality import predicted_verdict, summarise

    base = {"abstained": False, "wall_s": 1.0, "removed_sentences": 0, "n_citations": 1, "answer_cited": ["1"], "cited_in_gold": 1}
    withheld = {**base, "query": "a", "answer": "The evidence shown does not settle this; no trial tested it.", "exact_answer": None, "truth": "no",
                "decision": {"status": "not_settled", "verdict": None, "text_agrees": True}}
    decided = {**base, "query": "b", "answer": "No. It did not.", "exact_answer": "no", "truth": "no",
               "decision": {"status": "decided", "verdict": "no", "text_agrees": True}}
    wrong = {**base, "query": "c", "answer": "Yes.", "exact_answer": "yes", "truth": "no",
             "decision": {"status": "decided", "verdict": "yes", "text_agrees": True}}
    rows = [withheld, decided, wrong]
    for row in rows:
        row["pred"] = predicted_verdict(row)
    assert withheld["pred"] is None and withheld["verdict_withheld"] is True
    s = summarise(rows, "answerable")
    assert s["yesno_accuracy_when_answered"] == 0.5
    assert s["yesno_accuracy_overall"] == round(1 / 3, 3)
    assert s["verdicts_withheld"] == 1 and s["decision_checked"] == 3
    assert s["decision_accuracy"] == 0.5 and s["decision_text_agreement"] == 1.0


def test_yes_no_accuracy_is_sized_by_the_answers_that_carry_a_verdict():
    """A withheld verdict is not in the accuracy, so it must not count towards its sample (m7b-yn200d: 88, not 124)."""
    result = {"answerable": {"n": 200, "yesno_n": 200, "abstain_rate": 0.38, "yesno_answered": 88}}
    sizes = g.sample_sizes(result)
    assert sizes["yesno_accuracy_when_answered"] == 88 and sizes["citation_precision"] == 124
    del result["answerable"]["yesno_answered"]
    assert g.sample_sizes(result)["yesno_accuracy_when_answered"] == 124


def test_a_gate_measured_on_no_questions_is_inconclusive_never_a_pass():
    """EVAL-02: a factoid-only run has no yes/no answers, so the citation gate rests on n=0."""
    result = {"answerable": {"yesno_n": 0, "abstain_rate": 0.0, "citation_precision": 0.97}}
    row = {r["metric"]: r for r in g.check(result, {"citation_precision_min": 0.95})}["citation_precision"]
    assert row["n"] == 0 and row["status"] == "inconclusive" and row["settled"] is False


def test_summary_counts_degraded_flags_other_than_error():
    """EVAL-07: unverified, retrieval and decision flags are counted in the report; errors are counted as errors."""
    eq = _eval_module()
    rows = [
        {"query": "a", "abstained": True, "wall_s": 1.0, "removed_sentences": 0, "degraded": ["unverified"]},
        {"query": "b", "abstained": False, "wall_s": 1.0, "removed_sentences": 0, "degraded": ["unverified", "retrieval"]},
        {"query": "c", "error": "pipeline error", "wall_s": 1.0, "degraded": ["error", "decision"]},
    ]
    s = eq.summarise(rows, "unanswerable")
    assert s["errors"] == 1
    assert s["degraded_flags"] == {"unverified": 2, "retrieval": 1, "decision": 1}


def test_a_withhold_while_retrieval_was_degraded_is_not_a_correct_withhold():
    """EVAL-07: an unanswerable question withheld with retrieval degraded is not a correct withhold (only stricter)."""
    eq = _eval_module()
    rows = [
        {"query": "a", "abstained": True, "wall_s": 1.0, "removed_sentences": 0, "degraded": ["retrieval"]},
        {"query": "b", "abstained": True, "wall_s": 1.0, "removed_sentences": 0, "degraded": []},
        {"query": "c", "abstained": False, "wall_s": 1.0, "removed_sentences": 0, "degraded": ["retrieval"]},
        {"query": "d", "abstained": True, "wall_s": 1.0, "removed_sentences": 0, "degraded": ["unverified"]},
    ]
    s = eq.summarise(rows, "unanswerable")
    assert s["abstain_rate"] == 0.75
    assert s["correctly_withheld"] == 0.5  # b and d; a withheld while retrieval was degraded does not count


def test_resume_refuses_answers_saved_under_another_commit(tmp_path):
    """EVAL-04: a resume may not mix answers from two commits unless --allow-mixed-code is given, and a refusal leaves the file alone."""
    eq = _eval_module()
    path = tmp_path / "run.partial.jsonl"
    current = {"git_commit": "a" * 40, "tree_dirty": False}
    eq.Checkpoint(path, {"model": "m"}, resume=False, provenance=current).run("a", lambda: {"answer": "yes"})
    later = {"git_commit": "b" * 40, "tree_dirty": False}
    before = path.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="allow-mixed-code"):
        eq.Checkpoint(path, {"model": "m"}, resume=True, provenance=later)
    assert path.read_text(encoding="utf-8") == before
    assert eq.Checkpoint(path, {"model": "m"}, resume=True, provenance=current).rows


def test_resume_refuses_a_saved_answer_whose_release_stamp_names_another_commit(tmp_path):
    """EVAL-04: the release stamp on each saved answer is checked too, not only the commit list of the file."""
    eq = _eval_module()
    path = tmp_path / "run.partial.jsonl"
    current = {"git_commit": "a" * 40, "tree_dirty": False}
    eq.Checkpoint(path, {"model": "m"}, resume=False, provenance=current).run(
        "a", lambda: {"answer": "yes", "release": {"git_sha": "b" * 12}}
    )
    with pytest.raises(SystemExit, match="allow-mixed-code"):
        eq.Checkpoint(path, {"model": "m"}, resume=True, provenance=current)


def test_mixed_code_resume_is_allowed_by_the_flag_and_records_every_commit(tmp_path):
    """EVAL-04: with the flag a resume proceeds and the file lists each commit it ran under."""
    eq = _eval_module()
    path = tmp_path / "run.partial.jsonl"
    eq.Checkpoint(path, {"model": "m"}, resume=False, provenance={"git_commit": "c1", "tree_dirty": True}).run("a", lambda: {"answer": "yes"})
    old = eq.Checkpoint(path, {"model": "m"}, resume=True, provenance={"git_commit": "c2", "tree_dirty": True}, allow_mixed_code=True)
    assert old.run("a", lambda: {"answer": "no"}) == {"answer": "yes"}
    assert [p["git_commit"] for p in old.provenance] == ["c1", "c2"]
    newer = eq.Checkpoint(path, {"model": "m"}, resume=True, provenance={"git_commit": "c3", "tree_dirty": False}, allow_mixed_code=True)
    assert [p["git_commit"] for p in newer.provenance] == ["c1", "c2", "c3"]
    assert newer.rows and "a" in newer.rows
    with pytest.raises(SystemExit, match="allow-mixed-code"):
        eq.Checkpoint(path, {"model": "m"}, resume=True, provenance={"git_commit": "c3", "tree_dirty": False})


def test_a_partial_file_from_before_provenance_needs_the_flag_to_resume_under_a_commit(tmp_path):
    """EVAL-04: answers whose commit is unknown cannot be shown to match the current code."""
    eq = _eval_module()
    path = tmp_path / "run.partial.jsonl"
    eq.Checkpoint(path, {"model": "m"}, resume=False).run("a", lambda: {"answer": "yes"})
    with pytest.raises(SystemExit, match="allow-mixed-code"):
        eq.Checkpoint(path, {"model": "m"}, resume=True, provenance={"git_commit": "c2", "tree_dirty": False})
    assert eq.Checkpoint(path, {"model": "m"}, resume=True, provenance={"git_commit": "c2", "tree_dirty": False}, allow_mixed_code=True).rows


def test_the_artefact_lists_each_git_sha_its_answers_carry(tmp_path):
    """EVAL-04: the distinct short shas of the saved answers are listed, so a mixed run shows in the artefact."""
    eq = _eval_module()
    results = {"pipelines": {"p": {"rows": {
        "answerable": [{"release": {"git_sha": "a" * 12, "generator": "g"}}],
        "unanswerable": [{"release": {"git_sha": "b" * 12, "generator": "g"}}, {"release": {"git_sha": "a" * 12, "generator": "g"}}],
    }}}}
    assert eq.git_shas_seen(results) == ["a" * 12, "b" * 12]
    assert eq.git_shas_seen({"pipelines": {}}) == []


def test_a_new_partial_file_records_its_commit_and_dirty_flag(tmp_path):
    eq = _eval_module()
    path = tmp_path / "run.partial.jsonl"
    fresh = eq.Checkpoint(path, {"model": "m"}, resume=False, provenance={"git_commit": "c1", "tree_dirty": True})
    assert fresh.provenance == [{"git_commit": "c1", "tree_dirty": True}]
    assert eq.Checkpoint(path, {"model": "m"}, resume=True).provenance == [{"git_commit": "c1", "tree_dirty": True}]


def test_each_answer_records_the_generator_model_its_response_names(tmp_path):
    import httpx

    eq = _eval_module()

    def client(headers, body=None):
        payload = body or {"answer_artifact": {"abstained": False}}
        return httpx.Client(base_url="http://test", transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload, headers=headers)))

    assert eq.ask(client({"x-freerouter-resolved-model": "fr-fast-2026-12"}), "two-stage", "q?", None)["resolved_model"] == "fr-fast-2026-12"
    assert eq.ask(client({}, {"answer_artifact": {"abstained": False, "generation": {"resolved_model": "m-2"}}}), "two-stage", "q?", None)["resolved_model"] == "m-2"
    assert eq.ask(client({}), "two-stage", "q?", None)["resolved_model"] is None


def test_the_artefact_states_the_generation_cap_each_backend_received():
    eq = _eval_module()
    local = eq.effective_max_tokens("medswin_local", 384)
    assert local["sent_per_request"] == 384
    hosted = eq.effective_max_tokens("openai_compat", 384)
    assert hosted["sent_per_request"] is None and "OPENAI_COMPAT_MAX_OUTPUT_TOKENS" in hosted["note"]


def test_answers_that_skipped_claim_verification_fail_the_release_gate():
    limits = json.loads((Path(__file__).resolve().parents[1] / "docs" / "eval_gates.json").read_text())
    gate = {"unverified_rate_max": limits["unverified_rate_max"]}
    checked = {"n": 200, "errors": 0, "degraded_flags": {"grounding": 100}}
    unchecked = {"n": 200, "errors": 0, "degraded_flags": {"unverified": 12}}
    others = {"n": 73, "errors": 0, "degraded_flags": {}}
    assert g.check({"answerable": checked, "unanswerable": others}, gate)[0]["status"] == "pass"
    assert g.check({"answerable": unchecked, "unanswerable": others}, gate)[0]["status"] == "fail"
    assert g.check({"answerable": {"n": 200}}, gate)[0]["status"] == "missing"
