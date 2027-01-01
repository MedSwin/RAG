

import pytest


def test_a_leading_verdict_word_is_not_scored_as_part_of_the_claim():
    from app.safety.verifier import claim_for_check

    assert claim_for_check("Yes, oculocutaneous albinism is autosomal recessive.") == "Oculocutaneous albinism is autosomal recessive."
    assert claim_for_check("No, endostatin is not a proangiogenic factor.") == "Endostatin is not a proangiogenic factor."
    assert claim_for_check("Yes.") == "Yes."
    assert claim_for_check("Nothing suggests harm here.") == "Nothing suggests harm here."
    assert claim_for_check("Notably, the trial failed.") == "Notably, the trial failed."


def test_each_passage_is_also_scored_on_its_own(monkeypatch):
    import app.safety.verifier as V

    seen = []
    v = V.ClaimVerifier()
    monkeypatch.setattr(v, "_load", lambda: True)

    class Tok:
        eos_token = "</s>"

        def __call__(self, texts, **_k):
            if isinstance(texts, str):  # the length check on one input: short enough to fit
                return {"input_ids": [0]}
            seen.extend(texts)
            raise StopIteration  # stop before the model runs

    v._tokenizer = Tok()
    texts = ["Passage one is short.", "Passage two is short."]
    try:
        v.support(texts, ["A claim with words."])
    except StopIteration:
        pass
    joined = " ".join(seen)
    assert "Passage one is short. Passage two is short." in joined  # packed chunk
    assert "predict: Passage two is short.</s>" in joined  # passage on its own


def test_a_question_is_not_kept_as_an_answer():
    from app.safety.grounding import drop_questions

    data, removed = drop_questions({"answer": "Does Jarid2 play a role in early embryo development? Jarid2 is a PRC2 component."})
    assert data["answer"] == "Jarid2 is a PRC2 component."
    assert removed[0]["reason"] == "question_not_claim"
    only_question, _ = drop_questions({"answer": "Does Jarid2 play a role in early embryo development?"})
    assert only_question["answer"] == ""
    unchanged, none = drop_questions({"answer": "Jarid2 is required."})
    assert unchanged == {"answer": "Jarid2 is required."} and none == []


def test_the_local_verdict_may_not_be_empty():
    from lmformatenforcer import JsonSchemaParser

    from app.services.adapters.llm import local_answer_schema
    from app.services.prompts import benchmark

    exact = local_answer_schema(benchmark.SCHEMA)["properties"]["exact_answer"]["anyOf"]
    assert exact[0]["minLength"] == 1 and exact[1]["minItems"] == 1
    JsonSchemaParser(local_answer_schema(benchmark.SCHEMA))


def _fake_verifier(monkeypatch, score_of):
    """A verifier whose model scores each (passage, claim) pair with score_of(passage, claim)."""
    import torch

    import app.safety.verifier as V

    v = V.ClaimVerifier()
    monkeypatch.setattr(v, "_load", lambda: True)
    v._device = "cpu"
    batch = {}

    class Enc(dict):
        def to(self, _device):
            return self

    class Tok:
        eos_token = "</s>"

        def __call__(self, texts, **_k):
            batch["texts"] = [t[len("predict: "):].split("</s>") for t in texts]
            return Enc(input_ids=torch.zeros((len(texts), 1), dtype=torch.long))

    class Model:
        def __call__(self, **_k):
            vocab = max(V._LABEL_IDS) + 1
            logits = torch.full((len(batch["texts"]), 1, vocab), -20.0)
            for i, (doc, claim) in enumerate(batch["texts"]):
                p = min(max(score_of(doc, claim), 1e-6), 1 - 1e-6)
                logits[i, 0, V._LABEL_IDS[1]] = torch.log(torch.tensor(p / (1 - p)))
                logits[i, 0, V._LABEL_IDS[0]] = 0.0
            return type("Out", (), {"logits": logits})()

    v._tokenizer = Tok()
    v._model = Model()
    return v


@pytest.mark.parametrize("device, released", [("mps", 1), ("cpu", 0)])
def test_the_claim_check_hands_spare_gpu_memory_back(monkeypatch, device, released):
    """Left in the MPS allocator, the reserve grew about 1.5 GB a check until macOS killed the API."""
    import torch

    calls = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append(1))
    v = _fake_verifier(monkeypatch, lambda _doc, _claim: 0.9)
    v._device = torch.device(device)
    zeros = torch.zeros
    monkeypatch.setattr(torch, "zeros", lambda *a, **k: zeros(*a, **{**k, "device": "cpu"}))
    assert v.support(["Tofacitinib inhibits JAK1."], ["Tofacitinib is a JAK inhibitor."])
    assert len(calls) == released


def test_support_names_the_single_passage_that_best_supports_each_claim(monkeypatch):
    texts = ["Tofacitinib inhibits JAK1 and JAK3.", "Ulcerative colitis is a chronic disease."]
    v = _fake_verifier(monkeypatch, lambda doc, claim: 0.9 if doc == texts[0] else 0.1)
    scores, sources = v.support_and_sources(texts, ["Tofacitinib is a JAK inhibitor."])
    assert abs(scores[0] - 0.9) < 1e-3
    assert sources[0][0] == 0 and abs(sources[0][1] - 0.9) < 1e-3
    assert abs(v.support(texts, ["Tofacitinib is a JAK inhibitor."])[0] - 0.9) < 1e-3


def test_an_uncited_answer_cites_the_passage_the_claim_check_matched():
    from app.agents.synthesis import _MATCHED_CITATION_USE, SynthesisAgent
    from app.safety.grounding import verify_answer
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage, EvidenceBundle

    passages = [
        CandidatePassage(chunk_id="a#0", doc_id="a", source_type=SourceType.LIT, text="Tofacitinib inhibits JAK1 and JAK3."),
        CandidatePassage(chunk_id="b#0", doc_id="b", source_type=SourceType.LIT, text="Colitis is chronic."),
    ]
    scorer = lambda texts, claims: ([0.9 for _ in claims], [(0, 0.9) for _ in claims])
    data, removed = verify_answer({"answer": "Tofacitinib is a JAK inhibitor of JAK1 and JAK3."}, [p.text for p in passages], scorer, 0.3)
    assert removed == [] and data["_matched_sources"][0]["index"] == 0

    bundle = EvidenceBundle(passages=passages, total_tokens=0, cpg_count=0, emr_count=0, lit_count=2)
    rendered, provenance = SynthesisAgent(client=None)._render(
        {"answer": "Tofacitinib is a JAK inhibitor.", "_matched_chunk_ids": ["a#0"]}, bundle
    )
    assert provenance.cited_chunk_ids == ["a#0"]
    assert _MATCHED_CITATION_USE in rendered and "No valid retrieved chunk citations" not in rendered


def test_advice_and_next_steps_that_name_a_dose_are_claim_checked():
    from app.safety.grounding import verify_answer

    answer = {
        "answer": "Consider ibuprofen 400 mg for this patient with kidney disease. Review renal function regularly.",
        "next_steps": ["Start ibuprofen 400 mg three times daily", "Discuss options with the patient"],
        "uncertainty": "Ibuprofen 400 mg is safe in kidney disease",
    }
    reject_all = lambda texts, claims: [0.0] * len(claims)
    result, removed = verify_answer(answer, ["Ibuprofen 400 mg is contraindicated in kidney disease."], reject_all, 0.3)
    assert "ibuprofen" not in result["answer"].lower()
    assert "Review renal function regularly." in result["answer"]
    assert result["next_steps"] == ["Discuss options with the patient"]
    assert result["uncertainty"] == ""
    assert {r["field"] for r in removed} == {"answer", "next_steps", "uncertainty"}


def test_a_short_score_list_fails_the_request_instead_of_passing_claims():
    import pytest

    from app.safety.grounding import verify_answer

    answer = {"answer": "Drug A lowers blood pressure in adults. Drug B lowers it in children."}
    with pytest.raises(RuntimeError):
        verify_answer(answer, ["Drug A lowers blood pressure."], lambda texts, claims: [0.9], 0.3)


def _render_with(risks, removed, **extra):
    from app.agents.synthesis import SynthesisAgent
    from app.schemas.evidence import EvidenceBundle

    bundle = EvidenceBundle(passages=[], total_tokens=0, cpg_count=0, emr_count=0, lit_count=0)
    rendered, _ = SynthesisAgent(client=None)._render(
        {"answer": "Apixaban is preferred.", "contraindications_risks": risks, **extra}, bundle, removed=removed
    )
    return rendered


def test_a_contraindication_list_with_items_removed_says_it_is_incomplete():
    gone = [{"field": "contraindications_risks", "sentence": "Moderate to severe mitral stenosis"}]
    rendered = _render_with(["Mechanical heart valves"], gone)
    assert "Contraindications/risks (incomplete: 1 item withheld):\n- Mechanical heart valves" in rendered
    # With every item removed the heading stays, so the list does not read as "no risks".
    assert "Contraindications/risks (incomplete: 2 items withheld): none kept." in _render_with([], gone * 2)


def test_a_complete_list_or_a_withheld_answer_carries_no_such_label():
    other = [{"field": "answer", "sentence": "Something else."}]
    assert "Contraindications/risks:\n- Mechanical heart valves" in _render_with(["Mechanical heart valves"], other)
    gone = [{"field": "contraindications_risks", "sentence": "Moderate to severe mitral stenosis"}]
    assert "Contraindications/risks" not in _render_with([], gone, insufficient_evidence=True)
