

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
