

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
