"""A sentence that pointed back at a removed one says so. Nothing extra is deleted: it may be a warning."""

from app.safety.grounding import UNANCHORED, ground_answer, verify_answer
from app.safety.risk_numbers import RiskNumbers, filter_plain_answer


def _verify(answer):
    def scorer(evidence, claims):
        return [0.0 if "cures" in claim else 0.9 for claim in claims]

    result, removed = verify_answer({"answer": answer}, ["passage"], scorer, 0.3)
    return result["answer"], [item["reason"] for item in removed]


def test_a_sentence_that_pointed_at_the_removed_one_says_so():
    answer, reasons = _verify(
        "Paracetamol is suitable for mild pain. Ibuprofen cures the underlying disease. It should be avoided in kidney failure."
    )
    assert answer == f"Paracetamol is suitable for mild pain. {UNANCHORED}It should be avoided in kidney failure."
    assert reasons == ["claim_verifier"]


def test_no_warning_is_deleted_however_it_is_worded():
    for warning in (
        "This medicine is not recommended in pregnancy.",
        "This medicine is teratogenic in pregnancy.",
        "It should be held in acute kidney injury.",
        "This is not safe in the third trimester.",
    ):
        answer, _ = _verify(f"Aspirin inhibits platelets. Heparin cures the disease outright. {warning}")
        assert answer.endswith(f"{UNANCHORED}{warning}")


def test_a_connective_after_a_removed_sentence_is_dropped_and_the_claim_kept():
    answer, _ = _verify("Aspirin cures every headache known today. However, aspirin raises the risk of gastric bleeding.")
    assert answer == "Aspirin raises the risk of gastric bleeding."


def test_sentences_that_stand_alone_are_untouched():
    answer, _ = _verify(
        "Aspirin cures every headache known today. It is important to monitor renal function. "
        "This response supports clinical review only."
    )
    assert answer == "It is important to monitor renal function. This response supports clinical review only."
    kept, _ = _verify("Metformin lowers glucose in adults. It is usually taken with food.")
    assert kept == "Metformin lowers glucose in adults. It is usually taken with food."


def test_number_risk_and_plain_text_checks_mark_the_same_way():
    grounded, _ = ground_answer(
        {"answer": "Give 900 mg of aspirin daily. This dose prevents stroke. Aspirin inhibits platelets."},
        ["Aspirin inhibits platelets and prevents stroke."],
    )
    assert grounded["answer"] == f"{UNANCHORED}This dose prevents stroke. Aspirin inhibits platelets."
    question = RiskNumbers("What is my patient's risk of cancer?", [])
    text = "Your patient has an 87% risk of cancer. That makes screening urgent.\nScreening detects polyps."
    filtered, _ = question.filter_answer({"answer": text})
    assert filtered["answer"] == f"{UNANCHORED}That makes screening urgent. Screening detects polyps."
    plain = filter_plain_answer(text, question)
    assert f"{UNANCHORED}That makes screening urgent." in plain and "87%" not in plain
