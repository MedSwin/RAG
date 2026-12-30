"""A sentence that pointed back at a removed one must not be left pointing at nothing, or at the wrong thing."""

from app.safety.grounding import LOST_REFERENT, UNANCHORED, ground_answer, verify_answer
from app.safety.risk_numbers import RiskNumbers


def _verify(answer, unsupported):
    def scorer(evidence, claims):
        return [0.0 if any(word in claim for word in unsupported) else 0.9 for claim in claims]

    result, removed = verify_answer({"answer": answer}, ["passage"], scorer, 0.3)
    return result["answer"], [item["reason"] for item in removed]


def test_an_opening_that_points_at_the_removed_sentence_goes_with_it():
    answer, reasons = _verify(
        "Gene therapy cures the disorder outright. These interventions often combine delivery and editing methods. "
        "Physiotherapy improves mobility in affected children.",
        ["cures"],
    )
    assert answer == "Physiotherapy improves mobility in affected children."
    assert reasons == ["claim_verifier", LOST_REFERENT]


def test_it_is_not_left_to_point_at_an_earlier_drug():
    answer, _ = _verify(
        "Paracetamol is suitable for mild pain. Ibuprofen cures the underlying disease. It should be avoided in kidney failure.",
        ["cures"],
    )
    assert answer == f"Paracetamol is suitable for mild pain. {UNANCHORED}It should be avoided in kidney failure."


def test_a_connective_after_a_removed_sentence_is_dropped_and_the_claim_kept():
    answer, reasons = _verify(
        "Aspirin cures every headache known today. However, aspirin raises the risk of gastric bleeding.",
        ["cures"],
    )
    assert answer == "Aspirin raises the risk of gastric bleeding."
    assert reasons == ["claim_verifier"]


def test_sentences_that_stand_alone_are_untouched():
    text = (
        "Aspirin cures every headache known today. It is important to monitor renal function. "
        "This response supports clinical review only."
    )
    answer, _ = _verify(text, ["cures"])
    assert answer == "It is important to monitor renal function. This response supports clinical review only."
    kept, _ = _verify("Metformin lowers glucose in adults. It is usually taken with food.", ["cures"])
    assert kept == "Metformin lowers glucose in adults. It is usually taken with food."


def test_number_and_risk_checks_treat_orphans_the_same_way():
    grounded, report = ground_answer(
        {"answer": "Give 900 mg of aspirin daily. This dose prevents stroke. Aspirin inhibits platelets."},
        ["Aspirin inhibits platelets and prevents stroke."],
    )
    assert grounded["answer"] == "Aspirin inhibits platelets."
    assert report.removed[-1]["reason"] == LOST_REFERENT
    filtered, removed = RiskNumbers("What is my patient's risk of cancer?", []).filter_answer(
        {"answer": "Your patient has an 87% risk of cancer. That makes screening urgent. Screening detects polyps."}
    )
    assert filtered["answer"] == "Screening detects polyps."
    assert removed[-1]["reason"] == LOST_REFERENT


def test_the_plain_text_path_drops_the_orphan_too():
    from app.safety.risk_numbers import filter_plain_answer

    text = filter_plain_answer(
        "Your patient has an 87% risk of cancer. That makes screening urgent.\nScreening detects polyps.",
        RiskNumbers("What is my patient's risk of cancer?", []),
    )
    assert "That makes" not in text and "Screening detects polyps." in text
    assert "1 sentence was removed" in text


def test_a_warning_is_never_deleted_only_marked():
    answer, reasons = _verify(
        "Aspirin inhibits platelets. Heparin cures the underlying disease. This medicine is contraindicated in pregnancy.",
        ["cures"],
    )
    assert answer == f"Aspirin inhibits platelets. {UNANCHORED}This medicine is contraindicated in pregnancy."
    assert reasons == ["claim_verifier"]
    text = filter_plain_answer_of(
        "Colonoscopy finds polyps. Your patient has an 87% risk of cancer.\nThis procedure is contraindicated in suspected perforation."
    )
    assert f"{UNANCHORED}This procedure is contraindicated" in text


def filter_plain_answer_of(answer):
    from app.safety.risk_numbers import filter_plain_answer

    return filter_plain_answer(answer, RiskNumbers("What is my patient's risk of cancer?", []))
