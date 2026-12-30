"""A drug the question names must be in the evidence, even when it is also a dictionary word."""

import pytest

from app.medswin.topical import _must_appear, clinical_evidence_is_relevant, names_missing_from
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage


def _passage(text):
    return CandidatePassage(chunk_id="d#0", doc_id="d", source_type=SourceType.LIT, text=text, calibrated_score=0.95)


@pytest.mark.parametrize(
    "name", ["aspirin", "insulin", "lithium", "heparin", "morphine", "codeine", "colchicine", "potassium"]
)
def test_a_dictionary_word_drug_name_is_required(name):
    assert _must_appear(name) is True


@pytest.mark.parametrize(
    "question,passage,name",
    [
        ("Does aspirin reduce recurrent stroke?", "Clopidogrel reduces recurrent stroke.", "aspirin"),
        ("Is insulin safe in pregnancy?", "Metformin is safe in pregnancy.", "insulin"),
        ("Does lithium cause tremor?", "Valproate causes tremor.", "lithium"),
        ("Should morphine be avoided in renal failure?", "Oxycodone accumulates in renal failure.", "morphine"),
    ],
)
def test_evidence_about_another_drug_does_not_satisfy_the_name(question, passage, name):
    assert names_missing_from(question, [_passage(passage)]) == [name]


@pytest.mark.parametrize(
    "question,passage",
    [
        ("Does aspirin reduce recurrent stroke?", "Acetylsalicylic acid reduces recurrent stroke."),
        ("Is insulin safe in pregnancy?", "Insulin glargine is safe in pregnancy."),
        ("Is heparin safe in pregnancy?", "Enoxaparin is safe in pregnancy."),
        ("Does potassium rise with trimethoprim?", "Trimethoprim can cause hyperkalaemia."),
        ("Does iron help fatigue?", "Intravenous ferric carboxymaltose helps fatigue."),
        ("Does penicillin treat pharyngitis?", "Amoxicillin treats pharyngitis."),
        ("Does thyroxine affect heart rate?", "Levothyroxine affects heart rate."),
        ("Are insulins safe in pregnancy?", "Insulin is safe in pregnancy."),
        ("Does adrenaline help in anaphylaxis?", "Intramuscular epinephrine helps in anaphylaxis."),
        ("Is digitalis useful in atrial fibrillation?", "Digoxin is useful in atrial fibrillation."),
    ],
)
def test_another_form_of_the_same_drug_satisfies_the_name(question, passage):
    assert names_missing_from(question, [_passage(passage)]) == []


def test_clinical_relevance_fails_when_the_named_drug_is_absent():
    passages = [_passage("Oxycodone dose should be reduced in renal impairment. Monitor sedation.")]
    assert clinical_evidence_is_relevant("Should the morphine dose be reduced in renal impairment?", passages, 0.5) is False


def test_an_anaesthetic_grade_is_not_aspirin():
    assert _must_appear("asa") is False
