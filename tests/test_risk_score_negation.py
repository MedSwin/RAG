"""A score must not count a negated, family or uncertain statement as a patient fact."""

import pytest

from app.safety.risk_scores import (
    cha2ds2_vasc_from_chart,
    has_bled_from_chart,
    heart_score_from_chart,
    qsofa_from_chart,
    wells_pe_from_chart,
)

CHA = "Age 72. Sex: female. {hf} {htn} {dm} {stroke} {vasc}"
CHA_BASE = dict(hf="No heart failure.", htn="Hypertension.", dm="Diabetes.", stroke="No prior stroke.", vasc="No vascular disease.")
WELLS = "Clinical signs of DVT. PE is the most likely diagnosis. Heart rate 112. {imm} {prev} No hemoptysis. {mal}"
WELLS_BASE = dict(imm="No immobilization or surgery in the previous 4 weeks.", prev="No previous PE or DVT.", mal="No malignancy.")
HEART = "History {h}. ECG {e}. Age 52. {r} Troponin normal."
HEART_BASE = dict(h="highly suspicious", e="normal", r="One risk factor.")


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"stroke": "No history of stroke."}, 4),
        ({"hf": "No history of heart failure."}, 4),
        ({"dm": "No history of diabetes."}, 3),
        ({"htn": "No diabetes or hypertension.", "dm": ""}, 2),
        ({"dm": "Diabetes: no."}, 3),
        ({"dm": "Family history of diabetes."}, None),
        ({"dm": "Possible diabetes."}, None),
        ({"dm": "?diabetes."}, None),
        ({"dm": "Denies chest pain, diabetes."}, None),
        ({"dm": "No diabetes. Diabetes."}, None),
    ],
)
def test_cha2ds2_vasc_reads_negated_family_and_uncertain_wording(change, expected):
    assert cha2ds2_vasc_from_chart(CHA.format(**{**CHA_BASE, **change})) == expected


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"prev": "No history of PE or DVT."}, 7.5),
        ({"mal": "No history of cancer."}, 7.5),
        ({"mal": "Family history of cancer. No malignancy."}, 7.5),
        ({"imm": "No immobilisation. Recent surgery."}, None),
    ],
)
def test_wells_pe_does_not_add_points_for_a_negated_item(change, expected):
    assert wells_pe_from_chart(WELLS.format(**{**WELLS_BASE, **change})) == expected


@pytest.mark.parametrize(
    "change,expected",
    [
        ({"e": "shows no ST depression"}, None),
        ({"h": "not highly suspicious"}, None),
        ({"r": "No known CAD."}, None),
        ({"r": "No known CAD. One risk factor."}, 4),
    ],
)
def test_heart_does_not_score_a_negated_item(change, expected):
    assert heart_score_from_chart(HEART.format(**{**HEART_BASE, **change})) == expected


def test_has_bled_reads_no_history_of_uncontrolled_hypertension_as_absent():
    chart = (
        "Age 72. No history of uncontrolled hypertension. No abnormal renal function. No abnormal liver function. "
        "No history of stroke. No history of major bleed. No labile INR. Takes aspirin. No alcohol use."
    )
    assert has_bled_from_chart(chart) == 2


def test_qsofa_reads_no_history_of_confusion_as_absent():
    assert qsofa_from_chart("Respiratory rate 24. No history of confusion. Blood pressure 96/60.") == 2


# PAR-03 / PAR-07: an age or sex stated for a relative is never the patient's.
_PATIENT_FACTS = " Patient male. Hypertension. Diabetes. No heart failure. No vascular disease. No stroke."


@pytest.mark.parametrize(
    "opening",
    ["Mother, age 72, female.", "Mother, age 72, has AF.", "Mother, age 72.", "An 80 year old mother.", "An 80 year old mother lives nearby."],
)
def test_a_relatives_age_with_no_patient_age_gives_no_score(opening):
    assert cha2ds2_vasc_from_chart(opening + _PATIENT_FACTS) is None


@pytest.mark.parametrize("opening", ["A 72 year old mother of three.", "Lives with mother, age 72, sex female."])
def test_a_patient_age_next_to_a_relative_is_still_the_patients(opening):
    chart = opening + " Sex: female. No heart failure. Hypertension. Diabetes. No prior stroke. No vascular disease."
    assert cha2ds2_vasc_from_chart(chart) == 4
