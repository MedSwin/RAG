"""Ordinary chart wording that must raise a medication alert, or must not reach the patient."""

import pytest

from app.medswin.orchestrator import run_medication_check
from app.safety.drug_rules import chart_allergies, find_drugs
from app.safety.risk_scores import cha2ds2_vasc_from_chart, curb65_from_chart, has_bled_from_chart


def _alerted(chart: str, answer: str, query: str = "Which antibiotic?") -> bool:
    return bool(run_medication_check(query, answer, [chart]).alerts)


@pytest.mark.parametrize(
    "chart",
    [
        "No known drug allergies except penicillin.",
        "Allergies: none except penicillin",
        "NKDA except penicillin",
        "NKDA apart from penicillin.",
        "Anaphylaxis to penicillin.",
        "Patient reports anaphylaxis to penicillin.",
        "Allergies: PCN",
        "PCN allergy.",
    ],
)
def test_a_penicillin_allergy_in_any_wording_alerts_on_amoxicillin(chart):
    assert _alerted(chart, "Give amoxicillin 500 mg.")


def test_an_anaphylaxis_drug_is_not_a_current_medicine():
    assert find_drugs("Anaphylaxis to penicillin.") == []


def test_adrenaline_advice_after_anaphylaxis_is_still_read():
    assert find_drugs("Anaphylaxis: give amoxicillin never.") == ["amoxicillin"]


@pytest.mark.parametrize(
    "chart",
    ["No known drug allergies.", "Allergies: none", "No anaphylaxis to penicillin.", "NKDA"],
)
def test_no_allergy_stays_no_allergy(chart):
    assert chart_allergies(chart) == []


@pytest.mark.parametrize(
    "chart,answer",
    [
        ("Medications: Nardil 15 mg bd.", "Start sumatriptan."),
        ("Medications: Zocor 40 mg", "Start clarithromycin."),
        ("Medications: Lipex 40 mg", "Start clarithromycin."),
        ("Allergies: penicillin", "Give Augmentin."),
        ("Allergies: penicillin", "Give Tazocin."),
        ("Allergies: penicillin", "Give Staphylex."),
        ("Allergies: Augmentin", "Give amoxicillin."),
        ("Allergies: Keflex", "Give cephalexin."),
        ("Allergies: Bactrim", "Give co-trimoxazole."),
    ],
)
def test_a_brand_name_is_checked_like_its_generic(chart, answer):
    assert _alerted(chart, answer)


@pytest.mark.parametrize(
    "brand,generic",
    [("Coumadin", "warfarin"), ("Marevan", "warfarin"), ("Eliquis", "apixaban"), ("Parnate", "tranylcypromine"), ("Marplan", "isocarboxazid")],
)
def test_brand_names_read_as_generics(brand, generic):
    assert find_drugs(f"Takes {brand} daily.") == [generic]


def test_not_allergic_and_taking_the_drug_keeps_it_current():
    assert find_drugs("Not allergic, taking penicillin.") == ["penicillin"]


def test_the_drug_switched_to_is_still_proposed():
    assert find_drugs("Switch from warfarin to apixaban.", proposing=True) == ["apixaban"]


def test_never_stop_keeps_the_drug():
    assert find_drugs("Never stop warfarin abruptly.") == ["warfarin"]


@pytest.mark.parametrize(
    "question",
    ["How should penicillin allergy be assessed?", "What counts as penicillin allergy?"],
)
def test_a_general_question_about_an_allergy_records_none(question):
    assert chart_allergies(question) == []


def test_choosing_a_drug_for_an_allergic_patient_still_records_it():
    assert chart_allergies("Which antibiotic is safe in penicillin allergy?") == ["penicillin"]


@pytest.mark.parametrize("who", ["Twin", "Flatmate", "Cousin", "Nephew"])
def test_another_persons_allergy_is_not_the_patients(who):
    assert chart_allergies(f"{who} has a penicillin allergy.") == []


CHADS = "{} No heart failure. Hypertension. {} No prior stroke. No vascular disease."


@pytest.mark.parametrize("who", ["Twin", "Flatmate"])
def test_another_persons_diabetes_is_not_scored(who):
    assert cha2ds2_vasc_from_chart(CHADS.format("Age 72. Sex: female.", f"{who} has diabetes.")) is None


def test_a_relatives_age_is_not_the_patients():
    assert cha2ds2_vasc_from_chart("Mother aged 80. " + CHADS.format("Age 72. Sex: female.", "Diabetes.")) == 4
    assert curb65_from_chart("Mother aged 80. Age 50. No confusion. Urea 5 mmol/L. Respiratory rate 18. BP 120/80.") == 0
    assert cha2ds2_vasc_from_chart("Her 80-year-old mother visits. " + CHADS.format("Age 72. Sex: female.", "Diabetes.")) == 4


def test_two_different_patient_ages_give_no_score():
    assert cha2ds2_vasc_from_chart("Age 60. " + CHADS.format("Age 72. Sex: female.", "Diabetes.")) is None


def test_a_relatives_sex_is_not_the_patients():
    assert cha2ds2_vasc_from_chart(CHADS.format("Age 72. Wife is female.", "No diabetes.")) is None


def test_diabetes_insipidus_is_not_diabetes_mellitus():
    assert cha2ds2_vasc_from_chart(CHADS.format("Age 72. Sex: female.", "Diabetes insipidus. No diabetes mellitus.")) != 4


@pytest.mark.parametrize(
    "chart,answer",
    [
        ("Not allergic to penicillin, taking phenelzine.", "Start sumatriptan."),
        ("Not allergic to latex, taking Nardil.", "Start sumatriptan."),
        ("Not allergic to aspirin, taking Zocor.", "Start clarithromycin."),
        ("Not allergic to penicillin, on Zocor.", "Start clarithromycin."),
        ("Allergic to latex, taking phenelzine.", "Start sumatriptan."),
        ("Allergies: nil, taking phenelzine.", "Start sumatriptan."),
        ("Allergies: penicillin", "Anaphylaxis to penicillin, start amoxicillin."),
        ("Allergies: penicillin", "Penicillin allergy, so start amoxicillin."),
        ("Penicillin causes anaphylaxis.", "Give amoxicillin."),
        ("Allergies: nil. Penicillin causes anaphylaxis.", "Give amoxicillin."),
        ("Her allergies include penicillin.", "Give amoxicillin."),
        ("Allergies: cotrimoxazole", "Give co-trimoxazole."),
    ],
)
def test_regressions_that_must_alert(chart, answer):
    assert _alerted(chart, answer)


@pytest.mark.parametrize(
    "chart",
    [
        "Mother NKDA except penicillin.",
        "Twin NKDA except penicillin.",
        "Flatmate: no known drug allergies except penicillin.",
        "Family history: NKDA except penicillin.",
        "NKDA except penicillin, later ruled out.",
        "Anaphylaxis to penicillin ruled out.",
    ],
)
def test_someone_elses_or_ruled_out_allergy_is_not_recorded(chart):
    assert chart_allergies(chart) == []


@pytest.mark.parametrize(
    "text",
    ["NKDA except penicillin.", "Penicillin causes anaphylaxis.", "Do not give amoxicillin.",
     "Penicillin allergy, do not give amoxicillin.", "Allergic to penicillin so not on amoxicillin."],
)
def test_allergens_and_refused_drugs_stay_unlisted(text):
    assert find_drugs(text) == []


def test_switching_from_reads_like_switch_from():
    assert find_drugs("Switching from warfarin to apixaban.", proposing=True) == ["apixaban"]


def test_a_relative_age_without_a_patient_age_is_not_scored():
    chart = (
        "The 80 year old mother lives nearby. Sex: female. No heart failure. Hypertension. "
        "Diabetes. No prior stroke. No vascular disease."
    )
    assert cha2ds2_vasc_from_chart(chart) is None


@pytest.mark.parametrize("opening", ["A 72 year old mother of three.", "The 80 year old mother lives nearby. Patient is a 72 year old female."])
def test_a_patient_who_is_a_mother_keeps_her_age(opening):
    chart = opening + " Sex: female. No heart failure. Hypertension. Diabetes. No prior stroke. No vascular disease."
    assert cha2ds2_vasc_from_chart(chart) == 4


def test_an_aspirin_allergy_is_not_aspirin_use():
    base = (
        "Age 70. Hypertension. BP 170/90. No chronic kidney disease. No cirrhosis. No prior stroke. No bleeding history. "
        "No labile INR. No alcohol use. "
    )
    assert has_bled_from_chart(base + "No aspirin.") == 2
    assert has_bled_from_chart(base + "Aspirin allergy.") is None


@pytest.mark.parametrize(
    "chart,answer",
    [
        ("Anaphylaxis to latex, phenelzine.", "Start sumatriptan."),
        ("Hypersensitivity to latex, phenelzine 15 mg bd.", "Start sumatriptan."),
        ("NKDA except latex, taking phenelzine.", "Start sumatriptan."),
        ("NKDA except bees, on phenelzine.", "Start sumatriptan."),
        ("Mother NKDA except latex, taking phenelzine.", "Start sumatriptan."),
        ("Allergies: none except latex, taking phenelzine.", "Start sumatriptan."),
        ("No penicillin allergy, taking phenelzine.", "Start sumatriptan."),
        ("NKDA except penicillin, taking Zocor.", "Start clarithromycin."),
        ("Anaphylaxis to penicillin and cephalexin.", "Give cephalexin."),
    ],
)
def test_a_drug_listed_after_an_allergen_is_still_current(chart, answer):
    assert _alerted(chart, answer)


@pytest.mark.parametrize(
    "chart",
    ["Anaphylaxis to aspirin, taking Zocor.", "NKDA except aspirin, taking Zocor."],
)
def test_a_current_drug_is_not_recorded_as_an_allergen(chart):
    assert chart_allergies(chart) == ["aspirin"]
    assert not _alerted(chart, "Continue Zocor.")


_SCORE_FACTS = " No heart failure. Hypertension. No diabetes. No prior stroke. No vascular disease."


@pytest.mark.parametrize(
    "opening,score",
    [
        ("Patient, a mother of two, age 34, female.", 2),
        ("Single mother, age 28, female.", 2),
        ("New mother, 28F.", 2),
        ("Mother of a newborn, female, age 28.", 2),
        ("She is a mother of two, age 34, female.", 2),
        ("Lives with mother, age 72, sex female.", 3),
        ("Husband died, age 80, female.", 4),
        ("Age 72. Sex: female. 80-year-old mother.", 3),
        ("Age 50. 80 year old mother lives nearby. Sex: female.", 2),
        ("Age 72. Sex: female. Her mother is 80 years old.", 3),
        ("Age 72. Sex: female. Mother aged 95.", 3),
    ],
)
def test_the_patients_own_age_survives_a_mention_of_a_relative(opening, score):
    assert cha2ds2_vasc_from_chart(opening + _SCORE_FACTS) == score


@pytest.mark.parametrize(
    "chart,answer",
    [
        ("Anaphylaxis to penicillin, cephalexin.", "Give cephalexin."),
        ("Hypersensitivity to penicillin, cephalexin.", "Give cephalexin."),
        ("NKDA except penicillin, sulfa.", "Give Bactrim."),
        ("NKDA except penicillin, aspirin.", "Give ibuprofen."),
    ],
)
def test_every_allergen_in_a_comma_list_is_recorded(chart, answer):
    assert _alerted(chart, answer)


def test_an_allergy_ruled_out_inside_the_list_is_not_recorded():
    assert chart_allergies("Allergies: penicillin, later ruled out.") == []


@pytest.mark.parametrize("opening", ["Patient is the mother, age 72, female.", "The mother, age 72, female."])
def test_the_patient_called_the_mother_keeps_her_age(opening):
    assert cha2ds2_vasc_from_chart(opening + _SCORE_FACTS) == 3


@pytest.mark.parametrize("opening", ["Mother, aged 80.", "History from mother aged 80.", "Brought in by mother aged 80."])
def test_a_mother_aged_is_a_relative(opening):
    assert cha2ds2_vasc_from_chart(opening + " Sex: female." + _SCORE_FACTS) is None


@pytest.mark.parametrize(
    "chart,answer",
    [
        ("Anaphylaxis to both IV and oral penicillin.", "Start Tazocin 4.5 g IV."),
        ("Allergic reaction to penicillin.", "Start Amoxil 500 mg."),
        ("Had anaphylaxis after penicillin.", "Start Amoxil."),
        ("Reaction to Augmentin: anaphylaxis.", "Start Amoxil."),
        ("Intolerant of statins (myalgia).", "Start Lipex 20 mg."),
        ("Allergies: latex, medications include Lipex and Somac.", "Start Klacid."),
        ("On Nardil 15 mg.", "Start Endep 10 mg."),
        ("Doesn't smoke, takes Nardil.", "Start Zoloft."),
    ],
)
def test_common_australian_wording_alerts(chart, answer):
    assert _alerted(chart, answer)


@pytest.mark.parametrize(
    "chart,answer",
    [
        ("Doesn't take Lipex.", "Start Klacid."),
        ("Does not currently take Nardil.", "Give Imigran."),
        ("Patient denies taking Lipex.", "Start Klacid."),
        ("Allergic to penicillin, continue Keflex.", "Continue Keflex."),
        ("Allergic to aspirin, taking Zocor.", "Continue Zocor."),
        ("Allergic to aspirin, on Lipex 40 mg.", "Continue Lipex."),
    ],
)
def test_common_australian_wording_raises_no_false_alert(chart, answer):
    assert not _alerted(chart, answer)


@pytest.mark.parametrize(
    "opening", ["History from mother, age 80.", "NOK mother, age 80.", "Patient's mother, age 80.", "Hx: mother, aged 80."]
)
def test_a_relatives_age_after_a_comma_is_not_scored(opening):
    assert cha2ds2_vasc_from_chart(opening + " Sex: female." + _SCORE_FACTS) is None
