"""Deterministic medication rules. No model is called."""

from datetime import date

import pytest

from app.safety.drug_rules import (
    RULES,
    chart_allergies,
    check_allergies,
    check_interactions,
    check_medications,
    fhir_allergies,
    fhir_medications,
    find_drugs,
)


def test_the_rule_table_holds_the_sourced_onc_pairs():
    tiers = [rule.tier for rule in RULES]
    assert tiers.count("contraindicated") == 14  # ONC 2012 has 15; QT pair 8 needs CredibleMeds.
    assert tiers.count("interruptive") == 16
    assert tiers.count("passive") == 33
    assert len({rule.rule_id for rule in RULES}) == len(RULES)


def test_simvastatin_with_clarithromycin_is_contraindicated():
    alerts = check_interactions(["simvastatin"], ["clarithromycin"])
    assert [alert.rule_id for alert in alerts] == ["onc12-11"]
    assert alerts[0].indicator == "critical"


def test_the_highest_tier_wins_for_one_pair():
    # Diltiazem with simvastatin matches ONC 2012 pair 11 and 2013 keep-interruptive 7.
    alerts = check_interactions(["simvastatin", "diltiazem"])
    assert len(alerts) == 1
    assert alerts[0].tier == "contraindicated"


def test_atorvastatin_with_clarithromycin_is_not_the_2012_rule():
    # The 2012 panel removed atorvastatin from pair 11.
    assert check_interactions(["atorvastatin"], ["clarithromycin"]) == []


def test_two_chart_drugs_do_not_alert_when_only_a_new_drug_is_checked():
    alerts = check_interactions(["sertraline", "ibuprofen"], ["paracetamol"])
    assert alerts == []
    assert [a.rule_id for a in check_interactions(["sertraline", "ibuprofen"])] == ["onc13k-04"]


def test_aliases_fold_onto_one_name():
    alerts = check_interactions(["meperidine"], ["phenelzine"])
    assert alerts and alerts[0].drugs == ("pethidine", "phenelzine")
    assert check_interactions(["rifampin"], ["ritonavir"])[0].rule_id == "onc12-10"


def test_a_negated_or_stopped_drug_is_not_current():
    assert find_drugs("Warfarin was stopped. Started apixaban.") == ["apixaban"]
    assert find_drugs("Tranylcypromine was ceased in January 2025 and has not been restarted.") == []
    assert find_drugs("Warfarin (stopped). Taking apixaban.") == ["apixaban"]
    assert find_drugs("Warfarin 5 mg daily, not stopped. Apixaban held.") == ["warfarin"]
    assert find_drugs("Stopped warfarin 3 months ago; now on apixaban.") == ["apixaban"]
    assert find_drugs("Avoid simvastatin with clarithromycin.") == []
    assert find_drugs("Allergic to penicillin. Taking metoprolol.") == ["metoprolol"]


def test_a_lab_value_is_not_a_potassium_order():
    assert find_drugs("Serum potassium 5.8 mmol/L on lisinopril.") == ["lisinopril"]
    assert check_interactions(find_drugs("Serum potassium 5.8 mmol/L on lisinopril.")) == []


def test_a_word_inside_another_word_is_not_a_drug():
    assert find_drugs("ironically the zincite sample") == []


def test_a_same_class_allergy_is_critical():
    alerts = check_allergies(["Penicillin (anaphylaxis)"], ["amoxicillin"])
    assert alerts and alerts[0].indicator == "critical"
    assert alerts[0].drugs == ("penicillin", "amoxicillin")


def test_a_cross_class_allergy_is_not_asserted():
    assert check_allergies(["penicillin"], ["cefazolin"]) == []


def test_chart_allergy_lines():
    assert chart_allergies("Allergies: penicillin (rash); sulfa.") == ["penicillin (rash)"]
    assert chart_allergies("Allergies: NKDA") == []


def _bundle(*resources):
    return {"resourceType": "Bundle", "entry": [{"resource": item} for item in resources]}


def test_fhir_orders_and_allergies():
    meds = _bundle(
        {"resourceType": "MedicationRequest", "status": "active", "medicationCodeableConcept": {"text": "Simvastatin 40 MG Oral Tablet"}},
        {"resourceType": "MedicationRequest", "status": "stopped", "medicationCodeableConcept": {"text": "Warfarin 5 MG"}},
        {"resourceType": "MedicationRequest", "status": "active", "medicationCodeableConcept": {"coding": [{"display": "potassium chloride 600 MG"}]}},
    )
    allergies = _bundle(
        {"resourceType": "AllergyIntolerance", "clinicalStatus": {"coding": [{"code": "active"}]}, "code": {"text": "Penicillin"}},
        {"resourceType": "AllergyIntolerance", "clinicalStatus": {"coding": [{"code": "resolved"}]}, "code": {"text": "Codeine"}},
    )
    assert fhir_medications(meds) == ["simvastatin", "potassium chloride"]
    assert fhir_allergies(allergies) == ["Penicillin"]


def test_check_medications_combines_both_checks():
    result = check_medications(["simvastatin"], ["clarithromycin", "amoxicillin"], ["penicillin"])
    assert result.highest() == "contraindicated"
    kinds = sorted(alert.kind for alert in result.alerts)
    assert kinds == ["allergy", "interaction"]


def test_cards_come_most_severe_first_with_minor_pairs_last():
    """Hazard H16: a critical card is never below a warning or the shared info card."""
    from app.safety.cards import cards_from_check
    from app.safety.drug_rules import check_medications

    check = check_medications(["lisinopril", "sertraline", "simvastatin"], ["aspirin", "ibuprofen", "clarithromycin"], [])
    assert [card["indicator"] for card in cards_from_check(check)] == ["critical", "warning", "warning", "info"]


def test_a_drug_stopped_within_thirty_days_is_still_current_because_its_interactions_outlast_the_dose():
    today = date(2026, 12, 13)
    for text in ("Phenelzine was stopped 10 days ago.", "Stopped phenelzine last week.", "Phenelzine ceased in December 2026.",
                 "Phenelzine (stopped yesterday).", "Fluoxetine was discontinued 3 weeks ago."):
        assert find_drugs(text, today=today), text
    for text in ("Phenelzine was stopped 6 weeks ago.", "Phenelzine was ceased in January 2025.", "Stopped phenelzine in October 2026.",
                 "Phenelzine was stopped.", "Avoid phenelzine, stopped 2 days ago is not stated here but avoid applies"):
        assert not find_drugs(text, today=today), text
    # An allergy or a refusal is never "current", however recent.
    assert not find_drugs("Allergic to phenelzine, reaction last week.", today=today)
    assert check_interactions(find_drugs("Phenelzine was stopped 10 days ago.", today=today), ["sertraline"])


# --- Parsing defects PAR-01, 04, 14, 15, 16, 17, 18 (audit parsing.md) ----------------------------


def _alerts(current, proposed, allergies):
    return check_medications(current, proposed, allergies).alerts


def test_a_recorded_allergen_that_names_a_drug_alerts_on_that_same_drug_whatever_its_class():
    # PAR-14 (and the allergen half of PAR-06): the drug is outside the nine allergy class tables.
    for chart, drug in (
        ("Allergy: phenelzine.", "phenelzine"),
        ("Allergy: warfarin.", "warfarin"),
        ("Allergies: carbamazepine.", "carbamazepine"),
        ("Allergy: lamotrigine.", "lamotrigine"),
        ("Allergy: sertraline.", "sertraline"),
        ("Anaphylaxis to latex, phenelzine.", "phenelzine"),
    ):
        alerts = _alerts([], [drug], chart_allergies(chart))
        assert alerts and alerts[0].indicator == "critical", chart
        assert alerts[0].drugs == (drug, drug), chart


def test_a_same_drug_allergy_is_not_raised_by_a_denial_or_a_none_entry():
    assert not _alerts([], ["warfarin"], chart_allergies("Not allergic to warfarin."))
    assert not _alerts([], ["penicillin"], chart_allergies("Allergies: none except sulfa"))
    assert not _alerts([], ["warfarin"], chart_allergies("No known drug allergies."))
    assert not _alerts([], ["sertraline"], chart_allergies("Penicillin allergy."))


def test_an_allergen_that_is_tolerated_does_not_alert():
    # PAR-16: the allergen phrase stops at "but"; cefazolin is tolerated, not allergic.
    allergies = chart_allergies("Allergic to penicillin but tolerated cefazolin.")
    assert allergies == ["penicillin"]
    assert not _alerts([], ["cefazolin"], allergies)
    # The penicillin allergy itself still alerts on amoxicillin.
    assert _alerts([], ["amoxicillin"], allergies)
    assert not _alerts([], ["cefazolin"], chart_allergies("Allergic to penicillin, tolerated cefazolin."))


def test_a_drug_named_after_but_in_a_negated_clause_is_current():
    # PAR-17: the negation scope ends at "but".
    assert find_drugs("She is not on warfarin but takes aspirin.") == ["aspirin"]
    assert find_drugs("Not on warfarin, however takes aspirin.") == ["aspirin"]
    assert find_drugs("Stopped warfarin although still takes aspirin.") == ["aspirin"]
    assert check_interactions(find_drugs("She is not on warfarin but takes aspirin."), ["sertraline"])[0].rule_id == "onc13k-06"
    # Negation that continues into a proposal stays a negation.
    assert find_drugs("Avoid simvastatin but start atorvastatin.") == []
    assert find_drugs("Not on warfarin; takes aspirin.") == ["aspirin"]
    assert find_drugs("Do not stop warfarin.") == ["warfarin"]


def test_only_the_first_item_of_a_denied_allergy_list_is_left_out():
    # PAR-01, decided 2027-01-01: after "not allergic to", only what stands before the first comma is
    # covered. A later name may be a medicine the patient takes, so it is read as current and can alert.
    assert find_drugs("Not allergic to penicillin, phenelzine.") == ["phenelzine"]
    assert find_drugs("No known allergies to sulfa or penicillin, warfarin, aspirin.") == ["warfarin", "aspirin"]
    assert find_drugs("No reaction to latex, phenelzine.") == ["phenelzine"]
    assert check_interactions(find_drugs("Not allergic to penicillin, phenelzine."), ["fluoxetine"])
    # The first item, and an "and"/"or" list before any comma, stay out of the current medicines.
    assert find_drugs("Not allergic to penicillin.") == []
    assert find_drugs("Not allergic to penicillin or amoxicillin.") == []
    # A negation after the comma still applies to what follows it.
    assert find_drugs("Not allergic to penicillin, stopped phenelzine.") == []
    assert find_drugs("Not allergic to penicillin, not taking phenelzine.") == []
    # A recorded list is read the same way since 1 January 2027 (tests/test_owner_choices_jan.py).
    assert find_drugs("Allergic to penicillin, amoxicillin.") == ["amoxicillin"]
    assert chart_allergies("Not allergic to penicillin, phenelzine.") == []


@pytest.mark.parametrize(
    "chart, proposed",
    [
        ("Penicillin: anaphylaxis.", "amoxicillin"),
        ("Severe reaction to sulfa drugs.", "sulfamethoxazole"),
        ("Severe reaction to penicillin and cephalexin.", "amoxicillin"),
        ("Angioedema from lisinopril.", "ramipril"),
        ("Previously had angioedema with ramipril.", "ramipril"),
        ("Adverse reaction: penicillin (rash).", "amoxicillin"),
        ("Hives after cephalexin.", "cefalexin"),
        ("Rash with amoxicillin in 2015.", "amoxicillin"),
    ],
)
def test_a_reaction_phrasing_records_the_allergy_and_alerts_on_the_drug(chart, proposed):
    # PAR-15: "X: anaphylaxis", "severe reaction to X", "angioedema from X", "hives after X" and the like.
    # The drug stays in the current list as it did before (no current drug is dropped by this change).
    assert _alerts([], [proposed], chart_allergies(chart)), chart


def test_the_reaction_guards_keep_the_existing_negative_behaviour():
    # "Anaphylaxis: give amoxicillin never." still reads amoxicillin as a current drug, and records no allergy.
    assert find_drugs("Anaphylaxis: give amoxicillin never.") == ["amoxicillin"]
    assert chart_allergies("Anaphylaxis: give amoxicillin never.") == []
    # A word before "rash" that is not a drug or class is not recorded as an allergen.
    assert chart_allergies("Plan: rash care for the dermatology clinic.") == []
    assert chart_allergies("Hives: none.") == []
    # A rash with a current drug in the same clause: the drug is current, and no allergy is recorded.
    assert find_drugs("Rash with fever, takes aspirin.") == ["aspirin"]
    assert chart_allergies("Rash with fever, takes aspirin.") == []
    # A relative's reaction stays out of the patient's allergies.
    assert chart_allergies("Her father reacted to penicillin with a rash.") == []


@pytest.mark.parametrize(
    "text, drug",
    [
        ("Takes ASA 100 mg daily.", "aspirin"),
        ("Takes Ultram daily.", "tramadol"),
        ("Mobic 15 mg daily.", "meloxicam"),
        ("Celebrex 200 mg daily.", "celecoxib"),
        ("Norvasc 5 mg daily.", "amlodipine"),
        ("Tritace 5 mg daily.", "ramipril"),
        ("Zestril 10 mg daily.", "lisinopril"),
        ("Aldactone 25 mg daily.", "spironolactone"),
        ("Cipro 500 mg bd.", "ciprofloxacin"),
    ],
)
def test_a_brand_or_abbreviation_is_read_as_its_generic(text, drug):
    # PAR-04: brands and ASA whose generic is in the rule table.
    assert find_drugs(text) == [drug], text


@pytest.mark.parametrize(
    "current, proposed, rule_id",
    [
        ("Takes Ultram daily.", "sertraline", "onc13k-03"),
        ("Takes Zestril daily.", "potassium chloride", "onc13k-05"),
        ("Takes Cipro 500 mg.", "calcium carbonate", "onc13k-01"),
        ("Celebrex daily.", "sertraline", "onc13k-04"),
        ("ASA 100 mg daily.", "sertraline", "onc13k-06"),
    ],
)
def test_a_brand_in_the_chart_raises_the_same_interaction_as_its_generic(current, proposed, rule_id):
    alerts = _alerts(find_drugs(current), [proposed], [])
    assert rule_id in [alert.rule_id for alert in alerts], current


def test_asa_is_not_read_from_anaesthetic_grading_or_an_ordinary_word():
    # PAR-04: "ASA class II" is the anaesthetic grade, and "Asa" is a name.
    assert find_drugs("Patient is ASA class II for anaesthesia.") == []
    assert find_drugs("ASA II, for day surgery.") == []
    assert find_drugs("ASA 3 patient, awaiting surgery.") == []
    assert find_drugs("Asa Smith attends clinic.") == []
    assert find_drugs("Asa has no current medicines.") == []


def test_lasix_lanoxin_and_brilinta_are_not_added_because_their_generics_are_not_in_the_rule_table():
    assert find_drugs("Lasix 40 mg daily.") == []
    assert find_drugs("Lanoxin 0.25 mg daily.") == []
    assert find_drugs("Brilinta 90 mg bd.") == []


@pytest.mark.parametrize(
    "text",
    [
        "Patient's brother takes sertraline.",
        "Her brother takes sertraline.",
        "Mother takes warfarin.",
        "Father has a history of warfarin use.",
        "Family history: aspirin-induced bronchospasm in sister.",
        "Her father reacted to penicillin with a rash.",
    ],
)
def test_a_relatives_medicine_or_reaction_is_not_the_patients(text):
    # PAR-18: a relative's medicine is not a current medicine of the patient.
    assert find_drugs(text) == [], text


def test_a_patients_own_medicine_near_a_relative_is_still_current():
    assert find_drugs("Patient lives with her partner and takes warfarin.") == ["warfarin"]
    assert find_drugs("Her son takes warfarin, she takes aspirin.") == ["aspirin"]
    assert find_drugs("Family history of MI, on warfarin.") == ["warfarin"]
    assert find_drugs("Mother, age 72, has AF. Takes warfarin.") == ["warfarin"]


def test_an_asa_allergy_alerts_on_aspirin_but_an_asa_grade_is_not_an_allergy_drug():
    # PAR-04: "ASA" as an allergen is aspirin; "ASA class II" (grading) names no drug.
    for chart in ("ASA allergy.", "Allergic to ASA.", "Allergy: ASA."):
        assert [alert.drugs for alert in _alerts([], ["aspirin"], chart_allergies(chart))] == [("aspirin", "aspirin")], chart
    assert not _alerts([], ["aspirin"], chart_allergies("Patient is ASA class II for anaesthesia."))
