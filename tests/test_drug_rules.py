"""Deterministic medication rules. No model is called."""

from datetime import date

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
