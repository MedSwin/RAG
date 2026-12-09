"""The chat answer runs the fixed medication rules after synthesis."""

from app.medswin.cds import cards_from_chat
from app.medswin.orchestrator import medication_alert_lines, run_medication_check
from tests.test_cds_hooks import _response


def test_an_answer_that_adds_clarithromycin_to_simvastatin_raises_the_onc_rule():
    check = run_medication_check(
        "Treat community-acquired pneumonia.",
        "Clarithromycin 500 mg twice daily is an option [cpg-1].",
        ["Medications: simvastatin 40 mg nightly, metformin 1 g bd. Allergies: nil."],
    )
    assert check.current == ["simvastatin"]  # metformin has no rule, so the lexicon skips it
    assert check.proposed == ["clarithromycin"]
    assert [alert.rule_id for alert in check.alerts] == ["onc12-11"]
    lines = medication_alert_lines(check)
    assert lines == ["Medication rule alert: do not co-prescribe clarithromycin with simvastatin (onc12-11)."]


def test_a_chart_allergy_flags_a_same_class_recommendation():
    check = run_medication_check("Antibiotic for cellulitis?", "Flucloxacillin is first line [cpg-2].", ["Allergies: penicillin (anaphylaxis)."])
    assert check.alerts and check.alerts[0].kind == "allergy"
    assert "flucloxacillin is in the same class" in medication_alert_lines(check)[0]


def test_a_drug_the_answer_says_to_avoid_is_not_a_recommendation():
    check = run_medication_check("Patient on simvastatin needs a macrolide.", "Avoid clarithromycin; azithromycin is preferred [cpg-3].", [])
    assert "clarithromycin" not in check.proposed
    assert check.alerts == []


def test_the_question_supplies_current_drugs_without_a_chart():
    check = run_medication_check("Can I start sumatriptan in a patient taking phenelzine?", "Sumatriptan can be used [lit-1].", [])
    assert check.alerts and check.alerts[0].tier == "contraindicated"


def test_passive_alerts_do_not_lead_the_answer():
    check = run_medication_check("Hypertension on ramipril.", "Add hydrochlorothiazide [cpg-4].", [])
    assert [alert.tier for alert in check.alerts] == ["passive"]
    assert medication_alert_lines(check) == []


def test_the_patient_view_card_list_carries_the_rule_card():
    response = _response(accepted=True)
    response.medication_safety = run_medication_check(
        "q", "Clarithromycin is an option.", ["Medications: simvastatin 40 mg."]
    ).as_dict()
    cards = cards_from_chat(response, hook_instance="h1", patient_id="p1")
    assert [card["indicator"] for card in cards] == ["info", "critical"]
    assert cards[1]["extension"]["rule_id"] == "onc12-11"
    assert cards[1]["extension"]["hookInstance"] == "h1"
