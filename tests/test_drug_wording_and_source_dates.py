"""Allergy and replacement wording must not raise false alerts, and public source dates stay readable."""

import pytest

from app.medswin.orchestrator import run_medication_check
from app.safety.drug_rules import chart_allergies, find_drugs
from app.services.medswin.governance import redact_stored_trace


@pytest.mark.parametrize("text", ["a penicillin allergy", "penicillin-allergic patient", "Amoxicillin allergy.", "amoxicillin intolerance"])
def test_a_drug_named_as_an_allergy_is_not_a_drug_being_taken(text):
    assert find_drugs(text) == []


@pytest.mark.parametrize(
    "text",
    ["Which antibiotic with a penicillin allergy?", "Penicillin-allergic patient.", "Allergic to penicillin.", "Allergies: penicillin", "Allergy penicillin"],
)
def test_an_allergy_is_recorded_in_either_word_order(text):
    assert any("penicillin" in phrase.lower() for phrase in chart_allergies(text))


@pytest.mark.parametrize("text", ["No penicillin allergy.", "Denies penicillin allergy.", "Her allergy means amoxicillin should not be used."])
def test_a_denied_or_unnamed_allergy_is_not_recorded(text):
    assert [d for phrase in chart_allergies(text) for d in find_drugs(phrase, skip_negated=False)] == []


@pytest.mark.parametrize("phrase", ["in place of", "as an alternative to", "as a substitute for"])
def test_a_drug_being_replaced_is_not_proposed(phrase):
    check = run_medication_check("What treats this?", f"Use doxycycline {phrase} amoxicillin.", ["Allergies: penicillin"])
    assert check.alerts == []


def test_a_current_drug_is_still_checked_when_an_alternative_is_asked_for():
    check = run_medication_check("Is there an alternative to simvastatin with clarithromycin?", "Continue clarithromycin.", [])
    assert any(set(alert.drugs) == {"clarithromycin", "simvastatin"} for alert in check.alerts)


def test_an_allergy_stated_in_the_question_is_checked_against_the_answer():
    check = run_medication_check("Antibiotic with a penicillin allergy?", "Give amoxicillin.", [])
    assert [alert.kind for alert in check.alerts] == ["allergy"]


def test_a_guideline_date_stays_and_a_chart_date_is_redacted():
    out = redact_stored_trace(
        {
            "citations": [
                {"source_type": "cpg", "effective_date": "2024-03-01"},
                {"source_type": "emr", "effective_date": "2024-03-01"},
            ],
            "passages": [{"source_type": "cpg", "text": "Seen 2024-03-01.", "metadata": {"effective_date": "2024-03-01"}}],
            "effective_date": "2024-03-01",
        }
    )
    assert out["citations"][0]["effective_date"] == "2024-03-01"
    assert out["citations"][1]["effective_date"] == "[REDACTED_DATE]"
    assert out["passages"][0]["metadata"]["effective_date"] == "2024-03-01"
    assert "2024-03-01" not in out["passages"][0]["text"]
    assert out["effective_date"] == "[REDACTED_DATE]"
