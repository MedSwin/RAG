"""A surname that starts with a particle, or sits on the line after its title, must not reach a hosted model.

On 31 December 2026 "Mr de la Cruz", "Mrs van der Berg", "Mr al-Rashid", "Mr bin Ahmad" and "Ms du Plessis"
were all sent unchanged, and "can mr de la cruz" kept "cruz".
"""

import pytest

from app.safety.deidentify import deidentify_patient_text, speak_of_the_patient


@pytest.mark.parametrize("text, surname", [
    ("Mr de la Cruz eGFR is 40. Dose?", "Cruz"),
    ("can mr de la cruz take apixaban?", "cruz"),
    ("Can Mrs van der Berg take apixaban?", "Berg"),
    ("Mr al-Rashid takes warfarin.", "Rashid"),
    ("Mr bin Ahmad takes warfarin.", "Ahmad"),
    ("Ms du Plessis takes warfarin.", "Plessis"),
    ("Dr de Souza reviewed the chart.", "Souza"),
    ("Is Mr de la Cruz's dose right?", "Cruz"),
    ("Mr d'Angelo takes warfarin.", "Angelo"),
    ("Seen today with Mr\nWexford for warfarin review.", "Wexford"),
])
def test_the_surname_is_removed(text, surname):
    assert surname not in deidentify_patient_text(text)


@pytest.mark.parametrize("text", [
    "Discussed with the Dr\nPlan: continue apixaban.",
    "Severe MR\nDe novo atrial fibrillation.",
    "Is there a role for de-escalation of antiplatelet therapy?",
])
def test_clinical_lines_are_kept(text):
    assert deidentify_patient_text(text) == text


@pytest.mark.parametrize("question", [
    "Is Dr Murphy's sign positive on this scan?",
    "Does Mr Child-Pugh score change the apixaban dose?",
    "Dr Horner syndrome: does it matter?",
])
def test_a_named_sign_or_score_keeps_its_name_in_the_search(question):
    assert speak_of_the_patient(question) == question
