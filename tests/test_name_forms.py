"""Name forms that reached a hosted model on 31 December 2026. Every person here is invented."""

import pytest

from app.safety.deidentify import collect_identifiers, deidentify_patient_text


@pytest.mark.parametrize("text, leaked", [
    ("KAUR, Harpreet S. reviewed by cardiology.", ["KAUR", "Harpreet"]),
    ("KAUR, Harpreet S. DOB 02/11/1961", ["KAUR", "Harpreet"]),
    ("Liang, J. 58M seen in ED.", ["Liang"]),
    ("MENSAH, Kofi post-op day 2.", ["MENSAH", "Kofi"]),
    ("Mensah, Kofi 67 y/o", ["Mensah", "Kofi"]),
    ("Plan reviewed.\n- MENSAH, Kofi 67 y/o", ["MENSAH", "Kofi"]),
    ("Aunty Marlene Mundine was seen today.", ["Marlene", "Mundine"]),
    ("Auntie June attended with her daughter.", ["June"]),
    ("Fatima bint Khalid attended.", ["Fatima", "Khalid"]),
    ("Tran Thi Mai, 67F", ["Tran", "Thi", "Mai"]),
    ("Nguyen Thi Hong needs review.", ["Nguyen", "Hong"]),
    ("Nguyễn Thị Hồng needs review.", ["Nguyễn", "Hồng"]),
    ("Chen Wei-Lin presents with AF.", ["Chen", "Wei", "Lin"]),
    ("d.o.b. 1.2.45 on the form", ["1.2.45"]),
])
def test_the_identifier_is_removed(text, leaked):
    out = deidentify_patient_text(text)
    assert not [word for word in leaked if word in out], out


def test_an_accented_chart_name_typed_without_accents_is_removed():
    known = collect_identifiers("Patient: Nguyễn Thị Hồng. eGFR 40.")
    assert "Hong" not in deidentify_patient_text("Can Hong take warfarin?", known)


def test_a_listed_header_name_is_removed_from_a_later_question():
    known = collect_identifiers("KAUR, Harpreet S. DOB 02/11/1961")
    assert "KAUR" not in deidentify_patient_text("Can KAUR take warfarin?", known)


@pytest.mark.parametrize("text", [
    "Dyspnoea, Fatigue for 3 years.",
    "Aspirin, Clopidogrel reviewed by cardiology.",
    "Plan, Continue apixaban.",
    "Hypertension, Diabetes 58M.",
    "Warfarin, INR 3.4 reviewed.",
    "Bloods taken, Results reviewed.",
    "Seen today, Family present.",
    "Oedema, Ascites post-op.",
])
def test_clinical_lists_are_kept(text):
    assert deidentify_patient_text(text) == text


def test_a_hyphenated_cell_line_is_not_taken_as_the_rest_of_a_name():
    assert "PaCa-2" in deidentify_patient_text("Cell lines: MIA-PaCa-2 and U-937.")


@pytest.mark.parametrize("text", ["Fatima Al-Zahra takes warfarin.", "Ahmed El-Sayed, 70, takes warfarin.", "Sophie D'Angelo takes warfarin."])
def test_a_prefixed_surname_after_a_listed_given_name_goes_too(text):
    hidden = deidentify_patient_text(text)
    assert not any(part in hidden for part in ("Zahra", "Sayed", "Angelo"))
    assert "warfarin" in hidden


def test_a_medicine_that_looks_prefixed_is_kept():
    assert "Al-hydroxide" in deidentify_patient_text("Give Thomas Al-hydroxide 500 mg.")
