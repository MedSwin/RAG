from app.services.medswin.governance import redact_phi_text


def test_clinical_words_that_start_with_patient_are_not_redacted():
    for text in ("Include patient-applicability limits", "patient-specific dosing", "a patient 2023 cohort"):
        assert redact_phi_text(text) == text


def test_identifiers_with_and_without_a_separator_are_redacted():
    for text in ("MRN: 12345678", "patient id: AB-1234", "Patient ID 4455667", "URN 556677", "IHI 8003608166690503", "Medicare number 2123456701"):
        assert "[REDACTED_PATIENT_ID]" in redact_phi_text(text), text
