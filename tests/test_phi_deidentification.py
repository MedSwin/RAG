"""De-identification of patient text that is bound for a hosted model. Synthetic data only.

Phone numbers are from ACMA's range reserved for fiction, emails use example.com, and every person,
address and record number is invented.
"""

import itertools

from app.safety.deidentify import collect_identifiers, deidentify_patient_text, redact_phi_text

GIVEN = ["Margaret", "Thanh", "Aroha", "Declan", "Priya", "Mehmet", "Siobhan", "Kwame", "Ines", "Rangi", "Yuki", "Bronwyn"]
FAMILY = ["Okonkwo-Hale", "Nguyen-Price", "Castellano", "Fitzwilliam", "Rautenbach", "Abernethy", "Takahashi", "Oyelaran"]
STREETS = ["Wattle Grove", "Banksia Crescent", "Ironbark Road", "Jacaranda Lane", "Coolabah Street", "Waratah Parade"]
TOWNS = [("Ballarat", "VIC", "3350"), ("Toowoomba", "QLD", "4350"), ("Dubbo", "NSW", "2830"), ("Launceston", "TAS", "7250")]
HOSPITALS = ["Riverside Base Hospital", "St Brendan's Private Hospital", "Mount Ellery Health Service"]

CHART = """Name: Margaret Okonkwo-Hale    DOB: 04/07/1959    MRN: 4821973
Medicare number: 2953 48213 7    Phone: 0491 570 156
Address: 27 Wattle Grove, Ballarat VIC 3350    Email: patient412@example.com
Next of kin: Declan Fitzwilliam    GP: Dr Siobhan Abernethy
Admitted to Riverside Base Hospital on 12 March 2026.
67-year-old female. Problems: osteoarthritis of both knees; essential hypertension.
Current medicines:
- warfarin 5 mg daily (INR 2.0 - 3.0)
- metformin 500 mg twice daily"""
SECRETS = [
    "Margaret", "Okonkwo", "Hale", "04/07/1959", "4821973", "2953", "48213", "0491", "Wattle", "Ballarat", "3350",
    "patient412", "Declan", "Fitzwilliam", "Siobhan", "Abernethy", "Riverside", "12 March",
]


def _gone(text, *secrets, known=()):
    out = deidentify_patient_text(text, known)
    for secret in secrets:
        assert secret.lower() not in out.lower(), f"{secret!r} still in {out!r}"
    return out


def _kept(*texts):
    for text in texts:
        assert deidentify_patient_text(text) == text, (text, deidentify_patient_text(text))


# Identifiers that must go


def test_a_labelled_chart_loses_every_identifier_and_keeps_the_clinical_content():
    out = _gone(CHART, *SECRETS)
    for clinical in (
        "67-year-old female", "osteoarthritis of both knees", "essential hypertension",
        "warfarin 5 mg daily (INR 2.0 - 3.0)", "metformin 500 mg twice daily",
    ):
        assert clinical in out, clinical


def test_the_same_chart_flattened_to_one_line_loses_every_identifier():
    # The orchestrator joins chart rows with single spaces, so line ends cannot be relied on.
    out = _gone(" ".join(CHART.split()), *SECRETS)
    assert "67-year-old female" in out
    assert "warfarin 5 mg daily (INR 2.0 - 3.0)" in out


def test_every_synthetic_person_of_the_decider_probe_is_removed():
    people = list(itertools.product(GIVEN, FAMILY))
    for index, (given, family) in enumerate(people):
        kin_given, kin_family = people[(index * 7 + 5) % len(people)]
        gp_given, gp_family = people[(index * 11 + 3) % len(people)]
        town, state, postcode = TOWNS[index % len(TOWNS)]
        street, hospital = STREETS[index % len(STREETS)], HOSPITALS[index % len(HOSPITALS)]
        chart = (
            f"Name: {given} {family}    DOB: 11/02/1961    MRN: 5550{index:03d}\n"
            f"Medicare number: 3141 59265 3    Phone: 0491 570 157\n"
            f"Address: {index + 2} {street}, {town} {state} {postcode}    Email: patient{100 + index}@example.com\n"
            f"Next of kin: {kin_given} {kin_family}    GP: Dr {gp_given} {gp_family}\n"
            f"Admitted to {hospital} on 9 October 2026.\n"
            "65-year-old male. Problems: hypothyroidism."
        )
        secrets = [given, family, kin_given, kin_family, gp_given, gp_family, street, town, postcode, hospital, "9 October"]
        for layout in (chart, " ".join(chart.split())):
            out = _gone(layout, *secrets)
            assert "65-year-old male. Problems: hypothyroidism." in out


def test_patient_names_on_labelled_lines():
    _gone("Patient name: Thanh Nguyen-Price", "Thanh", "Nguyen", "Price")
    _gone("Patient: Aroha Castellano, 71F", "Aroha", "Castellano")
    _gone("Surname: OYELARAN  Given names: Kwame Mehmet", "Oyelaran", "Kwame", "Mehmet")
    _gone("NAME: RAUTENBACH, Ines", "Rautenbach", "Ines")
    _gone("Name - Liam O'Shaughnessy", "Liam", "Shaughnessy")
    _gone("Name: Pieter van der Merwe", "Pieter", "Merwe")
    _gone("name: yuki takahashi", "yuki", "takahashi")
    _gone("Name: Zoë Müller-Đặng", "Zoë", "Müller", "Đặng")


def test_next_of_kin_and_clinician_names():
    _gone("Next of kin: Priya Castellano (daughter)", "Priya", "Castellano")
    _gone("NOK: Rangi Abernethy 0491 570 158", "Rangi", "Abernethy", "0491")
    _gone("Emergency contact: Ines Rautenbach", "Ines", "Rautenbach")
    _gone("GP: Bronwyn Takahashi", "Bronwyn", "Takahashi")
    _gone("Referring doctor: Prof. Mehmet Oyelaran", "Mehmet", "Oyelaran")
    _gone("Reviewed by A/Prof Siobhan Fitzwilliam and Dr K. Rautenbach today", "Siobhan", "Fitzwilliam", "Rautenbach")


def test_names_in_free_text_prose():
    _gone("Margaret Castellano is a 67-year-old woman with atrial fibrillation.", "Margaret", "Castellano")
    _gone("Thanh Rautenbach, 54M, presents with chest pain.", "Thanh", "Rautenbach")
    _gone("I am seeing Aroha Takahashi with new breathlessness.", "Aroha", "Takahashi")
    _gone("Lives with her husband Declan and daughter Priya.", "Declan", "Priya")
    _gone("Mrs Oyelaran was started on apixaban.", "Oyelaran")
    _gone("Discussed with Kwame Abernethy, cardiologist.", "Kwame", "Abernethy")
    _gone("Patient name Ines Oyelaran, lives alone", "Ines", "Oyelaran")
    _gone("Daughter (Aroha) fills the dosette. Son: Rangi 0491 570 313", "Aroha", "Rangi")
    _gone("Seen by Nurse Yuki Castellano and physio Mehmet Takahashi", "Yuki", "Castellano", "Mehmet", "Takahashi")
    _gone("Pt Kwame Oyelaran reviewed. Kwame reports dizziness.", "Kwame", "Oyelaran")
    _gone("Seen by J Rautenbach", "Rautenbach")
    _gone("Attending: P. Castellano MD", "Castellano")


def test_a_name_from_a_labelled_line_is_removed_where_it_is_reused():
    out = _gone(f"{CHART}\nMargaret says Declan gives her the tablets. Okonkwo-Hale family aware.", "Margaret", "Declan", "Okonkwo")
    assert "gives her the tablets" in out


def test_a_chart_name_is_removed_from_the_question():
    known = collect_identifiers(CHART)
    assert "margaret" in {word.lower() for word in known}
    out = _gone("Can Margaret take ibuprofen with warfarin?", "Margaret", known=known)
    assert out == "Can [REDACTED_NAME] take ibuprofen with warfarin?"
    _gone("can margaret okonkwo-hale's warfarin be stopped?", "margaret", "okonkwo", "hale", known=known)
    _gone("Has Dr Abernethy or Mr Hale been told?", "Abernethy", "Hale", known=known)


def test_street_addresses_suburbs_and_postcodes():
    _gone("Address: Unit 4/18 Banksia Cres, Toowoomba QLD 4350", "Banksia", "Toowoomba", "4350", "4/18")
    _gone("Lives at 9 Ironbark Rd, Dubbo NSW 2830 with a carer", "Ironbark", "Dubbo", "2830")
    _gone("Home visit to 112A Coolabah Street Launceston.", "112A", "Coolabah")
    _gone("Mail to PO Box 731, Dubbo NSW 2830", "731", "Dubbo", "2830")
    _gone("She lives in Mount Gravatt and mobilises with a frame.", "Gravatt")
    _gone("Suburb: Toowoomba  Postcode: 4350", "Toowoomba", "4350")
    out = _gone("Moved from Ballarat, Victoria 3350 last year on perindopril 5 mg", "Ballarat", "3350")
    assert "perindopril 5 mg" in out


def test_hospitals_and_facilities():
    _gone("Transferred from St Brendan's Private Hospital yesterday", "Brendan")
    _gone("Seen at Royal Hospital for Women", "for Women")
    _gone("Hospital: Mount Ellery", "Ellery")
    _gone("Resident of Jacaranda Gardens Nursing Home", "Jacaranda")
    _gone("Scripts from Waratah Medical Centre", "Waratah")
    _gone("Presented to Riverside with syncope", "Riverside")
    _gone("Transferred from Riverside to Ellery for transplant assessment", "Riverside", "Ellery")
    _gone("CABG at St Brendan's 2014", "Brendan")


def test_admission_discharge_and_other_full_dates():
    for date in ("12 March 2026", "12th of March 2026", "March 12, 2026", "12/03/2026", "1/3/26", "2026-03-12", "12.03.2026", "12-Mar-2026", "12 Mar"):
        for lead in ("Admitted on", "Discharged", "Seen in clinic"):
            out = _gone(f"{lead} {date} and given ceftriaxone 1 g", date)
            assert "[REDACTED_DATE]" in out and "ceftriaxone 1 g" in out, out
    _gone("Admission date: March 2026", "March 2026")
    _gone("Admitted 12-15 March 2026", "12-15", "March")
    _gone("Date of birth: 3 May 1950", "3 May", "1950")
    _gone("Seen on Monday 14/12", "14/12")


def test_australian_record_numbers():
    _gone("Medicare: 2123 45670 1", "2123", "45670")
    _gone("Medicare card no. 2123456701/2", "2123456701")
    _gone("MRN 123 456", "123 456")
    _gone("UR number: 556677", "556677")
    _gone("IHI: 8003 6081 6669 0503", "8003", "6081", "6669", "0503")
    _gone("DVA file number NX123456A", "NX123456A")
    _gone("Hospital number: H4455667", "4455667")
    _gone("Dr Takahashi (Prov No. 2134567B)", "Takahashi", "2134567B")
    out = _gone("MRN: 4821973 67-year-old man", "4821973")
    assert "67-year-old man" in out


def test_phones_and_emails():
    for phone in ("0491 570 156", "(02) 5550 1234", "+61 491 570 156", "1300 975 707"):
        _gone(f"Call {phone} before the visit", phone)
    _gone("Phone: 98765432", "98765432")
    _gone("Write to m.okonkwo+gp@example.com", "okonkwo", "example.com")


def test_everything_the_shared_redactor_removes_is_also_removed():
    for text in (
        "Patient ID: ABC1234, DOB: 01/02/1970, call +1 555 123 4567 or test@example.com",
        "Review MRN: ABCD99 and Patient MRN: 123456.", "patient id: AB-1234", "URN 556677", "Call 555-234-5678",
    ):
        _gone(text, *[s for s in ("ABC1234", "01/02/1970", "555 123 4567", "test@", "ABCD99", "123456", "AB-1234", "556677", "555-234-5678") if s in text])


def test_a_second_pass_changes_nothing():
    for text in (CHART, " ".join(CHART.split())):
        once = deidentify_patient_text(text)
        assert deidentify_patient_text(once) == once


def test_empty_text_is_returned_as_it_is():
    assert deidentify_patient_text("") == ""
    assert deidentify_patient_text(None) is None
    assert collect_identifiers("", None) == ()


# Clinical meaning that must stay


def test_drug_names_and_doses_are_kept():
    _kept(
        "Warfarin 5 mg daily, Metformin 500 mg BD, Eliquis 2.5 mg",
        "Medication name: Warfarin 5 mg",
        "Name: Warfarin Dose: 5 mg nocte",
        "Name: Eliquis 5 mg twice daily",
        "GP: Review Warfarin dose in 2 weeks",
        "Give 1 000 000 units benzylpenicillin, then 1.2 g every 4 hours",
        "Titrate 5-10-20 mg over 3 weeks",
        "St John's Wort with Sertraline",
    )


def test_eponyms_and_scores_are_kept():
    _kept(
        "Parkinson disease, Crohn's disease, Hodgkin lymphoma and Graves disease",
        "Known Parkinson's and Crohn's",
        "Mother Graves disease, father Parkinson disease",
        "Wells score 4.5, Child-Pugh B, Glasgow Coma Scale 14",
        "Patient Health Questionnaire-9 score 12",
        "Hospital Anxiety and Depression Scale 9",
        "CHA2DS2-VASc 4, HAS-BLED 2, CURB-65 score 3",
        "Six Minute Walk Test 320 m; 6 Minute Walk Test 310 m",
        "Hashimoto thyroiditis, Cushing syndrome, Addison disease",
    )


def test_a_patient_who_shares_an_eponym_does_not_cost_the_diagnosis():
    known = collect_identifiers("Name: Harold Wells\nNext of kin: Joan Parkinson")
    out = _gone("Harold Wells has a Wells score of 6 and Parkinson's disease", "Harold", known=known)
    assert "Wells score of 6" in out and "Parkinson's disease" in out
    known = collect_identifiers("Name: Susan Long\nGP: Dr May Child")
    out = deidentify_patient_text("Is long-acting insulin safe? It may help. Child-Pugh A.", known)
    assert out == "Is long-acting insulin safe? It may help. Child-Pugh A."


def test_the_words_next_to_a_removed_name_are_kept():
    assert deidentify_patient_text("Mrs. Oyelaran's INR was 4.8") == "Mrs. [REDACTED_NAME]'s INR was 4.8"
    assert deidentify_patient_text("Mr Castellano COPD exacerbation") == "Mr [REDACTED_NAME] COPD exacerbation"
    for lead in ("Discharged to Riverside", "Lives in Toowoomba", "Seen by Yuki Castellano", "Address: 9 Ironbark Road, Dubbo"):
        out = deidentify_patient_text(f"{lead}. Warfarin restarted. Digoxin ceased.")
        assert out.endswith("]. Warfarin restarted. Digoxin ceased."), out


def test_an_unlabelled_given_name_is_removed_from_patient_text():
    out = deidentify_patient_text("Margaret needs a dose review.")
    assert "Margaret" not in out
    assert "dose review" in out
    kept = deidentify_patient_text("May cause bleeding. Aspirin is first-line.")
    assert kept == "May cause bleeding. Aspirin is first-line."


def test_a_question_asked_for_this_patient_is_kept():
    _kept(
        "For this patient: Have mutations in the ZEB2 gene been found in any human syndrome?",
        "For this patient: Is Abaloparatide effective for osteoporosis?",
        "This patient is about to start warfarin. Does the evidence identify an interaction?",
    )


def test_family_history_is_not_read_as_a_name():
    _kept(
        "Father Alzheimer disease; mother Lupus; sister SLE; son Duchenne muscular dystrophy",
        "Mother: Melanoma. Father: Gout. Brother (Schizophrenia)",
        "Partner Positive HIV status",
    )


def test_lab_values_ranges_and_intervals_are_kept():
    _kept(
        "Target INR 2.0 - 3.0 on warfarin",
        "95% CI 0.82-0.91 (p=0.001)",
        "Ref range 135 - 145 mmol/L",
        "Na 140 K 4.2 Cl 101 creatinine 98 eGFR 58 HbA1c 7.1%",
        "BP 128/76, HR 72, SpO2 97%, temp 36.8",
        "PMID 12516034",
        "Patient Sodium 128, Potassium 5.9",
        "Patient Haemoglobin 98, Platelets 210, Neutrophils 0.4, Troponin 40, Lactate 3.1",
        "PT 14 sec, APTT 60-85 sec",
    )


def test_year_spans_and_relative_timing_are_kept():
    _kept(
        "HbA1c fell in the 2019-2021 trial",
        "Stopped phenelzine 10 days ago, day 3 post-op, review in 6 weeks",
        "Antibiotics for 5/7 then review in 2/52",
        "Fluoxetine was ceased in January 2025",
        "Stroke in 2018",
        "The dose may 10 minutes later be repeated",
    )


def test_ordinary_clinical_prose_is_kept():
    _kept(
        "Patient: 67-year-old man with AF",
        "Patient is a 67-year-old woman with COPD",
        "She is a 70 year old female",
        "Admitted to ICU, then Cardiology, then General Medicine",
        "Discharged to residential aged care",
        "Lives in residential aged care",
        "Seen in Fracture Clinic; referred to Haematology",
        "Reviewed by Physiotherapy and Palliative Care",
        "Father: Ischaemic Heart Disease. Mother: Type 2 Diabetes",
        "Family history: Father: Stroke",
        "GP: Continue current treatment",
        "Include patient-applicability limits and patient-specific dosing",
        "Artemisinin ACT 2019 guideline",
        "Miss a dose? Dr review if INR above 4",
        "MR Angiography of the brain; MS Contin 30 mg",
        "Allergies: Penicillin (rash). Next of kin: not recorded",
        "Lives 10 minutes drive from the clinic",
        "Carer: daughter. Next of kin: wife. GP: unknown. Address: not provided",
        "Surgeon: Vascular. Consultant: Renal. Called Ambulance. Doctor Shopping risk",
        "Discharged to Rehab. PT Assessment done. Seen by CNC and OT",
    )


# The shared redactor also runs on literature, reranker inputs and embedded text: it must not get stricter


def test_the_shared_redactor_still_leaves_literature_alone():
    for text in (
        "Smith et al. at the Royal Melbourne Hospital enrolled patients from 12 March 2015",
        "Dr Wells described the score; 95% CI 0.82-0.91; INR 2.0 - 3.0; 2019-2021; 1 000 000 units",
    ):
        assert redact_phi_text(text) == text


def test_governance_exposes_the_same_functions():
    from app.services.medswin import governance

    assert governance.redact_phi_text is redact_phi_text
    assert governance.deidentify_patient_text is deidentify_patient_text
    assert governance.collect_identifiers is collect_identifiers
