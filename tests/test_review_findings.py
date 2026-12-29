"""Defects reproduced by the 29 December review. All patient text here is synthetic."""

import pytest

from app.medswin.orchestrator import run_medication_check
from app.safety import patient_text
from app.safety.risk_scores import (
    cha2ds2_vasc_from_chart,
    curb65_from_chart,
    has_bled_from_chart,
    heart_score_from_chart,
    qsofa_from_chart,
    wells_pe_from_chart,
)
from app.services.medswin.governance import redact_stored_trace

WELLS = "Clinical signs of DVT. PE is the most likely diagnosis. Heart rate 112. {imm} {prev} {hem} {mal}"
W = dict(imm="No immobilization or surgery in the previous 4 weeks.", prev="No previous PE or DVT.", hem="No hemoptysis.", mal="No malignancy.")


def wells(**change):
    return wells_pe_from_chart(WELLS.format(**{**W, **change}))


@pytest.mark.parametrize(
    "change",
    [
        {"prev": "Family history of PE."},
        {"prev": "Family history of DVT."},
        {"prev": "Previous DVT in her mother."},
        {"mal": "Mother has cancer."},
        {"hem": "Hemoptysis?"},
        {"mal": "Cancer screening up to date."},
        {"mal": "History of cancer in 1998, cured."},
        {"imm": "Recent surgery 6 months ago."},
    ],
)
def test_wells_gives_no_score_for_an_item_that_is_not_the_patients(change):
    assert wells(**change) is None


def test_a_family_history_beside_an_explicit_negative_does_not_change_the_score():
    assert wells(prev="No previous PE or DVT. Family history of PE.") == 7.5


def test_family_history_does_not_raise_other_scores():
    cha = "Age 72. Sex: female. No heart failure. Hypertension. Diabetes. Family history of {x}. No vascular disease."
    assert cha2ds2_vasc_from_chart(cha.format(x="stroke")) is None
    assert cha2ds2_vasc_from_chart(cha.format(x="TIA")) is None
    bled = (
        "Age 72. No uncontrolled hypertension. No abnormal renal function. No abnormal liver function. "
        "Family history of stroke. No history of major bleed. No labile INR. Takes aspirin. No alcohol use."
    )
    assert has_bled_from_chart(bled) is None
    heart = "History highly suspicious. ECG normal. Age 52. Family history of atherosclerotic disease. Troponin normal."
    assert heart_score_from_chart(heart) is None


def test_a_trailing_question_mark_means_uncertain():
    heart = "History {h} ECG normal. Age 52. One risk factor. Troponin normal{t}"
    assert heart_score_from_chart(heart.format(h="highly suspicious.", t="?")) is None
    assert heart_score_from_chart(heart.format(h="slightly suspicious?", t=".")) is None
    assert qsofa_from_chart("Respiratory rate 24. Confusion? Blood pressure 96/60.") is None
    assert curb65_from_chart("Age 72. Confusion? Urea 8 mmol/L. Respiratory rate 32. Blood pressure 85/50.") is None


def test_facts_inside_a_wh_question_still_count():
    question = (
        "What is the CHA2DS2-VASc score for a 72-year-old female with hypertension and diabetes, "
        "no heart failure, no prior stroke and no vascular disease?"
    )
    assert cha2ds2_vasc_from_chart(question) == 4


def alerts(chart, query="What should be given?", answer="Give amoxicillin."):
    return [alert.kind for alert in run_medication_check(query, answer, [chart]).alerts]


@pytest.mark.parametrize(
    "chart",
    [
        "Ruled out penicillin allergy.",
        "Penicillin allergy ruled out.",
        "Family history of penicillin allergy.",
        "Mother has a penicillin allergy.",
    ],
)
def test_a_ruled_out_or_relatives_allergy_does_not_alert(chart):
    assert alerts(chart) == []


def test_asking_whether_there_is_an_allergy_does_not_record_one():
    assert alerts("NKDA.", query="Does the patient have a penicillin allergy?") == []


@pytest.mark.parametrize("chart", ["Allergic penicillin", "Penicillin allergy?", "Allergies: penicillin"])
def test_a_recorded_or_suspected_allergy_still_alerts(chart):
    assert alerts(chart) == ["allergy"]


def test_a_drug_being_replaced_with_another_is_not_proposed():
    assert alerts("Allergies: penicillin", answer="Replace amoxicillin with doxycycline.") == []


@pytest.mark.parametrize("value", ["01/02/1990", "1990-02-01T08:30:00"])
def test_a_chart_date_field_is_redacted_in_any_format(value):
    out = redact_stored_trace({"passages": [{"source_type": "EMR", "metadata": {"effective_date": value}}]})
    assert out["passages"][0]["metadata"]["effective_date"] == "[REDACTED_DATE]"


CHART_NOTE = "Name: Margaret Okonkwo. Admitted 12 March 2019. On warfarin."
GUIDE = "Guideline of 12 March 2019 from St Vincent's Hospital."


def test_hosted_chart_embeddings_carry_no_identifiers(monkeypatch):
    monkeypatch.setattr(patient_text.settings, "CLOUD_MODE", True)
    chart, guide = patient_text.document_texts_for_embedding(
        [{"source_type": "EMR", "text": CHART_NOTE}, {"source_type": "CPG", "text": GUIDE}]
    )
    assert "Okonkwo" not in chart and "12 March 2019" not in chart and "warfarin" in chart
    assert guide == GUIDE


def test_published_text_keeps_its_date_and_site_on_the_way_to_the_reranker():
    token = patient_text._names.set(())
    try:
        assert patient_text.patient_text_for_model(patient_text.PublicText(GUIDE)) == GUIDE
        assert "12 March 2019" not in patient_text.patient_text_for_model(GUIDE)
    finally:
        patient_text._names.reset(token)


@pytest.mark.asyncio
async def test_the_chart_agent_prompt_does_not_carry_the_patient_id(monkeypatch):
    from app.agents import emr

    seen = {}

    async def fake(client, role, system, user, *args, **kwargs):
        seen["user"] = user

    monkeypatch.setattr(emr, "call_claim_agent", fake)
    await emr.EMRAgent(object()).explore("What now?", [], patient_id="MRN-889900")
    assert "MRN-889900" not in seen["user"]


@pytest.mark.parametrize("chart", ["Penicillin allergy, pneumonia ruled out.", "Allergies: penicillin, PE ruled out.", "Penicillin allergy, DVT excluded."])
def test_ruling_something_else_out_keeps_the_allergy(chart):
    assert alerts(chart) == ["allergy"]


@pytest.mark.parametrize("query", ["Is there a penicillin allergy?", "Any penicillin allergy?"])
def test_other_ways_of_asking_about_an_allergy_do_not_record_one(query):
    assert alerts("NKDA.", query=query) == []


def test_asking_for_a_drug_that_suits_an_allergy_still_alerts():
    assert alerts("", query="Is there an antibiotic safe with a penicillin allergy?") == ["allergy"]


def test_a_question_about_an_item_is_not_a_statement_of_it():
    assert wells(hem="What about hemoptysis?") is None


@pytest.mark.parametrize("mal", ["Active cancer on chemotherapy. History of cancer in 1998.", "Malignancy on chemotherapy. Pneumonia cured."])
def test_current_cancer_still_scores_beside_an_older_or_unrelated_note(mal):
    assert wells(mal=mal) == 8.5


def test_recent_surgery_still_scores_beside_an_older_operation():
    assert wells(imm="Surgery in the previous 4 weeks. Knee surgery 2 years ago.") == 9.0


CHA_DM = "Age 72. Sex: female. No heart failure. Hypertension. {dm} No prior stroke. No vascular disease."


@pytest.mark.parametrize("dm", ["Patient lives with sister and has diabetes.", "Daughter reports she has diabetes."])
def test_naming_a_relative_does_not_hide_the_patients_own_fact(dm):
    assert cha2ds2_vasc_from_chart(CHA_DM.format(dm=dm)) == 4


@pytest.mark.parametrize("dm", ["Parent has diabetes.", "Son has diabetes.", "Daughter has diabetes.", "Mother has type 2 diabetes.", "Family history: hypertension, diabetes."])
def test_a_relatives_condition_is_not_scored(dm):
    assert cha2ds2_vasc_from_chart(CHA_DM.format(dm=dm)) is None


@pytest.mark.parametrize(
    "dm",
    ["Mum has diabetes.", "Dad had diabetes.", "Mother has poorly controlled type 2 diabetes.", "Her mother, aged 80, has diabetes."],
)
def test_ordinary_wording_about_a_parent_gives_no_score(dm):
    assert cha2ds2_vasc_from_chart(CHA_DM.format(dm=dm)) is None


@pytest.mark.parametrize("family", ["Mother had a stroke.", "Mum had a stroke."])
def test_a_parents_stroke_neither_adds_points_nor_hides_an_explicit_negative(family):
    chart = "Age 72. Sex: female. No heart failure. Hypertension. Diabetes. {s} No vascular disease."
    assert cha2ds2_vasc_from_chart(chart.format(s=family)) is None
    assert cha2ds2_vasc_from_chart(chart.format(s=f"No prior stroke. {family}")) == 4


@pytest.mark.parametrize(
    "mal",
    [
        "Lung cancer diagnosed 2019, currently on chemotherapy.",
        "History of breast cancer, currently on chemotherapy.",
        "Colon cancer in remission, now recurrent.",
    ],
)
def test_cancer_under_treatment_scores_despite_its_diagnosis_date(mal):
    assert wells(mal=mal) == 8.5


@pytest.mark.parametrize("mal", ["History of cancer, not currently on chemotherapy.", "Breast cancer, now in remission."])
def test_cancer_not_under_treatment_gives_no_score(mal):
    assert wells(mal=mal) is None


@pytest.mark.parametrize("chart", ["Mum has a penicillin allergy.", "Penicillin allergy, now ruled out.", "Penicillin allergy (ruled out)."])
def test_a_parents_or_ruled_out_allergy_in_ordinary_wording_does_not_alert(chart):
    assert alerts(chart) == []


@pytest.mark.parametrize("query", ["Could this be a penicillin allergy?", "Is this patient allergic to penicillin?"])
def test_a_yes_no_question_about_allergy_records_nothing(query):
    assert alerts("NKDA.", query=query) == []


def test_a_question_about_a_patient_with_an_allergy_still_records_it():
    assert alerts("", query="Can I give amoxicillin to a patient with a penicillin allergy?") == ["allergy"]


@pytest.mark.parametrize(
    "dm", ["Maternal diabetes.", "Paternal type 2 diabetes.", "Wife has diabetes.", "Husband has diabetes.", "Partner has diabetes.", "Spouse has diabetes."]
)
def test_a_family_members_diabetes_in_any_wording_is_not_scored(dm):
    assert cha2ds2_vasc_from_chart(CHA_DM.format(dm=dm)) is None


def test_maternal_disease_is_not_scored_by_heart_or_wells():
    assert heart_score_from_chart("History highly suspicious. ECG normal. Age 52. Maternal known CAD. Troponin normal.") is None
    assert wells(mal="Maternal breast cancer.") is None


@pytest.mark.parametrize("chart", ["Maternal penicillin allergy.", "Paternal penicillin allergy.", "Wife has a penicillin allergy."])
def test_a_family_members_allergy_in_any_wording_does_not_alert(chart):
    assert alerts(chart) == []


@pytest.mark.parametrize("dm", ["Mother has hypertension and has diabetes.", "Lives with wife who has diabetes."])
def test_a_relatives_second_condition_is_not_the_patients(dm):
    assert cha2ds2_vasc_from_chart(CHA_DM.format(dm=dm)) is None


def test_the_search_endpoint_reranks_published_text_as_published():
    import inspect

    from app.api.v1.endpoints import retrieval

    assert "PublicText(candidate.text)" in inspect.getsource(retrieval)
