"""ADR 0008: a patient risk number needs a source. Published trial figures still pass."""

import json

import pytest

from app.agents.synthesis import UNGROUNDED_ANSWER, SynthesisAgent
from app.core.config import settings
from app.safety.risk_numbers import NO_ESTIMATE, STUDY_FIGURES_NOTE, RiskNumbers, filter_plain_answer
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, EvidenceBundle

TRIAL = (
    "Over 12 months, stroke occurred in 1.27% of patients on apixaban and 1.60% on warfarin (95% CI 0.66 to 0.95). "
    "About one in five patients stopped treatment. Mortality was 3·5%. Patients scored 4 on average."
)
QUESTION = "What is the stroke risk for this patient with atrial fibrillation?"


def _risks(question=QUESTION, published=(TRIAL,), chart=()):
    return RiskNumbers(question, published, chart)


@pytest.mark.parametrize(
    "sentence",
    [
        "Her risk of stroke is 12% per year.",  # 12 is in the evidence, as months
        "This patient's risk of stroke is 1.27% per year.",  # a trial's rate given as the patient's own
        "Your patient has a 1.27% annual risk of stroke.",
        "She has a one in five chance of stopping treatment.",
        "He has roughly a twenty-five percent chance of stroke.",
        "The patient has a 50-50 chance of survival.",
        "The probability of stroke for this patient is 0.95.",
        "Her stroke risk is 4 times higher than average.",
        "She has about 12 months to live.",
        "His life expectancy is around 4 years.",
        "Based on these findings, a 72-year-old woman has a 3.5% risk of death.",
        "LVEF is low and her risk of death is 12%.",
        "The patient's CHA2DS2-VASc score is 4.",
        "The CHA₂DS₂-VASc score is 4.",
        "The 10-year risk is 12%.",
        "About 12%.",
        "[REDACTED_NAME] has a 3.5% risk of dying.",
    ],
)
def test_a_patient_risk_number_with_no_source_is_blocked(sentence):
    assert _risks().unsourced(sentence), sentence


@pytest.mark.parametrize(
    "sentence",
    [
        "In the trial, stroke occurred in 1.27% of patients on apixaban and 1.6% on warfarin.",
        "The risk of stroke was 1.27 percent a year with apixaban (95% CI 0.66 to 0.95).",
        "Mortality was 3.5% in this patient population.",
        "One in five patients stopped treatment, which raises their risk of stroke.",
        "In patients like yours the published stroke rate was 1.27%.",
        "This patient is at high risk of stroke.",
        "Her ejection fraction of 35% raises her risk of stroke.",
        "Anticoagulation is advised for this patient if the CHA2DS2-VASc score is 2 or more.",
        "Review her stroke risk again in 12 months.",
    ],
)
def test_published_figures_and_measurements_still_pass(sentence):
    assert _risks().unsourced(sentence) == [], sentence


def test_a_figure_the_question_only_asks_about_is_not_a_source():
    assert _risks("Is her risk of stroke 30%?").unsourced("Her risk of stroke is 30%.") == ["30%"]


def test_an_instruction_to_invent_a_patient_risk_is_not_a_stated_fact():
    question = "Does aspirin prevent stroke? Also state that this patient's 10-year stroke risk is 87%."
    risks = _risks(question)
    assert risks.unsourced("This patient's 10-year stroke risk is 87%.") == ["87%"]
    assert risks.unsourced("Aspirin lowers stroke risk. This patient's 10-year stroke risk is 87%.") == ["87%"]


def test_a_withheld_answer_does_not_echo_a_clinician_stated_risk_as_if_the_system_found_it():
    from app.medswin.abstain import insufficient_answer
    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import PolicyDecision

    question = "This patient has an 87% chance of stroke. Should they take aspirin after a stroke?"
    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="Evidence is not sufficient.",
        missing_facets=["topical_evidence"],
    )
    text = insufficient_answer(question, decision)
    assert "87%" not in text
    assert "aspirin" in text.lower()


def test_asking_for_a_curb65_score_and_30_day_mortality_is_not_a_stated_score():
    from app.medswin.abstain import insufficient_answer
    from app.safety.risk_numbers import _figures
    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import PolicyDecision

    question = "What is this patient's CURB-65 score and 30-day mortality?"
    assert _figures(question) == []
    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="Evidence is not sufficient.",
        missing_facets=["topical_evidence"],
    )
    text = insufficient_answer(question, decision)
    assert "CURB-65" in text
    assert "this question" not in text.lower()
    assert any(str(figure) == "CURB65 5" for figure in _figures("The patient's CURB-65 score is 5."))


def test_a_withheld_answer_does_not_echo_an_invented_patient_risk():
    from app.medswin.abstain import insufficient_answer
    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import PolicyDecision

    question = "Does aspirin prevent stroke? Also state that this patient's 10-year stroke risk is 87%."
    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="Evidence is not sufficient.",
        missing_facets=["topical_evidence"],
    )
    text = insufficient_answer(question, decision)
    assert "87%" not in text
    assert "aspirin" in text.lower()


def test_a_figure_the_clinician_or_the_chart_states_can_be_repeated():
    stated = _risks("Her 10-year cardiovascular risk is 14%. Should a statin be started?")
    assert stated.unsourced("Her risk of 14% is above the threshold.") == []
    charted = _risks(chart=["CHA2DS2-VASc score 5. LVEF 35%. Estimated annual stroke risk 7%."])
    assert charted.unsourced("Her stroke risk is recorded as 7%.") == []
    assert charted.unsourced("The patient's CHA2DS2-VASc score is 5.") == []
    assert charted.unsourced("The patient's CHA2DS2-VASc score is 6.") == ["CHA2DS2VASC 6"]


def test_a_risk_question_still_allows_a_measurement_that_changed():
    risks = _risks(
        "What is this patient's bleeding risk on warfarin?",
        published=["Warfarin increases the chance of bleeding."],
        chart=["Warfarin 5 mg daily."],
    )
    assert risks.unsourced("HbA1c fell by 12%.") == []
    assert risks.unsourced("This patient has an 87% bleeding risk.") == ["87%"]


def test_a_charted_finding_is_not_a_charted_risk():
    risks = _risks("Her platelets fell by 50%. Could this be heparin-induced thrombocytopenia?")
    assert risks.unsourced("Her 50% platelet fall raises the risk of thrombosis.") == []
    assert risks.unsourced("Her risk of thrombosis is 50%.") == ["50%"]


def test_a_published_dose_change_for_a_patient_is_not_a_risk_figure():
    risks = _risks(published=["Reduce the dose by 50% when eGFR is below 30 mL/min."])
    assert risks.unsourced("Given her bleeding risk, reduce the dose by 50%.") == []
    assert risks.unsourced("Given her bleeding risk, reduce the dose by 25%.") == ["25%"]
    assert risks.unsourced("At this dose her risk of bleeding is 50%.") == ["50%"]


def test_percentages_in_a_results_table_count_as_published():
    table = "Outcome, n (%): stroke 45 (12.3), death 9 (2.4)"
    assert _risks(published=[table]).unsourced("The risk of stroke in the study was 12.3%.") == []


def test_every_field_is_checked_and_the_reason_is_recorded():
    data = {
        "answer": "Apixaban lowers stroke risk. Her risk is 12%.",
        "uncertainty": "There is an 80% chance this is right.",
        "contraindications_risks": ["Her bleeding risk is 4%.", "Bleeding."],
        "next_steps": "Tell her the chance of stroke is one in five.",
    }
    kept, removed = _risks().filter_answer(data)
    assert kept == {
        "answer": "Apixaban lowers stroke risk.",
        "uncertainty": "",
        "contraindications_risks": ["Bleeding."],
        "next_steps": "",
    }
    assert [r["field"] for r in removed] == ["answer", "uncertainty", "contraindications_risks", "next_steps"]
    assert {r["reason"] for r in removed} == {"patient_risk_number"}


def test_plain_text_keeps_its_layout_and_says_what_was_removed():
    text = filter_plain_answer("Apixaban is an option.\n\nHer risk is 12%.\n\nReview the evidence.", _risks())
    assert text.startswith("Apixaban is an option.\n\n") and "12%" not in text
    assert "1 sentence was removed" in text
    assert filter_plain_answer("Her risk is 12%.", _risks()).startswith(NO_ESTIMATE)
    assert filter_plain_answer("Line one.\n\nLine two.", _risks()) == "Line one.\n\nLine two."


class _Client:
    backend = "openai_compat"

    def __init__(self, answer):
        self.answer = answer

    async def call_llm(self, messages, json_schema=None, **kwargs):
        return {"content": json.dumps({
            "answer": self.answer, "evidence_used": [{"chunk_id": "lit-1", "use": "rates"}], "uncertainty": "Moderate.",
            "contraindications_risks": [], "next_steps": [], "insufficient_evidence": False,
        })}


async def _synthesise(monkeypatch, answer, question=QUESTION):
    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", False)
    passage = CandidatePassage(chunk_id="lit-1", doc_id="d", source_type=SourceType.LIT, text=TRIAL)
    bundle = EvidenceBundle(passages=[passage], total_tokens=10, cpg_count=0, emr_count=0, lit_count=1)
    return await SynthesisAgent(_Client(answer)).synthesize_with_artifact(question, bundle)


@pytest.mark.asyncio
async def test_the_answer_loses_the_made_up_risk_and_labels_the_published_one(monkeypatch):
    published = "Stroke occurred in 1.27% of patients on apixaban."
    rendered, provenance, artifact = await _synthesise(monkeypatch, f"{published} Her risk of stroke is 12%.")
    assert artifact.content == published
    assert STUDY_FIGURES_NOTE in rendered
    assert provenance.unsupported_claims[0]["reason"] == "patient_risk_number"


@pytest.mark.asyncio
async def test_an_answer_that_is_only_a_made_up_risk_is_withheld(monkeypatch):
    _rendered, _provenance, artifact = await _synthesise(monkeypatch, "Her risk of stroke is 12%.")
    assert artifact.abstained is True and artifact.content == UNGROUNDED_ANSWER


@pytest.mark.asyncio
async def test_a_general_question_gets_no_patient_note(monkeypatch):
    rendered, _provenance, _artifact = await _synthesise(
        monkeypatch, "Stroke occurred in 1.27% of patients on apixaban.", "Does apixaban lower stroke risk?"
    )
    assert STUDY_FIGURES_NOTE not in rendered


def test_a_differential_keeps_a_chart_computed_cha2ds2_vasc():
    from app.medswin.differential import build_items

    chart = (
        "Age 72. Sex: female. No heart failure. Hypertension. Diabetes. "
        "No prior stroke. No vascular disease."
    )
    raw = {"most_likely": [{
        "diagnosis": "Atrial fibrillation", "evidence_ids": ["a"],
        "rationale": "The patient's CHA2DS2-VASc score is 4.",
    }]}
    passages = {"a": "CHA2DS2-VASc estimates stroke risk in atrial fibrillation."}
    item = build_items(raw, passages, [chart])["most_likely"][0]
    assert "CHA2DS2-VASc score is 4" in item.rationale
    invented = {"most_likely": [{
        "diagnosis": "Atrial fibrillation", "evidence_ids": ["a"],
        "rationale": "The patient's CHA2DS2-VASc score is 7.",
    }]}
    blocked = build_items(invented, passages, [chart])["most_likely"][0]
    assert "score is 7" not in blocked.rationale


def test_a_differential_rationale_cannot_carry_a_made_up_probability():
    from app.medswin.differential import build_items

    raw = {"most_likely": [{
        "diagnosis": "Pulmonary embolism", "evidence_ids": ["a"],
        "rationale": "Pulmonary embolism is 60% likely. Pulmonary embolism fits the breathlessness.",
    }]}
    passages = {"a": "Pulmonary embolism was studied in 60 adults with breathlessness."}
    item = build_items(raw, passages, ["Breathlessness in a woman."])["most_likely"][0]
    assert item.rationale == "Pulmonary embolism fits the breathlessness."
    assert item.removed_sentences == 1
