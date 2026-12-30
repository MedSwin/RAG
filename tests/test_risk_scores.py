"""Validated risk scores are computed from chart facts, never invented by the model (ADR 0008)."""

import json

import pytest

from app.agents.synthesis import SynthesisAgent
from app.core.config import settings
from app.safety.risk_numbers import RiskNumbers
from app.safety.risk_scores import (
    cha2ds2_vasc,
    cha2ds2_vasc_from_chart,
    curb65,
    curb65_from_chart,
    has_bled,
    has_bled_from_chart,
)
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, EvidenceBundle

CHART = (
    "Age 72. Sex: female. No heart failure. Hypertension. Diabetes. "
    "No prior stroke. No vascular disease."
)
SCORE_QUESTION = "What is this patient's CHA2DS2-VASc score?"


def test_cha2ds2_vasc_scores_a_complete_chart():
    # 72-year-old woman with hypertension and diabetes: age 1 + female 1 + HTN 1 + DM 1 = 4
    assert (
        cha2ds2_vasc(
            age=72,
            sex="female",
            heart_failure=False,
            hypertension=True,
            diabetes=True,
            stroke=False,
            vascular=False,
        )
        == 4
    )


def test_cha2ds2_vasc_age_75_and_prior_stroke_score_two_each():
    assert (
        cha2ds2_vasc(
            age=80,
            sex="male",
            heart_failure=False,
            hypertension=False,
            diabetes=False,
            stroke=True,
            vascular=False,
        )
        == 4
    )


def test_cha2ds2_vasc_returns_none_when_a_required_fact_is_missing():
    assert (
        cha2ds2_vasc(
            age=72,
            sex="female",
            heart_failure=False,
            hypertension=True,
            diabetes=None,
            stroke=False,
            vascular=False,
        )
        is None
    )


def test_chart_text_yields_a_score_only_when_every_item_is_stated():
    assert cha2ds2_vasc_from_chart(CHART) == 4
    assert cha2ds2_vasc_from_chart("Age 72. Hypertension.") is None


def test_chart_age_written_as_yo_still_scores():
    chart = (
        "72 yo female. No heart failure. Hypertension. Diabetes. "
        "No prior stroke. No vascular disease."
    )
    assert cha2ds2_vasc_from_chart(chart) == 4


def test_compact_chart_age_and_sex_still_scores():
    chart = (
        "72M. No heart failure. Hypertension. Diabetes. "
        "No prior stroke. No vascular disease."
    )
    # 72-year-old man with hypertension and diabetes: age 1 + HTN 1 + DM 1 = 3
    assert cha2ds2_vasc_from_chart(chart) == 3


def test_curb65_scores_a_complete_set_of_facts():
    # Confusion + urea 8 + RR 32 + BP 85/50 + age 70 = 5
    assert (
        curb65(
            confusion=True,
            urea_mmol=8.0,
            respiratory_rate=32,
            systolic=85,
            diastolic=50,
            age=70,
        )
        == 5
    )


CURB65_CHART = (
    "Age 70. New confusion. Urea 8.2 mmol/L. Respiratory rate 32. "
    "Blood pressure 85/50. No hypotension wording needed."
)


def test_curb65_chart_text_yields_a_score_only_when_every_item_is_stated():
    assert curb65_from_chart(CURB65_CHART) == 5
    assert curb65_from_chart("Age 70. Respiratory rate 32.") is None


def test_curb65_returns_none_when_a_required_fact_is_missing():
    assert (
        curb65(
            confusion=True,
            urea_mmol=8.0,
            respiratory_rate=32,
            systolic=85,
            diastolic=None,
            age=70,
        )
        is None
    )


def test_stroke_risk_wording_is_not_counted_as_a_prior_stroke():
    # "stroke risk" and the score name itself are not a prior event.
    chart = CHART.replace("No prior stroke.", "Stroke risk is under review. CHA2DS2-VASc pending.")
    assert cha2ds2_vasc_from_chart(chart) is None
    bled = (
        "Age 72. Hypertension. No abnormal renal function. No abnormal liver function. "
        "Stroke risk discussed. No bleeding history. No labile INR. Takes aspirin. No alcohol use."
    )
    assert has_bled_from_chart(bled) is None


def test_a_score_computed_from_the_chart_is_allowed_and_a_different_score_is_blocked():
    risks = RiskNumbers(SCORE_QUESTION, [], [CHART])
    assert risks.unsourced("The patient's CHA2DS2-VASc score is 4.") == []
    assert risks.unsourced("The patient's CHA2DS2-VASc score is 6.") == ["CHA2DS2VASC 6"]


class _Client:
    backend = "openai_compat"

    def __init__(self, answer):
        self.answer = answer

    async def call_llm(self, messages, json_schema=None, **kwargs):
        return {
            "content": json.dumps(
                {
                    "answer": self.answer,
                    "evidence_used": [{"chunk_id": "emr-1", "use": "chart"}],
                    "uncertainty": "Computed from the chart facts.",
                    "contraindications_risks": [],
                    "next_steps": [],
                    "insufficient_evidence": False,
                }
            )
        }


def _bundle(chart=CHART):
    return EvidenceBundle(
        passages=[
            CandidatePassage(chunk_id="emr-1", doc_id="chart", source_type=SourceType.EMR, text=chart),
            CandidatePassage(
                chunk_id="cpg-1",
                doc_id="guide",
                source_type=SourceType.CPG,
                text="CHA2DS2-VASc estimates stroke risk in atrial fibrillation.",
            ),
        ],
        total_tokens=20,
        cpg_count=1,
        emr_count=1,
        lit_count=0,
    )


async def _synthesise(monkeypatch, answer, question=SCORE_QUESTION, chart=CHART):
    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", False)
    return await SynthesisAgent(_Client(answer)).synthesize_with_artifact(question, _bundle(chart))


@pytest.mark.asyncio
async def test_synthesis_keeps_the_score_computed_from_the_chart(monkeypatch):
    _rendered, _provenance, artifact = await _synthesise(
        monkeypatch, "The patient's CHA2DS2-VASc score is 4."
    )
    assert artifact.abstained is False
    assert "CHA2DS2-VASc score is 4" in artifact.content


@pytest.mark.asyncio
async def test_synthesis_drops_a_score_the_chart_does_not_compute(monkeypatch):
    _rendered, provenance, artifact = await _synthesise(
        monkeypatch, "The patient's CHA2DS2-VASc score is 6."
    )
    assert "score is 6" not in (artifact.content or "")
    assert any(item.get("reason") == "patient_risk_number" or "6" in str(item.get("numbers")) for item in provenance.unsupported_claims)


@pytest.mark.asyncio
async def test_synthesis_states_the_computed_score_when_the_model_omits_it(monkeypatch):
    _rendered, _provenance, artifact = await _synthesise(
        monkeypatch, "Anticoagulation decisions use the chart facts that are already recorded."
    )
    assert artifact.abstained is False
    assert "CHA2DS2-VASc" in artifact.content and "4" in artifact.content


@pytest.mark.asyncio
async def test_the_answer_model_is_told_the_score_computed_from_the_chart(monkeypatch):
    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", False)
    seen = {}

    class Client(_Client):
        async def call_llm(self, messages, json_schema=None, **kwargs):
            seen["prompt"] = messages[-1]["content"]
            return await super().call_llm(messages, json_schema=json_schema, **kwargs)

    await SynthesisAgent(Client("Anticoagulation decisions use the chart facts that are already recorded.")).synthesize_with_artifact(
        SCORE_QUESTION, _bundle()
    )
    assert "CHA2DS2-VASc" in seen["prompt"] and "4" in seen["prompt"]
    assert "must not invent" in seen["prompt"].lower() or "computed from the chart" in seen["prompt"].lower()


@pytest.mark.asyncio
async def test_synthesis_does_not_invent_a_score_when_the_chart_is_incomplete(monkeypatch):
    _rendered, _provenance, artifact = await _synthesise(
        monkeypatch,
        "Anticoagulation decisions use the chart facts that are already recorded.",
        chart="Age 72. Hypertension.",
    )
    assert "CHA2DS2-VASc score" not in (artifact.content or "")


HAS_BLED_CHART = (
    "Age 72. Uncontrolled hypertension. No abnormal renal function. No abnormal liver function. "
    "No prior stroke. No bleeding history. No labile INR. Takes aspirin. No alcohol use."
)
HAS_BLED_QUESTION = "What is this patient's HAS-BLED score?"


def test_has_bled_scores_a_complete_chart():
    # 72-year-old with uncontrolled hypertension and aspirin: elderly 1 + HTN 1 + drugs 1 = 3
    assert (
        has_bled(
            age=72,
            hypertension=True,
            renal=False,
            liver=False,
            stroke=False,
            bleeding=False,
            labile_inr=False,
            drugs=True,
            alcohol=False,
        )
        == 3
    )


def test_has_bled_returns_none_when_a_required_fact_is_missing():
    assert (
        has_bled(
            age=72,
            hypertension=True,
            renal=False,
            liver=False,
            stroke=False,
            bleeding=False,
            labile_inr=False,
            drugs=None,
            alcohol=False,
        )
        is None
    )


def test_has_bled_chart_text_yields_a_score_only_when_every_item_is_stated():
    assert has_bled_from_chart(HAS_BLED_CHART) == 3
    assert has_bled_from_chart("Age 72. Hypertension.") is None


def test_a_has_bled_score_computed_from_the_chart_is_allowed_and_a_different_score_is_blocked():
    risks = RiskNumbers(HAS_BLED_QUESTION, [], [HAS_BLED_CHART])
    assert risks.unsourced("The patient's HAS-BLED score is 3.") == []
    assert risks.unsourced("The patient's HAS-BLED score is 7.") == ["HASBLED 7"]


@pytest.mark.asyncio
async def test_synthesis_states_the_computed_has_bled_when_the_model_omits_it(monkeypatch):
    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", False)
    bundle = EvidenceBundle(
        passages=[
            CandidatePassage(chunk_id="emr-1", doc_id="chart", source_type=SourceType.EMR, text=HAS_BLED_CHART),
            CandidatePassage(
                chunk_id="cpg-1",
                doc_id="guide",
                source_type=SourceType.CPG,
                text="HAS-BLED estimates bleeding risk in atrial fibrillation.",
            ),
        ],
        total_tokens=20,
        cpg_count=1,
        emr_count=1,
        lit_count=0,
    )
    _rendered, _provenance, artifact = await SynthesisAgent(
        _Client("Bleeding risk is judged from the chart facts that are already recorded.")
    ).synthesize_with_artifact(HAS_BLED_QUESTION, bundle)
    assert artifact.abstained is False
    assert "HAS-BLED" in artifact.content and "3" in artifact.content


CURB65_QUESTION = "What is this patient's CURB-65 score?"


@pytest.mark.asyncio
async def test_synthesis_states_the_computed_curb65_when_the_model_omits_it(monkeypatch):
    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", False)
    bundle = EvidenceBundle(
        passages=[
            CandidatePassage(chunk_id="emr-1", doc_id="chart", source_type=SourceType.EMR, text=CURB65_CHART),
            CandidatePassage(
                chunk_id="cpg-1",
                doc_id="guide",
                source_type=SourceType.CPG,
                text="CURB-65 estimates pneumonia severity from chart observations.",
            ),
        ],
        total_tokens=20,
        cpg_count=1,
        emr_count=1,
        lit_count=0,
    )
    _rendered, _provenance, artifact = await SynthesisAgent(
        _Client("Severity is judged from the chart facts that are already recorded.")
    ).synthesize_with_artifact(CURB65_QUESTION, bundle)
    assert artifact.abstained is False
    assert "CURB-65" in artifact.content and "5" in artifact.content


def test_a_curb65_score_computed_from_the_chart_is_allowed_and_a_different_score_is_blocked():
    risks = RiskNumbers(CURB65_QUESTION, [], [CURB65_CHART])
    assert risks.unsourced("The patient's CURB-65 score is 5.") == []
    assert risks.unsourced("The patient's CURB-65 score is 1.") == ["CURB65 1"]


def test_attach_computed_score_writes_curb65_on_a_pneumonia_mortality_question():
    from app.safety.risk_scores import attach_computed_score

    attached = attach_computed_score(
        {"answer": "Severity is judged from the chart.", "insufficient_evidence": False},
        "What is the 30-day mortality risk in this pneumonia patient?",
        [CURB65_CHART],
    )
    assert "CURB-65" in attached["answer"] and "5" in attached["answer"]


@pytest.mark.asyncio
async def test_synthesis_scores_curb65_from_chart_facts_written_in_the_question(monkeypatch):
    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", False)
    bundle = EvidenceBundle(
        passages=[
            CandidatePassage(
                chunk_id="cpg-1",
                doc_id="guide",
                source_type=SourceType.CPG,
                text="CURB-65 estimates pneumonia severity from chart observations.",
            ),
        ],
        total_tokens=20,
        cpg_count=1,
        emr_count=0,
        lit_count=0,
    )
    question = f"{CURB65_CHART} What is this pneumonia patient's CURB-65 score?"
    _rendered, _provenance, artifact = await SynthesisAgent(
        _Client("Severity is judged from the chart facts that are already recorded.")
    ).synthesize_with_artifact(question, bundle)
    assert artifact.abstained is False
    assert "CURB-65" in artifact.content and "5" in artifact.content


def test_curb65_reads_bun_in_mg_dl_as_the_urea_item():
    chart = (
        "Age 70. New confusion. BUN 22 mg/dL. Respiratory rate 32. "
        "Blood pressure 85/50."
    )
    assert curb65_from_chart(chart) == 5
    assert curb65_from_chart("Age 70. New confusion. BUN 22. Respiratory rate 32. Blood pressure 85/50.") is None


def test_has_bled_counts_hypertension_only_when_it_is_uncontrolled():
    controlled = (
        "Age 72. Hypertension. Blood pressure 132/78. No abnormal renal function. "
        "No abnormal liver function. No prior stroke. No bleeding history. No labile INR. "
        "Takes aspirin. No alcohol use."
    )
    uncontrolled = (
        "Age 72. Uncontrolled hypertension. No abnormal renal function. "
        "No abnormal liver function. No prior stroke. No bleeding history. No labile INR. "
        "Takes aspirin. No alcohol use."
    )
    assert has_bled_from_chart(controlled) == 2
    assert has_bled_from_chart(uncontrolled) == 3
    assert has_bled_from_chart(
        "Age 72. Hypertension. No abnormal renal function. No abnormal liver function. "
        "No prior stroke. No bleeding history. No labile INR. Takes aspirin. No alcohol use."
    ) is None


def test_attach_computed_score_writes_cha2ds2_on_an_af_stroke_risk_question():
    from app.safety.risk_scores import attach_computed_score

    attached = attach_computed_score(
        {"answer": "Anticoagulation is judged from the chart.", "insufficient_evidence": False},
        "What is this atrial fibrillation patient's stroke risk?",
        [CHART],
    )
    assert "CHA2DS2-VASc" in attached["answer"] and "4" in attached["answer"]


def test_a_withheld_score_question_still_states_the_chart_computed_curb65():
    from app.medswin.abstain import insufficient_answer
    from app.safety.risk_scores import attach_computed_score, chart_texts_for_scores
    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import PolicyDecision

    question = f"{CURB65_CHART} What is this pneumonia patient's CURB-65 score?"
    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="Evidence is not sufficient.",
        missing_facets=["topical_evidence"],
    )
    withheld = insufficient_answer(question, decision)
    attached = attach_computed_score(
        {"answer": withheld, "insufficient_evidence": True},
        question,
        chart_texts_for_scores(question, []),
    )
    assert "CURB-65 score computed from the chart facts: 5" in attached["answer"]
    assert attached["insufficient_evidence"] is False


def test_attach_computed_score_writes_curb65_when_the_question_asks():
    from app.safety.risk_scores import attach_computed_score

    attached = attach_computed_score({"answer": "Severity is judged from the chart.", "insufficient_evidence": False}, CURB65_QUESTION, [CURB65_CHART])
    assert "CURB-65" in attached["answer"] and "5" in attached["answer"]


QSOFA_CHART = (
    "Respiratory rate 24. Altered mentation. Blood pressure 96/60."
)
QSOFA_QUESTION = "What is this patient's qSOFA score?"


def test_qsofa_scores_a_complete_chart():
    from app.safety.risk_scores import qsofa

    assert qsofa(respiratory_rate=24, altered_mentation=True, systolic=96) == 3
    assert qsofa(respiratory_rate=18, altered_mentation=False, systolic=120) == 0


def test_qsofa_returns_none_when_a_required_fact_is_missing():
    from app.safety.risk_scores import qsofa

    assert qsofa(respiratory_rate=24, altered_mentation=True, systolic=None) is None


def test_qsofa_chart_text_yields_a_score_only_when_every_item_is_stated():
    from app.safety.risk_scores import qsofa_from_chart

    assert qsofa_from_chart(QSOFA_CHART) == 3
    assert qsofa_from_chart("Respiratory rate 24. Blood pressure 96/60.") is None


def test_a_qsofa_score_computed_from_the_chart_is_allowed_and_a_different_score_is_blocked():
    risks = RiskNumbers(QSOFA_QUESTION, [], [QSOFA_CHART])
    assert risks.unsourced("The patient's qSOFA score is 3.") == []
    assert risks.unsourced("The patient's qSOFA score is 1.") == ["QSOFA 1"]


def test_attach_computed_score_writes_qsofa_when_the_question_asks():
    from app.safety.risk_scores import attach_computed_score

    attached = attach_computed_score(
        {"answer": "Sepsis severity is judged from the chart.", "insufficient_evidence": False},
        QSOFA_QUESTION,
        [QSOFA_CHART],
    )
    assert "qSOFA" in attached["answer"] and "3" in attached["answer"]


def test_heart_scores_a_complete_set_of_facts():
    from app.safety.risk_scores import heart_score

    # highly suspicious 2 + normal ECG 0 + age 45-64 1 + one risk factor 1 + normal troponin 0 = 4
    assert heart_score(history=2, ecg=0, age_points=1, risk_factors=1, troponin=0) == 4


def test_heart_returns_none_when_a_required_fact_is_missing():
    from app.safety.risk_scores import heart_score

    assert heart_score(history=2, ecg=0, age_points=1, risk_factors=1, troponin=None) is None
    assert heart_score(history=3, ecg=0, age_points=1, risk_factors=1, troponin=0) is None


HEART_CHART = (
    "History highly suspicious. ECG normal. Age 52. One risk factor. Troponin normal."
)
HEART_QUESTION = "What is this patient's HEART score?"


def test_heart_chart_text_yields_a_score_only_when_every_item_is_stated():
    from app.safety.risk_scores import heart_score_from_chart

    assert heart_score_from_chart(HEART_CHART) == 4
    assert heart_score_from_chart("History highly suspicious. ECG normal. Age 52.") is None


def test_attach_computed_score_writes_heart_when_the_question_asks():
    from app.safety.risk_scores import attach_computed_score

    attached = attach_computed_score(
        {"answer": "Chest-pain risk is judged from the chart.", "insufficient_evidence": False},
        HEART_QUESTION,
        [HEART_CHART],
    )
    assert "HEART" in attached["answer"] and "4" in attached["answer"]


def test_a_heart_score_computed_from_the_chart_is_allowed_and_a_different_score_is_blocked():
    risks = RiskNumbers(HEART_QUESTION, [], [HEART_CHART])
    assert risks.unsourced("The patient's HEART score is 4.") == []
    assert risks.unsourced("The patient's HEART score is 7.") == ["HEART 7"]


def test_wells_pe_scores_a_complete_set_of_facts():
    from app.safety.risk_scores import wells_pe

    # DVT signs 3 + PE most likely 3 + heart rate over 100 1.5 = 7.5
    assert (
        wells_pe(
            dvt_signs=True,
            pe_most_likely=True,
            heart_rate_over_100=True,
            immobilization_or_surgery=False,
            previous_pe_or_dvt=False,
            hemoptysis=False,
            malignancy=False,
        )
        == 7.5
    )


def test_wells_pe_returns_none_when_a_required_fact_is_missing():
    from app.safety.risk_scores import wells_pe

    assert (
        wells_pe(
            dvt_signs=True,
            pe_most_likely=True,
            heart_rate_over_100=True,
            immobilization_or_surgery=False,
            previous_pe_or_dvt=False,
            hemoptysis=False,
            malignancy=None,
        )
        is None
    )


WELLS_PE_CHART = (
    "Clinical signs of DVT. PE is the most likely diagnosis. Heart rate 112. "
    "No immobilization or surgery in the previous 4 weeks. No previous PE or DVT. "
    "No hemoptysis. No malignancy."
)
WELLS_PE_QUESTION = "What is this patient's Wells PE score?"


def test_wells_pe_chart_text_yields_a_score_only_when_every_item_is_stated():
    from app.safety.risk_scores import wells_pe_from_chart

    assert wells_pe_from_chart(WELLS_PE_CHART) == 7.5
    assert wells_pe_from_chart("Clinical signs of DVT. Heart rate 112.") is None


def test_attach_computed_score_writes_wells_pe_when_the_question_asks():
    from app.safety.risk_scores import attach_computed_score

    attached = attach_computed_score(
        {"answer": "PE probability is judged from the chart.", "insufficient_evidence": False},
        WELLS_PE_QUESTION,
        [WELLS_PE_CHART],
    )
    assert "Wells" in attached["answer"] and "7.5" in attached["answer"]


def test_attach_computed_score_does_not_treat_a_person_named_wells_as_the_pe_score():
    from app.safety.risk_scores import attach_computed_score

    attached = attach_computed_score(
        {"answer": "The paper reports the trial result.", "insufficient_evidence": False},
        "What did Dr Wells report about the trial?",
        [WELLS_PE_CHART],
    )
    assert "Wells PE score computed" not in attached["answer"]


def test_a_wells_pe_score_computed_from_the_chart_is_allowed_and_a_different_score_is_blocked():
    risks = RiskNumbers(WELLS_PE_QUESTION, [], [WELLS_PE_CHART])
    assert risks.unsourced("The patient's Wells score is 7.5.") == []
    assert risks.unsourced("The patient's Wells PE score is 7.5.") == []
    assert risks.unsourced("The patient's Wells score is 4.5.") == ["WELLS 4.5"]
    assert risks.unsourced("The patient's Wells PE score is 4.5.") == ["WELLS 4.5"]


def test_naive_states_the_score_computed_from_the_chart():
    import asyncio

    import numpy as np

    from app.medswin.naive import NaiveRAGOrchestrator

    class Embed:
        async def embed(self, texts):
            return [np.array([1.0, 0.0], dtype=np.float32)]

    class LLM:
        backend = "medswin_local"

        async def call_llm(self, messages, **kwargs):
            return {"content": "Anticoagulation decisions use the chart facts that are already recorded."}

    class Dense:
        async def retrieve(self, *args, **kwargs):
            return [
                CandidatePassage(chunk_id="emr-1", doc_id="chart", source_type=SourceType.EMR, text=CHART, dense_score=0.9),
                CandidatePassage(
                    chunk_id="cpg-1",
                    doc_id="guide",
                    source_type=SourceType.CPG,
                    text="CHA2DS2-VASc estimates stroke risk in atrial fibrillation.",
                    dense_score=0.8,
                ),
            ]

    class Repo:
        async def create(self, *args, **kwargs):
            return {}

        async def get(self, *args, **kwargs):
            return None

        async def update(self, *args, **kwargs):
            return {}

        async def update_last_active(self, *args, **kwargs):
            return True

    orch = NaiveRAGOrchestrator(embedding_client=Embed(), llm_client=LLM(), dense_retriever=Dense())
    orch.session_repo = Repo()
    orch.trace_repo = Repo()
    response = asyncio.run(
        orch.chat(query=SCORE_QUESTION, user_id="u", org_id="org", patient_id="p1")
    )
    assert "CHA2DS2-VASc" in (response.answer or "") and "4" in (response.answer or "")


# PAR-08: "drug alert" is not an alert mental state, and a computed score must not clear a safety withhold.
def test_drug_alert_is_not_read_as_an_alert_mental_state():
    from app.safety.risk_scores import qsofa_from_chart

    assert qsofa_from_chart("RR 24, BP 95/60. Drug alert: phenelzine + fluoxetine.") is None
    assert qsofa_from_chart("RR 24, BP 95/60. Medication alert.") is None


def test_alert_patient_is_still_read_as_normal_mentation():
    from app.safety.risk_scores import qsofa_from_chart

    assert qsofa_from_chart("Alert, RR 24, BP 95/60.") == 2
    assert qsofa_from_chart("Patient is alert. RR 24, BP 95/60.") == 2


def test_attaching_a_score_does_not_clear_a_safety_withhold():
    from app.safety.risk_scores import attach_computed_score

    withheld = "Withheld: a drug interaction needs clinician review."
    attached = attach_computed_score(
        {"answer": withheld, "insufficient_evidence": True},
        "qSOFA?",
        ["RR 24, BP 95/60, GCS 13."],
    )
    assert attached["insufficient_evidence"] is True
    assert attached["answer"].startswith(withheld)
    assert "qSOFA score computed" in attached["answer"]


# PAR-10: BUN phrasings with "of", "is" and "(BUN)".
@pytest.mark.parametrize(
    "bun,score",
    [
        ("BUN 20 mg/dL.", 5),
        ("BUN of 20 mg/dL.", 5),
        ("BUN is 20 mg/dL.", 5),
        ("(BUN) 20 mg/dL.", 5),
        ("Blood urea nitrogen (BUN) 20 mg/dL.", 5),
        ("BUN of 19 mg/dL.", 4),
    ],
)
def test_bun_phrasings_are_read_as_bun(bun, score):
    from app.safety.risk_scores import curb65_from_chart

    assert curb65_from_chart(f"Age 80. Confused. RR 32. BP 85/50. {bun}") == score


def test_a_number_that_is_not_bun_is_not_read_as_bun():
    from app.safety.risk_scores import curb65_from_chart

    assert curb65_from_chart("Age 80. Confused. RR 32. BP 85/50. Creatinine 20 mg/dL. Lactate 9 mg/dL.") is None
