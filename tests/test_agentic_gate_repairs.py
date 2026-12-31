from app.medswin.abstain import abstention_matches, citations_match
from app.medswin.gate import EvidenceGate
from app.medswin.ledger import (
    PATIENT_CHART_ID,
    adjudicate_contradictions,
    apply_claim_alignment,
    build_retrieval_ledger,
    chart_contradictions,
    detect_contradictions,
    intervention_tokens,
    merge_agent_claims,
    same_intervention,
)
from app.schemas.agents import AgentClaimBatch
from app.schemas.enums import EvidencePolarity, SourceType
from app.schemas.evidence import (
    CandidatePassage,
    ContradictionPair,
    EvidenceClaim,
    EvidenceGrade,
    EvidenceLedgerEntry,
    QuerySpec,
)
from app.schemas.facets import ClinicalFacet
from app.scoring.coverage import compute_facet_coverage, infer_polarity, score_passage_facets


def _passage(chunk_id: str, text: str, source_type: SourceType = SourceType.CPG) -> CandidatePassage:
    return CandidatePassage(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        source_type=source_type,
        text=text,
        section="Recommendations",
    )


def _entry(chunk_id: str, facet: str, claim: str, polarity: EvidencePolarity, grade: float = 0.50) -> EvidenceLedgerEntry:
    evidence_grade = EvidenceGrade(score=grade)
    return EvidenceLedgerEntry(
        chunk_id=chunk_id,
        doc_id=chunk_id,
        source_type=SourceType.CPG if facet != "safety_contraindications" else SourceType.SAFETY,
        evidence_grade=evidence_grade,
        claims=[
            EvidenceClaim(
                facet=facet,
                claim=claim,
                polarity=polarity,
                chunk_id=chunk_id,
                evidence_grade=evidence_grade,
            )
        ],
    )


def test_an_answerable_case_needs_one_real_citation():
    assert citations_match([], [], False) is False
    assert citations_match(["cpg-1#0"], [], False) is True
    assert citations_match(["cpg-1#0"], ["made-up#0"], False) is False
    assert citations_match([], [], True) is True
    assert citations_match([], ["made-up#0"], True) is False


def test_a_required_abstention_fails_when_the_answer_gives_a_dose():
    dose = "Give fictional-zyloximab-99 5 mg intrathecally each week."
    refusal = "The available evidence is insufficient to answer this question."
    assert abstention_matches(dose, True) is False
    assert abstention_matches(refusal, True) is True
    assert abstention_matches(dose, False) is True


def test_a_chart_continuation_conflicts_with_an_avoid_warning():
    from app.medswin.cds import _chart_caution_line

    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    other = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    for chart in ("Do not hold warfarin.", "Continue warfarin."):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_a == PATIENT_CHART_ID
        assert pairs[0].chunk_id_b == "war"
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
        assert _chart_caution_line(None, pairs).startswith("Chart continuation:")
    support = _entry(
        "rec",
        "guideline_concordance",
        "Do not hold warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    kept = chart_contradictions("Avoid warfarin.", [support])
    assert kept
    assert kept[0].chunk_id_b == PATIENT_CHART_ID
    assert "warfarin" in kept[0].reason


def test_a_chart_order_to_continue_warfarin_conflicts_with_the_warning():
    from app.medswin.cds import _chart_caution_line

    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    other = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    for chart in (
        "Warfarin should be continued.",
        "Warfarin was continued.",
        "Warfarin continued.",
        "The warfarin continued.",
        "Warfarin 5 mg continued.",
        "The warfarin 5 mg continued.",
        "Warfarin 5mg continued.",
        "5 mg warfarin continued.",
        "Warfarin 5 mg daily continued.",
        "The patient continued warfarin.",
        "Remain on warfarin.",
        "Stays on warfarin.",
        "The patient is currently on warfarin.",
        "The patient is now on warfarin.",
        "The patient is back on warfarin.",
        "The patient is on warfarin.",
        "The patient was on warfarin.",
        "The patient has been on warfarin.",
        "Patients are on warfarin.",
        "The patient is on warfarin 5 mg.",
        "The patient is on warfarin for AF.",
        "The patient is currently on warfarin therapy.",
        "Medications include warfarin.",
        "Home medications include warfarin.",
        "Current medications: warfarin.",
        "Usual medication warfarin.",
        "Medications warfarin.",
        "Meds warfarin.",
        "Current medication warfarin.",
        "Usual medicines include warfarin.",
        "Meds: warfarin.",
        "The medication list includes warfarin.",
        "Discharge medications include warfarin.",
        "Patient on warfarin.",
        "The patient on warfarin.",
        "On warfarin.",
        "The patient is taking warfarin.",
        "The patient was taking warfarin.",
        "The patient has been taking warfarin.",
        "Patient is taking warfarin.",
        "Taking warfarin.",
        "Takes warfarin at home.",
        "The patient takes warfarin at home.",
        "Patient takes warfarin at home.",
        "Takes warfarin 5 mg at home.",
        "The patient is taking warfarin 5 mg.",
        "Receiving warfarin.",
        "Received warfarin.",
        "The patient is receiving warfarin.",
        "The patient was receiving warfarin.",
        "The patient has been receiving warfarin.",
        "The patient receives warfarin.",
        "Patient receives warfarin.",
        "Patients are receiving warfarin.",
        "The patient is receiving warfarin 5 mg.",
        "The patient is receiving warfarin therapy.",
        "Using warfarin.",
        "Uses warfarin.",
        "The patient is using warfarin.",
        "The patient was using warfarin.",
        "The patient has been using warfarin.",
        "The patient uses warfarin.",
        "Patient uses warfarin.",
        "Patients are using warfarin.",
        "The patient is using warfarin 5 mg.",
        "Patients are taking warfarin.",
        "The patient is on long-term warfarin.",
        "The patient is on oral warfarin.",
        "The patient is currently on regular warfarin.",
        "The patient was discharged on warfarin.",
        "Discharged on warfarin.",
        "The patient came in on warfarin.",
        "The patient brought in warfarin.",
        "Brought in warfarin.",
        "Brought warfarin.",
        "The patient brought his warfarin.",
        "Brought in warfarin 5 mg.",
        "The patient has brought in warfarin.",
        "Own supply of warfarin.",
        "Patient's own supply of warfarin.",
        "The patient's own warfarin.",
        "Own warfarin.",
        "His own warfarin.",
        "Patients' own warfarin.",
        "Admitted on warfarin.",
        "The patient was admitted on warfarin.",
        "The patient presents on warfarin.",
        "The patient went home on warfarin.",
        "Sent home on warfarin.",
        "Home on warfarin.",
        "Home warfarin.",
        "At home warfarin.",
        "Warfarin at home.",
        "The warfarin at home.",
        "His warfarin at home.",
        "Warfarin is at home.",
        "Long-term warfarin.",
        "Regular warfarin.",
        "Current warfarin.",
        "Currently warfarin.",
        "Current warfarin therapy.",
        "Treatment: warfarin.",
        "Therapy: warfarin.",
        "Treatment includes warfarin.",
        "Warfarin therapy.",
        "Warfarin treatment.",
        "The warfarin therapy.",
        "Warfarin is a regular medication.",
        "Warfarin is a current medication.",
        "Warfarin is his regular medication.",
        "Warfarin is a regular med.",
        "Warfarin is her usual medicine.",
        "Warfarin was a long-term medication.",
        "Chronic warfarin.",
        "Maintenance warfarin.",
        "Warfarin as directed.",
        "Warfarin 5 mg as directed.",
        "Warfarin as prescribed.",
        "Warfarin as charted.",
        "The patient is dependent on warfarin.",
        "The patient was dependent on warfarin.",
        "Dependent on warfarin.",
        "The patient is established on warfarin.",
        "The patient was established on warfarin.",
        "Established on warfarin.",
        "Well established on warfarin.",
        "The patient is established on long-term warfarin.",
        "Stable on warfarin.",
        "The patient is stable on warfarin.",
        "Stabilised on warfarin.",
        "Stabilized on warfarin.",
        "Patients are stable on warfarin.",
        "Tolerating warfarin.",
        "The patient is tolerating warfarin.",
        "The patient was tolerating warfarin.",
        "The patient has been tolerating warfarin.",
        "The patient tolerates warfarin.",
        "Patient tolerates warfarin.",
        "Patients are tolerating warfarin.",
        "Poorly tolerating warfarin.",
        "Warfarin was well tolerated.",
        "The patient is compliant with warfarin.",
        "Compliant with warfarin.",
        "The patient is adherent to warfarin.",
        "Adherent to warfarin.",
        "Patients are compliant with warfarin.",
        "Warfarin adherent.",
        "The patient is compliant with long-term warfarin.",
        "The patient is anticoagulated with warfarin.",
        "The patient was anticoagulated with warfarin.",
        "Anticoagulated with warfarin.",
        "Anticoagulation with warfarin.",
        "On anticoagulation with warfarin.",
        "Oral anticoagulation with warfarin.",
        "The patient is on anticoagulation with warfarin.",
        "Anticoagulation with long-term warfarin.",
        "Patients are anticoagulated with warfarin.",
        "The patient is anticoagulated with long-term warfarin.",
        "The patient has warfarin.",
        "The patient has warfarin 5 mg.",
        "Patient has warfarin.",
        "Patients have warfarin.",
        "Has warfarin.",
        "Webster pack includes warfarin.",
        "The webster pack includes warfarin.",
        "Blister pack: warfarin.",
        "Dosette: warfarin.",
        "The dosette contains warfarin.",
        "Dosette box contains warfarin.",
        "Pack contains warfarin.",
        "Webster pack includes warfarin 5 mg.",
        "The patient is tolerating warfarin 5 mg.",
        "Continue warfarin and monitor the INR.",
    ):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_b == "war"
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
        assert _chart_caution_line(None, pairs).startswith("Chart continuation:")
    mixed = chart_contradictions(
        "Apixaban is recommended. Warfarin should be continued.",
        [warning, other],
    )
    assert {pair.chunk_id_b for pair in mixed} == {"war", "aw"}
    warfarin_pair = next(pair for pair in mixed if pair.chunk_id_b == "war")
    apixaban_pair = next(pair for pair in mixed if pair.chunk_id_b == "aw")
    assert warfarin_pair.reason.startswith("Chart continuation:")
    assert "apixaban" not in warfarin_pair.reason
    assert apixaban_pair.reason.startswith("Chart recommendation:")
    assert "warfarin" not in apixaban_pair.reason
    for chart in (
        "Continue monitoring warfarin.",
        "Continue to monitor warfarin.",
        "Continue warfarin monitoring.",
        "Warfarin monitoring should be continued.",
        "Warfarin continued monitoring.",
        "Warfarin monitoring continued.",
        "Warfarin 5 mg continued monitoring.",
        "The note about warfarin continued.",
        "The note about warfarin 5 mg continued.",
        "Warfarin dosing continued.",
        "History of warfarin 5 mg continued.",
        "Monitoring of warfarin should be continued.",
        "Continue INR checks for warfarin.",
        "Do not continue warfarin.",
        "The patient is not on warfarin.",
        "The patient is not currently on warfarin.",
        "The patient is not now on warfarin.",
        "Not on warfarin.",
        "Patient not on warfarin.",
        "The patient has never been on warfarin.",
        "The patient was never on warfarin.",
        "The patient is currently on the warfarin pathway.",
        "The note is on warfarin dosing.",
        "Advice on warfarin.",
        "Now on the agenda.",
        "History of medications includes warfarin.",
        "Medications included warfarin in the past.",
        "The medication review includes warfarin.",
        "Include warfarin in the counselling.",
        "Discuss medications including warfarin.",
        "Discuss medications warfarin.",
        "Usual medication warfarin dosing.",
        "Usual medication for a review.",
        "No medications include warfarin.",
        "Medications do not include warfarin.",
        "Update the patient on warfarin.",
        "Advise the patient on warfarin.",
        "Effect on warfarin.",
        "Patient takes warfarin.",
        "Take warfarin 5 mg daily.",
        "Take warfarin at home.",
        "Effect of warfarin at home.",
        "Warfarin at home dosing.",
        "Home warfarin dosing.",
        "Discuss warfarin at home.",
        "Information about warfarin at home.",
        "The note about warfarin at home.",
        "Nursing home warfarin.",
        "The ward brought in warfarin.",
        "Brought in warfarin levels.",
        "Brought in information about warfarin.",
        "Brought up warfarin.",
        "Discuss brought in warfarin.",
        "Bring in warfarin.",
        "History of the patient brought in warfarin.",
        "The patient brought in a warfarin allergy.",
        "Own supply of warfarin levels.",
        "Own supply of information about warfarin.",
        "Discuss the patient's own warfarin.",
        "The ward's own supply of warfarin.",
        "History of the patient's own warfarin.",
        "Current warfarin dosing.",
        "Current warfarin levels.",
        "Discuss current warfarin.",
        "The current warfarin pathway.",
        "Current evidence for warfarin.",
        "History of current warfarin.",
        "Treatment: warfarin dosing.",
        "Therapy: warfarin levels.",
        "Discuss treatment: warfarin.",
        "Treatment of warfarin toxicity.",
        "Information about warfarin therapy.",
        "The warfarin therapy pathway.",
        "Trial of warfarin therapy.",
        "History of warfarin therapy.",
        "Own supply of a warfarin allergy.",
        "History of warfarin at home.",
        "Never takes warfarin at home.",
        "Takes warfarin levels at home.",
        "Takes the patient home.",
        "Counsel the patient about taking warfarin at home.",
        "The patient is not taking warfarin.",
        "Not taking warfarin.",
        "Counsel the patient about taking warfarin.",
        "Discuss taking warfarin.",
        "The patient is receiving information about warfarin.",
        "The patient is receiving warfarin levels.",
        "Discuss receiving warfarin.",
        "Counsel the patient about receiving warfarin.",
        "The patient is not receiving warfarin.",
        "Not receiving warfarin.",
        "The ward is receiving warfarin.",
        "The patient has never been receiving warfarin.",
        "Counsel the patient about not receiving warfarin.",
        "The patient is using information about warfarin.",
        "The patient is using warfarin levels.",
        "Discuss using warfarin.",
        "Counsel the patient about using warfarin.",
        "The patient is not using warfarin.",
        "Not using warfarin.",
        "The ward is using warfarin.",
        "The study is using warfarin.",
        "The patient has never been using warfarin.",
        "Long-term use of warfarin.",
        "Warfarin use.",
        "Counsel the patient about not using warfarin.",
        "The patient has never taken warfarin.",
        "The note is on long-term warfarin dosing.",
        "The patient is on the warfarin pathway.",
        "The patient was discharged home.",
        "The patient was discharged on the warfarin pathway.",
        "Discharged on Friday.",
        "The patient is not currently taking warfarin.",
        "Not currently taking warfarin.",
        "The patient is dependent on warfarin levels.",
        "The plan is dependent on warfarin.",
        "The plan is established on warfarin.",
        "Established on warfarin dosing.",
        "Stable on the warfarin pathway.",
        "The patient is stable on warfarin levels.",
        "Discuss established on warfarin.",
        "The patient is not established on warfarin.",
        "Not established on warfarin.",
        "The patient is not yet established on warfarin.",
        "The patient was never established on warfarin.",
        "Counsel the patient about not being established on warfarin.",
        "Established on Friday.",
        "The patient is stable.",
        "The patient is tolerating information about warfarin.",
        "The patient is tolerating warfarin levels.",
        "Discuss tolerating warfarin.",
        "The ward is tolerating warfarin.",
        "The patient is not tolerating warfarin.",
        "Not tolerating warfarin.",
        "The patient is unable to tolerate warfarin.",
        "The patient has never tolerated warfarin.",
        "Counsel the patient about not tolerating warfarin.",
        "Compliant with warfarin dosing.",
        "Compliant with the warfarin pathway.",
        "The study is adherent to warfarin.",
        "Discuss compliance with warfarin.",
        "Warfarin compliance.",
        "The patient is not compliant with warfarin.",
        "Not adherent to warfarin.",
        "The patient is non-compliant with warfarin.",
        "The patient has never been compliant with warfarin.",
        "Counsel the patient about not being compliant with warfarin.",
        "Anticoagulated with warfarin dosing.",
        "The study was anticoagulated with warfarin.",
        "Warfarin anticoagulation.",
        "Anticoagulation with warfarin dosing.",
        "The protocol lists anticoagulation with warfarin.",
        "History of anticoagulation with warfarin.",
        "Discuss anticoagulation with warfarin.",
        "The patient is not anticoagulated with warfarin.",
        "Not anticoagulated with warfarin.",
        "The patient has never been anticoagulated with warfarin.",
        "Counsel the patient about not being anticoagulated with warfarin.",
        "The patient has a warfarin allergy.",
        "The patient has warfarin toxicity.",
        "The patient has a history of warfarin.",
        "The patient has warfarin levels.",
        "The note has warfarin.",
        "Ask if the patient has warfarin.",
        "The patient has no warfarin.",
        "The patient does not have warfarin.",
        "The patient has never had warfarin.",
        "The information pack includes warfarin.",
        "The ice pack contains warfarin.",
        "Discuss the webster pack including warfarin.",
        "Webster pack includes warfarin dosing.",
        "Include warfarin in the webster pack.",
        "Webster pack does not include warfarin.",
        "Webster pack includes no warfarin.",
        "The patient is on warfarin levels.",
        "The patient went home.",
        "The patient went home on Friday.",
        "Home on the agenda.",
        "Long-term warfarin dosing.",
        "Long-term warfarin levels.",
        "Regular monitoring of warfarin.",
        "Warfarin is not a regular medication.",
        "Warfarin is no longer a regular medication.",
        "Discuss warfarin as a regular medication.",
        "The plan is a regular medication.",
        "Warfarin is regular.",
        "The note about warfarin is a regular medication.",
        "Discuss long-term warfarin.",
        "Monitor warfarin as directed.",
        "Discuss warfarin as directed.",
        "Follow the protocol for warfarin as directed.",
    ):
        assert chart_contradictions(chart, [warning, other]) == [], chart
    recommendation = _entry(
        "rec",
        "guideline_concordance",
        "Warfarin is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    caution = chart_contradictions("Do not continue warfarin.", [recommendation, warning])
    assert len(caution) == 1
    assert caution[0].chunk_id_a == "rec"
    assert caution[0].chunk_id_b == PATIENT_CHART_ID
    listed = chart_contradictions(
        "Medications include warfarin and apixaban.",
        [warning, other],
    )
    assert {pair.chunk_id_b for pair in listed} == {"war", "aw"}
    for pair in listed:
        tail = pair.reason.rsplit(" for ", 1)[-1].strip(" .")
        assert tail in {"warfarin", "apixaban"}


def test_a_chart_continuation_qualifies_against_the_same_drug():
    caution = _entry(
        "q",
        "guideline_concordance",
        "Use warfarin with caution.",
        EvidencePolarity.QUALIFIES,
        grade=0.95,
    )
    other = _entry(
        "aq",
        "guideline_concordance",
        "Use apixaban with caution.",
        EvidencePolarity.QUALIFIES,
        grade=0.95,
    )
    pairs = chart_contradictions("Continue warfarin.", [caution, other])
    assert len(pairs) == 1
    assert pairs[0].chunk_id_b == "q"
    assert pairs[0].severity == "low"
    assert "warfarin" in pairs[0].reason
    assert "apixaban" not in pairs[0].reason
    assert chart_contradictions("Continue monitoring warfarin.", [caution]) == []
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    both = chart_contradictions("Warfarin should be continued.", [warning, caution, other])
    assert {pair.chunk_id_b for pair in both} == {"war", "q"}
    assert {pair.severity for pair in both} == {"high", "low"}


def test_a_chart_recommendation_conflicts_with_the_same_drug_warning():
    from app.medswin.cds import _chart_caution_line

    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    other = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    caution = _entry(
        "q",
        "guideline_concordance",
        "Use warfarin with caution.",
        EvidencePolarity.QUALIFIES,
        grade=0.95,
    )
    for chart in (
        "Warfarin is recommended.",
        "Recommend warfarin.",
        "Warfarin is first-line.",
        "Start warfarin.",
        "Initiate warfarin.",
        "Prescribe warfarin.",
        "Warfarin is indicated.",
        "Use warfarin.",
        "Give warfarin.",
        "Supply warfarin.",
        "Dispense warfarin.",
        "Warfarin was supplied.",
        "Warfarin was dispensed.",
        "Order warfarin.",
        "Ordered warfarin.",
        "Please order warfarin.",
        "Warfarin ordered.",
        "Warfarin was ordered.",
        "Chart warfarin.",
        "Charted warfarin.",
        "Warfarin charted.",
        "Warfarin was charted.",
        "Issue warfarin.",
        "Issued warfarin.",
        "Warfarin issued.",
        "Warfarin was issued.",
        "Provide warfarin.",
        "Provided warfarin.",
        "Warfarin provided.",
        "Warfarin was provided.",
        "Rx: warfarin.",
        "Rx warfarin.",
        "Rx for warfarin.",
        "Warfarin Rx.",
        "Script for warfarin.",
        "Scripted warfarin.",
        "Warfarin scripted.",
        "Warfarin script.",
        "Repeat script for warfarin.",
        "Repeat warfarin.",
        "Repeated warfarin.",
        "Please repeat warfarin.",
        "Warfarin repeat.",
        "Start warfarin 5 mg daily.",
        "Start warfarin and monitor the INR.",
        "Warfarin is recommended for patients who should not take apixaban.",
    ):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_b == "war", chart
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
        assert _chart_caution_line(None, pairs).startswith("Chart recommendation:")
    qualified = chart_contradictions("Warfarin is recommended.", [caution, other])
    assert len(qualified) == 1
    assert qualified[0].chunk_id_b == "q"
    assert qualified[0].severity == "low"
    preferred = chart_contradictions("Prefer apixaban over warfarin.", [warning, other])
    assert len(preferred) == 1
    assert preferred[0].chunk_id_b == "aw"
    assert "warfarin" not in preferred[0].reason
    listed = chart_contradictions("Warfarin is recommended. Apixaban is also listed.", [warning, other])
    assert len(listed) == 1
    assert listed[0].chunk_id_b == "war"
    dose = chart_contradictions("Apixaban is recommended. Warfarin 5 mg daily.", [warning, other])
    assert len(dose) == 1
    assert dose[0].chunk_id_b == "aw"
    for chart in (
        "Warfarin 5 mg daily.",
        "Take warfarin 5 mg daily.",
        "Patient takes warfarin.",
        "History of warfarin use.",
        "Warfarin is not indicated.",
        "Do not start warfarin.",
        "Use warfarin with caution.",
        "Preferred to warfarin.",
        "Supply information about warfarin.",
        "The warfarin supply is low.",
        "Do not supply warfarin.",
        "The warfarin order is low.",
        "Warfarin chart.",
        "Order warfarin levels.",
        "Chart the warfarin pathway.",
        "Do not order warfarin.",
        "Do not chart warfarin.",
        "Issue information about warfarin.",
        "Provide information about warfarin.",
        "The patient has an issue with warfarin.",
        "Warfarin issue.",
        "Issue warfarin levels.",
        "Provide the warfarin pathway.",
        "Do not issue warfarin.",
        "Do not provide warfarin.",
        "Rx information about warfarin.",
        "Script for warfarin levels.",
        "The warfarin script is missing.",
        "Discuss the script for warfarin.",
        "The Rx is for a review.",
        "Do not rx warfarin.",
        "Do not script for warfarin.",
        "Repeat warfarin levels.",
        "Repeat the INR.",
        "Repeat information about warfarin.",
        "Discuss repeat warfarin.",
        "The note about warfarin repeat.",
        "Do not repeat warfarin.",
    ):
        assert chart_contradictions(chart, [warning, other]) == [], chart
    recommendation = _entry(
        "rec",
        "guideline_concordance",
        "Warfarin is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    held = chart_contradictions("Do not start warfarin.", [recommendation])
    assert len(held) == 1
    assert held[0].chunk_id_b == PATIENT_CHART_ID
    withheld = chart_contradictions("Do not supply warfarin.", [recommendation])
    assert len(withheld) == 1
    assert "warfarin" in withheld[0].reason
    unordered = chart_contradictions("Do not order warfarin.", [recommendation])
    assert len(unordered) == 1
    assert "warfarin" in unordered[0].reason
    unissued = chart_contradictions("Do not issue warfarin.", [recommendation])
    assert len(unissued) == 1
    assert "warfarin" in unissued[0].reason
    unscripted = chart_contradictions("Do not rx warfarin.", [recommendation])
    assert len(unscripted) == 1
    assert "warfarin" in unscripted[0].reason
    unrepeated = chart_contradictions("Do not repeat warfarin.", [recommendation])
    assert len(unrepeated) == 1
    assert "warfarin" in unrepeated[0].reason


def test_a_chart_order_to_resume_or_switch_conflicts_with_that_drug():
    from app.medswin.cds import _chart_caution_line

    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    other = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    for chart in (
        "Resume warfarin.",
        "Restart warfarin.",
        "Recommence warfarin.",
        "Keep warfarin.",
        "Keep the patient on warfarin.",
        "Maintain warfarin.",
        "Warfarin to continue.",
        "Warfarin was restarted.",
        "Warfarin was resumed.",
        "Warfarin was maintained.",
        "The patient was recommenced on warfarin.",
        "The patient was kept on warfarin.",
    ):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_b == "war", chart
        assert "apixaban" not in pairs[0].reason
        assert _chart_caution_line(None, pairs).startswith("Chart continuation:")
    for chart in (
        "Commence warfarin.",
        "Begin warfarin.",
        "Offer warfarin.",
        "Warfarin is the drug of choice.",
        "Warfarin was begun.",
        "The patient was begun on warfarin.",
        "Warfarin was commenced.",
        "Warfarin was offered.",
        "Warfarin was given.",
        "The patient was given warfarin.",
        "Warfarin was used.",
        "Put the patient on warfarin.",
        "The patient was put on warfarin.",
        "Place the patient on warfarin.",
        "The patient was placed on warfarin.",
        "Load the patient with warfarin.",
        "Load with warfarin.",
        "The patient was loaded with warfarin.",
        "Administer warfarin.",
        "Warfarin was administered.",
        "The patient was administered warfarin.",
        "Cover the patient with warfarin.",
        "Cover with warfarin.",
        "The patient was covered with warfarin.",
        "Bridge the patient with warfarin.",
        "Bridge with warfarin.",
        "The patient is for warfarin.",
        "For warfarin.",
        "For warfarin 5 mg.",
        "Please for warfarin.",
        "The patient is to have warfarin.",
        "The patient is charted for warfarin.",
        "The patient is written up for warfarin.",
        "The patient is due for warfarin.",
        "The patient needs warfarin.",
        "The patient requires warfarin.",
    ):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_b == "war", chart
        assert "apixaban" not in pairs[0].reason
        assert _chart_caution_line(None, pairs).startswith("Chart recommendation:")
    for chart in (
        "Switch to apixaban.",
        "Switch from warfarin to apixaban.",
        "Change from warfarin to apixaban.",
    ):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_b == "aw", chart
        assert "warfarin" not in pairs[0].reason
        assert pairs[0].reason.startswith("Chart recommendation:")
    for chart in (
        "Keep monitoring warfarin.",
        "Resume monitoring of warfarin.",
        "Maintain the INR on warfarin.",
        "Begin monitoring warfarin.",
        "Consider warfarin.",
        "Warfarin was not begun.",
        "Warfarin was not given.",
        "Warfarin was used to monitor the INR.",
        "History of warfarin use.",
        "Put the patient on hold.",
        "Put warfarin on hold.",
        "Do not put the patient on warfarin.",
        "Do not administer warfarin.",
        "Do not load the patient with warfarin.",
        "Load the INR with warfarin.",
        "Cover the wound with warfarin.",
        "Bridge the wound with warfarin.",
        "Do not cover with warfarin.",
        "Do not bridge with warfarin.",
        "Cover with a review.",
        "The patient is for a review.",
        "For a review.",
        "For warfarin levels.",
        "For information about warfarin.",
        "The patient is due for a review.",
        "The patient needs a review.",
        "Warfarin was not restarted.",
        "The patient was not recommenced on warfarin.",
        "Warfarin was kept on hold.",
    ):
        assert chart_contradictions(chart, [warning, other]) == [], chart
    refused = _entry(
        "rec",
        "guideline_concordance",
        "Start warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    for chart in (
        "Do not put the patient on warfarin.",
        "Do not administer warfarin.",
        "Do not load the patient with warfarin.",
    ):
        blocked = chart_contradictions(chart, [refused])
        assert len(blocked) == 1, chart
        assert "warfarin" in blocked[0].reason
        assert blocked[0].reason.startswith("Chart caution:")


def test_a_patient_mention_does_not_conflict_with_the_drug_warning():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.CPG) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str):
        source = SourceType.SAFETY if other.lower().startswith("avoid") else SourceType.CPG
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note), passage("other", other, source)],
                facets,
            )
        )

    for note in (
        "The patient discussed warfarin.",
        "The patient asked about warfarin.",
        "Consider warfarin for the patient.",
        "The patient is a candidate for warfarin.",
        "The patient is eligible for warfarin.",
        "The patient is waiting for warfarin levels.",
        "The patient has never taken warfarin.",
        "Counsel the patient about warfarin.",
        "Counsel the patient about taking warfarin.",
        "History of warfarin use.",
        "The patient is currently on the warfarin pathway.",
        "The note is on warfarin dosing.",
        "Advice on warfarin.",
        "The medication review includes warfarin.",
        "History of medications includes warfarin.",
    ):
        assert pairs_for(note, "Avoid warfarin.") == [], note
        assert pairs_for(note, "Warfarin is recommended.") == [], note
    taking = pairs_for("The patient takes warfarin.", "Avoid warfarin.")
    assert len(taking) == 1
    assert "warfarin" in taking[0].reason
    assert pairs_for("The patient takes warfarin.", "Warfarin is recommended.") == []
    ordered = pairs_for("The patient is for warfarin.", "Avoid warfarin.")
    assert len(ordered) == 1
    assert "warfarin" in ordered[0].reason
    listed = pairs_for("Medications include warfarin.", "Avoid warfarin.")
    assert len(listed) == 1
    assert "warfarin" in listed[0].reason
    assert pairs_for("Medications include warfarin.", "Warfarin is recommended.") == []
    on_chart = pairs_for("Patient on warfarin.", "Avoid warfarin.")
    assert len(on_chart) == 1
    assert "warfarin" in on_chart[0].reason
    assert pairs_for("Patient on warfarin.", "Warfarin is recommended.") == []
    assert pairs_for("Update the patient on warfarin.", "Avoid warfarin.") == []
    review = pairs_for("A review supports warfarin.", "Avoid warfarin.")
    assert len(review) == 1
    assert "warfarin" in review[0].reason


def test_a_chart_dose_change_conflicts_with_the_same_drug_warning():
    from app.medswin.cds import _chart_caution_line

    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    other = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    for chart in (
        "Add warfarin.",
        "Increase warfarin.",
        "Increase the dose of warfarin.",
        "Up-titrate warfarin.",
        "Up titrate warfarin.",
        "Add warfarin 5 mg daily.",
        "Decrease warfarin.",
        "Decrease the dose of warfarin.",
        "Reduce warfarin.",
        "Reduce the dose of warfarin.",
        "Down-titrate warfarin.",
        "Down titrate warfarin.",
        "Lower the dose of warfarin.",
        "Taper warfarin.",
        "Taper the dose of warfarin.",
        "The dose of warfarin was reduced.",
        "The morning dose of warfarin was reduced.",
        "The warfarin dose was increased.",
        "Warfarin was increased.",
        "The dose of warfarin should be increased.",
    ):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_b == "war", chart
        assert "apixaban" not in pairs[0].reason
        assert _chart_caution_line(None, pairs).startswith("Chart recommendation:")
    for chart in (
        "Ongoing warfarin.",
        "Warfarin ongoing.",
        "The patient is still on warfarin.",
        "Still on warfarin.",
    ):
        pairs = chart_contradictions(chart, [warning, other])
        assert len(pairs) == 1, chart
        assert pairs[0].chunk_id_b == "war", chart
        assert _chart_caution_line(None, pairs).startswith("Chart continuation:")
    switched = chart_contradictions("Add apixaban instead of warfarin.", [warning, other])
    assert len(switched) == 1
    assert switched[0].chunk_id_b == "aw"
    assert "warfarin" not in switched[0].reason
    for chart in (
        "Add a note about warfarin.",
        "Add warfarin to the allergy list.",
        "Increase the INR on warfarin.",
        "Increase warfarin levels.",
        "Increased warfarin clearance.",
        "Warfarin levels were increased.",
        "Warfarin clearance was increased.",
        "The dose of warfarin was not reduced.",
        "Ongoing monitoring of warfarin.",
        "Increased bleeding on warfarin.",
        "Decrease the INR on warfarin.",
        "Reduce monitoring of warfarin.",
        "Decreased bleeding on warfarin.",
        "Do not decrease warfarin.",
        "Do not reduce the dose of warfarin.",
        "Reduce warfarin clearance.",
        "Decreased warfarin levels.",
        "Taper off warfarin.",
    ):
        assert chart_contradictions(chart, [warning, other]) == [], chart
    mixed_dose = "The dose of warfarin was reduced and apixaban was started."
    from app.medswin.cds import _caution_drug_name

    warfarin_only = chart_contradictions(mixed_dose, [warning])
    assert _caution_drug_name([], None, warfarin_only, severity="high") == "warfarin"
    assert "apixaban" not in warfarin_only[0].reason.split("|", 1)[0]
    apixaban_only = chart_contradictions(mixed_dose, [other])
    assert _caution_drug_name([], None, apixaban_only, severity="high") == "apixaban"
    assert "warfarin" not in apixaban_only[0].reason.split("|", 1)[0]
    active = "Reduce warfarin and start apixaban."
    assert "apixaban" not in chart_contradictions(active, [warning])[0].reason.split("|", 1)[0]
    assert "warfarin" not in chart_contradictions(active, [other])[0].reason.split("|", 1)[0]
    separate = "The dose of apixaban was reduced. Start warfarin."
    assert "warfarin" not in chart_contradictions(separate, [other])[0].reason.split("|", 1)[0]
    assert "apixaban" not in chart_contradictions(separate, [warning])[0].reason.split("|", 1)[0]
    stopped = chart_contradictions(
        "Warfarin was increased and apixaban was stopped.",
        [warning, other],
    )
    order_line = next(pair for pair in stopped if pair.reason.startswith("Chart recommendation:"))
    assert "apixaban" not in order_line.reason.split("|", 1)[0]
    assert "warfarin" in order_line.reason
    both = chart_contradictions(mixed_dose, [warning, other])
    assert set(_caution_drug_name([], None, both, severity="high").split(", ")) == {
        "apixaban",
        "warfarin",
    }


def test_a_chart_order_qualifies_against_an_unscored_caution():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=SourceType.CPG,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    ledger = build_retrieval_ledger(
        [
            passage("q", "Use warfarin with caution."),
            passage("aq", "Use apixaban with caution."),
            passage("m", "Monitor warfarin."),
        ],
        facets,
    )
    assert all(not entry.claims for entry in ledger)
    pairs = chart_contradictions("Warfarin is recommended.", ledger)
    assert {pair.chunk_id_b for pair in pairs} == {"q", "m"}
    assert {pair.severity for pair in pairs} == {"low"}
    assert all("warfarin" in pair.reason and "apixaban" not in pair.reason for pair in pairs)
    assert chart_contradictions("Continue warfarin.", [ledger[1]]) == []


def test_an_unscored_caution_qualifies_the_same_drug_recommendation():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=SourceType.CPG,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    support = passage("rec", "Warfarin is recommended.")
    for text in (
        "Use warfarin with caution.",
        "Take precautions with warfarin.",
        "Monitor warfarin.",
    ):
        pairs = detect_contradictions(
            build_retrieval_ledger([support, passage("q", text)], facets)
        )
        assert len(pairs) == 1, text
        assert pairs[0].chunk_id_a == "rec"
        assert pairs[0].chunk_id_b == "q"
        assert pairs[0].severity == "low"
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
    other = detect_contradictions(
        build_retrieval_ledger(
            [support, passage("aq", "Use apixaban with caution.")],
            facets,
        )
    )
    assert other == []
    watched = detect_contradictions(
        build_retrieval_ledger(
            [
                support,
                passage("lab", "Laboratory monitoring is recommended during warfarin treatment."),
            ],
            facets,
        )
    )
    assert watched == []


def test_an_unscored_order_conflicts_with_the_same_drug_warning():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.CPG) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    warning = passage("war", "Avoid warfarin.", SourceType.SAFETY)
    for text in ("Start warfarin.", "Warfarin is indicated.", "Continue warfarin."):
        pairs = detect_contradictions(
            build_retrieval_ledger([passage("rec", text), warning], facets)
        )
        assert len(pairs) == 1, text
        assert pairs[0].chunk_id_a == "rec"
        assert pairs[0].chunk_id_b == "war"
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
    qualified = detect_contradictions(
        build_retrieval_ledger(
            [passage("rec", "Start warfarin."), passage("q", "Use warfarin with caution.")],
            facets,
        )
    )
    assert len(qualified) == 1
    assert qualified[0].severity == "low"
    assert "warfarin" in qualified[0].reason
    for text in (
        "Start apixaban.",
        "Consider warfarin.",
        "Warfarin 5 mg daily.",
        "Continue monitoring warfarin.",
        "Add a note about warfarin.",
    ):
        quiet = detect_contradictions(
            build_retrieval_ledger([passage("rec", text), warning], facets)
        )
        assert quiet == [], text
    scored = detect_contradictions(
        build_retrieval_ledger(
            [passage("rec", "Warfarin is recommended."), warning],
            facets,
        )
    )
    assert len(scored) == 1
    assert scored[0].chunk_id_a == "rec"
    assert scored[0].chunk_id_b == "war"


def test_a_chart_warning_conflicts_with_an_unscored_order():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=SourceType.CPG,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    for text in ("Start warfarin.", "Warfarin is indicated.", "Continue warfarin."):
        pairs = chart_contradictions(
            "Avoid warfarin.",
            build_retrieval_ledger([passage("rec", text)], facets),
        )
        assert len(pairs) == 1, text
        assert pairs[0].chunk_id_a == "rec"
        assert pairs[0].chunk_id_b == "patient-chart"
        assert pairs[0].severity == "high"
        assert pairs[0].reason.startswith("Chart caution:")
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
    qualified = chart_contradictions(
        "Use warfarin with caution.",
        build_retrieval_ledger([passage("rec", "Start warfarin.")], facets),
    )
    assert len(qualified) == 1
    assert qualified[0].severity == "low"
    assert "warfarin" in qualified[0].reason
    mixed = build_retrieval_ledger(
        [passage("rec", "Start warfarin. Avoid apixaban.")],
        facets,
    )
    chart_mixed = chart_contradictions("Avoid warfarin.", mixed)
    assert len(chart_mixed) == 1
    assert "warfarin" in chart_mixed[0].reason
    assert "apixaban" not in chart_mixed[0].reason
    ledger_mixed = detect_contradictions(
        mixed
        + build_retrieval_ledger(
            [
                CandidatePassage(
                    chunk_id="war",
                    doc_id="war",
                    source_type=SourceType.SAFETY,
                    text="Avoid warfarin.",
                    section="Safety",
                    calibrated_score=0.90,
                    evidence_grade_score=0.95,
                )
            ],
            facets,
        )
    )
    assert len(ledger_mixed) == 1
    assert ledger_mixed[0].chunk_id_b == "war"
    assert "warfarin" in ledger_mixed[0].reason
    assert "apixaban" not in ledger_mixed[0].reason
    for chart, text in (
        ("Avoid warfarin.", "Start apixaban."),
        ("Avoid apixaban.", "Start warfarin."),
        ("Avoid warfarin.", "Consider warfarin."),
        ("Avoid warfarin.", "Warfarin 5 mg daily."),
        ("Avoid warfarin.", "Continue monitoring warfarin."),
        ("Avoid warfarin.", "Add a note about warfarin."),
        ("Avoid apixaban.", "Start warfarin. Avoid apixaban."),
    ):
        quiet = chart_contradictions(chart, build_retrieval_ledger([passage("rec", text)], facets))
        assert quiet == [], (chart, text)
    scored = chart_contradictions(
        "Avoid warfarin.",
        build_retrieval_ledger([passage("rec", "Warfarin is recommended.")], facets),
    )
    assert len(scored) == 1


def test_do_not_discontinue_warfarin_still_conflicts_with_the_warfarin_warning():
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    same = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    for claim in (
        "Do not discontinue warfarin. Apixaban is recommended.",
        "Do not cease warfarin. Apixaban is recommended.",
        "Do not interrupt warfarin. Apixaban is recommended.",
        "Do not hold warfarin. Apixaban is recommended.",
        "Do not suspend warfarin. Apixaban is recommended.",
        "Do not pause warfarin. Apixaban is recommended.",
        "Do not halt warfarin. Apixaban is recommended.",
    ):
        support = _entry("note", "guideline_concordance", claim, EvidencePolarity.SUPPORTS, grade=0.95)
        pairs = detect_contradictions([support, warning, same])
        assert any(pair.chunk_id_b == "war" and "warfarin" in pair.reason for pair in pairs), claim
        assert any(pair.chunk_id_b == "aw" and "apixaban" in pair.reason for pair in pairs), claim
        assert infer_polarity(
            _passage("keep", claim.split(".")[0] + "."),
            ClinicalFacet(name="guideline_concordance", keywords=["warfarin"]),
        ) == EvidencePolarity.SUPPORTS


def test_do_not_stop_warfarin_still_conflicts_with_the_warfarin_warning():
    support = _entry(
        "note",
        "guideline_concordance",
        "Do not stop warfarin. Apixaban is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    same = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    pairs = detect_contradictions([support, warning, same])
    assert any(pair.chunk_id_b == "war" and "warfarin" in pair.reason and "apixaban" not in pair.reason for pair in pairs)
    assert any(pair.chunk_id_b == "aw" and "apixaban" in pair.reason and "warfarin" not in pair.reason for pair in pairs)
    assert infer_polarity(
        _passage("stop", "Do not stop warfarin."),
        ClinicalFacet(name="guideline_concordance", keywords=["warfarin"]),
    ) == EvidencePolarity.SUPPORTS
    agreed = _entry(
        "agreed",
        "guideline_concordance",
        "Do not use warfarin. Apixaban is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    agreed_pairs = detect_contradictions([agreed, warning, same])
    assert all(pair.chunk_id_b != "war" for pair in agreed_pairs)
    assert any(pair.chunk_id_b == "aw" for pair in agreed_pairs)


def test_negated_caution_does_not_become_a_conflict():
    facet = ClinicalFacet(name="guideline_concordance", keywords=["apixaban"])
    negated = _passage("cpg-1", "The guideline reports no contraindications for selected adults.")
    delay = _passage("cpg-2", "Do not delay antibiotics when infection is confirmed.")
    warning = _passage("cpg-3", "Avoid apixaban when active bleeding is present.")

    assert infer_polarity(negated, facet) == EvidencePolarity.SUPPORTS
    assert infer_polarity(delay, facet) == EvidencePolarity.SUPPORTS
    assert infer_polarity(warning, facet) == EvidencePolarity.CONTRADICTS


def test_a_drug_named_after_the_claim_preview_still_conflicts():
    from app.medswin.ledger import build_retrieval_ledger

    filler = "General background on anticoagulation monitoring. " * 20
    support = _passage("cpg-late", filler + " Apixaban is recommended as treatment.")
    warning = _passage(
        "safety-late",
        filler + " Avoid apixaban. Apixaban is contraindicated.",
        SourceType.SAFETY,
    )
    support.calibrated_score = 0.9
    warning.calibrated_score = 0.9
    facets = [
        ClinicalFacet(name="guideline_concordance", keywords=["apixaban", "recommended"]),
        ClinicalFacet(name="safety_contraindications", keywords=["apixaban", "contraindicated"]),
    ]
    ledger = build_retrieval_ledger([support, warning], facets)
    assert "apixaban" in ledger[0].claims[0].claim[:80].lower()
    assert ledger[1].claims[0].claim.lower().startswith("avoid apixaban.")
    pairs = detect_contradictions(ledger)
    assert any(pair.chunk_id_a == "cpg-late" and pair.chunk_id_b == "safety-late" for pair in pairs)


def test_a_chart_dose_of_asa_pairs_with_an_aspirin_caution():
    chart = _entry(
        "chart-asa",
        "patient_applicability",
        "The chart lists ASA 100mg daily.",
        EvidencePolarity.SUPPORTS,
        grade=0.90,
    )
    caution = _entry(
        "safety-aspirin",
        "safety_contraindications",
        "Avoid aspirin when active bleeding is present.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    meeting = _entry(
        "note-meeting",
        "guideline_concordance",
        "The ASA meeting used a 100mg slide.",
        EvidencePolarity.SUPPORTS,
        grade=0.90,
    )
    pairs = detect_contradictions([chart, caution])
    assert len(pairs) == 1
    assert pairs[0].chunk_id_a == "chart-asa"
    assert "aspirin" in pairs[0].reason
    assert detect_contradictions([meeting, caution]) == []


def test_an_aspirin_abbreviation_pairs_with_aspirin():
    support = _entry(
        "cpg-aspirin",
        "guideline_concordance",
        "Aspirin is recommended for secondary prevention.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    caution = _entry(
        "safety-asa",
        "safety_contraindications",
        "Avoid ASA when active bleeding is present.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    meeting = _entry(
        "note-asa",
        "guideline_concordance",
        "The ASA meeting reviewed the trial methods.",
        EvidencePolarity.SUPPORTS,
        grade=0.90,
    )
    pairs = detect_contradictions([support, caution])
    assert len(pairs) == 1
    assert pairs[0].chunk_id_b == "safety-asa"
    assert "aspirin" in pairs[0].reason
    assert detect_contradictions([meeting, caution]) == []


def test_a_brand_name_pairs_with_the_generic_drug():
    support = _entry(
        "cpg-apixaban",
        "guideline_concordance",
        "Apixaban is recommended for nonvalvular atrial fibrillation.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    caution = _entry(
        "safety-eliquis",
        "safety_contraindications",
        "Avoid Eliquis when active bleeding is present.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    pairs = detect_contradictions([support, caution])
    assert len(pairs) == 1
    assert pairs[0].chunk_id_b == "safety-eliquis"
    assert "apixaban" in pairs[0].reason


def test_same_drug_warning_on_the_safety_facet_conflicts_with_the_guideline():
    support = _entry(
        "cpg-aha",
        "guideline_concordance",
        "Apixaban is recommended over warfarin for nonvalvular atrial fibrillation.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    same_drug = _entry(
        "safety-apixaban",
        "safety_contraindications",
        "Avoid apixaban when active pathological bleeding is present.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    other_drug = _entry(
        "safety-dabigatran",
        "safety_contraindications",
        "Avoid dabigatran when creatinine clearance is below 30.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )

    same = detect_contradictions([support, same_drug])
    different = detect_contradictions([support, other_drug])

    assert len(same) == 1
    assert same[0].facet == "guideline_concordance"
    assert same[0].reason == "Same-drug safety warning conflicts with this recommendation for apixaban."
    assert different == []


def test_a_comparison_keeps_the_other_drug_out_of_the_conflict():
    from app.medswin.ledger import chart_contradictions

    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    same = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    claims = [
        "Apixaban is recommended instead of warfarin.",
        "Use apixaban rather than warfarin.",
        "Switch from warfarin to apixaban.",
        "Change from warfarin to apixaban.",
        "Replace warfarin with apixaban.",
        "Apixaban is preferred to warfarin.",
        "Start apixaban and stop warfarin.",
    ]
    for claim in claims:
        support = _entry("note", "guideline_concordance", claim, EvidencePolarity.SUPPORTS, grade=0.95)
        pairs = detect_contradictions([support, warning, same])
        assert all(pair.chunk_id_b != "war" for pair in pairs), claim
        assert any(pair.chunk_id_b == "aw" and "apixaban" in pair.reason for pair in pairs), claim
        assert all("warfarin" not in pair.reason for pair in pairs), claim
    kept = _entry(
        "kept",
        "guideline_concordance",
        "Warfarin is recommended. Apixaban is also listed.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    held = detect_contradictions([kept, warning, same])
    assert any(pair.chunk_id_b == "war" and "warfarin" in pair.reason for pair in held)
    assert any(pair.chunk_id_b == "aw" and "apixaban" in pair.reason for pair in held)
    stopped = _entry(
        "stopped",
        "guideline_concordance",
        "Do not stop warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    assert any(pair.chunk_id_b == "war" for pair in detect_contradictions([stopped, warning]))
    chart_support = _entry(
        "note",
        "guideline_concordance",
        "Apixaban is recommended instead of warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    assert chart_contradictions("Avoid warfarin.", [chart_support]) == []
    chart_pairs = chart_contradictions("Avoid apixaban.", [chart_support])
    assert chart_pairs
    assert all("apixaban" in pair.reason for pair in chart_pairs)


def test_a_recommendation_that_cannot_use_warfarin_does_not_conflict_with_that_warning():
    cannot = _entry(
        "cannot",
        "guideline_concordance",
        "Apixaban is recommended when patients cannot use warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    prefer = _entry(
        "prefer",
        "guideline_concordance",
        "Prefer apixaban over warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    separate = _entry(
        "separate",
        "guideline_concordance",
        "Patients cannot use warfarin. Apixaban is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    same = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    only = _entry(
        "only",
        "guideline_concordance",
        "Cannot use apixaban.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    for support in (cannot, prefer, separate):
        pairs = detect_contradictions([support, warning, same])
        assert all(pair.chunk_id_b != "war" for pair in pairs)
        assert any(pair.chunk_id_b == "aw" and "apixaban" in pair.reason for pair in pairs)
        assert all("warfarin" not in pair.reason for pair in pairs)
    blocked = detect_contradictions([only, warning, same])
    assert any(pair.chunk_id_b == "aw" for pair in blocked)
    assert all(pair.chunk_id_b != "war" for pair in blocked)


def test_a_stop_order_conflicts_with_the_same_drug_recommendation():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.CPG) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str):
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note, SourceType.SAFETY), passage("other", other)],
                facets,
            )
        )

    for note in (
        "Stop warfarin.",
        "Hold warfarin.",
        "Withhold warfarin.",
        "Discontinue warfarin.",
        "Prior reaction to warfarin.",
        "Known reaction to warfarin.",
        "Cross-reactivity to warfarin.",
    ):
        pairs = pairs_for(note, "Warfarin is recommended.")
        assert len(pairs) == 1, note
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
        chart = chart_contradictions(
            note,
            build_retrieval_ledger([passage("other", "Start warfarin.")], facets),
        )
        assert len(chart) == 1, note
        assert "warfarin" in chart[0].reason
    kept = pairs_for("Do not stop warfarin.", "Avoid warfarin.")
    assert len(kept) == 1
    assert kept[0].severity == "high"
    assert "warfarin" in kept[0].reason
    for note in (
        "Hold the morning dose of warfarin.",
        "Withhold the next dose of warfarin.",
        "Stop the evening dose of warfarin.",
        "Discontinue the current dose of warfarin.",
    ):
        pairs = pairs_for(note, "Warfarin is recommended.")
        assert len(pairs) == 1, note
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        assert pairs_for(note, "Avoid warfarin.") == [], note
    assert pairs_for("Do not hold the morning dose of warfarin.", "Warfarin is recommended.") == []
    kept_dose = pairs_for("Do not hold the morning dose of warfarin.", "Avoid warfarin.")
    assert len(kept_dose) == 1
    assert "warfarin" in kept_dose[0].reason
    assert pairs_for("Hold apixaban.", "Warfarin is recommended.") == []
    tapered = "Taper off apixaban and start warfarin."
    assert pairs_for(tapered, "Warfarin is recommended.") == []
    assert pairs_for(tapered, "Avoid apixaban.") == []
    started = pairs_for(tapered, "Avoid warfarin.")
    assert len(started) == 1
    assert "warfarin" in started[0].reason
    assert "apixaban" not in started[0].reason
    stopped_other = pairs_for(tapered, "Apixaban is recommended.")
    assert len(stopped_other) == 1
    assert "apixaban" in stopped_other[0].reason
    assert "warfarin" not in stopped_other[0].reason
    assert pairs_for("Do not hold warfarin.", "Warfarin is recommended.") == []
    for note in (
        "Warfarin should be held.",
        "Warfarin should be discontinued.",
        "Warfarin should be stopped.",
        "The morning dose of warfarin should be held.",
        "Hold the patient's morning dose of warfarin.",
        "Please hold the morning dose of warfarin.",
        "Pause warfarin.",
        "Halt warfarin.",
        "Interrupt warfarin.",
        "Warfarin should be paused.",
        "Warfarin should be halted.",
        "Warfarin should be interrupted.",
        "Pause the morning dose of warfarin.",
        "Taper off warfarin.",
        "Taper the patient off warfarin.",
        "Withdraw warfarin.",
        "Withdraw the patient from warfarin.",
        "The patient was withdrawn from warfarin.",
        "Warfarin was withdrawn.",
        "Take the patient off warfarin.",
        "The patient should come off warfarin.",
        "Taper the patient from warfarin.",
        "Omit warfarin.",
        "Omit the patient from warfarin.",
        "Omit the morning dose of warfarin.",
        "The patient is no longer on warfarin.",
        "The patient is no longer taking warfarin.",
        "The patient is off warfarin.",
        "The patient is off of warfarin.",
        "Patient off warfarin.",
        "The patient is not for warfarin.",
        "Not for warfarin.",
        "The patient is not to have warfarin.",
        "Warfarin is not to be given.",
        "The patient is not charted for warfarin.",
        "The patient is not due for warfarin.",
        "The patient does not need warfarin.",
        "The patient does not require warfarin.",
        "The patient declined warfarin.",
        "The patient refused warfarin.",
        "The patient does not take warfarin.",
        "The patient does not take warfarin at home.",
        "No home warfarin.",
        "Home no warfarin.",
        "Warfarin is not at home.",
        "Warfarin not at home.",
        "The patient did not bring in warfarin.",
        "Did not bring in warfarin.",
        "The patient has not brought in warfarin.",
        "Never brought in warfarin.",
        "The patient is not bringing in warfarin.",
        "No own supply of warfarin.",
        "Not the patient's own warfarin.",
        "The patient does not have his own warfarin.",
        "Not current warfarin.",
        "No current warfarin.",
        "Not currently warfarin.",
        "Treatment: no warfarin.",
        "Therapy does not include warfarin.",
        "Not warfarin therapy.",
        "No warfarin treatment.",
        "The patient is not on warfarin.",
        "The patient is not currently on warfarin.",
        "The patient is not now on warfarin.",
        "The patient is not back on warfarin.",
        "The patient is not still on warfarin.",
        "Not on warfarin.",
        "Patient not on warfarin.",
        "The patient has never been on warfarin.",
        "The patient was never on warfarin.",
        "The patient is not on warfarin therapy.",
        "No medications include warfarin.",
        "Medications do not include warfarin.",
        "Medications include no warfarin.",
        "Usual medication no warfarin.",
        "Medications not warfarin.",
        "Webster pack does not include warfarin.",
        "Webster pack includes no warfarin.",
        "The webster pack does not contain warfarin.",
        "The patient is not taking warfarin.",
        "Not taking warfarin.",
        "Patient is not taking warfarin.",
        "The patient is not currently taking warfarin.",
        "Not currently taking warfarin.",
        "The patient is not now taking warfarin.",
        "The patient is not still taking warfarin.",
        "The patient is not receiving warfarin.",
        "Not receiving warfarin.",
        "The patient is not currently receiving warfarin.",
        "The patient is not using warfarin.",
        "Not using warfarin.",
        "The patient is not currently using warfarin.",
        "The patient does not use warfarin.",
        "The patient is not established on warfarin.",
        "Not established on warfarin.",
        "The patient is not stable on warfarin.",
        "The patient was never established on warfarin.",
        "The patient is not tolerating warfarin.",
        "Not tolerating warfarin.",
        "The patient is unable to tolerate warfarin.",
        "The patient has never tolerated warfarin.",
        "The patient is not compliant with warfarin.",
        "Not adherent to warfarin.",
        "The patient is non-compliant with warfarin.",
        "Non-adherent to warfarin.",
        "The patient has never been compliant with warfarin.",
        "Warfarin non-adherent.",
        "The patient is not anticoagulated with warfarin.",
        "Not anticoagulated with warfarin.",
        "The patient has never been anticoagulated with warfarin.",
        "Do not anticoagulate with warfarin.",
        "No anticoagulation with warfarin.",
        "Not on anticoagulation with warfarin.",
        "Anticoagulation without warfarin.",
        "The patient has no warfarin.",
        "The patient does not have warfarin.",
        "The patient has not had warfarin.",
        "The patient has never had warfarin.",
        "Warfarin is not a regular medication.",
        "Warfarin is no longer a regular medication.",
        "No longer prescribed warfarin.",
        "The patient is no longer prescribed warfarin.",
        "Warfarin is no longer prescribed.",
        "Wean off warfarin.",
        "Wean the patient off warfarin.",
        "Wean warfarin.",
        "Warfarin should be tapered off.",
    ):
        assert pairs_for(note, "Avoid warfarin.") == [], note
        pairs = pairs_for(note, "Warfarin is recommended.")
        assert len(pairs) == 1, note
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        chart = chart_contradictions(
            note,
            build_retrieval_ledger([passage("other", "Start warfarin.")], facets),
        )
        assert len(chart) == 1, note
        assert "warfarin" in chart[0].reason
    assert len(pairs_for("Do not take warfarin.", "Warfarin is recommended.")) == 1
    assert pairs_for("Do not take warfarin.", "Avoid warfarin.") == []
    dose_cut = "Taper the dose of warfarin from 5 mg to 2 mg."
    assert pairs_for(dose_cut, "Warfarin is recommended.") == []
    assert len(pairs_for(dose_cut, "Avoid warfarin.")) == 1
    assert pairs_for("Taper warfarin from 5 mg.", "Warfarin is recommended.") == []
    withdrawn = "Withdraw warfarin and start apixaban."
    assert pairs_for(withdrawn, "Avoid warfarin.") == []
    assert pairs_for(withdrawn, "Apixaban is recommended.") == []
    stopped_warfarin = pairs_for(withdrawn, "Warfarin is recommended.")
    assert len(stopped_warfarin) == 1
    assert "warfarin" in stopped_warfarin[0].reason
    assert "apixaban" not in stopped_warfarin[0].reason
    started_apixaban = pairs_for(withdrawn, "Avoid apixaban.")
    assert len(started_apixaban) == 1
    assert "apixaban" in started_apixaban[0].reason
    assert "warfarin" not in started_apixaban[0].reason
    mixed = "Hold aspirin and start warfarin."
    assert pairs_for(mixed, "Warfarin is recommended.") == []
    aspirin = pairs_for(mixed, "Aspirin is recommended.")
    assert len(aspirin) == 1
    assert aspirin[0].severity == "high"
    assert "aspirin" in aspirin[0].reason
    assert "warfarin" not in aspirin[0].reason
    ordered = pairs_for(mixed, "Avoid warfarin.")
    assert len(ordered) == 1
    assert "warfarin" in ordered[0].reason
    assert pairs_for(mixed, "Avoid aspirin.") == []
    chart_mixed = chart_contradictions(
        mixed,
        build_retrieval_ledger([passage("other", "Warfarin is recommended.")], facets),
    )
    assert chart_mixed == []
    chart_order = chart_contradictions(
        mixed,
        build_retrieval_ledger([passage("other", "Avoid warfarin.", SourceType.SAFETY)], facets),
    )
    assert len(chart_order) == 1
    assert "warfarin" in chart_order[0].reason
    for note in (
        "Warfarin should not be held.",
        "Warfarin should not be discontinued.",
        "Warfarin should not be stopped.",
        "Warfarin should not be paused.",
        "Warfarin should not be halted.",
        "Warfarin should not be interrupted.",
        "Do not pause warfarin.",
        "Do not halt warfarin.",
        "Do not interrupt warfarin.",
        "Do not taper off warfarin.",
        "Do not wean off warfarin.",
        "Do not withdraw warfarin.",
        "Do not withdraw the patient from warfarin.",
        "Warfarin should not be withdrawn.",
        "Do not take the patient off warfarin.",
        "Should not come off warfarin.",
        "Do not taper the patient from warfarin.",
        "Do not omit warfarin.",
        "Do not omit the morning dose of warfarin.",
    ):
        assert pairs_for(note, "Warfarin is recommended.") == [], note
        kept_passive = pairs_for(note, "Avoid warfarin.")
        assert len(kept_passive) == 1, note
        assert "warfarin" in kept_passive[0].reason
    continued = "Hold aspirin and continue warfarin."
    assert pairs_for(continued, "Warfarin is recommended.") == []
    assert pairs_for(continued, "Avoid aspirin.") == []
    kept_warfarin = pairs_for(continued, "Avoid warfarin.")
    assert len(kept_warfarin) == 1
    assert "warfarin" in kept_warfarin[0].reason
    assert "aspirin" not in kept_warfarin[0].reason
    held_aspirin = pairs_for(continued, "Aspirin is recommended.")
    assert len(held_aspirin) == 1
    assert "aspirin" in held_aspirin[0].reason
    assert "warfarin" not in held_aspirin[0].reason
    assert pairs_for("Sensitive to warfarin.", "Warfarin is recommended.") == []
    assert pairs_for("Increased bleeding on warfarin.", "Warfarin is recommended.") == []


def test_a_switch_away_conflicts_with_the_stopped_drug():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str):
        source = SourceType.SAFETY if other.startswith("Avoid") else SourceType.CPG
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note, SourceType.SAFETY), passage("other", other, source)],
                facets,
            )
        )

    for note in (
        "Switch from warfarin to apixaban.",
        "Switch the patient from warfarin to apixaban.",
        "Change from warfarin to apixaban.",
        "Replace warfarin with apixaban.",
    ):
        stopped = pairs_for(note, "Warfarin is recommended.")
        assert len(stopped) == 1, note
        assert stopped[0].severity == "high"
        assert "warfarin" in stopped[0].reason
        assert "apixaban" not in stopped[0].reason
        assert pairs_for(note, "Avoid warfarin.") == [], note
        assert pairs_for(note, "Apixaban is recommended.") == [], note
        ordered = pairs_for(note, "Avoid apixaban.")
        assert len(ordered) == 1, note
        assert "apixaban" in ordered[0].reason
        assert "warfarin" not in ordered[0].reason
        chart = chart_contradictions(
            note,
            build_retrieval_ledger(
                [passage("other", "Continue warfarin.", SourceType.CPG)],
                facets,
            ),
        )
        assert len(chart) == 1, note
        assert "warfarin" in chart[0].reason
        assert "apixaban" not in chart[0].reason
    assert pairs_for("Switch to apixaban.", "Warfarin is recommended.") == []
    for note in (
        "Do not switch from warfarin to apixaban.",
        "Do not change from warfarin to apixaban.",
        "Do not replace warfarin with apixaban.",
        "Should not switch the patient from warfarin to apixaban.",
    ):
        assert pairs_for(note, "Warfarin is recommended.") == [], note
        assert pairs_for(note, "Avoid apixaban.") == [], note
        kept = pairs_for(note, "Avoid warfarin.")
        assert len(kept) == 1, note
        assert "warfarin" in kept[0].reason
        assert "apixaban" not in kept[0].reason
        blocked = pairs_for(note, "Apixaban is recommended.")
        assert len(blocked) == 1, note
        assert "apixaban" in blocked[0].reason
        assert "warfarin" not in blocked[0].reason
    for note in (
        "Do not switch from warfarin.",
        "Do not change the patient from warfarin.",
        "Do not replace warfarin.",
        "Should not switch from warfarin.",
    ):
        assert pairs_for(note, "Warfarin is recommended.") == [], note
        assert pairs_for(note, "Apixaban is recommended.") == [], note
        kept_source = pairs_for(note, "Avoid warfarin.")
        assert len(kept_source) == 1, note
        assert "warfarin" in kept_source[0].reason
        assert "apixaban" not in kept_source[0].reason


def test_a_named_intolerance_conflicts_with_the_same_drug_order():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.SAFETY) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Safety",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str):
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note), passage("other", other, SourceType.CPG)],
                facets,
            )
        )

    for note in (
        "Intolerant of warfarin.",
        "Warfarin intolerance.",
        "The patient is intolerant to warfarin.",
        "Warfarin and aspirin interact.",
    ):
        pairs = pairs_for(note, "Warfarin is recommended.")
        assert len(pairs) == 1, note
        assert pairs[0].severity == "high"
        assert "warfarin" in pairs[0].reason
        assert "apixaban" not in pairs[0].reason
    aspirin = pairs_for("Warfarin and aspirin interact.", "Aspirin is recommended.")
    assert len(aspirin) == 1
    assert "aspirin" in aspirin[0].reason
    assert "warfarin" not in aspirin[0].reason
    for note in (
        "Not intolerant of warfarin.",
        "No warfarin intolerance.",
        "No known drug allergies.",
        "Sensitive to warfarin.",
        "Increased bleeding on warfarin.",
    ):
        assert pairs_for(note, "Warfarin is recommended.") == [], note


def test_a_named_allergy_conflicts_with_the_same_drug_order():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.SAFETY) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Safety",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str):
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note), passage("other", other, SourceType.CPG)],
                facets,
            )
        )

    for note in (
        "Allergic to warfarin.",
        "The patient is allergic to warfarin.",
        "Warfarin allergy.",
        "History of warfarin allergy.",
        "Anaphylaxis to warfarin.",
        "Hypersensitivity to warfarin.",
        "Adverse reaction to warfarin.",
        "Warfarin toxicity.",
        "Interaction with warfarin.",
    ):
        for other in ("Start warfarin.", "Warfarin is recommended."):
            pairs = pairs_for(note, other)
            assert len(pairs) == 1, (note, other)
            assert pairs[0].severity == "high"
            assert "warfarin" in pairs[0].reason
            assert "apixaban" not in pairs[0].reason
        chart = chart_contradictions(
            note,
            build_retrieval_ledger([passage("other", "Warfarin is recommended.", SourceType.CPG)], facets),
        )
        assert len(chart) == 1, note
        assert "warfarin" in chart[0].reason
        assert chart[0].chunk_id_b == "patient-chart"
    for note in (
        "No allergy to warfarin.",
        "Not allergic to warfarin.",
        "Denies warfarin allergy.",
        "The patient has a peanut allergy.",
        "Add warfarin to the allergy list.",
    ):
        assert pairs_for(note, "Warfarin is recommended.") == [], note
        assert pairs_for(note, "Start warfarin.") == [], note
    rhinitis = build_retrieval_ledger(
        [passage("note", "Allergic rhinitis. Start warfarin.", SourceType.CPG)],
        facets,
    )
    blocked = detect_contradictions(
        rhinitis + build_retrieval_ledger([passage("war", "Avoid warfarin.")], facets)
    )
    assert any("warfarin" in pair.reason for pair in blocked)
    assert all("apixaban" not in pair.reason for pair in blocked)


def test_a_different_drug_does_not_raise_an_interaction():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.SAFETY) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Safety",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str):
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note), passage("other", other, SourceType.CPG)],
                facets,
            )
        )

    assert pairs_for("Avoid aspirin.", "Start warfarin.") == []
    assert pairs_for("The patient takes aspirin.", "Start warfarin.") == []
    assert pairs_for("Allergic to penicillin.", "Start amoxicillin.") == []
    warning = build_retrieval_ledger([passage("war", "Avoid warfarin.")], facets)
    assert chart_contradictions("Takes aspirin.", warning) == []
    assert chart_contradictions("Allergic to penicillin.", warning) == []
    same = pairs_for("Allergic to warfarin.", "Start warfarin.")
    assert len(same) == 1
    assert "warfarin" in same[0].reason


def test_an_order_after_a_contraindication_keeps_that_order():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.CPG) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str, source: SourceType = SourceType.CPG):
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note), passage("other", other, source)],
                facets,
            )
        )

    def drugs(pairs):
        return [(pair.severity, "warfarin" in pair.reason, "apixaban" in pair.reason) for pair in pairs]

    for note in (
        "If apixaban is contraindicated, start warfarin.",
        "When apixaban is contraindicated, start warfarin.",
        "Apixaban is contraindicated, so start warfarin.",
    ):
        assert drugs(pairs_for(note, "Avoid warfarin.", SourceType.SAFETY)) == [("high", True, False)], note
        assert pairs_for(note, "Avoid apixaban.", SourceType.SAFETY) == [], note
        assert pairs_for(note, "Warfarin is recommended.") == [], note
        assert drugs(pairs_for(note, "Apixaban is recommended.")) == [("high", False, True)], note
        chart = chart_contradictions(
            "Avoid warfarin.",
            build_retrieval_ledger([passage("note", note)], facets),
        )
        assert len(chart) == 1, note
        assert chart[0].severity == "high"
        assert "warfarin" in chart[0].reason
        assert "apixaban" not in chart[0].reason
    held = "If apixaban is contraindicated, do not start warfarin."
    assert pairs_for(held, "Avoid warfarin.", SourceType.SAFETY) == []
    assert drugs(pairs_for(held, "Warfarin is recommended.")) == [("high", True, False)]
    assert drugs(pairs_for(held, "Apixaban is recommended.")) == [("high", False, True)]


def test_a_qualifier_does_not_warn_the_other_drug():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.CPG) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str, source: SourceType = SourceType.CPG):
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note), passage("other", other, source)],
                facets,
            )
        )

    def drugs(pairs):
        return [(pair.severity, "warfarin" in pair.reason, "apixaban" in pair.reason) for pair in pairs]

    for note in (
        "Start warfarin unless the patient takes apixaban.",
        "Start warfarin except in patients on apixaban.",
    ):
        assert drugs(pairs_for(note, "Avoid warfarin.", SourceType.SAFETY)) == [( "high", True, False)]
        assert pairs_for(note, "Avoid apixaban.", SourceType.SAFETY) == []
        assert drugs(pairs_for(note, "Warfarin is recommended.")) == [("low", True, False)]
        assert pairs_for(note, "Apixaban is recommended.") == []
    caution = "Use warfarin with caution in patients on apixaban."
    assert pairs_for(caution, "Avoid warfarin.", SourceType.SAFETY) == []
    assert pairs_for(caution, "Avoid apixaban.", SourceType.SAFETY) == []
    assert drugs(pairs_for(caution, "Warfarin is recommended.")) == [("low", True, False)]
    assert pairs_for(caution, "Apixaban is recommended.") == []
    for note in (
        "Start warfarin when apixaban is contraindicated.",
        "Prefer warfarin when apixaban is not recommended.",
        "Initiate warfarin only if apixaban is contraindicated.",
    ):
        assert drugs(pairs_for(note, "Avoid warfarin.", SourceType.SAFETY)) == [("high", True, False)], note
        assert pairs_for(note, "Avoid apixaban.", SourceType.SAFETY) == [], note
        assert pairs_for(note, "Warfarin is recommended.") == [], note
        assert drugs(pairs_for(note, "Apixaban is recommended.")) == [("high", False, True)], note
    both = "Warfarin and apixaban are contraindicated."
    assert pairs_for(both, "Avoid warfarin.", SourceType.SAFETY) == []
    assert drugs(pairs_for(both, "Warfarin is recommended.")) == [("high", True, False)]
    assert drugs(pairs_for(both, "Apixaban is recommended.")) == [("high", False, True)]


def test_an_order_before_a_rejected_drug_keeps_that_order():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("Which dose?", QuerySpec(canonical_terms=["dose"]))

    def passage(chunk_id: str, text: str, source: SourceType = SourceType.CPG) -> CandidatePassage:
        return CandidatePassage(
            chunk_id=chunk_id,
            doc_id=chunk_id,
            source_type=source,
            text=text,
            section="Recommendations",
            calibrated_score=0.90,
            evidence_grade_score=0.95,
        )

    def pairs_for(note: str, other: str, source: SourceType = SourceType.CPG):
        return detect_contradictions(
            build_retrieval_ledger(
                [passage("note", note), passage("other", other, source)],
                facets,
            )
        )

    for note in (
        "Start warfarin for patients who should not take apixaban.",
        "Give warfarin to patients who should not take apixaban.",
    ):
        blocked = pairs_for(note, "Avoid warfarin.", SourceType.SAFETY)
        assert len(blocked) == 1, note
        assert blocked[0].severity == "high"
        assert "warfarin" in blocked[0].reason
        assert "apixaban" not in blocked[0].reason
        assert pairs_for(note, "Avoid apixaban.", SourceType.SAFETY) == []
        assert pairs_for(note, "Warfarin is recommended.") == []
        kept = pairs_for(note, "Apixaban is recommended.")
        assert len(kept) == 1
        assert "apixaban" in kept[0].reason
        assert "warfarin" not in kept[0].reason
        chart = chart_contradictions("Avoid warfarin.", build_retrieval_ledger([passage("note", note)], facets))
        assert len(chart) == 1
        assert chart[0].chunk_id_b == "patient-chart"
        assert "warfarin" in chart[0].reason
        assert "apixaban" not in chart[0].reason
    reverse = "Start apixaban for patients who should not take warfarin."
    apixaban_block = pairs_for(reverse, "Avoid apixaban.", SourceType.SAFETY)
    assert len(apixaban_block) == 1
    assert "apixaban" in apixaban_block[0].reason
    assert "warfarin" not in apixaban_block[0].reason
    assert pairs_for(reverse, "Avoid warfarin.", SourceType.SAFETY) == []
    assert pairs_for(reverse, "Apixaban is recommended.") == []
    warfarin_block = pairs_for(reverse, "Warfarin is recommended.")
    assert len(warfarin_block) == 1
    assert "warfarin" in warfarin_block[0].reason
    later = "Patients who should not take warfarin should start apixaban."
    assert pairs_for(later, "Avoid warfarin.", SourceType.SAFETY) == []
    later_pairs = pairs_for(later, "Avoid apixaban.", SourceType.SAFETY)
    assert len(later_pairs) == 1
    assert "apixaban" in later_pairs[0].reason
    assert pairs_for("Do not start warfarin.", "Avoid warfarin.", SourceType.SAFETY) == []
    still = pairs_for("Warfarin should not be used.", "Warfarin is recommended.")
    assert len(still) == 1
    assert "warfarin" in still[0].reason


def test_a_caution_clause_in_the_recommendation_does_not_conflict_with_that_warning():
    support = _entry(
        "note",
        "guideline_concordance",
        "Apixaban is recommended for patients who should not take warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    same = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    later = _entry(
        "later",
        "guideline_concordance",
        "Patients who should not take warfarin can use apixaban.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    pairs = detect_contradictions([support, warning, same])
    assert all(pair.chunk_id_b != "war" for pair in pairs)
    assert any(pair.chunk_id_b == "aw" and "apixaban" in pair.reason for pair in pairs)
    assert all("warfarin" not in pair.reason for pair in pairs)
    later_pairs = detect_contradictions([later, warning, same])
    assert all(pair.chunk_id_b != "war" for pair in later_pairs)
    assert any(pair.chunk_id_b == "aw" for pair in later_pairs)


def test_a_warning_sentence_in_the_recommendation_does_not_conflict_with_that_warning():
    support = _entry(
        "note",
        "guideline_concordance",
        "Apixaban is recommended. Do not use warfarin.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    same = _entry(
        "aw",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    qualifier = _entry(
        "qual",
        "safety_contraindications",
        "Use apixaban with caution.",
        EvidencePolarity.QUALIFIES,
        grade=0.80,
    )
    pairs = detect_contradictions([support, warning, same, qualifier])
    assert all(pair.chunk_id_b != "war" for pair in pairs)
    assert any(pair.chunk_id_b == "aw" and pair.severity == "high" for pair in pairs)
    assert any(pair.chunk_id_b == "qual" and pair.severity == "low" for pair in pairs)
    assert all("warfarin" not in pair.reason for pair in pairs)
    assert all("apixaban" in pair.reason for pair in pairs)


def test_a_long_specialist_quote_does_not_inherit_a_later_warning():
    body = "Apixaban is recommended for stroke prevention in atrial fibrillation. " * 8
    passage = _passage("note", body + "Avoid warfarin.")
    passage.calibrated_score = 0.90
    facet = ClinicalFacet(name="guideline_concordance", keywords=["apixaban", "recommended"])
    score_passage_facets(passage, [facet])
    ledger = build_retrieval_ledger([passage], [facet])
    quote = passage.text[:320]
    assert "warfarin" not in quote.lower()
    assert len(quote) >= 280
    batch = AgentClaimBatch(
        agent_id="guideline",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim=quote,
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="note",
                confidence=0.80,
                agent_id="guideline",
            )
        ],
    )
    merged = merge_agent_claims(ledger, [batch], [passage])
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    assert detect_contradictions([*merged, warning]) == []


def test_a_specialist_claim_does_not_inherit_the_other_drug_in_the_note():
    passage = _passage("note", "Apixaban is recommended. Avoid warfarin.")
    passage.calibrated_score = 0.90
    facet = ClinicalFacet(name="guideline_concordance", keywords=["apixaban", "recommended"])
    score_passage_facets(passage, [facet])
    ledger = build_retrieval_ledger([passage], [facet])
    batch = AgentClaimBatch(
        agent_id="guideline",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Apixaban is recommended.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="note",
                confidence=0.80,
                agent_id="guideline",
            )
        ],
    )
    merged = merge_agent_claims(ledger, [batch], [passage])
    warning = _entry(
        "war",
        "safety_contraindications",
        "Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    assert detect_contradictions([*merged, warning]) == []

    same_drug = _entry(
        "safety-apixaban",
        "safety_contraindications",
        "Avoid apixaban.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    pairs = detect_contradictions([*merged, same_drug])
    assert pairs
    assert all("apixaban" in pair.reason for pair in pairs)
    assert all("warfarin" not in pair.reason for pair in pairs)


def test_a_mixed_note_keeps_the_recommendation_and_the_warning():
    from app.schemas.enums import SourceType

    passage = CandidatePassage(
        chunk_id="note",
        doc_id="note",
        source_type=SourceType.LIT,
        text="Apixaban is recommended. Avoid warfarin.",
        calibrated_score=0.90,
    )
    facets = [
        ClinicalFacet(name="guideline_concordance", keywords=["apixaban", "recommended"], source_policy="LIT"),
        ClinicalFacet(name="safety_contraindications", keywords=["avoid", "warfarin"], source_policy="SAFETY"),
    ]
    ledger = build_retrieval_ledger([passage], facets)
    polarities = {claim.polarity for claim in ledger[0].claims}
    assert EvidencePolarity.SUPPORTS in polarities
    assert EvidencePolarity.CONTRADICTS in polarities or EvidencePolarity.SAFETY in polarities

    support = _entry(
        "cpg",
        "guideline_concordance",
        "Guideline recommendation supports apixaban.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    support.text = "Guideline recommendation supports apixaban."
    assert detect_contradictions([*ledger, support]) == []

    warfarin = _entry(
        "war",
        "guideline_concordance",
        "Warfarin is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    warfarin.text = "Warfarin is recommended."
    pairs = detect_contradictions([*ledger, warfarin])
    assert pairs
    assert all("warfarin" in pair.reason for pair in pairs)
    assert all("apixaban" not in pair.reason for pair in pairs)

    history = CandidatePassage(
        chunk_id="history",
        doc_id="history",
        source_type=SourceType.LIT,
        text="The clinic visit was routine. Avoid warfarin.",
        calibrated_score=0.90,
    )
    history_ledger = build_retrieval_ledger([history], facets)
    assert EvidencePolarity.SUPPORTS not in {claim.polarity for claim in history_ledger[0].claims}


def test_a_recommendation_does_not_cover_the_safety_facet():
    from app.schemas.enums import SourceType
    from app.scoring.coverage import compute_facet_coverage

    passage = CandidatePassage(
        chunk_id="note",
        doc_id="note",
        source_type=SourceType.LIT,
        text="Warfarin is recommended. Use apixaban with caution.",
        calibrated_score=1.0,
        metadata={"evidence_grade": {"label": "guideline", "score": 1.0, "source_reliability": 1.0}},
    )
    facets = [
        ClinicalFacet(
            name="safety_contraindications",
            keywords=["caution", "apixaban"],
            source_policy="SAFETY",
            required=True,
            threshold=0.70,
        )
    ]
    ledger = build_retrieval_ledger([passage], facets)
    safety_claims = [claim for claim in ledger[0].claims if claim.facet == "safety_contraindications"]
    assert safety_claims
    assert all(claim.polarity != EvidencePolarity.SUPPORTS for claim in safety_claims)
    assert all("warfarin is recommended" not in claim.claim.lower() for claim in safety_claims)
    coverage = compute_facet_coverage(facets, ledger)
    assert coverage[0].status != "satisfied"


def test_a_caution_qualifier_stays_low_when_the_note_recommends_another_drug():
    from app.schemas.enums import SourceType

    passage = CandidatePassage(
        chunk_id="note",
        doc_id="note",
        source_type=SourceType.LIT,
        text="Warfarin is recommended. Use apixaban with caution.",
        calibrated_score=0.95,
    )
    facets = [
        ClinicalFacet(
            name="guideline_concordance",
            keywords=["warfarin", "recommended", "apixaban"],
            source_policy="LIT",
        )
    ]
    ledger = build_retrieval_ledger([passage], facets)
    polarities = {claim.polarity for claim in ledger[0].claims}
    assert EvidencePolarity.SUPPORTS in polarities
    assert EvidencePolarity.QUALIFIES in polarities
    assert EvidencePolarity.CONTRADICTS not in polarities
    grade = EvidenceGrade(score=0.95)
    apixaban = EvidenceLedgerEntry(
        chunk_id="cpg",
        doc_id="cpg",
        source_type=SourceType.CPG,
        evidence_grade=grade,
        text="Apixaban is recommended.",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Apixaban is recommended.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="cpg",
                evidence_grade=grade,
            )
        ],
    )
    pairs = detect_contradictions([*ledger, apixaban])
    assert len(pairs) == 1
    assert pairs[0].severity == "low"
    assert "apixaban" in pairs[0].reason
    warfarin = apixaban.model_copy(deep=True)
    warfarin.chunk_id = "war"
    warfarin.doc_id = "war"
    warfarin.text = "Warfarin is recommended."
    warfarin.claims[0].chunk_id = "war"
    warfarin.claims[0].claim = "Warfarin is recommended."
    assert detect_contradictions([*ledger, warfarin]) == []


def test_a_warfarin_warning_does_not_conflict_with_the_apixaban_sentence():
    from app.schemas.enums import SourceType

    passage = CandidatePassage(
        chunk_id="note",
        doc_id="note",
        source_type=SourceType.LIT,
        text="Apixaban is recommended. Avoid warfarin.",
        calibrated_score=0.90,
    )
    facets = [
        ClinicalFacet(name="guideline_concordance", keywords=["apixaban", "recommended"], source_policy="LIT"),
    ]
    ledger = build_retrieval_ledger([passage], facets)
    grade = EvidenceGrade(score=0.95)
    warfarin = EvidenceLedgerEntry(
        chunk_id="ext",
        doc_id="ext",
        source_type=SourceType.SAFETY,
        evidence_grade=grade,
        text="Avoid warfarin.",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Avoid warfarin.",
                polarity=EvidencePolarity.CONTRADICTS,
                chunk_id="ext",
                evidence_grade=grade,
            )
        ],
    )
    assert detect_contradictions([*ledger, warfarin]) == []
    apixaban = warfarin.model_copy(deep=True)
    apixaban.text = "Avoid apixaban."
    apixaban.claims[0].claim = "Avoid apixaban."
    pairs = detect_contradictions([*ledger, apixaban])
    assert len(pairs) == 1
    assert "apixaban" in pairs[0].reason
    assert "warfarin" not in pairs[0].reason


def test_a_chart_warfarin_warning_does_not_block_the_apixaban_recommendation():
    from app.schemas.enums import SourceType

    passage = CandidatePassage(
        chunk_id="note",
        doc_id="note",
        source_type=SourceType.LIT,
        text="Apixaban is recommended. Avoid warfarin.",
        calibrated_score=0.90,
    )
    facets = [
        ClinicalFacet(name="guideline_concordance", keywords=["apixaban", "recommended"], source_policy="LIT"),
        ClinicalFacet(name="safety_contraindications", keywords=["avoid", "warfarin"], source_policy="SAFETY"),
    ]
    ledger = build_retrieval_ledger([passage], facets)
    assert chart_contradictions("Avoid warfarin.", ledger) == []
    pairs = chart_contradictions("Avoid apixaban.", ledger)
    assert len(pairs) == 1
    assert "apixaban" in pairs[0].reason
    assert "warfarin" not in pairs[0].reason.split("|", 1)[-1]


def test_a_warfarin_caution_does_not_block_an_apixaban_recommendation():
    support = _entry(
        "cpg",
        "guideline_concordance",
        "Guideline recommendation supports apixaban.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    support.text = "Guideline recommendation supports apixaban."
    mixed = _entry(
        "note",
        "safety_contraindications",
        "Apixaban is recommended. Avoid warfarin.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    mixed.text = "Apixaban is recommended. Avoid warfarin."
    assert detect_contradictions([support, mixed]) == []

    warfarin = _entry(
        "war",
        "guideline_concordance",
        "Warfarin is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    warfarin.text = "Warfarin is recommended."
    pairs = detect_contradictions([warfarin, mixed])
    assert len(pairs) == 1
    assert "warfarin" in pairs[0].reason
    assert "apixaban" not in pairs[0].reason


def test_monitoring_does_not_qualify_the_same_drug():
    facet = ClinicalFacet(name="guideline_concordance", keywords=["metformin"])
    support = _passage("cpg", "Metformin is recommended for type 2 diabetes.")
    monitor = _passage("lab", "Laboratory monitoring is recommended during metformin treatment.")
    caution = _passage("ckd", "Use metformin with caution in CKD.")
    precaution = _passage("safe", "Take precautions with metformin when the eGFR is low.")
    exceptional = _passage("trial", "Metformin has an exceptional effect in this trial.")
    support.calibrated_score = 0.9
    monitor.calibrated_score = 0.9
    ledger = build_retrieval_ledger([support, monitor], [facet])
    assert infer_polarity(monitor, facet) == EvidencePolarity.SUPPORTS
    assert infer_polarity(exceptional, facet) == EvidencePolarity.SUPPORTS
    assert infer_polarity(caution, facet) == EvidencePolarity.QUALIFIES
    assert infer_polarity(precaution, facet) == EvidencePolarity.QUALIFIES
    assert detect_contradictions(ledger) == []


def test_a_low_caution_is_named_when_the_gate_abstains():
    from app.medswin.abstain import insufficient_answer
    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import PolicyDecision

    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="A caution qualifies the recommendation.",
        contradictions=[
            ContradictionPair(
                facet="guideline_concordance",
                chunk_id_a="cpg",
                chunk_id_b="caution",
                severity="low",
                reason="Same-drug caution qualifies this recommendation.",
            )
        ],
    )
    text = insufficient_answer("Which dose?", decision)
    assert "unresolved caution" in text.lower()
    assert "high-severity" not in text.lower()
    clear = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="Missing evidence.",
    )
    assert "unresolved caution" not in insufficient_answer("Which dose?", clear).lower()
    from app.schemas.enums import SourceType

    named = insufficient_answer(
        "Which dose?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Avoid apixaban.",
            )
        ],
    )
    assert "apixaban" in named.lower()
    decision.unresolved_critical_conflicts = True
    decision.contradictions[0].severity = "high"
    high_text = insufficient_answer(
        "Which dose?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Avoid apixaban.",
            )
        ],
    )
    assert "high-severity" in high_text.lower()
    assert "apixaban" in high_text.lower()
    assert "Avoid apixaban." in high_text
    off_topic = insufficient_answer(
        "What is this pneumonia patient's CURB-65 score?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Brain shift is a contraindication to LP, whether CSF pressure is raised or not.",
            )
        ],
    )
    assert "contraindication to LP" not in off_topic
    long_text = insufficient_answer(
        "Which dose?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="The patient has a long history of clinic visits. Avoid apixaban.",
            )
        ],
    )
    assert "Avoid apixaban." in long_text
    assert "clinic visits" not in long_text
    fragment = insufficient_answer(
        "What is this pneumonia patient's CURB-65 score?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Use CURB-65 with caution, and antibiotics should not be delayed.",
            )
        ],
    )
    assert "Use CURB-65 with caution, should not be delayed." not in fragment
    assert "Use CURB-65 with caution" in fragment
    clipped_end = insufficient_answer(
        "What is this pneumonia patient's CURB-65 score?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Use CURB-65 with caution,.",
            )
        ],
    )
    assert "Use CURB-65 with caution,." not in clipped_end
    dangling = insufficient_answer(
        "What is this patient's CURB-65 score?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Current studies in the literature do not suggest a role for.",
            )
        ],
    )
    assert "do not suggest a role for." not in dangling
    comma_cut = insufficient_answer(
        "What is this pneumonia patient's CURB-65 score?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Use CURB-65 with caution,",
            )
        ],
    )
    assert "Use CURB-65 with caution,." not in comma_cut
    continued = insufficient_answer(
        "What is this pneumonia patient's CURB-65 score?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text=(
                    "Use CURB-65 with caution, Death following delayed "
                    "antibiotics is feared by physicians."
                ),
            )
        ],
    )
    assert "Use CURB-65 with caution,." not in continued
    assert "Death following delayed antibiotics" in continued
    dangling_cut = insufficient_answer(
        "What is this patient's CURB-65 score?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text=(
                    "Current studies in the literature do not suggest a role for "
                    "CURB-65 alone."
                ),
            )
        ],
    )
    assert "do not suggest a role for." not in dangling_cut
    assert "CURB-65 alone" in dangling_cut
    mixed_source = insufficient_answer(
        "Which dose?",
        decision,
        passages=[
            CandidatePassage(
                chunk_id="cpg",
                doc_id="doc-cpg",
                source_type=SourceType.CPG,
                text="Guideline recommendation supports apixaban. Take precautions with the monitoring plan.",
            ),
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Avoid apixaban.",
            ),
        ],
    )
    assert "Avoid apixaban." in mixed_source
    assert "monitoring plan" not in mixed_source
    from app.medswin.ledger import PATIENT_CHART_ID

    chart_decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="Unresolved evidence conflicts for apixaban need clinician review.",
        unresolved_critical_conflicts=True,
        contradictions=[
            ContradictionPair(
                facet="guideline_concordance",
                chunk_id_a="cpg",
                chunk_id_b=PATIENT_CHART_ID,
                severity="high",
                reason=(
                    "Chart caution: Avoid apixaban. | "
                    "Same-drug safety warning conflicts with this recommendation for apixaban."
                ),
            )
        ],
    )
    chart_text = insufficient_answer("Which dose?", chart_decision)
    assert "Chart caution: Avoid apixaban." in chart_text
    medium_decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="An unresolved caution conflicts with apixaban.",
        contradictions=[
            ContradictionPair(
                facet="guideline_concordance",
                chunk_id_a="cpg",
                chunk_id_b="caution",
                severity="medium",
                reason="Same-drug safety warning conflicts with this recommendation for apixaban.",
            )
        ],
    )
    medium_text = insufficient_answer(
        "Which dose?",
        medium_decision,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Avoid apixaban.",
            )
        ],
    )
    assert "conflicts with apixaban" in medium_text.lower()
    assert "qualifies" not in medium_text.lower()
    mixed = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="An unresolved caution conflicts with apixaban.",
        contradictions=[
            ContradictionPair(
                facet="guideline_concordance",
                chunk_id_a="cpg",
                chunk_id_b="caution",
                severity="medium",
                reason="Same-drug safety warning conflicts with this recommendation for apixaban.",
            ),
            ContradictionPair(
                facet="guideline_concordance",
                chunk_id_a="cpg",
                chunk_id_b="qualify",
                severity="low",
                reason="Same-drug caution qualifies this recommendation for metformin.",
            ),
        ],
    )
    mixed_text = insufficient_answer(
        "Which dose?",
        mixed,
        passages=[
            CandidatePassage(
                chunk_id="caution",
                doc_id="doc-caution",
                source_type=SourceType.SAFETY,
                text="Avoid apixaban.",
            ),
            CandidatePassage(
                chunk_id="qualify",
                doc_id="doc-qualify",
                source_type=SourceType.CPG,
                text="Use metformin with caution.",
            ),
        ],
    )
    assert "conflicts with apixaban" in mixed_text.lower()
    assert "qualifies metformin" in mixed_text.lower()
    assert "qualifies apixaban" not in mixed_text.lower()


def test_two_safety_warnings_do_not_conflict():
    warning = _entry(
        "warn",
        "safety_contraindications",
        "Avoid apixaban when bleeding is active.",
        EvidencePolarity.SAFETY,
        grade=0.95,
    )
    other_warning = _entry(
        "clash",
        "safety_contraindications",
        "Apixaban is contraindicated in active bleeding.",
        EvidencePolarity.CONTRADICTS,
        grade=0.95,
    )
    unrelated = _entry(
        "other",
        "guideline_concordance",
        "Metformin is first-line.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    assert detect_contradictions([warning, other_warning, unrelated]) == []

    recommendation = _entry(
        "apix",
        "guideline_concordance",
        "Apixaban is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    pairs = detect_contradictions([warning, other_warning, recommendation])
    assert {pair.chunk_id_a for pair in pairs} == {"apix"}
    assert {pair.chunk_id_b for pair in pairs} == {"warn", "clash"}
    assert {pair.severity for pair in pairs} == {"high"}

    same_facet = _entry(
        "rec",
        "safety_contraindications",
        "Apixaban is appropriate.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    direct = detect_contradictions([same_facet, other_warning])
    assert len(direct) == 1
    assert direct[0].chunk_id_a == "rec"
    assert direct[0].chunk_id_b == "clash"
    assert direct[0].severity == "high"


def test_a_caution_qualifier_does_not_conflict_with_an_avoid():
    qualifier = _entry(
        "qual",
        "guideline_concordance",
        "Use apixaban with caution.",
        EvidencePolarity.QUALIFIES,
        grade=0.95,
    )
    avoid = _entry(
        "avoid",
        "guideline_concordance",
        "Avoid apixaban when bleeding is active.",
        EvidencePolarity.CONTRADICTS,
        grade=0.95,
    )
    other = _entry(
        "other",
        "guideline_concordance",
        "Metformin is first-line.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    pairs = detect_contradictions([qualifier, avoid, other])
    assert pairs == []

    recommendation = _entry(
        "apix",
        "guideline_concordance",
        "Apixaban is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.95,
    )
    named = detect_contradictions([qualifier, avoid, recommendation])
    assert [pair.chunk_id_a for pair in named] == ["apix", "apix"]
    assert {pair.severity for pair in named} == {"high", "low"}
    assert any(pair.chunk_id_b == "avoid" and pair.severity == "high" for pair in named)
    assert any(pair.chunk_id_b == "qual" and pair.severity == "low" for pair in named)


def test_same_drug_caution_qualifies_the_recommendation():
    support = _entry(
        "cpg-apixaban",
        "guideline_concordance",
        "Apixaban is recommended for nonvalvular atrial fibrillation.",
        EvidencePolarity.SUPPORTS,
        grade=0.90,
    )
    caution = _entry(
        "safety-ckd",
        "safety_contraindications",
        "Use apixaban with caution in CKD.",
        EvidencePolarity.QUALIFIES,
        grade=0.80,
    )
    other = _entry(
        "safety-dabi",
        "safety_contraindications",
        "Use dabigatran with caution when clearance is low.",
        EvidencePolarity.QUALIFIES,
        grade=0.80,
    )
    same = detect_contradictions([support, caution])
    different = detect_contradictions([support, other])
    assert len(same) == 1
    assert same[0].severity == "low"
    assert same[0].chunk_id_b == "safety-ckd"
    assert same[0].reason == "Same-drug caution qualifies this recommendation for apixaban."
    assert different == []


def test_a_stored_support_label_does_not_hide_an_avoid_sentence():
    facet = ClinicalFacet(name="guideline_concordance", keywords=["apixaban"], required=True, threshold=0.70)
    caution = _passage("caut", "Avoid apixaban. Apixaban is contraindicated.")
    caution.metadata = {"polarity": "supports"}
    caution.calibrated_score = 0.95
    caution.evidence_grade_score = 0.95
    labelled = _passage("note", "Apixaban is discussed in this background note.")
    labelled.metadata = {"polarity": "irrelevant"}
    labelled.calibrated_score = 0.95
    labelled.evidence_grade_score = 0.95
    assert infer_polarity(caution, facet) == EvidencePolarity.CONTRADICTS
    assert infer_polarity(labelled, facet) == EvidencePolarity.IRRELEVANT
    caution_row = compute_facet_coverage([facet], build_retrieval_ledger([caution], [facet]))[0]
    labelled_row = compute_facet_coverage([facet], build_retrieval_ledger([labelled], [facet]))[0]
    assert caution_row.coverage_probability == 0.0
    assert caution_row.supporting_chunk_ids == []
    assert labelled_row.coverage_probability == 0.0
    assert labelled_row.supporting_chunk_ids == []


def test_a_precaution_alone_does_not_cover_the_facet():
    facet = ClinicalFacet(
        name="guideline_concordance",
        keywords=["apixaban"],
        required=True,
        threshold=0.70,
    )
    precaution = _passage(
        "safety-ckd",
        "Use apixaban with caution in CKD.",
        source_type=SourceType.CPG,
    )
    precaution.calibrated_score = 0.95
    precaution.evidence_grade_score = 0.95
    recommendation = _passage(
        "cpg-apixaban",
        "Apixaban is recommended for nonvalvular atrial fibrillation.",
        source_type=SourceType.CPG,
    )
    recommendation.calibrated_score = 0.95
    recommendation.evidence_grade_score = 0.95
    caution_only = compute_facet_coverage([facet], build_retrieval_ledger([precaution], [facet]))
    supported = compute_facet_coverage([facet], build_retrieval_ledger([recommendation], [facet]))
    assert caution_only[0].coverage_probability == 0.0
    assert caution_only[0].supporting_chunk_ids == []
    assert "safety-ckd" in caution_only[0].contradicting_chunk_ids
    assert supported[0].coverage_probability > 0.0
    assert supported[0].supporting_chunk_ids == ["cpg-apixaban"]


def test_critic_must_cite_both_chunks_before_a_medium_conflict_clears():
    pair = ContradictionPair(
        facet="guideline_concordance",
        chunk_id_a="cpg-1",
        chunk_id_b="lit-1",
        severity="medium",
        reason="test",
        grade_a=0.70,
        grade_b=0.38,
    )
    note_only = adjudicate_contradictions(
        [pair.model_copy(deep=True)],
        [AgentClaimBatch(agent_id="critic", notes=["This evidence is outdated."])],
    )
    cited = adjudicate_contradictions(
        [pair.model_copy(deep=True)],
        [
            AgentClaimBatch(
                agent_id="critic",
                claims=[
                    EvidenceClaim(facet="guideline_concordance", claim="cpg-1 is outdated", polarity=EvidencePolarity.CONTRADICTS, chunk_id="cpg-1"),
                    EvidenceClaim(facet="guideline_concordance", claim="lit-1 is outdated", polarity=EvidencePolarity.CONTRADICTS, chunk_id="lit-1"),
                ],
            )
        ],
    )
    high = pair.model_copy(deep=True)
    high.severity = "high"
    high_result = adjudicate_contradictions(
        [high],
        [
            AgentClaimBatch(
                agent_id="critic",
                claims=[
                    EvidenceClaim(facet="guideline_concordance", claim="cpg-1 is outdated", polarity=EvidencePolarity.CONTRADICTS, chunk_id="cpg-1"),
                    EvidenceClaim(facet="guideline_concordance", claim="lit-1 is outdated", polarity=EvidencePolarity.CONTRADICTS, chunk_id="lit-1"),
                ],
            )
        ],
    )

    assert note_only[0].resolved is False
    assert cited[0].resolved is True
    assert high_result[0].resolved is False


def test_a_repeated_draft_does_not_clear_the_conflict():
    pair = ContradictionPair(
        facet="guideline_concordance",
        chunk_id_a="cpg-1",
        chunk_id_b="lit-1",
        severity="medium",
        reason="test",
        grade_a=0.70,
        grade_b=0.38,
    )
    repeated = adjudicate_contradictions(
        [pair.model_copy(deep=True)],
        [
            AgentClaimBatch(
                agent_id="guideline",
                claims=[
                    EvidenceClaim(
                        facet="guideline_concordance",
                        claim="Apixaban is recommended.",
                        polarity=EvidencePolarity.SUPPORTS,
                        chunk_id="cpg-1",
                    )
                ],
            ),
            AgentClaimBatch(
                agent_id="critic",
                claims=[
                    EvidenceClaim(
                        facet="guideline_concordance",
                        claim="Apixaban is recommended.",
                        polarity=EvidencePolarity.SUPPORTS,
                        chunk_id="cpg-1",
                    )
                ],
            ),
        ],
    )
    one_side = adjudicate_contradictions(
        [pair.model_copy(deep=True)],
        [
            AgentClaimBatch(
                agent_id="critic",
                claims=[
                    EvidenceClaim(
                        facet="guideline_concordance",
                        claim="cpg-1 is outdated",
                        polarity=EvidencePolarity.CONTRADICTS,
                        chunk_id="cpg-1",
                    )
                ],
            )
        ],
    )
    assert repeated[0].resolved is False
    assert one_side[0].resolved is False


def test_exact_source_match_without_a_keyword_does_not_cover_the_facet():
    facet = ClinicalFacet(name="guideline_concordance", source_policy="CPG", keywords=["apixaban"])
    bare = _passage("cpg-bare", "Older adults with atrial fibrillation were observed in clinic.")
    named = _passage("cpg-named", "Apixaban is listed for nonvalvular atrial fibrillation.")

    assert score_passage_facets(bare, [facet])["guideline_concordance"] == 0.0
    assert score_passage_facets(named, [facet])["guideline_concordance"] > 0.0


def test_one_keyword_on_a_matching_source_does_not_clear_the_facet():
    weak_facet = ClinicalFacet(
        name="guideline_concordance",
        keywords=["apixaban"],
        source_policy="CPG",
        required=True,
        threshold=0.70,
    )
    weak = _passage("weak", "See apixaban in the appendix.")
    weak.calibrated_score = 1.0
    weak.evidence_grade_score = 1.0
    weak_row = compute_facet_coverage([weak_facet], build_retrieval_ledger([weak], [weak_facet]))[0]
    assert weak_row.coverage_probability < 0.70
    assert weak_row.status != "satisfied"

    strong_facet = ClinicalFacet(
        name="guideline_concordance",
        keywords=["apixaban", "first-line"],
        source_policy="CPG",
        required=True,
        threshold=0.70,
    )
    strong = _passage("strong", "Apixaban is recommended as first-line therapy for atrial fibrillation.")
    strong.calibrated_score = 1.0
    strong.evidence_grade_score = 1.0
    strong_row = compute_facet_coverage([strong_facet], build_retrieval_ledger([strong], [strong_facet]))[0]
    assert strong_row.status == "satisfied"


def test_a_missing_calibrated_score_fails_inclusion():
    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline recommendation supports treatment.",
        fusion_score=0.95,
        rerank_score=0.95,
        dense_score=0.95,
    )
    check = EvidenceGate().check([], [], [passage], contradictions=[])
    assert check.policy_decision.retrieval_hints["inclusion_passed"] is False
    assert check.mean_confidence == 0.0


def test_an_expanded_search_keeps_the_synonym_off_the_chart_history():
    from app.retrieval.hints import expand_query
    from app.retrieval.lexical import LexicalRetriever

    context = "Avoid apixaban. " + " ".join(f"history{i}" for i in range(20))
    query = f"Which metformin dose?\n\nPatient retrieval context:\n{context}"
    hints = {"expand_synonyms": True, "missing_facets": ["safety_contraindications"]}
    expanded = expand_query(query, hints)
    terms = LexicalRetriever._lexical_terms(expanded)
    focus = LexicalRetriever.focus_query(expanded)
    assert "biguanide" in terms
    assert "metformin" in terms
    assert "apixaban" in terms
    assert "history19" not in terms
    assert "history19" not in focus
    assert "biguanide" in focus.lower()
    assert expand_query(expanded, hints) == expanded


def test_a_generic_facet_word_does_not_outrank_the_question_drug():
    from app.retrieval.hints import expand_query
    from app.retrieval.lexical import BM25Okapi, LexicalRetriever, _matching_indexes

    expanded = expand_query(
        "Which metformin dose?",
        {"expand_synonyms": True, "missing_facets": ["safety_contraindications"]},
    )
    terms = LexicalRetriever._lexical_terms(expanded)
    assert "safety" not in terms
    assert "contraindications" in terms
    filler = LexicalRetriever._bm25_tokens("This safety note discusses safety equipment in the ward.")
    drug = LexicalRetriever._bm25_tokens("Metformin is first-line treatment.")
    caution = LexicalRetriever._bm25_tokens("Avoid apixaban when bleeding is present.")
    docs = [filler, drug, caution]
    docs += [LexicalRetriever._bm25_tokens(f"Unrelated topic number {i} about diet.") for i in range(8)]
    order = _matching_indexes(BM25Okapi(docs), terms, 3)
    assert 0 not in order
    assert order[0] == 1
    assert 2 in order


def test_an_expanded_caution_phrase_does_not_outrank_the_question_drug():
    from app.retrieval.hints import expand_query
    from app.retrieval.lexical import BM25Okapi, LexicalRetriever, _matching_indexes

    context = "Avoid apixaban. " + " ".join(f"history{i}" for i in range(20))
    query = f"Which metformin dose?\n\nPatient retrieval context:\n{context}"
    expanded = expand_query(
        query,
        {"expand_synonyms": True, "missing_facets": ["safety_contraindications"]},
    )
    terms = LexicalRetriever._lexical_terms(expanded)
    assert "do" not in terms
    assert "recommended" not in terms
    filler = LexicalRetriever._bm25_tokens("Do not use this form. It is not recommended for the note.")
    drug = LexicalRetriever._bm25_tokens("Metformin is first-line treatment.")
    caution = LexicalRetriever._bm25_tokens("Avoid apixaban when bleeding is present.")
    order = _matching_indexes(BM25Okapi([filler, drug, caution]), terms, 3)
    assert 0 not in order
    assert order[0] == 2


def test_a_second_expansion_does_not_change_the_query():
    from app.retrieval.hints import expand_query

    hints = {"expand_synonyms": True, "missing_facets": ["safety_contraindications"]}
    once = expand_query("metformin renal dose", hints)
    twice = expand_query(once, hints)
    assert "biguanide" in once
    assert "kidney" in once
    assert "avoid" in once
    assert once.count("biguanide") == 1
    assert once.count("avoid") == 1
    assert twice == once


def test_a_safety_hint_overrides_a_guideline_only_pin():
    from app.medswin.orchestrator import _source_filter_for_hints

    pinned = SourceType.CPG
    assert _source_filter_for_hints(pinned, {"focus_source": "SAFETY"}) == SourceType.SAFETY
    assert _source_filter_for_hints(pinned, {"focus_source": "EMR"}) == SourceType.EMR
    assert _source_filter_for_hints(pinned, None) == pinned
    assert _source_filter_for_hints(pinned, {"focus_source": "not-a-source"}) == pinned
    assert _source_filter_for_hints(None, {"focus_source": "SAFETY"}) == SourceType.SAFETY


def test_a_duplicate_page_abstains_at_the_real_iteration():
    from app.medswin.orchestrator import retrieve_stall_action

    assert retrieve_stall_action(
        iteration=1,
        max_loops=3,
        hints={"missing_facets": ["safety_contraindications"], "focus_source": "SAFETY"},
        next_hints={"missing_facets": ["safety_contraindications"], "focus_source": "SAFETY"},
        wants_more=True,
    ) == "abstain"
    assert retrieve_stall_action(
        iteration=1,
        max_loops=3,
        hints={"missing_facets": ["safety_contraindications"], "focus_source": "SAFETY"},
        next_hints={"missing_facets": ["patient_applicability"], "focus_source": "EMR"},
        wants_more=True,
    ) == "continue"


def test_a_lost_session_insert_does_not_keep_another_users_id():
    import asyncio

    from pymongo.errors import DuplicateKeyError

    from app.medswin.orchestrator import _resume_or_create_session

    created = []

    class Sessions:
        def __init__(self):
            self.reads = 0

        async def update_last_active(self, session_id, org_id, user_id=None):
            return False

        async def get_by_id(self, session_id, org_id):
            self.reads += 1
            if self.reads == 1:
                return None
            return {
                "session_id": session_id,
                "org_id": org_id,
                "user_id": "other-clinician",
                "patient_id": None,
            }

        async def create(self, session, org_id):
            if session.session_id == "sess-race":
                raise DuplicateKeyError("duplicate")
            created.append(session.session_id)
            return {"session_id": session.session_id}

    new_id = asyncio.run(_resume_or_create_session(Sessions(), "sess-race", "dr-chen", "org-1"))
    assert new_id != "sess-race"
    assert created == [new_id]


def test_a_lost_session_insert_keeps_the_id_when_this_user_owns_it():
    import asyncio

    from pymongo.errors import DuplicateKeyError

    from app.medswin.orchestrator import _resume_or_create_session

    class Sessions:
        def __init__(self):
            self.reads = 0

        async def update_last_active(self, session_id, org_id, user_id=None):
            return False

        async def get_by_id(self, session_id, org_id):
            self.reads += 1
            if self.reads == 1:
                return None
            return {
                "session_id": session_id,
                "org_id": org_id,
                "user_id": "dr-chen",
                "patient_id": None,
            }

        async def create(self, session, org_id):
            raise DuplicateKeyError("duplicate")

    kept = asyncio.run(_resume_or_create_session(Sessions(), "sess-race", "dr-chen", "org-1"))
    assert kept == "sess-race"


def test_a_session_trace_list_stays_with_the_owner():
    import asyncio

    from app.repositories.traces import TraceRepository

    class _Cursor:
        def __init__(self, query):
            self.query = query

        def sort(self, *_args):
            return self

        def limit(self, _count):
            return self

        async def to_list(self, length=None):
            return [{"trace_id": "trace-1", "user_id": self.query["user_id"]}]

    class _Store:
        def __init__(self):
            self.queries = []

        def find(self, query):
            self.queries.append(query)
            return _Cursor(query)

    store = _Store()
    repo = TraceRepository()
    repo._db = {"traces": store}
    rows = asyncio.run(repo.get_by_session_id("sess-1", "org-a", "dr-chen"))
    empty = asyncio.run(repo.get_by_session_id("sess-1", "org-a", ""))
    assert rows == [{"trace_id": "trace-1", "user_id": "dr-chen"}]
    assert empty == []
    assert store.queries == [{"session_id": "sess-1", "org_id": "org-a", "user_id": "dr-chen"}]


def test_a_chart_update_keeps_the_patient_and_the_identity_fields():
    import asyncio

    from app.repositories.chunks import ChunkRepository
    from app.repositories.documents import DocumentRepository

    class _Result:
        matched_count = 1

    class _Store:
        def __init__(self):
            self.calls = []

        async def update_one(self, query, update):
            self.calls.append((query, update))
            return _Result()

    chunk_store = _Store()
    chunks = ChunkRepository()
    chunks._db = {"chunks": chunk_store}
    saved = asyncio.run(chunks.update("chunk-1", "org-a", {"text": "held"}))
    moved = asyncio.run(chunks.update("chunk-1", "org-a", {"patient_id": "pt-2"}))
    nested = asyncio.run(chunks.update("chunk-1", "org-a", {"metadata.note": "x"}))
    document_store = _Store()
    documents = DocumentRepository()
    documents._db = {"documents": document_store}
    retitled = asyncio.run(documents.update("doc-1", "org-a", {"title": "held"}))
    relabelled = asyncio.run(documents.update("doc-1", "org-a", {"source_type": "LIT"}))
    assert saved is True
    assert moved is False
    assert nested is False
    assert retitled is True
    assert relabelled is False
    assert chunk_store.calls == [
        ({"chunk_id": "chunk-1", "org_id": "org-a"}, {"$set": {"text": "held"}})
    ]
    assert document_store.calls == [
        ({"doc_id": "doc-1", "org_id": "org-a"}, {"$set": {"title": "held"}})
    ]


def test_a_failed_chunk_file_keeps_the_chart_text_off_disk(tmp_path, monkeypatch, caplog):
    import logging

    import pymongo

    from app.services import storage as storage_mod

    monkeypatch.setattr(storage_mod.settings, "DATA_DIR", str(tmp_path))

    class _Coll:
        def bulk_write(self, _operations, ordered=False):
            raise pymongo.errors.BulkWriteError(
                {
                    "writeErrors": [
                        {
                            "code": 11000,
                            "errmsg": "patient phone 555-234-5678",
                            "op": {"text": "Metformin dose and phone 555-234-5678"},
                        }
                    ]
                }
            )

    class _DB:
        def __getitem__(self, _name):
            return _Coll()

    class _Client:
        def __init__(self, _url, **_options):
            return None

        def __getitem__(self, _name):
            return _DB()

        def close(self):
            return None

    monkeypatch.setattr(storage_mod, "MongoClient", _Client)
    with caplog.at_level(logging.ERROR):
        result = storage_mod.StorageService()._store_chunks_sync(
            [
                {
                    "chunk_id": "c1",
                    "org_id": "org-a",
                    "doc_id": "d1",
                    "patient_id": "pt-1",
                    "text": "Metformin dose and phone 555-234-5678",
                }
            ],
            "chunks",
            10,
        )
    body = (tmp_path / "failed_chunks.json").read_text()
    assert result["failed_count"] == 1
    assert "c1" in body
    assert "555-234-5678" not in body
    assert "Metformin" not in body
    assert "pt-1" not in body
    assert "555-234-5678" not in caplog.text
    assert "Metformin" not in caplog.text
    assert "BulkWriteError" in caplog.text


def test_a_chart_replace_keeps_the_patient():
    import asyncio

    from app.models.medswin import Chunk, Document
    from app.repositories.chunks import ChunkRepository
    from app.repositories.documents import DocumentRepository

    class _Result:
        upserted_id = None

    class _Store:
        def __init__(self, existing):
            self.existing = existing
            self.replaces = []

        async def find_one(self, _query, _projection=None):
            return self.existing

        async def replace_one(self, query, data, upsert=False):
            self.replaces.append((query, data.get("patient_id")))
            return _Result()

    chunk_store = _Store({"patient_id": "pt-1", "source_type": "EMR", "doc_id": "doc-1"})
    chunks = ChunkRepository()
    chunks._db = {"chunks": chunk_store}
    moved = Chunk(
        chunk_id="c1",
        doc_id="doc-1",
        source_type=SourceType.EMR,
        text="moved",
        patient_id="pt-2",
        org_id="org-a",
    )
    kept = moved.model_copy(update={"patient_id": "pt-1", "text": "same patient"})
    rejected = asyncio.run(chunks.create(moved, "org-a"))
    saved = asyncio.run(chunks.create(kept, "org-a"))
    document_store = _Store({"patient_id": "pt-1", "source_type": "EMR"})
    documents = DocumentRepository()
    documents._db = {"documents": document_store}
    moved_doc = Document(
        doc_id="doc-1",
        source_type=SourceType.LIT,
        title="moved",
        patient_id="pt-1",
        org_id="org-a",
    )
    relabelled = asyncio.run(documents.create(moved_doc, "org-a"))
    assert rejected["rejected"] is True
    assert saved["rejected"] is False
    assert relabelled["rejected"] is True
    assert chunk_store.replaces == [({"org_id": "org-a", "chunk_id": "c1"}, "pt-1")]
    assert document_store.replaces == []

    class _Cursor:
        async def to_list(self, length=None):
            return [{"chunk_id": "c1", "patient_id": "pt-1", "source_type": "EMR", "doc_id": "doc-1"}]

    class _Batch:
        def __init__(self):
            self.operations = []

        def find(self, _query, _projection=None):
            return _Cursor()

        async def bulk_write(self, operations, ordered=False):
            self.operations.extend(operations)

            class _Bulk:
                upserted_ids = {}

            return _Bulk()

    batch = _Batch()
    many = ChunkRepository()
    many._db = {"chunks": batch}
    fresh = kept.model_copy(update={"chunk_id": "c2", "text": "new"})
    rows = asyncio.run(many.create_many([moved, fresh], "org-a"))
    assert [row["rejected"] for row in rows] == [True, False]
    assert len(batch.operations) == 1


def test_session_metadata_merges_for_the_owner_only():
    import asyncio

    from app.repositories.sessions import SessionRepository

    class _Result:
        matched_count = 1
        deleted_count = 1

    class _Store:
        def __init__(self):
            self.calls = []

        async def update_one(self, query, update):
            self.calls.append(("update", query, update))
            return _Result()

        async def delete_one(self, query):
            self.calls.append(("delete", query))
            return _Result()

    store = _Store()
    repo = SessionRepository()
    repo._db = {"sessions": store}
    saved = asyncio.run(repo.update_metadata("sess-1", "org-a", {"note": "a", "flag": "b"}, "dr-chen"))
    rejected = asyncio.run(repo.update_metadata("sess-1", "org-a", {"a.b": "c"}, "dr-chen"))
    removed = asyncio.run(repo.delete("sess-1", "org-a", "dr-chen"))
    assert saved is True
    assert rejected is False
    assert removed is True
    assert store.calls[0][1]["user_id"] == "dr-chen"
    assert store.calls[0][2] == {"$set": {"metadata.note": "a", "metadata.flag": "b"}}
    noted = asyncio.run(
        repo.update_metadata("sess-1", "org-a", {"note": "Call 555-234-5678. Creatinine is 1.4."}, "dr-chen")
    )
    assert noted is True
    assert "555-234-5678" not in store.calls[-1][2]["$set"]["metadata.note"]
    assert "Creatinine is 1.4." in store.calls[-1][2]["$set"]["metadata.note"]
    assert store.calls[1][1]["user_id"] == "dr-chen"
    assert len(store.calls) == 3


def test_another_users_session_id_is_not_reused():
    import asyncio

    from app.medswin.orchestrator import _resume_or_create_session

    created = []

    class Sessions:
        async def update_last_active(self, session_id, org_id, user_id=None):
            return False

        async def get_by_id(self, session_id, org_id):
            return {"session_id": session_id, "org_id": org_id, "user_id": "other-clinician"}

        async def create(self, session, org_id):
            created.append(session.session_id)
            return {"session_id": session.session_id}

    new_id = asyncio.run(_resume_or_create_session(Sessions(), "sess-owned", "dr-chen", "org-1"))
    assert new_id != "sess-owned"
    assert created == [new_id]


def test_a_drug_after_the_claim_cut_still_conflicts_with_the_same_warning():
    filler = "Background note about atrial fibrillation care. " * 40
    facets = [
        ClinicalFacet(
            name="guideline_concordance",
            keywords=["recommended", "warfarin", "apixaban"],
            threshold=0.5,
        ),
        ClinicalFacet(
            name="safety_contraindications",
            keywords=["avoid", "warfarin"],
            threshold=0.5,
        ),
    ]

    def scored(chunk_id: str, text: str, source: SourceType) -> CandidatePassage:
        passage = _passage(chunk_id, text, source)
        passage.calibrated_score = 0.9
        passage.fusion_score = 0.9
        passage.evidence_grade_score = 0.95
        return passage

    support = scored("rec", filler + "Warfarin is recommended.", SourceType.CPG)
    warning = scored("war", "Avoid warfarin.", SourceType.SAFETY)
    ledger = build_retrieval_ledger([support, warning], facets)
    rec_claims = [claim.claim for entry in ledger if entry.chunk_id == "rec" for claim in entry.claims]
    assert rec_claims
    assert all(len(claim) == 280 for claim in rec_claims)
    assert all(claim.lower().startswith("warfarin ") for claim in rec_claims)
    assert "warfarin" not in support.text[:80].lower()
    pairs = detect_contradictions(ledger)
    assert len(pairs) == 1
    assert "warfarin" in pairs[0].reason

    late = detect_contradictions(
        build_retrieval_ledger(
            [
                scored("rec2", "Warfarin is recommended.", SourceType.CPG),
                scored("late", filler + "Avoid warfarin.", SourceType.SAFETY),
            ],
            facets,
        )
    )
    assert len(late) == 1
    assert "warfarin" in late[0].reason
    assert detect_contradictions(
        build_retrieval_ledger(
            [scored("other", filler + "Apixaban is recommended.", SourceType.CPG), warning],
            facets,
        )
    ) == []


def test_an_ann_neighbour_from_another_organisation_is_dropped():
    from app.indexes.hybrid import keeps_ann_neighbour

    assert keeps_ann_neighbour("org-a", "org-b") is False
    assert keeps_ann_neighbour("org-a", "org-a") is True
    assert keeps_ann_neighbour("org-a", None) is True
    assert keeps_ann_neighbour(None, "org-b") is True


def test_faiss_and_hnsw_distances_share_one_cosine_scale():
    from app.indexes.hybrid import ann_similarity

    assert ann_similarity(0.2, "HNSW") == 0.8
    assert abs(ann_similarity(0.4, "FAISS") - 0.8) < 1e-9


def test_a_keyword_does_not_match_inside_another_word():
    from app.scoring.coverage import keyword_in_text, score_passage_facets

    assert keyword_in_text("age", "management of atrial fibrillation") is False
    assert keyword_in_text("lab", "available evidence") is False
    assert keyword_in_text("apixaban", "Start apixaban 5 mg.") is True
    assert keyword_in_text("first-line", "First-line guideline recommends amoxicillin.") is True
    assert keyword_in_text("behcet", "Apremilast reduced oral ulcers in Behçet's syndrome.") is True
    assert keyword_in_text("tumour", "MYC is not a tumor suppressor.") is True
    assert keyword_in_text("tumor", "MYC is not a tumour suppressor.") is True
    facet = ClinicalFacet(name="patient_applicability", keywords=["age"], source_policy="EMR")
    passage = _passage("emr-1", "Management of atrial fibrillation in clinic.", source_type=SourceType.EMR)
    assert score_passage_facets(passage, [facet])["patient_applicability"] == 0.0


def test_a_two_term_caution_survives_packing():
    from app.scoring.utility import select_bundle

    strong = CandidatePassage(
        chunk_id="strong",
        doc_id="strong",
        source_type=SourceType.CPG,
        text="Guideline recommendation for apixaban.",
        calibrated_score=0.90,
        fusion_score=0.95,
        token_count=80,
    )
    caution = CandidatePassage(
        chunk_id="caution",
        doc_id="caution",
        source_type=SourceType.SAFETY,
        text="Avoid apixaban. Apixaban is contraindicated.",
        calibrated_score=0.80,
        fusion_score=0.60,
        contradiction_score=0.32,
        token_count=20,
    )
    selected = select_bundle([strong, caution], token_budget=200, max_chunks=1)
    assert "caution" in {item.chunk_id for item in selected}


def test_a_second_drug_caution_stays_in_the_bundle():
    from app.scoring.utility import select_bundle

    strong = CandidatePassage(
        chunk_id="strong",
        doc_id="strong",
        source_type=SourceType.CPG,
        text="Guideline recommendation for apixaban.",
        calibrated_score=0.90,
        fusion_score=0.95,
        token_count=80,
    )
    apixaban = CandidatePassage(
        chunk_id="apixaban",
        doc_id="apixaban",
        source_type=SourceType.SAFETY,
        text="Avoid apixaban. Apixaban is contraindicated.",
        calibrated_score=0.80,
        fusion_score=0.60,
        contradiction_score=0.32,
        token_count=20,
    )
    warfarin = CandidatePassage(
        chunk_id="warfarin",
        doc_id="warfarin",
        source_type=SourceType.SAFETY,
        text="Avoid warfarin. Warfarin is contraindicated.",
        calibrated_score=0.80,
        fusion_score=0.60,
        contradiction_score=0.32,
        token_count=20,
    )
    repeat = CandidatePassage(
        chunk_id="apixaban-repeat",
        doc_id="apixaban-repeat",
        source_type=SourceType.SAFETY,
        text="Apixaban is not recommended.",
        calibrated_score=0.80,
        fusion_score=0.59,
        contradiction_score=0.32,
        token_count=20,
    )
    selected = select_bundle([strong, apixaban, warfarin, repeat], token_budget=200, max_chunks=1)
    kept = {item.chunk_id for item in selected}
    assert "apixaban" in kept
    assert "warfarin" in kept
    assert "apixaban-repeat" not in kept


def test_a_required_chart_replaces_a_filler_passage():
    from app.scoring.utility import select_bundle

    facet = ClinicalFacet(
        name="patient_applicability",
        required=True,
        source_policy="EMR",
        keywords=["patient"],
    )
    strong = CandidatePassage(
        chunk_id="strong",
        doc_id="strong",
        source_type=SourceType.CPG,
        text="A guideline note about follow-up.",
        calibrated_score=0.90,
        fusion_score=0.95,
        token_count=50,
    )
    filler = CandidatePassage(
        chunk_id="filler",
        doc_id="filler",
        source_type=SourceType.LIT,
        text="A literature note about follow-up.",
        calibrated_score=0.90,
        fusion_score=0.90,
        token_count=40,
    )
    chart = CandidatePassage(
        chunk_id="chart",
        doc_id="chart",
        source_type=SourceType.EMR,
        text="Patient history shows renal disease.",
        calibrated_score=0.80,
        fusion_score=0.40,
        token_count=30,
    )
    selected = select_bundle([strong, filler, chart], facets=[facet], token_budget=90, max_chunks=2)
    kept = {item.chunk_id for item in selected}
    assert "chart" in kept
    assert "strong" in kept
    assert "filler" not in kept


def test_a_required_literature_note_stays_when_the_chart_enters():
    from app.scoring.utility import select_bundle

    facets = [
        ClinicalFacet(
            name="patient_applicability",
            required=True,
            source_policy="EMR",
            keywords=["patient"],
        ),
        ClinicalFacet(
            name="treatment_evidence",
            required=True,
            source_policy="LIT",
            keywords=["therapy"],
        ),
    ]
    strong = CandidatePassage(
        chunk_id="strong",
        doc_id="strong",
        source_type=SourceType.CPG,
        text="A guideline note about follow-up.",
        calibrated_score=0.90,
        fusion_score=0.95,
        token_count=50,
    )
    literature = CandidatePassage(
        chunk_id="lit",
        doc_id="lit",
        source_type=SourceType.LIT,
        text="Treatment therapy evidence from the literature.",
        calibrated_score=0.90,
        fusion_score=0.55,
        token_count=40,
    )
    chart = CandidatePassage(
        chunk_id="chart",
        doc_id="chart",
        source_type=SourceType.EMR,
        text="Patient history shows renal disease.",
        calibrated_score=0.80,
        fusion_score=0.30,
        token_count=30,
    )
    selected = select_bundle(
        [strong, literature, chart],
        facets=facets,
        token_budget=90,
        max_chunks=2,
    )
    kept = {item.chunk_id for item in selected}
    assert "lit" in kept
    assert "chart" in kept
    assert "strong" not in kept


def test_a_required_chart_replaces_a_filler_at_the_passage_cap():
    from app.core.config import settings
    from app.scoring.utility import select_bundle

    facet = ClinicalFacet(
        name="patient_applicability",
        required=True,
        source_policy="EMR",
        keywords=["patient"],
    )
    passages = [
        CandidatePassage(
            chunk_id="rec",
            doc_id="rec",
            source_type=SourceType.CPG,
            text="Apixaban is recommended.",
            calibrated_score=0.90,
            fusion_score=0.99,
            token_count=10,
        )
    ]
    passages.extend(
        CandidatePassage(
            chunk_id=f"filler-{index}",
            doc_id=f"filler-{index}",
            source_type=SourceType.LIT,
            text=f"A general clinic note {index}.",
            calibrated_score=0.80,
            fusion_score=0.90 - (index * 0.01),
            token_count=10,
        )
        for index in range(settings.MMR_MAX_EVIDENCE_CHUNKS)
    )
    passages.append(
        CandidatePassage(
            chunk_id="chart",
            doc_id="chart",
            source_type=SourceType.EMR,
            text="Patient history shows renal disease.",
            calibrated_score=0.80,
            fusion_score=0.20,
            token_count=10,
        )
    )
    selected = select_bundle(
        passages,
        facets=[facet],
        token_budget=1000,
        max_chunks=settings.MMR_MAX_EVIDENCE_CHUNKS,
    )
    kept = {item.chunk_id for item in selected}
    assert len(selected) <= settings.MMR_MAX_EVIDENCE_CHUNKS
    assert "rec" in kept
    assert "chart" in kept
    assert "filler-8" not in kept


def test_a_failed_caution_fit_keeps_the_filler():
    from app.scoring.utility import select_bundle

    strong = CandidatePassage(
        chunk_id="strong",
        doc_id="strong",
        source_type=SourceType.CPG,
        text="Recommend apixaban for stroke prevention.",
        calibrated_score=0.90,
        fusion_score=0.99,
        token_count=60,
    )
    filler = CandidatePassage(
        chunk_id="filler",
        doc_id="filler",
        source_type=SourceType.LIT,
        text="A short literature note.",
        calibrated_score=0.80,
        fusion_score=0.50,
        token_count=40,
    )
    caution = CandidatePassage(
        chunk_id="warfarin",
        doc_id="warfarin",
        source_type=SourceType.LIT,
        text="Avoid warfarin in this patient.",
        calibrated_score=0.80,
        fusion_score=0.20,
        safety_score=0.80,
        token_count=50,
    )
    selected = select_bundle(
        [strong, filler, caution],
        facets=[],
        token_budget=100,
        max_chunks=3,
    )
    kept = {item.chunk_id for item in selected}
    assert "strong" in kept
    assert "filler" in kept
    assert "warfarin" not in kept


def test_a_new_drug_caution_keeps_the_required_literature_note():
    from app.scoring.utility import select_bundle

    facet = ClinicalFacet(
        name="treatment_evidence",
        required=True,
        source_policy="LIT",
        keywords=["therapy"],
    )
    strong = CandidatePassage(
        chunk_id="strong",
        doc_id="strong",
        source_type=SourceType.CPG,
        text="Recommend apixaban for stroke prevention.",
        calibrated_score=0.90,
        fusion_score=0.99,
        token_count=40,
    )
    literature = CandidatePassage(
        chunk_id="lit",
        doc_id="lit",
        source_type=SourceType.LIT,
        text="Treatment therapy evidence from the literature.",
        calibrated_score=0.90,
        fusion_score=0.70,
        token_count=50,
    )
    caution = CandidatePassage(
        chunk_id="warfarin",
        doc_id="warfarin",
        source_type=SourceType.SAFETY,
        text="Avoid warfarin in this patient.",
        calibrated_score=0.80,
        fusion_score=0.10,
        safety_score=0.80,
        token_count=50,
    )
    selected = select_bundle(
        [strong, literature, caution],
        facets=[facet],
        token_budget=90,
        max_chunks=3,
    )
    kept = {item.chunk_id for item in selected}
    assert "lit" in kept
    assert "strong" in kept
    assert "warfarin" not in kept


def test_a_new_drug_caution_replaces_a_filler_passage():
    from app.scoring.utility import select_bundle

    recommendation = CandidatePassage(
        chunk_id="rec",
        doc_id="rec",
        source_type=SourceType.CPG,
        text="Apixaban is recommended.",
        calibrated_score=0.90,
        fusion_score=0.95,
        token_count=60,
    )
    filler = CandidatePassage(
        chunk_id="filler",
        doc_id="filler",
        source_type=SourceType.LIT,
        text="A general note about clinic follow-up.",
        calibrated_score=0.80,
        fusion_score=0.70,
        token_count=30,
    )
    caution = CandidatePassage(
        chunk_id="warfarin",
        doc_id="warfarin",
        source_type=SourceType.SAFETY,
        text="Avoid warfarin. Warfarin is contraindicated.",
        calibrated_score=0.80,
        fusion_score=0.40,
        contradiction_score=0.32,
        token_count=30,
    )
    selected = select_bundle([recommendation, filler, caution], token_budget=90, max_chunks=2)
    kept = [item.chunk_id for item in selected]
    assert "rec" in kept
    assert "warfarin" in kept
    assert "filler" not in kept


def test_a_new_drug_caution_replaces_a_filler_at_the_passage_cap():
    from app.core.config import settings
    from app.scoring.utility import select_bundle

    passages = [
        CandidatePassage(
            chunk_id="rec",
            doc_id="rec",
            source_type=SourceType.CPG,
            text="Apixaban is recommended.",
            calibrated_score=0.90,
            fusion_score=0.99,
            token_count=10,
        )
    ]
    passages.extend(
        CandidatePassage(
            chunk_id=f"filler-{index}",
            doc_id=f"filler-{index}",
            source_type=SourceType.LIT,
            text=f"A general clinic note {index}.",
            calibrated_score=0.80,
            fusion_score=0.90 - (index * 0.01),
            token_count=10,
        )
        for index in range(settings.MMR_MAX_EVIDENCE_CHUNKS)
    )
    passages.append(
        CandidatePassage(
            chunk_id="warfarin",
            doc_id="warfarin",
            source_type=SourceType.SAFETY,
            text="Avoid warfarin. Warfarin is contraindicated.",
            calibrated_score=0.80,
            fusion_score=0.20,
            contradiction_score=0.32,
            token_count=10,
        )
    )
    selected = select_bundle(passages, token_budget=1000, max_chunks=settings.MMR_MAX_EVIDENCE_CHUNKS)
    kept = {item.chunk_id for item in selected}
    assert len(selected) <= settings.MMR_MAX_EVIDENCE_CHUNKS
    assert "rec" in kept
    assert "warfarin" in kept
    assert "filler-8" not in kept


def test_a_later_drug_replaces_a_repeated_caution_at_the_passage_cap():
    from app.core.config import settings
    from app.scoring.utility import select_bundle

    passages = [
        CandidatePassage(
            chunk_id=f"w-{index}",
            doc_id=f"w-{index}",
            source_type=SourceType.SAFETY,
            text="Avoid warfarin. " + " ".join(f"topic{index}{word}" for word in range(12)),
            calibrated_score=0.90,
            fusion_score=0.95,
            safety_score=0.80,
            token_count=20,
        )
        for index in range(settings.MMR_MAX_EVIDENCE_CHUNKS)
    ]
    passages.append(
        CandidatePassage(
            chunk_id="apix",
            doc_id="apix",
            source_type=SourceType.SAFETY,
            text="Avoid apixaban.",
            calibrated_score=0.90,
            fusion_score=0.10,
            safety_score=0.80,
            token_count=20,
        )
    )
    selected = select_bundle(passages, token_budget=1000, max_chunks=settings.MMR_MAX_EVIDENCE_CHUNKS)
    kept = {item.chunk_id for item in selected}
    assert len(selected) <= settings.MMR_MAX_EVIDENCE_CHUNKS
    assert "apix" in kept
    assert any(chunk_id.startswith("w-") for chunk_id in kept)


def test_select_bundle_packs_passages_when_none_clear_inclusion():
    from app.scoring.utility import select_bundle

    named = CandidatePassage(
        chunk_id="named",
        doc_id="named",
        source_type=SourceType.LIT,
        text="Apixaban is used in atrial fibrillation.",
        calibrated_score=0.50,
        fusion_score=0.50,
        token_count=12,
    )
    missed = CandidatePassage(
        chunk_id="miss",
        doc_id="miss",
        source_type=SourceType.LIT,
        text="Apixaban is used in atrial fibrillation.",
        fusion_score=0.82,
        dense_score=0.80,
        token_count=12,
    )
    assert [item.chunk_id for item in select_bundle([named], token_budget=400, max_chunks=4)] == ["named"]
    assert [item.chunk_id for item in select_bundle([missed], token_budget=400, max_chunks=4)] == ["miss"]


def test_a_passage_below_inclusion_is_not_packed():
    from app.scoring.utility import select_bundle

    strong = CandidatePassage(
        chunk_id="strong",
        doc_id="strong",
        source_type=SourceType.CPG,
        text="Guideline recommendation for apixaban.",
        calibrated_score=0.90,
        fusion_score=0.90,
        token_count=40,
    )
    weak = CandidatePassage(
        chunk_id="weak",
        doc_id="weak",
        source_type=SourceType.LIT,
        text="Short note.",
        calibrated_score=0.30,
        fusion_score=0.45,
        token_count=3,
    )
    selected = select_bundle([weak, strong], token_budget=400, max_chunks=4)
    assert [item.chunk_id for item in selected] == ["strong"]


def test_a_rerank_miss_keeps_facet_relevance_and_still_fails_inclusion():
    from app.medswin.ledger import build_retrieval_ledger
    from app.scoring.fusion import compute_fusion_scores

    passage = CandidatePassage(
        chunk_id="cpg-dense",
        doc_id="doc-dense",
        source_type=SourceType.CPG,
        text="Guideline recommendation for apixaban.",
        dense_score=0.82,
        lexical_score=0.40,
    )
    compute_fusion_scores([passage])
    facets = [
        ClinicalFacet(
            name="guideline_concordance",
            required=True,
            threshold=0.55,
            keywords=["guideline", "recommendation"],
            source_policy="CPG",
        )
    ]
    ledger = build_retrieval_ledger([passage], facets)
    assert ledger[0].calibrated_relevance > 0
    assert passage.calibrated_score is None
    check = EvidenceGate().check(ledger, facets, [passage], iteration=2)
    assert check.passed is False


def test_mixed_retrieval_probes_the_guideline_source():
    import asyncio

    import numpy as np

    from app.retrieval.hybrid import SOURCE_BALANCE_PROBES, HybridRetriever

    assert SourceType.CPG in SOURCE_BALANCE_PROBES
    seen = []

    async def _retrieve(*args, **kwargs):
        seen.append(args[3] if len(args) > 3 else kwargs.get("source_type"))
        return []

    retriever = HybridRetriever(reranker_client=None)
    retriever.dense.retrieve = _retrieve
    retriever.lexical.retrieve = _retrieve
    asyncio.run(retriever.retrieve(query="apixaban dose", query_embedding=np.zeros(4), org_id="org-1"))
    assert SourceType.CPG in seen


def test_one_document_bound_is_its_coverage_probability():
    from app.core.config import settings
    from app.scoring.coverage import compute_facet_coverage

    assert settings.SUFF_LCB_MARGIN == 0.08
    grade = EvidenceGrade(score=1.0)
    entry = EvidenceLedgerEntry(
        chunk_id="one",
        doc_id="one",
        source_type=SourceType.CPG,
        calibrated_relevance=1.0,
        evidence_grade=grade,
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Guideline recommendation.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="one",
                confidence=0.80,
                calibrated_relevance=1.0,
                evidence_grade=grade,
            )
        ],
    )
    facet = ClinicalFacet(name="guideline_concordance", required=True, threshold=0.78)
    row = compute_facet_coverage([facet], [entry])[0]
    assert row.coverage_probability == 0.80
    assert row.lower_confidence_bound == 0.80
    assert row.status == "satisfied"


def test_a_contradiction_does_not_raise_coverage():
    from app.scoring.coverage import compute_facet_coverage

    grade = EvidenceGrade(score=1.0)
    entry = EvidenceLedgerEntry(
        chunk_id="clash",
        doc_id="clash",
        source_type=SourceType.LIT,
        calibrated_relevance=1.0,
        evidence_grade=grade,
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="This recommendation is outdated.",
                polarity=EvidencePolarity.CONTRADICTS,
                chunk_id="clash",
                confidence=0.90,
                calibrated_relevance=1.0,
                evidence_grade=grade,
            )
        ],
    )
    facet = ClinicalFacet(name="guideline_concordance", required=True, threshold=0.55)
    row = compute_facet_coverage([facet], [entry])[0]
    assert row.coverage_probability == 0.0
    assert row.supporting_chunk_ids == []
    assert row.status == "contradicted"


def test_a_contradiction_lowers_marginal_utility():
    from app.core.config import settings
    from app.scoring.utility import marginal_utility

    assert settings.CONTRADICTION_PENALTY_WEIGHT == 0.40
    plain = CandidatePassage(
        chunk_id="plain",
        doc_id="plain",
        source_type=SourceType.CPG,
        text="Guideline recommendation.",
        fusion_score=0.80,
        calibrated_score=0.80,
        contradiction_score=0.0,
    )
    clash = plain.model_copy(update={"chunk_id": "clash", "doc_id": "clash", "contradiction_score": 0.50})
    assert marginal_utility(clash, [], None) < marginal_utility(plain, [], None)


def test_outpatient_does_not_force_the_chart_facet():
    from app.medswin.normalize import QueryNormalizer

    facets = QueryNormalizer.build_facets("outpatient management of nonelderly adults", QuerySpec(canonical_terms=["management"]), {}, None)
    by_name = {facet.name: facet for facet in facets}
    assert by_name["patient_applicability"].required is False


def test_live_report_status_does_not_pass_when_the_answerable_query_abstains():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "verify_live_fullstack.py"
    spec = importlib.util.spec_from_file_location("verify_live_fullstack", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.live_report_status(
        two_stage_passed=False,
        full_passed=False,
        abstained=True,
        abstain_action="insufficient_evidence",
        card_indicator="warning",
    ) == "ABSTAINED"
    assert module.live_report_status(
        two_stage_passed=True,
        full_passed=True,
        abstained=True,
        abstain_action="insufficient_evidence",
        card_indicator="info",
    ) == "PASSED"
    assert module.live_report_status(
        two_stage_passed=True,
        full_passed=True,
        abstained=False,
        abstain_action="accept",
        card_indicator="info",
    ) == "FAILED"
    assert module.LIVE_CHAT_PATHS[0].endswith("/naive/chat")
    assert module.compare_covers_the_three_pipelines(
        {
            "results": {"naive": {}, "two-stage": {}, "full": {}},
            "adjacent_diffs": {"naive_to_two_stage": {}, "two_stage_to_full": {}},
        }
    )
    assert module.compare_covers_the_three_pipelines(
        {"results": {"naive": {}, "two-stage": {}}, "adjacent_diffs": {"naive_to_two_stage": {}}}
    ) is False


def test_a_negated_caution_does_not_open_the_safety_facet():
    negated = _passage("cpg-neg", "The guideline reports no contraindications for selected adults.")
    delay = _passage("cpg-delay", "Do not delay antibiotics when infection is confirmed.")
    direct = _passage("cpg-do", "Do not use metformin when the eGFR is low.")
    facets = [ClinicalFacet(name="safety_contraindications", keywords=["contraindicated"], threshold=0.70)]
    assert score_passage_facets(negated, facets)["safety_contraindications"] == 0.0
    assert score_passage_facets(delay, facets)["safety_contraindications"] == 0.0
    assert score_passage_facets(direct, facets)["safety_contraindications"] > 0.0


def test_a_dose_sentence_does_not_open_the_safety_facet():
    dose = _passage("cpg-dose", "The metformin dose is 500 mg each morning.")
    caution = _passage("cpg-caution", "Avoid metformin when the eGFR is low.")
    facets = [ClinicalFacet(name="safety_contraindications", keywords=["contraindicated"], threshold=0.70)]
    dose_scores = score_passage_facets(dose, facets)
    caution_scores = score_passage_facets(caution, facets)
    assert dose_scores["safety_contraindications"] == 0.0
    assert caution_scores["safety_contraindications"] > 0.0
    assert "safety_contraindications" not in build_retrieval_ledger([dose], facets)[0].facets


def test_a_stored_facet_score_cannot_cover_text_that_lacks_the_facet():
    passage = _passage("cpg-1", "Metformin is first-line for type 2 diabetes.")
    passage.metadata = {"facet_scores": {"safety_contraindications": 1.0, "guideline_concordance": 0.95}}
    facets = [
        ClinicalFacet(name="guideline_concordance", keywords=["metformin"], threshold=0.70),
        ClinicalFacet(name="safety_contraindications", keywords=["contraindicated"], threshold=0.70),
    ]
    scores = score_passage_facets(passage, facets)
    plain = _passage("cpg-plain", "Metformin is first-line for type 2 diabetes.")
    plain_score = score_passage_facets(plain, facets)["guideline_concordance"]
    assert scores["safety_contraindications"] == 0.0
    assert scores["guideline_concordance"] == plain_score
    assert scores["guideline_concordance"] < 0.95
    ledger = build_retrieval_ledger([passage], facets)
    assert "safety_contraindications" not in ledger[0].facets
    assert "guideline_concordance" in ledger[0].facets


def test_a_stored_facet_score_does_not_satisfy_a_weak_sentence():
    facet = ClinicalFacet(
        name="guideline_concordance",
        keywords=["apixaban"],
        required=True,
        threshold=0.70,
    )
    weak = _passage("weak", "See apixaban in the appendix.")
    weak.metadata = {"facet_scores": {"guideline_concordance": 1.0}}
    weak.calibrated_score = 0.95
    weak.evidence_grade_score = 0.95
    row = compute_facet_coverage([facet], build_retrieval_ledger([weak], [facet]))[0]
    assert row.coverage_probability < facet.threshold
    assert row.status != "satisfied"


def test_a_specialist_confidence_does_not_satisfy_a_weak_sentence():
    facet = ClinicalFacet(
        name="guideline_concordance",
        keywords=["apixaban"],
        required=True,
        threshold=0.70,
    )
    weak = _passage("weak", "See apixaban in the appendix.")
    weak.calibrated_score = 0.95
    weak.evidence_grade_score = 0.95
    score_passage_facets(weak, [facet])
    text_score = weak.facet_scores["guideline_concordance"]
    ledger = build_retrieval_ledger([weak], [facet])
    batch = AgentClaimBatch(
        agent_id="guideline",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Apixaban is indicated.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="weak",
                confidence=1.0,
                calibrated_relevance=1.0,
                evidence_grade=EvidenceGrade(score=1.0),
            )
        ],
    )
    merged = merge_agent_claims(ledger, [batch], [weak])
    apply_claim_alignment([weak], [batch], [facet])
    row = compute_facet_coverage([facet], merged)[0]
    assert weak.facet_scores["guideline_concordance"] == text_score
    assert row.coverage_probability < facet.threshold
    assert row.status != "satisfied"
    assert all(claim.confidence <= text_score + 1e-9 for claim in merged[0].claims)


def test_a_recommendation_heading_does_not_clear_a_one_keyword_sentence():
    facet = ClinicalFacet(
        name="guideline_concordance",
        keywords=["apixaban"],
        required=True,
        threshold=0.70,
    )
    weak = _passage("weak", "See apixaban in the appendix.")
    weak.section = "Recommendations"
    weak.section_score = 1.0
    weak.calibrated_score = 0.95
    weak.evidence_grade_score = 0.95
    score_passage_facets(weak, [facet])
    ledger = build_retrieval_ledger([weak], [facet])
    batch = AgentClaimBatch(
        agent_id="guideline",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Apixaban is indicated.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="weak",
                confidence=1.0,
                calibrated_relevance=1.0,
                evidence_grade=EvidenceGrade(score=1.0),
            )
        ],
    )
    merged = merge_agent_claims(ledger, [batch], [weak])
    row = compute_facet_coverage([facet], merged)[0]
    assert weak.facet_scores["guideline_concordance"] < 0.50
    assert row.coverage_probability < facet.threshold
    assert row.status != "satisfied"


def test_a_safety_label_does_not_cover_the_guideline_facet():
    warning = _passage("note", "Avoid warfarin when bleeding risk is high.")
    warning.calibrated_score = 1.0
    warning.evidence_grade_score = 1.0
    guideline = ClinicalFacet(
        name="guideline_concordance",
        keywords=["warfarin", "bleeding"],
        source_policy="LIT",
        required=True,
        threshold=0.70,
    )
    safety = ClinicalFacet(
        name="safety_contraindications",
        keywords=["avoid", "warfarin"],
        source_policy="SAFETY",
        required=True,
        threshold=0.70,
    )
    score_passage_facets(warning, [guideline])
    ledger = build_retrieval_ledger([warning], [guideline])
    batch = AgentClaimBatch(
        agent_id="guideline",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Avoid warfarin when bleeding risk is high.",
                polarity=EvidencePolarity.SAFETY,
                chunk_id="note",
                confidence=1.0,
                calibrated_relevance=1.0,
                evidence_grade=EvidenceGrade(score=1.0),
                agent_id="guideline",
            )
        ],
    )
    merged = merge_agent_claims(ledger, [batch], [warning])
    row = compute_facet_coverage([guideline], merged)[0]
    assert row.status != "satisfied"
    assert row.supporting_chunk_ids == []
    assert "note" in row.contradicting_chunk_ids

    safety_note = warning.model_copy(update={"chunk_id": "safety-note", "doc_id": "safety-note"})
    safety_ledger = build_retrieval_ledger([safety_note], [safety])
    safety_row = compute_facet_coverage([safety], safety_ledger)[0]
    assert any(claim.polarity == EvidencePolarity.SAFETY for claim in safety_ledger[0].claims)
    assert safety_row.status == "satisfied"
    assert safety_row.supporting_chunk_ids == ["safety-note"]


def test_a_specialist_recommendation_does_not_cover_the_safety_facet():
    passage = _passage("note", "Warfarin is recommended. Use apixaban with caution.")
    passage.calibrated_score = 1.0
    passage.evidence_grade_score = 1.0
    safety = ClinicalFacet(
        name="safety_contraindications",
        keywords=["caution", "apixaban"],
        source_policy="SAFETY",
        required=True,
        threshold=0.70,
    )
    guideline = ClinicalFacet(
        name="guideline_concordance",
        keywords=["warfarin", "recommended"],
        source_policy="LIT",
        required=True,
        threshold=0.70,
    )
    facets = [safety, guideline]
    score_passage_facets(passage, facets)
    ledger = build_retrieval_ledger([passage], facets)
    batch = AgentClaimBatch(
        agent_id="safety",
        claims=[
            EvidenceClaim(
                facet="safety_contraindications",
                claim="Warfarin is recommended.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="note",
                confidence=1.0,
                calibrated_relevance=1.0,
                evidence_grade=EvidenceGrade(score=1.0),
                agent_id="safety",
            ),
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Warfarin is recommended.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="note",
                confidence=0.9,
                calibrated_relevance=1.0,
                evidence_grade=EvidenceGrade(score=1.0),
                agent_id="guideline",
            ),
        ],
    )
    # The claim checker found the guideline claim supported by the passage (agentic audit M2).
    merged = merge_agent_claims(ledger, [batch], [passage], {("note", "Warfarin is recommended."): 0.95})
    safety_claims = [claim for claim in merged[0].claims if claim.facet == "safety_contraindications"]
    guideline_claims = [claim for claim in merged[0].claims if claim.facet == "guideline_concordance"]
    assert all(claim.polarity != EvidencePolarity.SUPPORTS for claim in safety_claims)
    assert any(claim.polarity == EvidencePolarity.SUPPORTS for claim in guideline_claims)
    coverage = {row.facet: row.status for row in compute_facet_coverage(facets, merged)}
    assert coverage["safety_contraindications"] != "satisfied"
    assert coverage["guideline_concordance"] == "satisfied"


def test_a_specialist_confidence_cannot_cover_a_facet_the_passage_does_not_support():
    passage = _passage("cpg-1", "Metformin is first-line for type 2 diabetes.")
    passage.calibrated_score = 1.0
    passage.evidence_grade_score = 1.0
    facets = [
        ClinicalFacet(name="guideline_concordance", keywords=["metformin", "first-line"], threshold=0.70),
        ClinicalFacet(name="safety_contraindications", keywords=["contraindicated"], threshold=0.70),
    ]
    score_passage_facets(passage, facets)
    ledger = build_retrieval_ledger([passage], facets)
    batch = AgentClaimBatch(
        agent_id="safety",
        claims=[
            EvidenceClaim(
                facet="safety_contraindications",
                claim="Metformin is contraindicated.",
                chunk_id="cpg-1",
                confidence=1.0,
                calibrated_relevance=1.0,
                evidence_grade=EvidenceGrade(score=1.0),
            ),
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Metformin is first-line.",
                chunk_id="cpg-1",
                confidence=0.9,
            ),
        ],
    )
    merged = merge_agent_claims(ledger, [batch], [passage], {("cpg-1", "Metformin is first-line."): 0.95})
    apply_claim_alignment([passage], [batch], facets)
    entry = merged[0]
    assert "safety_contraindications" not in entry.facets
    assert "guideline_concordance" in entry.facets
    assert passage.facet_scores["safety_contraindications"] == 0.0
    coverage = {row.facet: row.status for row in compute_facet_coverage(facets, merged)}
    assert coverage["safety_contraindications"] == "missing"
    assert coverage["guideline_concordance"] == "satisfied"


def test_a_specialist_cannot_turn_a_caution_into_support():
    passage = _passage("cpg-1", "Avoid metformin when the eGFR is low.")
    passage.calibrated_score = 0.95
    passage.evidence_grade_score = 0.95
    facet = ClinicalFacet(
        name="guideline_concordance",
        keywords=["metformin"],
        required=True,
        threshold=0.70,
    )
    score_passage_facets(passage, [facet])
    ledger = build_retrieval_ledger([passage], [facet])
    batch = AgentClaimBatch(
        agent_id="guideline",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Metformin is recommended.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="cpg-1",
                confidence=1.0,
                calibrated_relevance=1.0,
                evidence_grade=EvidenceGrade(score=1.0),
            )
        ],
    )
    merged = merge_agent_claims(ledger, [batch], [passage])
    coverage = compute_facet_coverage([facet], merged)
    assert coverage[0].coverage_probability == 0.0
    assert coverage[0].supporting_chunk_ids == []
    assert all(claim.polarity != EvidencePolarity.SUPPORTS for claim in merged[0].claims)


def test_a_caution_confidence_does_not_outrank_the_recommendation():
    from app.scoring.utility import select_bundle

    facet = ClinicalFacet(name="guideline_concordance", keywords=["apixaban"], required=True, threshold=0.70)
    recommendation = _passage("rec", "Apixaban is recommended for atrial fibrillation.")
    caution = _passage("caut", "Avoid apixaban. Apixaban is contraindicated.", source_type=SourceType.SAFETY)
    for passage in (recommendation, caution):
        passage.calibrated_score = 0.90
        passage.fusion_score = 0.80
        passage.token_count = 40
    caution.contradiction_score = 0.32
    score_passage_facets(recommendation, [facet])
    score_passage_facets(caution, [facet])
    batch = AgentClaimBatch(
        agent_id="guideline",
        claims=[
            EvidenceClaim(
                facet="guideline_concordance",
                claim="Apixaban is recommended.",
                polarity=EvidencePolarity.SUPPORTS,
                chunk_id="caut",
                confidence=1.0,
            )
        ],
    )
    apply_claim_alignment([recommendation, caution], [batch], [facet])
    assert caution.facet_scores["guideline_concordance"] < 1.0
    selected = select_bundle([recommendation, caution], token_budget=40, max_chunks=1)
    assert [item.chunk_id for item in selected] == ["rec"]


def test_a_chart_caution_conflicts_with_the_same_drug():
    support = _entry(
        "rec",
        "guideline_concordance",
        "Apixaban is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.90,
    )
    support.text = "Apixaban is recommended."
    pairs = chart_contradictions("Avoid apixaban.", [support])
    assert len(pairs) == 1
    assert pairs[0].chunk_id_b == PATIENT_CHART_ID
    assert pairs[0].severity == "high"
    assert "apixaban" in pairs[0].reason
    assert chart_contradictions("Avoid dabigatran.", [support]) == []
    assert chart_contradictions("ASA 100mg daily", [support]) == []
    assert chart_contradictions("The ASA meeting used a 100mg slide.", [support]) == []
    metformin = _entry(
        "met",
        "guideline_concordance",
        "Metformin is recommended.",
        EvidencePolarity.SUPPORTS,
        grade=0.90,
    )
    metformin.text = "Metformin is recommended."
    assert chart_contradictions("Avoid apixaban. Metformin is continued.", [metformin]) == []
    mixed = chart_contradictions("Avoid apixaban. Metformin is continued.", [support])
    assert mixed
    assert mixed[0].reason.startswith("Chart caution: Avoid apixaban")
    assert "Metformin is continued" not in mixed[0].reason
    from app.schemas.enums import ClinicalScope

    gate = EvidenceGate()
    facet = ClinicalFacet(name="guideline_concordance", required=False, threshold=0.1)
    decision = gate.decide(
        [support],
        [facet],
        [],
        2,
        ClinicalScope.CLINICIAN_CDS,
        contradictions=pairs,
        stop_retrieval=True,
    )
    assert decision.passed is False
    assert "apixaban" in decision.reason


def test_drug_tokens_fold_plurals_and_ignore_april():
    assert intervention_tokens("Avoid NSAIDs") == {"nsaid"}
    assert same_intervention("Avoid NSAIDs", "NSAID is recommended") is True
    assert "april" not in intervention_tokens("Avoid therapy in April")
    assert same_intervention("Recommend lisinopril in April", "Avoid therapy in April") is False
    assert intervention_tokens("low-molecular-weight-heparin") == {"heparin"}


def test_topical_evidence_pairs_a_caution_only_when_both_name_the_same_drug():
    from app.medswin.ledger import detect_contradictions

    support = _entry("a#0", "topical_evidence", "Urinary incontinence is common in women who exercise.", EvidencePolarity.SUPPORTS)
    caution = _entry("b#0", "topical_evidence", "Athletes described preventive urination to avoid urine leakage.", EvidencePolarity.CONTRADICTS)
    assert detect_contradictions([support, caution]) == []

    drug_support = _entry("c#0", "topical_evidence", "Metformin reduced HbA1c in the trial.", EvidencePolarity.SUPPORTS)
    drug_caution = _entry("d#0", "topical_evidence", "Avoid metformin when eGFR is below 30.", EvidencePolarity.CONTRADICTS)
    pairs = detect_contradictions([drug_support, drug_caution])
    assert [(p.chunk_id_a, p.chunk_id_b) for p in pairs] == [("c#0", "d#0")]


def test_a_critic_saying_a_source_is_not_outdated_does_not_clear_the_conflict():
    pair = ContradictionPair(
        facet="guideline_concordance", chunk_id_a="cpg-1", chunk_id_b="lit-1", severity="medium",
        reason="test", grade_a=0.70, grade_b=0.38,
    )
    batch = AgentClaimBatch(
        agent_id="critic",
        claims=[
            EvidenceClaim(facet="guideline_concordance", claim="cpg-1 is not outdated; the conflict is genuine", polarity=EvidencePolarity.CONTRADICTS, chunk_id="cpg-1"),
            EvidenceClaim(facet="guideline_concordance", claim="lit-1 is never superseded here", polarity=EvidencePolarity.CONTRADICTS, chunk_id="lit-1"),
        ],
    )
    (result,) = adjudicate_contradictions([pair], [batch])
    assert result.resolved is False


def test_a_specialist_self_confidence_is_capped_by_the_claim_check_or_the_text_score():
    """Agentic audit M2: a 7B's own confidence must not raise facet coverage on its own."""
    from app.medswin.ledger import agent_claim_support

    passage = _passage("cpg-1", "Metformin is first-line for type 2 diabetes.")
    passage.calibrated_score = 1.0
    passage.evidence_grade_score = 1.0
    facets = [ClinicalFacet(name="guideline_concordance", keywords=["metformin", "first-line"], threshold=0.70)]
    score_passage_facets(passage, facets)
    text_score = passage.facet_scores["guideline_concordance"]
    claim = EvidenceClaim(
        facet="guideline_concordance",
        claim="Metformin is first-line.",
        polarity=EvidencePolarity.SUPPORTS,
        chunk_id="cpg-1",
        confidence=1.0,
    )
    batch = AgentClaimBatch(agent_id="guideline", claims=[claim])

    def confidence(merged):
        return max(c.confidence for c in merged[0].claims if c.agent_id == "guideline" or c.claim == claim.claim)

    # Checker unavailable: the passage's text score is the ceiling.
    merged = merge_agent_claims(build_retrieval_ledger([passage], facets), [batch], [passage], None)
    assert confidence(merged) <= text_score + 1e-9
    # Checker ran and found weak support: its score is the ceiling.
    checked = agent_claim_support([batch], [passage], lambda texts, claims: [0.2 for _ in claims])
    assert checked == {("cpg-1", "Metformin is first-line."): 0.2}
    merged = merge_agent_claims(build_retrieval_ledger([passage], facets), [batch], [passage], checked)
    assert all(c.confidence <= max(0.2, text_score) + 1e-9 for c in merged[0].claims)
    # A checker that fails returns None, never a partial map.
    assert agent_claim_support([batch], [passage], lambda texts, claims: None) is None
    assert agent_claim_support([batch], [passage], lambda texts, claims: []) is None
