"""ADR 0008: the gate grades an answer, and withholds only for the reasons the ADR lists."""

import ast
from pathlib import Path

import pytest

from app.medswin.gate import EvidenceGate
from app.medswin.ledger import PATIENT_CHART_ID, build_retrieval_ledger, detect_contradictions
from app.medswin.normalize import QueryNormalizer
from app.medswin.topical import INTENT_CLINICAL, query_intent, topical_facet
from app.schemas.enums import ClinicalScope, EvidencePolarity, PolicyAction, SourceType
from app.schemas.evidence import CandidatePassage, ContradictionPair, PolicyDecision
from app.schemas.facets import ClinicalFacet
from app.scoring.coverage import infer_polarity

LAST_LOOP = 2
DOSE_QUESTION = "What dose of apixaban is used in atrial fibrillation?"
INTERNAL_NAMES = ("guideline_concordance", "safety_contraindications", "evidence_quality", "patient_applicability")


def _passage(chunk_id, text, source_type=SourceType.LIT, score=0.90, **extra):
    return CandidatePassage(
        chunk_id=chunk_id,
        doc_id=f"doc-{chunk_id}",
        source_type=source_type,
        text=text,
        calibrated_score=score,
        fusion_score=score,
        **extra,
    )


def _pair(severity, a="a", b="b", reason="Same-drug caution for apixaban.", resolved=False):
    return ContradictionPair(
        facet="guideline_concordance", chunk_id_a=a, chunk_id_b=b, severity=severity, reason=reason, resolved=resolved
    )


def _literature():
    return [
        _passage("a", "Apixaban 5 mg twice daily was studied in atrial fibrillation."),
        _passage("b", "Trial of apixaban in adults with atrial fibrillation.", score=0.85),
    ]


def _decide(passages, facets=(), iteration=LAST_LOOP, contradictions=(), query=None, stop=False):
    facets = list(facets)
    return EvidenceGate().decide(
        build_retrieval_ledger(passages, facets),
        facets,
        passages,
        iteration,
        ClinicalScope.CLINICIAN_CDS,
        contradictions=list(contradictions),
        stop_retrieval=stop,
        query=query,
    )


# --- weak passages -----------------------------------------------------------


def test_one_weak_passage_does_not_veto_strong_ones():
    decision = _decide([*_literature(), _passage("weak", "Background note.", score=0.20)])
    assert decision.passed is True
    assert decision.grade == "strong"
    assert decision.retrieval_hints["weak_passage_ids"] == ["weak"]
    assert decision.retrieval_hints["mean_confidence"] == pytest.approx(0.875)


def test_a_weak_passage_cannot_cover_a_required_facet():
    facet = ClinicalFacet(name="guideline_concordance", threshold=0.05, keywords=["guideline"])
    weak = _passage("weak", "Guideline text.", SourceType.CPG, score=0.50)
    assert _decide([weak, *_literature()], [facet]).missing_facets == ["guideline_concordance"]


def test_a_weak_passage_cannot_supply_the_term_the_question_names():
    query = "Does vexaltimab improve survival in lung cancer?"
    passages = [
        _passage("a", "Survival improved in lung cancer.", score=0.72),
        _passage("b", "Lung cancer survival trial.", score=0.72),
        _passage("weak", "Vexaltimab was mentioned once.", score=0.10),
    ]
    decision = _decide(passages, [topical_facet(query, 0.70)], query=query)
    assert (decision.passed, decision.grade) == (False, "withheld")


def test_only_weak_passages_are_withheld():
    decision = _decide([_passage("weak", "Apixaban note.", score=0.40)])
    assert (decision.passed, decision.grade) == (False, "withheld")
    assert decision.action == PolicyAction.INSUFFICIENT_EVIDENCE


def test_a_named_passage_below_inclusion_is_answered_as_limited():
    query = "Is apixaban used in atrial fibrillation?"
    decision = _decide(
        [_passage("weak", "Apixaban is used in atrial fibrillation.", score=0.50)],
        [topical_facet(query, 0.70)],
        query=query,
    )
    assert (decision.passed, decision.grade) == (True, "limited")
    assert any("inclusion" in gap.lower() or "modest" in gap.lower() or "below" in gap.lower() for gap in decision.gaps)


def test_a_named_passage_below_inclusion_still_answers_when_another_hit_is_strong():
    query = "Is apixaban used in atrial fibrillation?"
    passages = [
        _passage("strong", "Anticoagulation reduces stroke in atrial fibrillation.", score=0.90),
        _passage("named", "Apixaban is used in atrial fibrillation.", score=0.50),
    ]
    decision = _decide(passages, [topical_facet(query, 0.70)], query=query)
    assert (decision.passed, decision.grade) == (True, "limited")


def test_a_clinical_question_with_a_named_passage_below_inclusion_is_limited():
    query = "What dose of apixaban is used in atrial fibrillation?"
    decision = _decide(
        [_passage("weak", "Apixaban 5 mg twice daily is used in atrial fibrillation.", score=0.50)],
        QueryNormalizer.build_facets(query),
        query=query,
    )
    assert (decision.passed, decision.grade) == (True, "limited")


def test_a_rerank_miss_answers_as_limited_when_the_passages_name_the_question():
    query = "Is apixaban used in atrial fibrillation?"
    passage = CandidatePassage(
        chunk_id="miss",
        doc_id="doc-miss",
        source_type=SourceType.LIT,
        text="Apixaban is used in atrial fibrillation.",
        fusion_score=0.82,
        dense_score=0.80,
    )
    decision = _decide([passage], [topical_facet(query, 0.70)], query=query)
    assert (decision.passed, decision.grade) == (True, "limited")


def test_a_clinical_rerank_miss_answers_as_limited_when_the_passages_name_the_question():
    query = "What dose of apixaban is used in atrial fibrillation?"
    passage = CandidatePassage(
        chunk_id="miss",
        doc_id="doc-miss",
        source_type=SourceType.LIT,
        text="Apixaban 5 mg twice daily is used in atrial fibrillation.",
        fusion_score=0.82,
        dense_score=0.80,
    )
    decision = _decide([passage], QueryNormalizer.build_facets(query), query=query)
    assert (decision.passed, decision.grade) == (True, "limited")


def test_a_clinical_question_whose_names_are_present_is_limited_when_coverage_is_incomplete():
    query = "What dose of apixaban is used in atrial fibrillation?"
    decision = _decide(
        [_passage("named", "The recommended dose of apixaban is 5 mg twice daily.")],
        QueryNormalizer.build_facets(query),
        query=query,
    )
    assert (decision.passed, decision.grade) == (True, "limited")


# --- disagreements -----------------------------------------------------------


@pytest.mark.parametrize("severity", ["low", "medium"])
def test_a_minor_disagreement_is_stated_and_does_not_block(severity):
    decision = _decide(_literature(), contradictions=[_pair(severity)], iteration=0)
    assert decision.passed is True
    assert decision.action == PolicyAction.ACCEPT
    assert decision.grade == "moderate"
    assert any("caution" in gap for gap in decision.gaps)
    assert decision.gaps[0] in decision.reason


def test_an_unresolved_high_conflict_is_still_withheld():
    decision = _decide(_literature(), contradictions=[_pair("high")])
    assert (decision.passed, decision.grade) == (False, "withheld")
    assert decision.unresolved_critical_conflicts is True


def test_a_medium_chart_caution_is_stated_on_a_graded_answer():
    # ADR 0008 (2026-12-31, approved by the owner): only a high-severity chart conflict withholds.
    decision = _decide(_literature(), contradictions=[_pair("medium", b=PATIENT_CHART_ID)], iteration=0)
    assert (decision.passed, decision.grade) == (True, "moderate")
    assert any("caution" in gap for gap in decision.gaps)
    assert decision.gaps[0] in decision.reason


def test_a_high_chart_conflict_still_withholds():
    decision = _decide(_literature(), contradictions=[_pair("high", b=PATIENT_CHART_ID)])
    assert (decision.passed, decision.grade) == (False, "withheld")


def test_a_resolved_conflict_does_not_lower_the_grade():
    assert _decide(_literature(), contradictions=[_pair("high", resolved=True)]).grade == "strong"


# --- missing source types ----------------------------------------------------


def test_a_dose_question_with_literature_only_is_limited_and_says_so():
    facets = QueryNormalizer.build_facets(DOSE_QUESTION)
    decision = _decide(_literature(), facets, query=DOSE_QUESTION)
    assert decision.passed is True
    assert decision.grade == "limited"
    assert "No guideline or drug-safety source was found for this question." in decision.gaps
    assert not any(name in text for name in INTERNAL_NAMES for text in [*decision.gaps, decision.reason])


def test_a_dose_question_is_never_above_limited_without_a_guideline_or_safety_source():
    facets = [
        ClinicalFacet(
            name="guideline_concordance",
            threshold=0.30,
            keywords=["apixaban", "atrial", "fibrillation", "adults", "trial"],
        )
    ]
    passages = _literature()
    for passage in passages:
        passage.evidence_grade_score = 0.95
    decision = _decide(passages, facets, query=DOSE_QUESTION)
    assert decision.missing_facets == []
    assert decision.grade == "limited"


def test_a_limited_answer_searches_again_first_then_passes_when_loops_run_out():
    facets = QueryNormalizer.build_facets(DOSE_QUESTION)
    early = _decide(_literature(), facets, iteration=0, query=DOSE_QUESTION)
    assert (early.passed, early.action, early.grade) == (False, PolicyAction.RETRIEVE_MORE, None)
    stopped = _decide(_literature(), facets, iteration=0, query=DOSE_QUESTION, stop=True)
    assert (stopped.passed, stopped.action, stopped.grade) == (True, PolicyAction.ACCEPT, "limited")


def test_without_the_question_a_missing_facet_still_withholds():
    """The gate cannot tell "incomplete" from "irrelevant" without the question, so it fails safe."""
    decision = _decide(_literature(), QueryNormalizer.build_facets(DOSE_QUESTION))
    assert (decision.passed, decision.grade) == (False, "withheld")


# --- what still withholds ----------------------------------------------------


def test_no_passages_and_missing_source_identity_are_withheld():
    assert _decide([], query=DOSE_QUESTION).grade == "withheld"
    unsourced = CandidatePassage(
        chunk_id="a",
        doc_id="",
        source_type=SourceType.LIT,
        text="Apixaban in atrial fibrillation.",
        calibrated_score=0.90,
        fusion_score=0.90,
    )
    alone = _decide([unsourced])
    assert alone.grade == "withheld"
    assert "source identity" in alone.reason
    # Owner, 2027-01-01: beside a sourced passage it is dropped, and the answer stands on the rest.
    beside = _decide([unsourced, _literature()[1]])
    assert beside.grade != "withheld"
    assert "source identity" not in (beside.reason or "")


def test_a_weak_unused_passage_with_missing_identity_does_not_veto_sourced_evidence():
    weak = _passage(
        "bg",
        "Background note without a source identity.",
        score=0.20,
        metadata={"weak_provenance": True},
    )
    decision = _decide([*_literature(), weak], query=DOSE_QUESTION)
    assert decision.grade != "withheld"
    assert "source identity" not in (decision.reason or "")


def test_a_usable_weak_provenance_passage_is_dropped_and_does_not_withhold_the_answer():
    # ADR 0008 (2026-12-31, approved by the owner): a weak-provenance flag drops the passage from the
    # usable set. Only a missing chunk, document or source identity withholds.
    weak = _passage("w", "Apixaban 5 mg twice daily in atrial fibrillation.", score=0.92, metadata={"weak_provenance": True})
    strong = [
        _passage("c", "Apixaban is recommended for stroke prevention in atrial fibrillation.", score=0.88),
        _passage("d", "Dose adjustment of apixaban in atrial fibrillation depends on renal function.", score=0.86),
    ]
    decision = _decide([*_literature(), *strong, weak], iteration=0)
    assert decision.passed is True
    assert decision.grade != "withheld"
    assert "source identity" not in (decision.reason or "")


INVENTED = (
    "fictional-zyloximab-99", "zyloximab", "quorvanil", "blenzatrol-7", "mervantine-xr", "vexaltimab",
    "zorbanex", "trelvamab", "xenoflurane", "flurbonin", "calyxorin-4", "nexamab-12", "orphx-9",
    "zxql4", "2029", "2032", "2033", "2034",
)


def _clinical_probes():
    source = (Path(__file__).resolve().parents[1] / "scripts" / "eval_quality.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "UNANSWERABLE":
            return [q for q in ast.literal_eval(node.value) if query_intent(q) == INTENT_CLINICAL]
    raise AssertionError("UNANSWERABLE not found")


@pytest.mark.parametrize("probe", _clinical_probes())
def test_clinical_unanswerable_probes_stay_withheld_against_the_closest_passages(probe):
    """Worst case: high-scoring passages holding every word of the question except the invented one."""
    text = probe.lower()
    for name in INVENTED:
        text = text.replace(name, " ")
    passages = [_passage("a", text, score=0.72), _passage("b", text, score=0.72)]
    decision = _decide(passages, QueryNormalizer.build_facets(probe), query=probe)
    assert (decision.passed, decision.grade) == (False, "withheld"), probe


# --- guideline cautions ------------------------------------------------------

GUIDELINE = ClinicalFacet(name="guideline_concordance", keywords=["apixaban"])
SAFETY = ClinicalFacet(name="safety_contraindications", keywords=["apixaban"])
RECOMMENDS_WITH_CAUTION = "Apixaban is recommended for atrial fibrillation. Avoid apixaban in active bleeding."


def test_a_guideline_that_recommends_with_a_caution_qualifies_rather_than_contradicts():
    passage = _passage("g", RECOMMENDS_WITH_CAUTION, SourceType.CPG)
    assert infer_polarity(passage, GUIDELINE) == EvidencePolarity.QUALIFIES
    assert infer_polarity(passage, SAFETY) == EvidencePolarity.SAFETY


def test_that_guideline_is_a_low_disagreement_on_the_guideline_facet():
    support = _passage("s", "Apixaban is recommended for atrial fibrillation.", SourceType.CPG)
    caution = _passage("g", RECOMMENDS_WITH_CAUTION, SourceType.CPG)
    pairs = detect_contradictions(build_retrieval_ledger([support, caution], [GUIDELINE]))
    assert {pair.severity for pair in pairs} <= {"low"}


def _guideline_with_caution():
    support = _passage("s", "Apixaban is recommended for atrial fibrillation.", SourceType.CPG)
    caution = _passage("g", RECOMMENDS_WITH_CAUTION, SourceType.CPG)
    for passage in (support, caution):
        passage.evidence_grade_score = 0.95
    return build_retrieval_ledger([support, caution], [GUIDELINE, SAFETY])


def test_that_guideline_stays_low_when_the_question_also_has_a_safety_facet():
    """Every clinical question has both facets, and the safety claim used to pair as a high conflict."""
    pairs = detect_contradictions(_guideline_with_caution())
    assert pairs
    assert {pair.severity for pair in pairs} == {"low"}


def test_a_specialist_warning_on_that_guideline_still_counts_in_full():
    ledger = _guideline_with_caution()
    entry = next(item for item in ledger if item.chunk_id == "g")
    warning = next(c for c in entry.claims if c.polarity == EvidencePolarity.SAFETY)
    entry.claims.append(warning.model_copy(update={"agent_id": "safety"}))
    assert any(pair.severity != "low" for pair in detect_contradictions(ledger))


# --- the question's own names ------------------------------------------------


def _covered_facets():
    """Facets the literature passages below satisfy, so nothing is missing and the grade is limited."""
    return [
        ClinicalFacet(
            name="guideline_concordance",
            threshold=0.30,
            keywords=["apixaban", "atrial", "fibrillation", "adults", "trial"],
        )
    ]


def _graded_literature():
    passages = _literature()
    for passage in passages:
        passage.evidence_grade_score = 0.95
    return passages


def test_a_name_the_evidence_never_mentions_withholds_even_when_every_facet_is_covered():
    query = "What dose of apixaban is used in atrial fibrillation in 2029?"
    decision = _decide(_graded_literature(), _covered_facets(), query=query)
    assert decision.missing_facets == []
    assert (decision.passed, decision.grade) == (False, "withheld")


def test_a_covered_question_whose_names_all_appear_is_still_limited():
    decision = _decide(_graded_literature(), _covered_facets(), query=DOSE_QUESTION)
    assert (decision.passed, decision.grade) == (True, "limited")


def test_an_ordinary_long_word_need_not_appear_in_the_evidence():
    query = "What is the appropriate apixaban dose for atrial fibrillation?"
    decision = _decide(_literature(), QueryNormalizer.build_facets(query), query=query)
    assert (decision.passed, decision.grade) == (True, "limited")


def test_an_off_topic_question_is_withheld_even_when_passages_share_ordinary_words():
    query = "What is the capital of Australia?"
    passages = [
        _passage("a", "Australian research institutions in Brisbane, Melbourne and Sydney."),
        _passage("b", "The study enrolled patients from Australian hospitals.", score=0.88),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert (decision.passed, decision.grade) == (False, "withheld")


def test_an_ordinary_biomedical_question_is_still_answered():
    query = "Are sleep apnea and snoring associated with cardiac arrhythmias?"
    passages = [
        _passage("a", "Sleep apnea and snoring are associated with cardiac arrhythmias."),
        _passage("b", "Patients with sleep apnea have more cardiac arrhythmias.", score=0.88),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_incidence_need_not_appear_when_the_evidence_reports_prevalence():
    query = "Is there increased incidence of incontinence in athletes?"
    passages = [
        _passage("a", "The prevalence of urinary incontinence is high in female athletes."),
        _passage("b", "Female athletes have urinary incontinence during sport.", score=0.88),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_an_inflected_ordinary_word_does_not_withhold_on_topic_evidence():
    query = "Is delayed enhancement documented in patients with non-ischemic dilated cardiomyopathy?"
    passages = [
        _passage("a", "Delayed enhancement on cardiac MRI is common in non-ischemic dilated cardiomyopathy."),
        _passage("b", "Patients with dilated cardiomyopathy show delayed enhancement.", score=0.88),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_a_parenthetical_alias_does_not_withhold_when_the_other_form_appears():
    query = "Do histone variant mH2A (macro-H2A) levels decrease upon differentiation?"
    passages = [
        _passage("a", "macroH2A levels rise during differentiation of stem cells."),
        _passage("b", "The macro histone variant macroH2A is upregulated upon differentiation.", score=0.84),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True


def test_a_misspelt_disease_name_does_not_withhold_the_correctly_spelt_evidence():
    query = "Is Brucella abortus the organism that causes brucillosis known to cause spontaneous abortions in humans?"
    passages = [
        _passage("a", "Brucella abortus is a bacterium which causes abortions and infertility in cattle and undulant fever in humans."),
        _passage("b", "Brucellosis is caused by Gram-negative coccobacillus belonging to genus Brucella.", score=0.88),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_a_yes_no_class_claim_is_answered_when_the_drug_is_named():
    query = "Is lucatumumab a polyclonal antibody?"
    passages = [
        _passage("a", "Lucatumumab is a fully human anti-CD40 antagonist monoclonal antibody."),
        _passage("b", "Lucatumumab blocks interaction of CD40L with CD40.", score=0.86),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_a_cyp_isoform_matches_the_family_name_in_the_evidence():
    query = "Does atemoya juice inhibit tye CYP3A4 enzyme?"
    passages = [
        _passage("a", "Atemoya juice inhibited CYP1A2, but not the activities of CYP2C9 and CYP3A."),
        _passage("b", "Preadministration of atemoya had no effect on CYP1A2 pharmacokinetics.", score=0.86),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True


def test_a_latin_singular_in_the_question_matches_the_plural_in_the_evidence():
    query = "Is Protoporphyrinogen oxidase localized to the mitochondrium?"
    passages = [
        _passage("a", "Protoporphyrinogen oxidase is localized to mitochondria in mammalian cells."),
        _passage("b", "The oxidase localizes to mitochondria.", score=0.88),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True


def test_a_hyphenated_code_in_the_question_matches_the_unhyphenated_passage():
    query = "Can LB-100 sensitize ovarian carcinoma to cisplatin?"
    passages = [
        _passage("a", "LB100 sensitizes ovarian carcinoma cells to cisplatin."),
        _passage("b", "LB100 increased cisplatin cytotoxicity in ovarian carcinoma lines.", score=0.86),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True


def test_a_drug_class_word_need_not_appear_when_the_evidence_names_the_drug():
    query = "First-line antibiotic for community pneumonia with allergy check"
    passages = [
        _passage("g", "First-line guideline recommends amoxicillin for uncomplicated community pneumonia.", SourceType.CPG),
        _passage("s", "Contraindicated in severe penicillin allergy or prior anaphylaxis.", SourceType.SAFETY, score=0.88),
    ]
    facets = QueryNormalizer.build_facets(query)
    # A missing name is a blocker, so the gate would withhold at once. These passages miss facets
    # instead, which earns another search first.
    assert _decide(passages, facets, iteration=0, query=query).action == PolicyAction.RETRIEVE_MORE


def test_a_removed_patient_name_is_not_a_term_the_evidence_must_contain():
    query = "What dose of apixaban is used in atrial fibrillation for [REDACTED_NAME]?"
    decision = _decide(_literature(), QueryNormalizer.build_facets(query), query=query)
    assert (decision.passed, decision.grade) == (True, "limited")


def test_phase_iii_matches_phase_3_in_the_evidence():
    query = "Has MLE4901 been tested in phase III clinical trials?"
    passages = [
        _passage("a", "MLE4901 entered phase 3 trials in healthy volunteers."),
        _passage("b", "The phase 3 study of MLE4901 reported safety outcomes.", score=0.86),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_british_spelling_matches_the_american_form_in_the_evidence():
    query = "Is myc a tumour suppressor gene?"
    passages = [
        _passage("a", "MYC is a proto-oncogene, not a tumor suppressor."),
        _passage("b", "MYC overexpression drives tumor growth rather than suppressing it.", score=0.87),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_a_hyphenated_descriptor_matches_when_its_name_parts_appear():
    query = "Do U6-associated proteins Lsm4 and Lsm6 interact with SMN?"
    passages = [
        _passage("a", "Lsm4 and Lsm6 proteins bind U6 snRNA and interact with SMN."),
        _passage("b", "The Lsm4-Lsm6 complex binds U6 and SMN.", score=0.88),
    ]
    decision = _decide(passages, QueryNormalizer.build_facets(query), query=query)
    assert decision.passed is True
    assert decision.grade in {"strong", "moderate", "limited"}


def test_the_pipeline_gives_the_gate_the_question():
    """Without it a missing guideline still withholds, so limited answers would never be given."""
    root = Path(__file__).resolve().parents[1]
    for path, expected in (("app/medswin/orchestrator.py", 3), ("app/services/medswin/policy.py", 1)):
        calls = [
            node
            for node in ast.walk(ast.parse((root / path).read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.gate.check"
        ]
        assert sum(any(k.arg == "query" for k in call.keywords) for call in calls) == expected, path


@pytest.mark.parametrize(
    ("text", "source_type"),
    [
        ("Avoid apixaban in active bleeding.", SourceType.CPG),
        ("Warfarin is recommended. Avoid apixaban.", SourceType.CPG),
        ("Apixaban is not recommended. Avoid apixaban.", SourceType.CPG),
        ("Apixaban is not indicated here. Avoid apixaban.", SourceType.CPG),
        (RECOMMENDS_WITH_CAUTION, SourceType.SAFETY),
    ],
)
def test_a_real_warning_still_contradicts(text, source_type):
    assert infer_polarity(_passage("w", text, source_type), GUIDELINE) == EvidencePolarity.CONTRADICTS


# --- schema and wording ------------------------------------------------------


def test_a_stored_decision_without_the_new_fields_still_parses():
    old = PolicyDecision.model_validate({"passed": True, "action": "accept", "reason": "stored"})
    assert (old.grade, old.gaps) == (None, [])


def test_the_withheld_answer_uses_plain_words():
    from app.medswin.abstain import insufficient_answer

    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="Evidence is not sufficient.",
        missing_facets=[*INTERNAL_NAMES, "topical_evidence", "renal_dosing"],
    )
    text = insufficient_answer("Which dose?", decision)
    assert "clinical guideline recommendations" in text
    assert "renal dosing" in text
    assert "facet" not in text.lower()
    assert not any(name in text for name in (*INTERNAL_NAMES, "topical_evidence"))
