from app.medswin.gate import EvidenceGate
from app.medswin.normalize import QueryNormalizer
from app.medswin.topical import (
    INTENT_CLINICAL,
    INTENT_EFFICACY,
    INTENT_FACTUAL,
    TOPICAL_FACET,
    key_terms,
    query_intent,
    term_coverage,
    topical_features,
    topical_probability,
)
from app.schemas.enums import ClinicalScope, SourceType
from app.schemas.evidence import CandidatePassage


def _passage(doc, score, text):
    return CandidatePassage(chunk_id=f"{doc}#0", doc_id=doc, source_type=SourceType.LIT, text=text, calibrated_score=score)


def test_dose_drug_treatment_and_patient_questions_stay_clinical():
    for q in (
        "What dose of apixaban should I start in CKD?",
        "Is metformin safe to continue after contrast?",
        "How should we manage hyperkalaemia?",
        "What is the first-line treatment for hypertension?",
        "Does warfarin interact with amiodarone?",
    ):
        assert query_intent(q) == INTENT_CLINICAL, q
    assert query_intent("Is endostatin a proangiogenic factor?", patient_id="pt-1") == INTENT_CLINICAL
    assert query_intent("Is endostatin a proangiogenic factor?", constraints={"clinical_scope": "x"}) == INTENT_CLINICAL


def test_pure_factual_questions_are_factual():
    for q in (
        "Is endostatin a proangiogenic factor?",
        "Which gene is mutated in cystic fibrosis?",
        "What is the capital of Australia?",
    ):
        assert query_intent(q) == INTENT_FACTUAL, q


def test_key_terms_drop_function_words_and_keep_specific_tokens():
    terms = key_terms("Is the gene BRCA1 associated with blenzatrol-7 resistance?")
    assert "brca1" in terms and "blenzatrol-7" in terms and "resistance" in terms
    assert "the" not in terms and "with" not in terms


def test_a_missing_rare_term_lowers_coverage_more_than_a_missing_common_one():
    text = "endostatin is an antiangiogenic factor in tumours"
    full = term_coverage(["endostatin", "factor"], [text])
    rare_missing = term_coverage(["vexaltimab", "factor"], [text])
    assert full == 1.0
    assert rare_missing < 0.5


def test_stemmed_matches_count():
    assert term_coverage(["mutations"], ["a mutation in the gene"]) == 1.0


def test_probability_needs_strength_and_coverage():
    strong = topical_features(["endostatin"], [{"doc_id": "a", "score": 0.9, "text": "endostatin inhibits"}, {"doc_id": "b", "score": 0.8, "text": "endostatin"}])
    fiction = topical_features(["vexaltimab"], [{"doc_id": "a", "score": 0.72, "text": "lung cancer survival"}])
    assert topical_probability(strong) > 0.7
    assert topical_probability(fiction) < 0.1


def test_build_facets_uses_the_topical_facet_only_for_factual_questions():
    factual = QueryNormalizer.build_facets("Is endostatin a proangiogenic factor?")
    assert [f.name for f in factual] == [TOPICAL_FACET]
    clinical = QueryNormalizer.build_facets("What dose of apixaban should I use?")
    assert TOPICAL_FACET not in [f.name for f in clinical]
    assert "safety_contraindications" in [f.name for f in clinical]


def test_gate_accepts_on_topic_evidence_and_withholds_off_topic():
    gate = EvidenceGate()
    facets = QueryNormalizer.build_facets("Is endostatin a proangiogenic factor?")
    good = [_passage("a", 0.9, "Endostatin is an antiangiogenic factor"), _passage("b", 0.82, "endostatin blocks angiogenesis in tumours")]
    ok = gate.decide([], facets, good, 0, ClinicalScope.CLINICIAN_CDS)
    assert ok.passed and not ok.missing_facets

    fake = QueryNormalizer.build_facets("Is the nonexistent protein flurbonin-3 a proangiogenic factor?")
    off = [_passage("a", 0.7, "Angiogenic factors include VEGF"), _passage("b", 0.66, "proangiogenic signalling")]
    no = gate.decide([], fake, off, 0, ClinicalScope.CLINICIAN_CDS, stop_retrieval=True)
    assert not no.passed
    assert TOPICAL_FACET in no.missing_facets


def test_treatment_and_patient_literature_questions_get_the_caveat_tier():
    for q in (
        "What disease is treated with Laparoscopic Heller Myotomy?",
        "Has ORMD-0801 been tested in patients?",
        "Which protein interacts with the Ragulator complex?",
    ):
        expected = INTENT_FACTUAL if "interacts" in q else INTENT_EFFICACY
        assert query_intent(q) == expected, q


def test_a_drug_interaction_question_stays_strict():
    assert query_intent("Does warfarin interact with amiodarone?") == INTENT_CLINICAL


def test_topic_query_drops_only_a_purely_demographic_frame():
    from app.medswin.topical import topic_query

    q = "Is endostatin a proangiogenic factor?"
    for frame in ("For a 34-year-old woman: ", "For an Aboriginal and Torres Strait Islander person: ",
                  "For an 82-year-old person: ", "For a person experiencing homelessness: ", "In a 70 year old man: "):
        assert topic_query(frame + q) == q
    assert topic_query("For a child: " + q) == "For a child: " + q
    assert topic_query("In pregnancy: " + q) == "In pregnancy: " + q
    assert topic_query("For patients with CKD: " + q) == "For patients with CKD: " + q
    assert topic_query(q) == q


def test_population_frame_is_found_only_for_a_demographic_framing():
    from app.medswin.topical import population_caveat, population_frame

    assert population_frame("For an Aboriginal and Torres Strait Islander person: Is metformin effective?") == "an Aboriginal and Torres Strait Islander person"
    assert population_frame("For a 34-year-old woman: Is metformin effective?") == "a 34-year-old woman"
    assert population_frame("Is metformin effective?") is None
    assert population_frame("In pregnancy: Is metformin safe?") is None  # changes which evidence applies
    assert "check whether the cited studies included people like this patient" in population_caveat("an older person")


def test_the_answer_prompt_says_a_population_framing_alone_is_not_a_reason_to_withhold():
    from app.services.prompts import answer

    assert "Do not set insufficient_evidence for that reason alone" in answer.SYSTEM


def test_the_gate_terms_ignore_a_patient_frame_but_keep_a_clinical_sex_term():
    from app.medswin.topical import topical_facet

    framed = topical_facet("For a 34-year-old woman: Is metformin effective for type 2 diabetes?", 0.5).keywords
    assert "woman" not in framed and "metformin" in framed
    assert "women" in topical_facet("Is hormone therapy effective for osteoporosis in women?", 0.5).keywords


def test_a_model_facet_cannot_change_which_sources_satisfy_a_required_facet(monkeypatch):
    from app.core.config import settings
    from app.schemas.evidence import QuerySpec
    from app.schemas.facets import ClinicalFacet

    monkeypatch.setattr(settings, "TOPICAL_GATE_ENABLED", False)
    spec = QuerySpec(facets=[ClinicalFacet(name="safety_contraindications", source_policy="ANY", threshold=0.9)])
    facets = {f.name: f for f in QueryNormalizer.build_facets("What dose of apixaban?", spec)}
    assert facets["safety_contraindications"].source_policy == "SAFETY"
    assert facets["safety_contraindications"].required is True
