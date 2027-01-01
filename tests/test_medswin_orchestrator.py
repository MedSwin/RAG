import numpy as np

from app.agents.base import parse_claims
from app.medswin.normalize import QueryNormalizer
from app.models.medswin import CandidatePassage, ClinicalFacet, ClinicalScope, QuerySpec, SourceType
from app.schemas.enums import PipelineId, PolicyAction
from app.schemas.traces import AuditTrace, RerankTrace, RetrievalTrace
from app.services.medswin.orchestrator import MedSwinOrchestrator


class FakeEmbeddingClient:
    async def embed(self, texts):
        return [np.array([1.0, 0.0], dtype=np.float32)]


class FakeRetriever:
    async def retrieve(self, **kwargs):
        passage = CandidatePassage(
            chunk_id="c1",
            doc_id="d1",
            source_type=SourceType.CPG,
            text="Guideline recommendation supports therapy.",
            section="Recommendations",
            calibrated_score=0.9,
            rerank_score=0.9,
            fusion_score=0.9,
            evidence_grade_score=0.95,
        )
        return [passage], RetrievalTrace(union_count=1)

    async def rerank(self, query, candidates, **_kwargs):
        return candidates, RerankTrace(calibration_version="test")

    def fuse_and_select(self, candidates, facets=None, agent_weights=None):
        return candidates

    def rank(self, candidates, facets=None):
        return candidates

    def select(self, candidates, facets=None, agent_weights=None, token_budget=None):
        return candidates

    def build_bundle(self, passages, **kwargs):
        from app.models.medswin import EvidenceBundle

        return EvidenceBundle(
            passages=passages,
            total_tokens=20,
            cpg_count=1,
            emr_count=0,
            lit_count=0,
            safety_count=0,
            facet_coverage=kwargs.get("facet_coverage") or [],
            evidence_ledger=kwargs.get("evidence_ledger") or [],
            contradictions=kwargs.get("contradictions") or [],
            policy_decision=kwargs.get("policy_decision"),
        )


class EmptyRepo:
    async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
        return []


async def _noop_agents(*args, **kwargs):
    return []


def test_the_dense_query_drops_the_chart_history():
    import asyncio

    seen = []

    class Embedder:
        async def embed(self, texts):
            seen.extend(texts)
            return [np.array([1.0, 0.0], dtype=np.float32)]

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            note = "Avoid apixaban. " + " ".join(f"history{i}" for i in range(40))
            return [{"source_type": "EMR", "text": note}]

    class RecordingRetriever(FakeRetriever):
        def __init__(self):
            self.rerank_queries = []
            self.retrieve_queries = []

        async def rerank(self, query, candidates, **_kwargs):
            self.rerank_queries.append(query)
            return await super().rerank(query, candidates)

        async def retrieve(self, **kwargs):
            self.retrieve_queries.append(kwargs.get("query") or "")
            return await super().retrieve(**kwargs)

    retriever = RecordingRetriever()
    orchestrator = MedSwinOrchestrator(
        embedding_client=Embedder(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    orchestrator.retriever = retriever
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which metformin dose?")
    asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            "Which metformin dose?",
            QuerySpec(canonical_terms=["metformin"]),
            "org",
            "pt-1",
            {},
            trace,
        )
    )
    assert seen
    assert "Avoid apixaban." in seen[0]
    assert "metformin" in seen[0].lower()
    assert "history39" not in seen[0]
    assert "history39" in trace.retrieval_query
    assert retriever.rerank_queries
    assert "Avoid apixaban." in retriever.rerank_queries[0]
    assert "metformin" in retriever.rerank_queries[0].lower()
    assert "history39" not in retriever.rerank_queries[0]
    assert "history39" in retriever.retrieve_queries[0]


def test_the_retrieval_query_stores_the_redacted_patient_synopsis():
    import asyncio

    seen = []

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **kwargs):
            seen.append(kwargs)
            return [{"source_type": "EMR", "text": "Call 555-234-5678. Creatinine is 1.4."}]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert returned == trace.retrieval_query
    assert "555-234-5678" not in returned
    assert "Creatinine is 1.4." in returned
    assert "[REDACTED_PHONE]" in returned
    assert trace.messages[-1].content.startswith("Built retrieval-only patient synopsis")
    assert seen == [{"source_type": "EMR", "limit": 3}]
    asked = asyncio.run(
        orchestrator._patient_query("Call 555-234-5678 about the dose", "org", None, {}, trace)
    )
    assert "555-234-5678" not in asked
    assert "[REDACTED_PHONE]" in asked


def test_the_stored_synopsis_keeps_chart_words():
    import asyncio

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [
                {
                    "chunk_id": "chart-9",
                    "source_type": "EMR",
                    "text": "Avoid warfarin. Email nurse@clinic.test. DOB: 01/02/1940.",
                },
                {"chunk_id": "chart-2", "source_type": "EMR", "text": "Age 80."},
                {"chunk_id": "chart-3", "source_type": "EMR", "text": "Creatinine is 1.4."},
                {"chunk_id": "chart-4", "source_type": "EMR", "text": "Avoid apixaban."},
            ]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert "Avoid warfarin." in returned
    assert "Age 80." in returned
    assert "Creatinine is 1.4." in returned
    assert "Avoid apixaban." not in returned
    assert "chart-9" not in returned
    assert "nurse@clinic.test" not in returned
    assert "[REDACTED_EMAIL]" in returned
    assert "01/02/1940" not in returned
    assert "[REDACTED_DOB]" in returned


def test_a_long_chart_note_keeps_the_next_caution():
    import asyncio

    filler = " ".join(["history"] * 200)

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [
                {"source_type": "EMR", "text": filler},
                {"source_type": "EMR", "text": "Avoid apixaban."},
            ]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert "Avoid apixaban." in returned
    assert returned.split().count("history") < 140


def test_a_caution_at_the_end_of_a_long_note_stays_in_the_synopsis():
    import asyncio

    note = " ".join(["history"] * 200) + " Avoid apixaban."

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [{"source_type": "EMR", "text": note}]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert "Avoid apixaban." in returned
    assert len(returned.split()) <= 160


def test_a_second_caution_in_a_long_note_stays_in_the_synopsis():
    import asyncio

    note = " ".join(["history"] * 150) + " Avoid warfarin. Avoid apixaban."

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [{"source_type": "EMR", "text": note}]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert "Avoid warfarin." in returned
    assert "Avoid apixaban." in returned
    assert len(returned.split()) <= 160


def test_a_chart_warning_stays_when_dose_lines_fill_the_row():
    from app.medswin.orchestrator import _chart_synopsis

    sentence = "The patient takes {drug} 150 mg twice daily with breakfast."
    drugs = [
        "dabigatran",
        "rivaroxaban",
        "edoxaban",
        "warfarin",
        "heparin",
        "enoxaparin",
        "aspirin",
        "ibuprofen",
        "ketorolac",
        "metformin",
    ]
    note = " ".join(sentence.format(drug=drug) for drug in drugs) + " Avoid apixaban."
    synopsis = _chart_synopsis(
        [
            {"text": note},
            {"text": "Age 80 years."},
            {"text": "Creatinine is 1.4 today."},
        ]
    )
    lowered = synopsis.lower()
    assert "avoid apixaban" in lowered
    assert "warfarin" in lowered
    assert len(synopsis.split()) <= 140


def test_a_later_drug_stays_when_repeated_chart_cautions_fill_the_row():
    from app.medswin.orchestrator import _chart_synopsis

    note = " ".join(
        ["Avoid warfarin because the bleed risk stays high for this patient today."] * 30
    ) + " Avoid apixaban."
    synopsis = _chart_synopsis(
        [{"text": note}, {"text": "Age 80."}, {"text": "Clinic follow-up."}]
    )
    lowered = synopsis.lower()
    assert "warfarin" in lowered
    assert "apixaban" in lowered
    assert len(synopsis.split()) <= 140


def test_a_later_drug_stays_when_earlier_chart_cautions_are_long():
    from app.medswin.orchestrator import _chart_synopsis

    note = " ".join(
        f"Avoid warfarin because the monitoring plan stays long in note {index}."
        for index in range(8)
    ) + " Avoid apixaban."
    synopsis = _chart_synopsis(
        [{"text": note}, {"text": "Creatinine is 1.4."}, {"text": "Age 80."}]
    )
    lowered = synopsis.lower()
    assert "warfarin" in lowered
    assert "apixaban" in lowered
    assert len(synopsis.split()) <= 140


def test_a_caution_qualifier_at_the_end_of_a_long_note_stays():
    import asyncio

    note = " ".join(["history"] * 150) + " Use apixaban with caution."

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [{"source_type": "EMR", "text": note}]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert "Use apixaban with caution." in returned


def test_monitoring_at_the_end_of_a_long_note_does_not_replace_the_start():
    import asyncio

    note = "Creatinine is 1.4. " + " ".join(["history"] * 150) + " The plan includes monitoring."

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [{"source_type": "EMR", "text": note}]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert "Creatinine is 1.4." in returned
    assert "monitoring" not in returned


def test_a_late_caution_reaches_the_specialist_pool():
    import asyncio

    passages = [
        CandidatePassage(
            chunk_id=f"fill-{index}",
            doc_id=f"fill-{index}",
            source_type=SourceType.CPG,
            text=f"A general diet note {index}.",
            calibrated_score=0.95,
        )
        for index in range(41)
    ]
    passages.append(
        CandidatePassage(
            chunk_id="caution",
            doc_id="caution",
            source_type=SourceType.SAFETY,
            text="Avoid apixaban.",
            calibrated_score=0.90,
        )
    )
    seen = []
    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )

    async def retrieve(**kwargs):
        return list(passages), RetrievalTrace(union_count=len(passages))

    async def rerank(query, candidates, **kwargs):
        return list(candidates), RerankTrace()

    async def _capture(**kwargs):
        seen.append([item.chunk_id for item in kwargs["candidates"]])
        return []

    orchestrator.retriever.retrieve = retrieve
    orchestrator.retriever.rerank = rerank
    orchestrator._dispatch_agents = _capture
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    spec = QuerySpec(canonical_terms=["apixaban"], facets=[
        ClinicalFacet(name="safety_contraindications", required=True, threshold=0.7, keywords=["apixaban"])
    ])
    bundle, _check = asyncio.run(
        orchestrator._retrieve_with_sufficiency("Which dose?", spec, "org", None, {}, trace)
    )
    assert seen
    assert "caution" in seen[0]
    assert seen[0][0] == "caution"
    assert bundle.passages
    assert bundle.passages[0].chunk_id == "caution"


def test_the_model_question_drops_the_phone():
    import asyncio

    seen = []

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Traces:
        async def create(self, trace, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            seen.append(query)
            return QuerySpec(canonical_terms=["metformin"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            seen.append(query)
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()

    async def _retrieve(**kwargs):
        from app.schemas.evidence import EvidenceBundle, PolicyDecision

        seen.append(kwargs["query"])
        bundle = EvidenceBundle(
            passages=[],
            total_tokens=0,
            cpg_count=0,
            emr_count=0,
            lit_count=0,
            policy_decision=PolicyDecision(
                passed=False, action=PolicyAction.INSUFFICIENT_EVIDENCE, reason="stop"
            ),
        )
        return bundle, type("Check", (), {"iteration": 0, "policy_decision": bundle.policy_decision})()

    orchestrator._retrieve_with_sufficiency = _retrieve
    asyncio.run(
        orchestrator.chat(query="Call 555-234-5678 about metformin", user_id="u1", org_id="org1")
    )
    assert seen
    assert all("555-234-5678" not in item for item in seen)
    assert any("[REDACTED_PHONE]" in item for item in seen)


def test_query_spec_coercion_recovers_malformed_llm_fields():
    data = QueryNormalizer(None).coerce_spec({
        "canonical_terms": ["heart failure"],
        "clinical_scope": "treatment evidence retrieval",
        "facets": [
            {
                "name": "treatment",
                "threshold": "relevant to intervention comparative effectiveness",
                "weight": "1.25",
                "keywords": "therapy",
            }
        ],
    })

    spec = QuerySpec(**data)

    assert spec.clinical_scope == ClinicalScope.CLINICIAN_CDS
    assert spec.facets[0].threshold == 0.70
    assert spec.facets[0].weight == 1.25
    assert spec.facets[0].keywords == ["therapy"]
    assert spec.facets[0].required is False

    high = QueryNormalizer(None).coerce_spec({"facets": [{"name": "extra", "threshold": 4.0, "required": True}]})
    assert high["facets"][0]["threshold"] <= 1.0
    extra = QueryNormalizer.build_facets("guideline management", QuerySpec(**high), {}, None)
    added = next(facet for facet in extra if facet.name == "extra")
    assert added.required is False
    from app.core.config import settings

    assert added.threshold <= settings.SUFF_CRITICAL_FACET_THRESHOLD


def test_claim_parser_keeps_only_retrieved_chunks_and_canonical_facets():
    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Avoid therapy in severe renal impairment.",
        calibrated_score=0.8,
    )
    facets = [ClinicalFacet(name="safety_contraindications")]
    batch = parse_claims(
        "safety",
        {
            "claims": [
                {"facet": "contraindication", "claim": "Avoid in renal impairment", "chunk_id": "c1", "polarity": "safety"},
                {"facet": "safety", "claim": "hallucinated", "chunk_id": "missing", "polarity": "supports"},
            ]
        },
        [passage],
        facets=facets,
    )
    assert len(batch.claims) == 1
    assert batch.claims[0].facet == "safety_contraindications"
    assert batch.claims[0].chunk_id == "c1"


def test_a_retrieval_failure_abstains_once():
    import asyncio

    class _FailedRetriever(FakeRetriever):
        def __init__(self):
            self.calls = 0

        async def retrieve(self, **kwargs):
            self.calls += 1
            return [], RetrievalTrace(union_count=0, error="Dense retrieval failed: RuntimeError")

    orchestrator = MedSwinOrchestrator(embedding_client=FakeEmbeddingClient(), reranker_client=None)
    retriever = _FailedRetriever()
    orchestrator.retriever = retriever
    orchestrator.chunk_repo = EmptyRepo()
    orchestrator._dispatch_agents = _noop_agents
    from app.schemas.traces import AuditTrace

    trace = AuditTrace(trace_id="t-fail", session_id="s1", user_id="u1", org_id="org1", query="q")
    bundle, final_check = asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            query="What treatment is safe?",
            query_spec=QuerySpec(canonical_terms=["treatment"]),
            org_id="org1",
            patient_id=None,
            constraints={},
            trace=trace,
        )
    )
    assert retriever.calls == 1
    assert final_check.policy_decision.reason == "Retrieval failed."
    assert final_check.policy_decision.action == PolicyAction.INSUFFICIENT_EVIDENCE
    assert bundle.policy_decision.reason == "Retrieval failed."
    assert bundle.passages == []
    assert trace.retrieval_backend == "error"


def test_retrieve_with_sufficiency_returns_policy_artifacts_for_insufficient_bundle():
    import asyncio

    orchestrator = MedSwinOrchestrator(embedding_client=FakeEmbeddingClient(), reranker_client=None)
    orchestrator.retriever = FakeRetriever()
    orchestrator.chunk_repo = EmptyRepo()
    orchestrator._dispatch_agents = _noop_agents
    from app.schemas.traces import AuditTrace

    trace = AuditTrace(trace_id="t1", session_id="s1", user_id="u1", org_id="org1", query="q", patient_id="patient1")
    bundle, final_check = asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            query="What treatment is safe for this patient?",
            query_spec=QuerySpec(canonical_terms=["treatment"]),
            org_id="org1",
            patient_id="patient1",
            constraints={},
            trace=trace,
        )
    )

    assert bundle.policy_decision is not None
    assert bundle.policy_decision.passed is False
    assert bundle.facet_coverage
    assert trace.policy_decisions
    assert final_check is not None
    assert final_check.passed is False


def test_two_stage_skips_mac_but_keeps_gate():
    import asyncio

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.retriever = FakeRetriever()
    orchestrator.chunk_repo = EmptyRepo()
    from app.schemas.traces import AuditTrace

    trace = AuditTrace(trace_id="t4", session_id="s1", user_id="u1", org_id="org1", query="q", patient_id="patient1")
    bundle, final_check = asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            query="What treatment is safe for this patient?",
            query_spec=QuerySpec(canonical_terms=["treatment"]),
            org_id="org1",
            patient_id="patient1",
            constraints={},
            trace=trace,
        )
    )

    assert final_check is not None
    assert final_check.passed is False
    assert bundle.policy_decision is not None
    assert bundle.policy_decision.passed is False
    mac = [call for call in trace.tool_calls if call.tool_name == "pipeline.mac"]
    assert mac
    assert mac[0].result["status"] == "skipped_by_pipeline"


def test_two_stage_does_not_adjudicate_a_conflict(monkeypatch):
    import asyncio

    calls = []

    def _spy(pairs, batches):
        calls.append(list(batches))
        return pairs

    monkeypatch.setattr("app.medswin.orchestrator.adjudicate_contradictions", _spy)
    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.retriever = FakeRetriever()
    orchestrator.chunk_repo = EmptyRepo()
    from app.schemas.traces import AuditTrace

    trace = AuditTrace(trace_id="t4b", session_id="s1", user_id="u1", org_id="org1", query="q", patient_id="patient1")
    asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            query="What treatment is safe for this patient?",
            query_spec=QuerySpec(canonical_terms=["treatment"]),
            org_id="org1",
            patient_id="patient1",
            constraints={},
            trace=trace,
        )
    )
    assert orchestrator.policy.enable_mac is False
    assert calls == []


def test_retrieval_packs_with_the_policy_token_budget(monkeypatch):
    import asyncio

    seen = {}

    def _pack(selected, facets=None, token_budget=None):
        seen["token_budget"] = token_budget
        return selected

    monkeypatch.setattr("app.medswin.orchestrator.pack_bundle", _pack)
    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.policy = type(orchestrator.policy)(
        **{**orchestrator.policy.__dict__, "generation_token_budget": 222}
    )
    orchestrator.retriever = FakeRetriever()
    orchestrator.chunk_repo = EmptyRepo()
    from app.schemas.traces import AuditTrace

    trace = AuditTrace(trace_id="t5", session_id="s1", user_id="u1", org_id="org1", query="q")
    asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            query="What treatment is safe?",
            query_spec=QuerySpec(canonical_terms=["treatment"]),
            org_id="org1",
            patient_id=None,
            constraints={},
            trace=trace,
        )
    )
    assert seen["token_budget"] == 222


def test_a_later_drug_stays_when_repeated_cautions_fill_the_specialist_list():
    from app.medswin.orchestrator import _specialist_candidates

    repeated = [
        CandidatePassage(
            chunk_id=f"w-{index}",
            doc_id=f"w-{index}",
            source_type=SourceType.SAFETY,
            text=f"Avoid warfarin. note {index}",
            calibrated_score=0.90,
            safety_score=0.90,
        )
        for index in range(40)
    ]
    later = CandidatePassage(
        chunk_id="apix",
        doc_id="apix",
        source_type=SourceType.SAFETY,
        text="Avoid apixaban.",
        calibrated_score=0.60,
        safety_score=0.40,
    )
    shown = _specialist_candidates([*repeated, later])
    ids = [item.chunk_id for item in shown]
    assert "apix" in ids
    assert any(chunk_id.startswith("w-") for chunk_id in ids)
    assert len(shown) <= 40


def test_a_dropped_caution_stays_on_the_rejected_list():
    from app.medswin.orchestrator import rejected_chunk_ids

    fillers = [
        CandidatePassage(
            chunk_id=f"filler-{index}",
            doc_id=f"doc-{index}",
            source_type=SourceType.LIT,
            text="A general note.",
            calibrated_score=0.90,
        )
        for index in range(50)
    ]
    caution = CandidatePassage(
        chunk_id="caution",
        doc_id="doc-caution",
        source_type=SourceType.SAFETY,
        text="Avoid apixaban.",
        calibrated_score=0.80,
        safety_score=0.80,
    )
    dropped = rejected_chunk_ids([*fillers, caution], {"kept"})
    assert dropped[0] == "caution"
    assert "filler-49" not in dropped
    assert len(dropped) == 50


def test_a_later_drug_stays_when_repeated_cautions_fill_the_rejected_list():
    from app.medswin.orchestrator import rejected_chunk_ids

    repeated = [
        CandidatePassage(
            chunk_id=f"w-{index}",
            doc_id=f"w-{index}",
            source_type=SourceType.SAFETY,
            text=f"Avoid warfarin. note {index}",
            calibrated_score=0.90,
            safety_score=0.90,
        )
        for index in range(50)
    ]
    later = CandidatePassage(
        chunk_id="apix",
        doc_id="apix",
        source_type=SourceType.SAFETY,
        text="Avoid apixaban.",
        calibrated_score=0.60,
        safety_score=0.40,
    )
    dropped = rejected_chunk_ids([*repeated, later], set())
    assert "apix" in dropped
    assert any(chunk_id.startswith("w-") for chunk_id in dropped)
    assert len(dropped) <= 50


def test_supplied_session_id_is_created_when_it_is_missing():
    import asyncio

    created = []

    class Sessions:
        async def update_last_active(self, session_id, org_id, user_id=None):
            return False

        async def create(self, session, org_id):
            created.append((session.session_id, session.user_id, org_id))
            return {"session_id": session.session_id}

    orchestrator = MedSwinOrchestrator(embedding_client=FakeEmbeddingClient(), reranker_client=None)
    orchestrator.session_repo = Sessions()
    session_id = asyncio.run(orchestrator._open_session("sess-live-cdss-001", "dr-chen", "st-vincent-cdss", {}))
    assert session_id == "sess-live-cdss-001"
    assert created == [("sess-live-cdss-001", "dr-chen", "st-vincent-cdss")]


def test_a_second_patient_opens_a_new_session():
    import asyncio

    class Sessions:
        def __init__(self):
            self.rows = {}

        async def update_last_active(self, session_id, org_id, user_id=None):
            row = self.rows.get((session_id, org_id))
            return bool(row and row.get("user_id") == user_id)

        async def get_by_id(self, session_id, org_id):
            return self.rows.get((session_id, org_id))

        async def create(self, session, org_id):
            self.rows[(session.session_id, org_id)] = session.model_dump()
            return {}

        async def claim_patient(self, session_id, org_id, user_id, patient_id):
            row = self.rows.get((session_id, org_id))
            if row and row.get("user_id") == user_id and not row.get("patient_id"):
                row["patient_id"] = patient_id
                return True
            return False

    orchestrator = MedSwinOrchestrator(embedding_client=FakeEmbeddingClient(), reranker_client=None)
    repo = Sessions()
    orchestrator.session_repo = repo
    first = asyncio.run(orchestrator._open_session("sess-1", "dr-chen", "org-a", {}, patient_id="patient-1"))
    second = asyncio.run(orchestrator._open_session("sess-1", "dr-chen", "org-a", {}, patient_id="patient-2"))
    assert first == "sess-1"
    assert second != "sess-1"
    assert repo.rows[("sess-1", "org-a")]["patient_id"] == "patient-1"
    assert repo.rows[(second, "org-a")]["patient_id"] == "patient-2"


def test_an_empty_accept_is_stored_as_insufficient():
    import asyncio

    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import EvidenceBundle, PolicyDecision

    stored = []

    class Traces:
        async def create(self, trace, org_id):
            stored.append(trace)
            return {}

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    bundle = EvidenceBundle(
        passages=[],
        total_tokens=0,
        cpg_count=0,
        emr_count=0,
        lit_count=0,
        policy_decision=PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="empty pass"),
    )

    async def _retrieve(**kwargs):
        return bundle, type("Check", (), {"iteration": 0})()

    orchestrator._retrieve_with_sufficiency = _retrieve
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))
    assert response.policy_decision.passed is False
    assert response.policy_decision.action == PolicyAction.INSUFFICIENT_EVIDENCE
    assert stored[-1].policy_decisions[-1].action == PolicyAction.INSUFFICIENT_EVIDENCE
    assert response.session_id and response.session_id == stored[-1].session_id


def test_a_synthesis_abstain_is_the_last_stored_decision():
    import asyncio

    from app.schemas.evidence import AnswerArtifact, AnswerProvenance, EvidenceBundle, PolicyDecision

    stored = []

    class Traces:
        async def create(self, trace, org_id):
            stored.append(trace)
            return {}

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline text.",
        calibrated_score=0.9,
    )
    accept = PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="gate passed")
    bundle = EvidenceBundle(
        passages=[passage],
        total_tokens=12,
        cpg_count=1,
        emr_count=0,
        lit_count=0,
        policy_decision=accept,
    )

    async def _retrieve(**kwargs):
        kwargs["trace"].policy_decisions.append(accept)
        return bundle, type("Check", (), {"iteration": 0, "policy_decision": accept})()

    async def _abstain(*args, **kwargs):
        return "", AnswerProvenance(), AnswerArtifact(content="", rendered_text="", abstained=True)

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    orchestrator._retrieve_with_sufficiency = _retrieve
    orchestrator.synthesis_agent.synthesize_with_artifact = _abstain
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))
    actions = [item.action for item in stored[-1].policy_decisions]
    assert actions[0] == PolicyAction.ACCEPT
    assert actions[-1] == PolicyAction.INSUFFICIENT_EVIDENCE
    assert response.policy_decision.action == PolicyAction.INSUFFICIENT_EVIDENCE
    assert response.policy_decision.passed is False
    assert response.degraded_mode.get("synthesis") is True
    assert stored[-1].degraded_mode.get("synthesis") is True




def test_a_request_past_its_budget_ends_in_a_stored_abstention(monkeypatch):
    """Agentic audit M5, story S-budget-1: a stuck model call no longer holds the request open."""
    import time as _time

    from app.core.config import settings

    monkeypatch.setattr(settings, "CHAT_DEADLINE_S", 0.5)
    import asyncio

    from app.schemas.evidence import AnswerArtifact, AnswerProvenance, EvidenceBundle, PolicyDecision

    stored = []

    class Traces:
        async def create(self, trace, org_id):
            stored.append(trace)
            return {}

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline text.",
        calibrated_score=0.9,
    )
    accept = PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="gate passed")
    bundle = EvidenceBundle(
        passages=[passage],
        total_tokens=12,
        cpg_count=1,
        emr_count=0,
        lit_count=0,
        policy_decision=accept,
    )

    async def _retrieve(**kwargs):
        kwargs["trace"].policy_decisions.append(accept)
        return bundle, type("Check", (), {"iteration": 0, "policy_decision": accept})()

    async def _abstain(*args, **kwargs):
        await asyncio.sleep(30)  # a model call that never returns in time
        return "", AnswerProvenance(), AnswerArtifact(content="", rendered_text="", abstained=True)

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    orchestrator._retrieve_with_sufficiency = _retrieve
    orchestrator.synthesis_agent.synthesize_with_artifact = _abstain
    started = _time.perf_counter()
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))
    assert _time.perf_counter() - started < 5
    assert response.degraded_mode.get("deadline") is True
    assert response.answer_artifact.abstained is True
    assert "time allowed" in response.answer
    assert stored and stored[-1].degraded_mode.get("deadline") is True


def test_a_cut_off_answer_is_recorded_on_the_trace():
    """Agentic audit M4: how the answer's model call ended is on the trace."""
    import asyncio

    from app.schemas.evidence import AnswerArtifact, AnswerProvenance, EvidenceBundle, PolicyDecision

    stored = []

    class Traces:
        async def create(self, trace, org_id):
            stored.append(trace)
            return {}

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline text.",
        calibrated_score=0.9,
    )
    accept = PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="gate passed")
    bundle = EvidenceBundle(
        passages=[passage],
        total_tokens=12,
        cpg_count=1,
        emr_count=0,
        lit_count=0,
        policy_decision=accept,
    )

    async def _retrieve(**kwargs):
        kwargs["trace"].policy_decisions.append(accept)
        return bundle, type("Check", (), {"iteration": 0, "policy_decision": accept})()

    async def _abstain(*args, **kwargs):
        generation = {"finish_reason": "length", "schema_constrained": True, "response_format_dropped": False}
        unchecked = {"status": "not_checked", "reason": "patient_specific", "verdict": None}
        return "", AnswerProvenance(), AnswerArtifact(content="", rendered_text="", abstained=True, generation=generation, decision_check=unchecked)

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    orchestrator._retrieve_with_sufficiency = _retrieve
    orchestrator.synthesis_agent.synthesize_with_artifact = _abstain
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))
    calls = [c for c in stored[-1].tool_calls if c.tool_name == "model.answer"]
    assert calls and calls[0].result["finish_reason"] == "length"
    assert response.degraded_mode.get("generation") is True
    # A verdict never sent to the hosted decider is not recorded as a decision.yes_no call (ADR 0006).
    names = [c.tool_name for c in stored[-1].tool_calls]
    assert "decision.not_checked" in names and "decision.yes_no" not in names

def test_a_saturated_queue_abstains_on_the_same_model():
    import asyncio

    import httpx

    from app.schemas.evidence import EvidenceBundle, PolicyDecision

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Traces:
        async def create(self, trace, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    class LocalQueue:
        def __init__(self):
            self.calls = []

        async def post(self, url, json, headers):
            self.calls.append(url)
            request = httpx.Request("POST", url)
            return httpx.Response(503, request=request)

    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline recommendation supports treatment.",
        calibrated_score=0.9,
    )
    accept = PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="gate passed")
    bundle = EvidenceBundle(
        passages=[passage],
        total_tokens=12,
        cpg_count=1,
        emr_count=0,
        lit_count=0,
        policy_decision=accept,
    )

    async def _retrieve(**kwargs):
        kwargs["trace"].policy_decisions.append(accept)
        return bundle, type("Check", (), {"iteration": 0, "policy_decision": accept})()

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    queue = LocalQueue()
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    orchestrator.supervisor.backend = "medswin_local"
    orchestrator.supervisor.model = "MedSwin/MedSwin-DaRE-TIES-KD-0.7"
    orchestrator.supervisor.base_url = "http://127.0.0.1:9/v1/chat/completions"
    orchestrator.supervisor.client = queue
    orchestrator._retrieve_with_sufficiency = _retrieve
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))

    assert queue.calls == [
        "http://127.0.0.1:9/v1/chat/completions",
        "http://127.0.0.1:9/v1/chat/completions",
    ]
    assert response.generator_profile == "medswin"
    assert response.answer_artifact.abstained is True
    assert response.policy_decision.passed is False
    assert response.policy_decision.action == PolicyAction.INSUFFICIENT_EVIDENCE
    assert "evidence check failed" in response.answer.lower()
    assert "start warfarin" not in response.answer.lower()


def test_trace_failure_keeps_the_gated_answer():
    import asyncio

    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import EvidenceBundle, PolicyDecision

    class BoomTrace:
        async def create(self, trace, org_id):
            raise RuntimeError("mongo down")

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return []

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = BoomTrace()
    orchestrator.normalizer = Normalizer()
    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="No evidence.",
    )
    bundle = EvidenceBundle(
        passages=[],
        total_tokens=0,
        cpg_count=0,
        emr_count=0,
        lit_count=0,
        policy_decision=decision,
    )

    async def _retrieve(**kwargs):
        return bundle, type("Check", (), {"iteration": 0})()

    orchestrator._retrieve_with_sufficiency = _retrieve
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))
    assert response.degraded_mode.get("trace") is True
    assert response.policy_decision.action == PolicyAction.INSUFFICIENT_EVIDENCE
    assert "insufficient" in response.answer.lower()


def test_session_failure_keeps_the_gated_answer():
    import asyncio

    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import EvidenceBundle, PolicyDecision

    class BoomSession:
        async def create(self, session, org_id):
            raise RuntimeError("mongo down")

    class Traces:
        async def create(self, trace, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return []

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = BoomSession()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="No evidence.",
    )
    bundle = EvidenceBundle(
        passages=[],
        total_tokens=0,
        cpg_count=0,
        emr_count=0,
        lit_count=0,
        policy_decision=decision,
    )

    async def _retrieve(**kwargs):
        return bundle, type("Check", (), {"iteration": 0})()

    orchestrator._retrieve_with_sufficiency = _retrieve
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))
    assert response.degraded_mode.get("session") is True
    assert response.policy_decision.action == PolicyAction.INSUFFICIENT_EVIDENCE
    assert "insufficient" in response.answer.lower()


def test_failed_request_does_not_leak_previous_ranked_evidence():
    import asyncio

    class Sessions:
        async def create(self, session, org_id):
            return {}

    stored = []

    class Traces:
        async def create(self, trace, org_id):
            stored.append(trace)
            return {}

    class Embedder:
        def __init__(self):
            self.empty = False

        async def embed(self, texts):
            return [] if self.empty else [np.array([1.0, 0.0], dtype=np.float32)]

    class Normalizer:
        def __init__(self):
            self.fail = False

        async def normalize(self, query, trace):
            if self.fail:
                raise RuntimeError("normalizer failed")
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.99)]

    embedder = Embedder()
    normalizer = Normalizer()
    orchestrator = MedSwinOrchestrator(
        embedding_client=embedder, reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.retriever = FakeRetriever()
    orchestrator.chunk_repo = EmptyRepo()
    orchestrator.normalizer = normalizer

    first = asyncio.run(orchestrator.chat(query="q1", user_id="u1", org_id="org-a"))
    assert [item.doc_id for item in first.ranked_evidence] == ["d1"]

    embedder.empty = True
    second = asyncio.run(orchestrator.chat(query="q2", user_id="u2", org_id="org-b"))
    assert second.ranked_evidence == []

    embedder.empty = False
    normalizer.fail = True
    third = asyncio.run(
        orchestrator.chat(query="q3", user_id="u3", org_id="org-c", hook_instance="hook-9")
    )
    assert third.ranked_evidence == []
    assert third.degraded_mode.get("error") is True
    assert third.policy_decision is not None
    assert third.policy_decision.passed is False
    assert third.answer_artifact.abstained is True
    assert stored[-1].error_type == "RuntimeError"
    assert stored[-1].generator_profile == third.generator_profile
    assert stored[-1].generator_model == orchestrator.supervisor.model
    assert stored[-1].generator_model
    assert stored[-1].hook_instance == "hook-9"
    assert stored[0].retrieval_query == "q1"
    assert stored[0].retrieval_traces[0].query == "q1"
    assert "normalizer failed" not in (stored[-1].final_answer or "")


def test_the_answer_model_sees_the_patient_chart():
    import asyncio

    from app.agents.synthesis import SynthesisAgent
    from app.schemas.evidence import EvidenceBundle, PolicyDecision

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Traces:
        async def create(self, trace, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["dose"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return []

    class _Client:
        backend = "foundry"
        calls = []

        async def call_llm(self, messages, json_schema=None, **kwargs):
            self.calls.append(messages)
            return {"content": '{"answer":"Review the chart dose.","evidence_used":[],"insufficient_evidence":false}'}

    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Apixaban is recommended.",
        section="Recommendations",
        calibrated_score=0.9,
    )
    bundle = EvidenceBundle(
        passages=[passage],
        total_tokens=20,
        cpg_count=1,
        emr_count=0,
        lit_count=0,
        policy_decision=PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="Evidence is sufficient."),
    )

    async def _retrieve(**kwargs):
        kwargs["trace"].retrieval_query = "Which dose?\n\nPatient retrieval context:\nASA 100mg daily"
        return bundle, type("Check", (), {"iteration": 0})()

    client = _Client()
    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    orchestrator.synthesis_agent = SynthesisAgent(client)
    orchestrator._retrieve_with_sufficiency = _retrieve
    asyncio.run(orchestrator.chat(query="Which dose?", user_id="u1", org_id="org1", patient_id="pt-1"))
    user = client.calls[0][1]["content"]
    assert "Patient chart:" in user
    assert "ASA 100mg daily" in user
    assert "Cite only a chunk_id from the evidence." in user
    assert user.index("ASA 100mg daily") < user.index("Evidence:")


def test_the_specialist_sees_the_patient_chart():
    import asyncio

    from app.schemas.agents import AgentClaimBatch

    seen = []

    class Agent:
        async def explore(self, query, passages, facets, patient_id=None):
            seen.append(query)
            return AgentClaimBatch(agent_id="emr", claims=[])

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [{"source_type": "EMR", "text": "ASA 100mg daily"}]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.FULL
    )
    orchestrator.chunk_repo = Charts()
    orchestrator.retriever = FakeRetriever()
    for name in ("emr_agent", "guideline_agent", "safety_agent", "quality_agent", "critic_agent"):
        setattr(orchestrator, name, Agent())
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            "Which dose?",
            QuerySpec(canonical_terms=["dose"]),
            "org",
            "pt-1",
            {},
            trace,
        )
    )
    assert seen
    assert all("Patient chart:" in query for query in seen)
    assert all("ASA 100mg daily" in query for query in seen)


def test_a_chart_caution_blocks_the_same_drug_recommendation():
    import asyncio

    from app.medswin.ledger import PATIENT_CHART_ID
    from app.schemas.facets import ClinicalFacet

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [{"source_type": "EMR", "text": "Avoid apixaban."}]

    class Retriever(FakeRetriever):
        async def retrieve(self, **kwargs):
            passages, retrieval_trace = await super().retrieve(**kwargs)
            passages[0].text = "Apixaban is recommended."
            return passages, retrieval_trace

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    orchestrator.retriever = Retriever()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    bundle, check = asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            "Which dose?",
            QuerySpec(
                canonical_terms=["apixaban"],
                facets=[ClinicalFacet(name="guideline_concordance", keywords=["apixaban"], required=True)],
            ),
            "org",
            "pt-1",
            {},
            trace,
        )
    )
    pairs = bundle.contradictions
    assert any(pair.chunk_id_b == PATIENT_CHART_ID for pair in pairs)
    assert check.passed is False
    assert "apixaban" in check.policy_decision.reason


def test_an_order_left_out_of_the_bundle_still_conflicts_with_the_warning():
    import asyncio

    from app.schemas.facets import ClinicalFacet

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return []

    class Retriever(FakeRetriever):
        async def retrieve(self, **kwargs):
            recommendation = CandidatePassage(
                chunk_id="api",
                doc_id="api",
                source_type=SourceType.CPG,
                text="Apixaban is recommended.",
                section="Recommendations",
                calibrated_score=0.9,
                rerank_score=0.9,
                fusion_score=0.9,
                evidence_grade_score=0.95,
            )
            order = CandidatePassage(
                chunk_id="ord",
                doc_id="ord",
                source_type=SourceType.CPG,
                text="Start warfarin.",
                section="Recommendations",
                calibrated_score=0.9,
                rerank_score=0.9,
                fusion_score=0.9,
                evidence_grade_score=0.95,
            )
            warning = CandidatePassage(
                chunk_id="war",
                doc_id="war",
                source_type=SourceType.SAFETY,
                text="Avoid warfarin.",
                section="Contraindications",
                calibrated_score=0.9,
                rerank_score=0.9,
                fusion_score=0.9,
                evidence_grade_score=0.95,
            )
            return [recommendation, order, warning], RetrievalTrace(union_count=3)

        def select(self, candidates, facets=None, agent_weights=None, token_budget=None):
            return [item for item in candidates if item.chunk_id != "ord"]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    orchestrator.retriever = Retriever()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    bundle, check = asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            "Which dose?",
            QuerySpec(
                canonical_terms=["warfarin"],
                facets=[
                    ClinicalFacet(name="guideline_concordance", keywords=["recommended"], required=False, threshold=0.1),
                    ClinicalFacet(name="safety_contraindications", keywords=["avoid"], required=False, threshold=0.1),
                ],
            ),
            "org",
            "pt-1",
            {},
            trace,
        )
    )
    pairs = [pair for pair in bundle.contradictions if pair.chunk_id_a == "ord"]
    assert len(pairs) == 1
    assert pairs[0].chunk_id_b == "war"
    assert "warfarin" in pairs[0].reason
    assert "apixaban" not in pairs[0].reason
    assert check.passed is False
    assert "warfarin" in check.policy_decision.reason
    assert any(passage.chunk_id == "ord" for passage in bundle.passages)


def test_a_chart_order_conflicts_with_a_warning_left_out_of_the_bundle():
    import asyncio

    from app.schemas.facets import ClinicalFacet

    class Charts:
        async def get_by_patient_id(self, patient_id, org_id, **_kwargs):
            return [{"source_type": "EMR", "text": "Warfarin is recommended."}]

    class Retriever(FakeRetriever):
        async def retrieve(self, **kwargs):
            recommendation = CandidatePassage(
                chunk_id="rec",
                doc_id="rec",
                source_type=SourceType.CPG,
                text="Apixaban is recommended.",
                section="Recommendations",
                calibrated_score=0.9,
                rerank_score=0.9,
                fusion_score=0.9,
                evidence_grade_score=0.95,
            )
            warning = CandidatePassage(
                chunk_id="war",
                doc_id="war",
                source_type=SourceType.SAFETY,
                text="Avoid warfarin.",
                section="Contraindications",
                calibrated_score=0.9,
                rerank_score=0.9,
                fusion_score=0.9,
                evidence_grade_score=0.95,
            )
            return [recommendation, warning], RetrievalTrace(union_count=2)

        def select(self, candidates, facets=None, agent_weights=None, token_budget=None):
            return [item for item in candidates if item.chunk_id != "war"]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = Charts()
    orchestrator.retriever = Retriever()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Which dose?")
    bundle, check = asyncio.run(
        orchestrator._retrieve_with_sufficiency(
            "Which dose?",
            QuerySpec(
                canonical_terms=["warfarin"],
                facets=[
                    ClinicalFacet(name="guideline_concordance", keywords=["recommended"], required=False, threshold=0.1),
                    ClinicalFacet(name="safety_contraindications", keywords=["avoid"], required=False, threshold=0.1),
                ],
            ),
            "org",
            "pt-1",
            {},
            trace,
        )
    )
    pairs = [pair for pair in bundle.contradictions if pair.chunk_id_b == "war"]
    assert pairs
    assert pairs[0].chunk_id_a == "patient-chart"
    assert "warfarin" in pairs[0].reason
    assert "apixaban" not in pairs[0].reason
    assert check.passed is False
    assert "warfarin" in check.policy_decision.reason



def test_an_answer_the_verifier_could_not_check_is_flagged(monkeypatch):
    import asyncio

    from app.core.config import settings
    from app.schemas.evidence import AnswerArtifact, AnswerProvenance, EvidenceBundle, PolicyDecision

    class Traces:
        async def create(self, trace, org_id):
            return {}

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    passage = CandidatePassage(chunk_id="c1", doc_id="d1", source_type=SourceType.CPG, text="Guideline text.", calibrated_score=0.9)
    accept = PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="gate passed")
    bundle = EvidenceBundle(passages=[passage], total_tokens=12, cpg_count=1, emr_count=0, lit_count=0, policy_decision=accept)

    async def _retrieve(**kwargs):
        kwargs["trace"].policy_decisions.append(accept)
        return bundle, type("Check", (), {"iteration": 0, "policy_decision": accept})()

    async def _answer(*args, **kwargs):
        return "Use it.", AnswerProvenance(), AnswerArtifact(content="Use it.", rendered_text="Use it.", abstained=False)

    def run(enabled: bool, weights: str):
        monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", enabled)
        monkeypatch.setattr(settings, "CLAIM_VERIFIER_PATH", weights)
        import app.safety.verifier as verifier_module

        monkeypatch.setattr(verifier_module, "_VERIFIER", None)
        orchestrator = MedSwinOrchestrator(embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE)
        orchestrator.session_repo = Sessions()
        orchestrator.trace_repo = Traces()
        orchestrator.normalizer = Normalizer()
        orchestrator._retrieve_with_sufficiency = _retrieve
        orchestrator.synthesis_agent.synthesize_with_artifact = _answer
        return asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))

    assert run(True, "/nonexistent/minicheck").degraded_mode.get("unverified") is True
    assert not run(False, "/nonexistent/minicheck").degraded_mode.get("unverified")


def test_withheld_answer_names_the_check_that_removed_its_sentences():
    from app.medswin.orchestrator import _ungrounded_reason

    verifier = _ungrounded_reason([{"sentence": "x", "support": 0.1, "reason": "claim_verifier"}])
    assert "claim verifier" in verifier and "dose" not in verifier
    lexical = _ungrounded_reason([{"sentence": "x", "numbers": ["5 mg"], "drugs": []}])
    assert "dose or a drug" in lexical
    both = _ungrounded_reason([{"reason": "question_not_claim"}, {"reason": "claim_verifier"}])
    assert "repeated a question" in both and "claim verifier" in both


def test_a_chart_read_failure_is_flagged_not_treated_as_an_empty_chart():
    """Agentic audit H5: the medication rules failed open with no flag when the chart store failed."""
    import asyncio

    from app.medswin.orchestrator import CHART_UNAVAILABLE_LINE

    class BrokenCharts:
        async def get_by_patient_id(self, *args, **kwargs):
            raise ConnectionError("chart store down")

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.chunk_repo = BrokenCharts()
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="Can she take ibuprofen?")
    degraded = {}
    answer, check = asyncio.run(
        orchestrator._apply_medication_rules("Can she take ibuprofen?", "Ibuprofen is reasonable.", "pt-1", "org", trace, degraded)
    )
    assert degraded["medication_rules"] is True
    assert answer.startswith(CHART_UNAVAILABLE_LINE)
    assert trace.medication_safety["chart_unavailable"] is True
    assert trace.tool_calls[-1].result["chart_unavailable"] is True

    # No patient: nothing to read, so nothing is flagged.
    trace = AuditTrace(trace_id="t2", session_id="s", user_id="u", org_id="org", query="q")
    degraded = {}
    answer, _ = asyncio.run(orchestrator._apply_medication_rules("q", "Answer.", None, "org", trace, degraded))
    assert degraded == {} and answer == "Answer."

    # The retrieval context lookup flags the same failure.
    trace = AuditTrace(trace_id="t3", session_id="s", user_id="u", org_id="org", query="Which dose?")
    returned = asyncio.run(orchestrator._patient_query("Which dose?", "org", "pt-1", {}, trace))
    assert returned == "Which dose?"
    assert trace.degraded_mode["patient_context"] is True


def _no_passage_orchestrator(stored, *, search_error=None, chunks_in_org=None):
    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import EvidenceBundle, PolicyDecision
    from app.schemas.traces import RetrievalTrace

    class Traces:
        async def create(self, trace, org_id):
            stored.append(trace)
            return {}

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["treatment"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    bundle = EvidenceBundle(
        passages=[], total_tokens=0, cpg_count=0, emr_count=0, lit_count=0,
        policy_decision=PolicyDecision(passed=False, action=PolicyAction.INSUFFICIENT_EVIDENCE, reason="Evidence is not sufficient."),
    )

    async def _retrieve(**kwargs):
        errors = search_error if isinstance(search_error, list) else [search_error]
        for error in errors:
            kwargs["trace"].retrieval_traces.append(RetrievalTrace(error=error))
        return bundle, type("Check", (), {"iteration": 0})()

    async def _empty(org_id):
        return chunks_in_org == 0

    orchestrator._retrieve_with_sufficiency = _retrieve
    orchestrator._corpus_is_empty = _empty
    return orchestrator


def test_a_failed_evidence_search_is_a_system_failure_not_insufficient_evidence():
    """With no index built, the search raises; the clinician must not read that as a finding."""
    import asyncio

    from app.medswin.orchestrator import SEARCH_FAILED
    from app.medswin.basis import build_basis

    stored = []
    orchestrator = _no_passage_orchestrator(stored, search_error="Dense retrieval failed: RuntimeError", chunks_in_org=0)
    response = asyncio.run(orchestrator.chat(query="Can she continue metformin?", user_id="u1", org_id="org1"))
    assert response.answer == SEARCH_FAILED and response.policy_decision.reason == SEARCH_FAILED
    assert response.degraded_mode["error"] and response.degraded_mode["retrieval"]
    assert stored[-1].error_type == "EvidenceSearchFailed"
    assert "insufficient" not in response.answer.lower()
    assert "Degraded:" not in " ".join(build_basis(response, "q")["limitations"])


def test_an_organisation_with_no_evidence_loaded_is_told_so():
    import asyncio

    from app.medswin.orchestrator import CORPUS_EMPTY

    stored = []
    response = asyncio.run(_no_passage_orchestrator(stored, chunks_in_org=0).chat(query="q", user_id="u1", org_id="org1"))
    assert response.answer == CORPUS_EMPTY and response.degraded_mode["empty_corpus"] and response.degraded_mode["error"]
    assert stored[-1].error_type == "NoEvidenceLoaded"


def test_a_withheld_answer_still_leads_with_a_medication_alert():
    import asyncio

    stored = []
    orchestrator = _no_passage_orchestrator(stored, chunks_in_org=1)
    response = asyncio.run(
        orchestrator.chat(
            query="Can she take clarithromycin with simvastatin?",
            user_id="u1",
            org_id="org1",
        )
    )
    assert response.policy_decision.passed is False
    assert "Medication rule alert" in (response.answer or "")
    assert "clarithromycin" in (response.answer or "").lower()
    # The alert panel and CDS cards read the structured field, not the answer text.
    assert [sorted(alert["drugs"]) for alert in response.medication_safety["alerts"]] == [["clarithromycin", "simvastatin"]]


def test_no_matching_passage_in_a_loaded_corpus_is_still_insufficient_evidence():
    import asyncio

    stored = []
    response = asyncio.run(_no_passage_orchestrator(stored, chunks_in_org=40).chat(query="q", user_id="u1", org_id="org1"))
    assert "The available evidence is insufficient" in response.answer
    assert not response.degraded_mode.get("error") and not response.degraded_mode.get("empty_corpus")


def test_a_later_failed_pass_after_one_that_ran_is_not_called_a_failed_search():
    """The first pass read evidence and found nothing usable; only the second failed."""
    import asyncio

    stored = []
    orchestrator = _no_passage_orchestrator(stored, search_error=[None, "Lexical retrieval failed: OSError"], chunks_in_org=40)
    response = asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))
    assert "The available evidence is insufficient" in response.answer
    assert response.degraded_mode["retrieval"] and not response.degraded_mode.get("error")


def test_a_withheld_curb65_question_still_states_the_score_computed_from_the_question():
    import asyncio

    from app.schemas.enums import PolicyAction
    from app.schemas.evidence import EvidenceBundle, PolicyDecision

    class Sessions:
        async def create(self, session, org_id):
            return {}

    class Traces:
        async def create(self, trace, org_id):
            return {}

    class Normalizer:
        async def normalize(self, query, trace):
            return QuerySpec(canonical_terms=["curb-65"])

        def build_facets(self, query, query_spec, constraints, patient_id):
            return []

    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="No evidence.",
    )
    bundle = EvidenceBundle(
        passages=[],
        total_tokens=0,
        cpg_count=0,
        emr_count=0,
        lit_count=0,
        policy_decision=decision,
    )

    async def _retrieve(**kwargs):
        kwargs["trace"].policy_decisions.append(decision)
        return bundle, type("Check", (), {"iteration": 0, "policy_decision": decision})()

    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    orchestrator.session_repo = Sessions()
    orchestrator.trace_repo = Traces()
    orchestrator.normalizer = Normalizer()
    orchestrator._retrieve_with_sufficiency = _retrieve
    query = (
        "Age 70. New confusion. Urea 8.2 mmol/L. Respiratory rate 32. "
        "Blood pressure 85/50. What is this pneumonia patient's CURB-65 score?"
    )
    response = asyncio.run(orchestrator.chat(query=query, user_id="u1", org_id="org1"))
    assert "CURB-65 score computed from the chart facts: 5" in response.answer


def test_the_corpus_count_reads_the_organisation_only():
    import asyncio

    seen = []

    class Chunks:
        async def count_documents(self, query, limit=None):
            seen.append((query, limit))
            return 0 if query["org_id"] == "empty-org" else 1

    class Db:
        chunks = Chunks()

    import app.core.database as database

    original = database.get_database
    database.get_database = lambda: Db()
    try:
        orchestrator = MedSwinOrchestrator.__new__(MedSwinOrchestrator)
        assert asyncio.run(orchestrator._corpus_is_empty("empty-org")) is True
        assert asyncio.run(orchestrator._corpus_is_empty("loaded-org")) is False
    finally:
        database.get_database = original
    assert seen[0] == ({"org_id": "empty-org"}, 1)


def test_a_failed_request_still_raises_the_alert_the_question_itself_names():
    import asyncio

    stored = []
    orchestrator = _no_passage_orchestrator(stored, chunks_in_org=1)

    async def broken(query, trace):
        raise RuntimeError("normaliser down")

    orchestrator.normalizer.normalize = broken
    response = asyncio.run(orchestrator.chat(query="Can she take clarithromycin with simvastatin?", user_id="u1", org_id="org1"))
    assert response.degraded_mode["error"]
    assert response.answer.startswith("Medication rule alert: do not co-prescribe")
    assert response.medication_safety["alerts"] and stored[-1].final_answer == response.answer
