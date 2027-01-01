"""With a chart attached, its caution lines ride on the search query. They must not sink an answering passage."""

import asyncio

import pytest

from app.medswin.topical import _must_appear
from app.retrieval.hybrid import HybridRetriever
from app.schemas.enums import PipelineId, SourceType
from app.schemas.evidence import CandidatePassage, QuerySpec
from app.schemas.facets import ClinicalFacet
from app.schemas.traces import AuditTrace, RerankTrace, RetrievalTrace
from app.medswin.orchestrator import MedSwinOrchestrator
from tests.test_medswin_orchestrator import FakeEmbeddingClient

QUESTION = "Which anticoagulant is preferred?"
WITH_CHART = f"{QUESTION}\n\nPatient retrieval context:\nAllergy: penicillin (rash)."


def _passage(chunk_id):
    return CandidatePassage(chunk_id=chunk_id, doc_id=chunk_id, source_type=SourceType.CPG, text=chunk_id)


class Reranker:
    """The guideline answers the question; the allergy text matches only the chart's caution line."""

    async def rerank(self, query, passages, return_logits=False):
        chart = "penicillin" in query
        scores = {"guideline": 0.5 if chart else 0.98, "allergy": 0.9 if chart else 0.01}
        return [{"index": i, "score": scores[text], "logit": None} for i, text in enumerate(passages)]


def _scored(**kwargs):
    retriever = HybridRetriever(reranker_client=Reranker())
    ranked, _ = asyncio.run(retriever.rerank(WITH_CHART, [_passage("guideline"), _passage("allergy")], **kwargs))
    return {c.chunk_id: round(c.calibrated_score, 2) for c in ranked}


def test_each_passage_keeps_its_higher_score():
    alone = _scored()
    both = _scored(also=QUESTION)
    assert both["guideline"] > alone["guideline"]
    assert both["allergy"] == alone["allergy"]


def _searched(patient_query):
    orchestrator = MedSwinOrchestrator(
        embedding_client=FakeEmbeddingClient(), reranker_client=None, pipeline=PipelineId.TWO_STAGE
    )
    asked = []

    async def retrieve(**kwargs):
        return [_passage("guideline")], RetrievalTrace(union_count=1)

    async def rerank(query, candidates, **kwargs):
        asked.append((query, kwargs.get("also")))
        return candidates, RerankTrace()

    async def chart_query(*args, **kwargs):
        return patient_query

    async def no_agents(**kwargs):
        return []

    orchestrator.retriever.retrieve = retrieve
    orchestrator.retriever.rerank = rerank
    orchestrator._patient_query = chart_query
    orchestrator._dispatch_agents = no_agents
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query=QUESTION)
    spec = QuerySpec(canonical_terms=["anticoagulant"], facets=[
        ClinicalFacet(name="safety_contraindications", required=True, threshold=0.7, keywords=["anticoagulant"])
    ])
    asyncio.run(orchestrator._retrieve_with_sufficiency(QUESTION, spec, "org", "pt", {}, trace))
    return asked


def test_a_chart_search_also_scores_the_question_alone():
    query, also = _searched(WITH_CHART)[0]
    assert "penicillin" in query
    assert also and all("penicillin" not in text for text in also) and "anticoagulant" in also[0]


def test_a_chart_search_also_scores_the_model_s_search_question(monkeypatch):
    async def rewrite(client, question, chart):
        return "Which anticoagulant suits a patient with atrial fibrillation?"

    monkeypatch.setattr("app.medswin.orchestrator.search_question", rewrite)
    # The fixture's short question has no word the scope check counts as medical.
    monkeypatch.setattr("app.medswin.orchestrator.question_in_scope", lambda query: True)
    assert _searched(WITH_CHART)[0][1][-1] == "Which anticoagulant suits a patient with atrial fibrillation?"


def test_a_search_without_a_chart_scores_once():
    assert _searched(QUESTION)[0][1] is None


@pytest.mark.parametrize("shorthand", ["72F", "58M", "45yo", "3yr"])
def test_an_age_and_sex_shorthand_need_not_appear_in_the_evidence(shorthand):
    assert not _must_appear(shorthand.lower())


@pytest.mark.parametrize("name", ["brca1", "cox-2", "18f-fdg", "250mg-x", "p53"])
def test_a_coined_name_with_digits_still_must_appear(name):
    assert _must_appear(name)


def test_a_failed_second_pass_keeps_the_first_scores():
    class FailsOnTheSecondCall(Reranker):
        calls = 0

        async def rerank(self, query, passages, return_logits=False):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("reranker timed out")
            return await super().rerank(query, passages, return_logits)

    retriever = HybridRetriever(reranker_client=FailsOnTheSecondCall())
    ranked, trace = asyncio.run(
        retriever.rerank(WITH_CHART, [_passage("guideline"), _passage("allergy")], also=QUESTION)
    )

    assert {c.chunk_id: round(c.calibrated_score or 0, 2) for c in ranked} == _scored()
    assert trace.error is None
