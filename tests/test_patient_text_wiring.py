"""Patient identifiers stay out of hosted model calls (ADR 0007). Synthetic data only, no network."""

import asyncio
import json

import httpx
import pytest

from app.agents import decision
from app.agents.base import passage_context
from app.core.config import settings
from app.medswin.orchestrator import MedSwinOrchestrator
from app.safety import patient_text
from app.schemas.enums import PipelineId, SourceType
from app.schemas.evidence import CandidatePassage
from app.schemas.traces import AuditTrace
from app.services.adapters.llm import LLMClient

CHART = (
    "Name: Margaret Okonkwo-Hale    DOB: 04/07/1959    MRN: 4821973\n"
    "Address: 27 Wattle Grove, Ballarat VIC 3350\n"
    "Next of kin: Declan Fitzwilliam    GP: Dr Siobhan Abernethy\n"
    "Admitted to Riverside Base Hospital on 12 March 2026.\n"
    "67-year-old female. Takes warfarin 5 mg daily."
)
SECRETS = ("Margaret", "Okonkwo", "Hale", "Wattle", "Ballarat", "Declan", "Fitzwilliam", "Abernethy", "Riverside", "12 March")


class Charts:
    def __init__(self, *texts):
        self.rows = [{"source_type": "EMR", "text": text} for text in texts]

    async def get_by_patient_id(self, patient_id, org_id, limit=None, **_kwargs):
        return self.rows[:limit]


class BrokenCharts:
    async def get_by_patient_id(self, *args, **kwargs):
        raise ConnectionError("chart store down")


class Embedder:
    async def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]


@pytest.fixture(autouse=True)
def _local_mode(monkeypatch):
    monkeypatch.setattr(settings, "CLOUD_MODE", False)


def _assert_clean(text):
    for secret in SECRETS:
        assert secret.lower() not in text.lower(), f"{secret!r} still in {text!r}"


def _orchestrator(charts):
    orchestrator = MedSwinOrchestrator(embedding_client=Embedder(), reranker_client=None, pipeline=PipelineId.TWO_STAGE)
    orchestrator.chunk_repo = charts
    return orchestrator


def _trace():
    return AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="org", query="q")


def test_the_question_and_the_cut_down_chart_lose_the_names_the_whole_chart_gave():
    # The names are on the fourth row, which the three-row synopsis never shows.
    orchestrator = _orchestrator(Charts("Margaret reports dizziness.", "INR 2.4", "Declan fills the dosette.", CHART))

    async def run():
        await patient_text.start("openai_compat", "pt-1", "org", orchestrator.chunk_repo)
        question = patient_text.patient_text_for_model("Can Margaret take ibuprofen with warfarin?")
        return question, await orchestrator._patient_query(question, "org", "pt-1", {}, _trace())

    question, query = asyncio.run(run())
    assert question == "Can [REDACTED_NAME] take ibuprofen with warfarin?"
    _assert_clean(query)
    assert "INR 2.4" in query and "dizziness" in query


def test_local_generation_keeps_the_dates_and_places_of_the_chart():
    async def run():
        await patient_text.start("medswin_local", "pt-1", "org", BrokenCharts())  # not even read
        return patient_text.patient_text_for_model(CHART)

    assert asyncio.run(run()) == CHART


def test_only_chart_passages_get_the_strict_rules():
    literature = "Dr Wells enrolled patients at the Royal Melbourne Hospital from 12 March 2015."
    passages = [
        CandidatePassage(chunk_id="emr-1", doc_id="e", source_type=SourceType.EMR, text=CHART),
        CandidatePassage(chunk_id="lit-1", doc_id="l", source_type=SourceType.LIT, text=literature),
    ]

    async def run():
        await patient_text.start("openai_compat", "pt-1", "org", Charts(CHART))
        return patient_text.passage_for_model(passages[0]), patient_text.passage_for_model(passages[1]), passage_context(passages[:1])

    chart, paper, context = asyncio.run(run())
    _assert_clean(chart)
    _assert_clean(context)
    assert "warfarin 5 mg daily" in chart
    assert paper == literature


def test_a_recently_stopped_medicine_survives_the_removal_of_its_stop_date(monkeypatch):
    original = "Phenelzine was ceased on 12 March 2026."
    monkeypatch.setattr(
        patient_text, "find_drugs", lambda text: ["phenelzine"] if "12 March" in text or "still interact" in text else []
    )

    async def run():
        await patient_text.start("openai_compat", "pt-1", "org", Charts(original))
        return patient_text.chart_row_for_model(original)

    row = asyncio.run(run())
    assert "12 March" not in row
    assert "still interact: phenelzine" in row


def test_the_carried_over_medicine_reads_as_a_current_one():
    from app.safety.drug_rules import find_drugs

    assert find_drugs("Recent medicines that may still interact: phenelzine. Phenelzine was ceased on [REDACTED_DATE].") == ["phenelzine"]


def test_nothing_is_sent_when_the_chart_names_cannot_be_read():
    sent = []

    class Normalizer:
        async def normalize(self, query, trace):
            sent.append(query)
            raise AssertionError("the question must not reach a model")

    class Store:
        async def create(self, *args):
            return {}

    orchestrator = _orchestrator(BrokenCharts())
    orchestrator.supervisor.backend = "openai_compat"
    orchestrator.normalizer = Normalizer()
    orchestrator.session_repo = orchestrator.trace_repo = Store()
    response = asyncio.run(orchestrator.chat(query="Can Margaret take ibuprofen?", user_id="u", org_id="org", patient_id="pt-1"))
    assert sent == []
    assert response.answer_artifact.abstained is True
    assert response.degraded_mode["error"] is True


def test_the_gateway_client_removes_a_name_a_prompt_builder_missed(monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", True)
    monkeypatch.setenv("GENERATION_BACKEND", "openai_compat")
    monkeypatch.setattr(settings, "OPENAI_COMPAT_BASE_URL", "https://gateway.test/v1")
    monkeypatch.setattr(settings, "OPENAI_COMPAT_API_KEY", "sk-test")
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def run():
        client = LLMClient("http://ignored")
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        await patient_text.start(client.backend, "pt-1", "org", Charts(CHART))
        await client.call_llm([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Margaret takes warfarin 5 mg."}])
        await client.close()

    asyncio.run(run())
    assert bodies[0]["messages"][-1]["content"] == "[REDACTED_NAME] takes warfarin 5 mg."
    assert bodies[0]["messages"][0]["content"] == "Be brief."


def test_the_hosted_decider_never_gets_a_titled_name(monkeypatch):
    monkeypatch.setattr(settings, "FREE_ROUTER_API_URL", "https://router.test/v1")
    monkeypatch.setattr(settings, "FREE_ROUTER_API_KEY", "sk-test")
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(400)

    asyncio.run(decision.decide_yes_no("Is ibuprofen safe for Mrs Oyelaran?", [], transport=httpx.MockTransport(handler)))
    assert "Oyelaran" not in bodies[0]["input"]
    assert "Is ibuprofen safe" in bodies[0]["input"]


def test_a_removed_name_does_not_stop_the_decider():
    assert decision.question_names_the_patient("Can Margaret take it?", "Name: Margaret Hale") is True
    assert decision.question_names_the_patient("Can [REDACTED_NAME] take it?", "Name: [REDACTED_NAME]") is False
