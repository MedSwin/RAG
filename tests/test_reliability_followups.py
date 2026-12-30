"""Reliability follow-ups: local embedding off the loop, stream metadata, verifier retry and input
fitting, and a reranker failure recorded as degraded. Fakes only: no model, network or server."""

import asyncio
from pathlib import Path
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest

import app.api.v1.endpoints.embedding as embedding
import app.safety.verifier as V
from app.core.config import settings
from app.models.medswin import CandidatePassage, ClinicalFacet, QuerySpec, SourceType
from app.retrieval.hybrid import HybridRetriever
from app.schemas.enums import PipelineId, PolicyAction
from app.schemas.traces import RerankTrace
from app.services.medswin.orchestrator import MedSwinOrchestrator


# REL-04: the local /embed forward pass must leave the event loop and must not overlap itself.


def _embed_request(text="hello"):
    return embedding.EmbeddingRequest(text=text)


def _http_request():
    return SimpleNamespace(state=SimpleNamespace(), client=SimpleNamespace(host="test"))


def test_local_embed_runs_off_the_event_loop(monkeypatch):
    seen = {}

    def fake_local(texts, normalize):
        seen["thread"] = threading.get_ident()
        return [[0.1, 0.2]], 2

    monkeypatch.setattr(embedding, "_local_embed", fake_local)
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    monkeypatch.setattr(embedding.caller_quota, "check", lambda *a, **k: None)

    async def call():
        loop_thread = threading.get_ident()
        await embedding.embed_text(_embed_request(), _http_request())
        return loop_thread

    loop_thread = asyncio.run(call())
    assert seen["thread"] != loop_thread


def test_concurrent_local_embeds_run_one_forward_pass_at_a_time(monkeypatch):
    active = {"now": 0, "peak": 0}
    guard = threading.Lock()

    def fake_local(texts, normalize):
        with guard:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        time.sleep(0.05)
        with guard:
            active["now"] -= 1
        return [[0.1, 0.2]], 2

    monkeypatch.setattr(embedding, "_local_embed", fake_local)
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    monkeypatch.setattr(embedding.caller_quota, "check", lambda *a, **k: None)

    async def call_twice():
        await asyncio.gather(
            embedding.embed_text(_embed_request("one"), _http_request()),
            embedding.embed_text(_embed_request("two"), _http_request()),
        )

    asyncio.run(call_twice())
    assert active["peak"] == 1


# REL-07: a failed verifier load is retried after a cooldown, not disabled for the process.


def test_a_failed_verifier_load_is_retried_after_the_cooldown(monkeypatch, tmp_path):
    weights = tmp_path / "minicheck"
    weights.mkdir()
    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", True)
    clock = [1000.0]
    monkeypatch.setattr(V.time, "monotonic", lambda: clock[0])

    attempts = []

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def to(self, _device):
            return self

        def eval(self):
            return self

    class FakeTokenizer:
        @staticmethod
        def from_pretrained(path):
            attempts.append(path)
            if len(attempts) == 1:
                raise OSError("MPS allocation failed")
            return object()

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = FakeTokenizer
    fake_transformers.AutoModelForSeq2SeqLM = FakeModel
    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda name: name
    fake_torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    v = V.ClaimVerifier(str(weights))
    assert v.available
    assert v._load() is False
    assert not v.available

    clock[0] += V._RETRY_COOLDOWN_S - 1
    assert not v.available

    clock[0] += 2
    assert v.available
    assert v._load() is True
    assert len(attempts) == 2


# REL-08: a long passage is cut from its end; the claim is never cut out of the verifier input.


class _Tokenizer:
    """One token per word; the end-of-sequence marker counts as a token."""

    eos_token = "</s>"

    def __call__(self, text, **_kwargs):
        return {"input_ids": text.replace("</s>", " </s> ").split()}


def test_a_long_passage_is_cut_so_the_claim_survives():
    v = V.ClaimVerifier("/nonexistent")
    v._tokenizer = _Tokenizer()
    claim = "Warfarin roughly doubles the bleeding risk."
    doc = " ".join(f"word{i}" for i in range(1500))

    text = v._fit_input(doc, claim)

    assert text is not None
    assert text.endswith("</s>" + claim)
    assert len(_Tokenizer()(text)["input_ids"]) <= V._MAX_INPUT_TOKENS


def test_a_passage_that_fits_is_passed_on_unchanged():
    v = V.ClaimVerifier("/nonexistent")
    v._tokenizer = _Tokenizer()
    assert v._fit_input("Short passage.", "Claim here.") == "predict: Short passage.</s>Claim here."


def test_a_claim_too_long_to_fit_is_not_scored_as_supported(monkeypatch):
    import torch

    class Enc(dict):
        def to(self, _device):
            return self

    class Tok(_Tokenizer):
        def __init__(self):
            self.batches = []

        def __call__(self, texts, **kwargs):
            if isinstance(texts, str):
                return super().__call__(texts, **kwargs)
            self.batches.append(list(texts))
            return Enc(input_ids=torch.zeros((len(texts), 1), dtype=torch.long))

    class Model:
        def __call__(self, input_ids=None, decoder_input_ids=None, **_kwargs):
            logits = torch.full((input_ids.size(0), 1, max(V._LABEL_IDS) + 1), -20.0)
            logits[:, 0, V._LABEL_IDS[1]] = 20.0
            return SimpleNamespace(logits=logits)

    v = V.ClaimVerifier("/nonexistent")
    monkeypatch.setattr(v, "_load", lambda: True)
    v._device = "cpu"
    v._model = Model()
    v._tokenizer = Tok()
    short_claim = "Warfarin roughly doubles the bleeding risk."
    long_claim = " ".join(f"claimword{i}" for i in range(2000))

    scores, _sources = v.support_and_sources(["Warfarin is an anticoagulant with bleeding risk."], [short_claim, long_claim])

    assert scores[0] > 0.9
    assert scores[1] == 0.0
    assert not any("claimword" in text for batch in v._tokenizer.batches for text in batch)


# REL-10: a reranker failure is recorded on its trace, so the answer can say the check did not run.


def test_a_reranker_failure_is_recorded_on_its_trace():
    class ErroringReranker:
        async def rerank(self, query, passages, return_logits=False):
            raise RuntimeError("reranker timed out")

    candidates = [
        CandidatePassage(
            chunk_id="c1", doc_id="d1", source_type=SourceType.CPG, text="Guideline text.", calibrated_score=0.9
        )
    ]
    retriever = HybridRetriever(reranker_client=ErroringReranker())

    _, trace = asyncio.run(retriever.rerank("query", candidates))

    assert trace.error == "reranker timed out"


class _Sessions:
    async def create(self, session, org_id):
        return {}

    async def update_last_active(self, *args, **kwargs):
        return False


class _Traces:
    async def create(self, trace, org_id):
        return {}


class _Normalizer:
    async def normalize(self, query, trace):
        return QuerySpec(canonical_terms=["treatment"])

    def build_facets(self, query, query_spec, constraints, patient_id):
        return [ClinicalFacet(name="treatment", required=True, threshold=0.7)]


class _Embedder:
    async def embed(self, texts):
        import numpy as np

        return [np.array([1.0, 0.0], dtype=np.float32)]


def _chat(*, rerank_error=False, generation=None):
    from app.schemas.evidence import AnswerArtifact, AnswerProvenance, EvidenceBundle, PolicyDecision

    passage = CandidatePassage(
        chunk_id="c1", doc_id="d1", source_type=SourceType.CPG, text="Guideline text.", calibrated_score=0.9
    )
    accept = PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason="gate passed")
    bundle = EvidenceBundle(passages=[passage], total_tokens=12, cpg_count=1, emr_count=0, lit_count=0, policy_decision=accept)

    async def _retrieve(**kwargs):
        trace = kwargs["trace"]
        trace.policy_decisions.append(accept)
        if rerank_error:
            trace.rerank_traces.append(RerankTrace(calibration_version="identity:rerank-error", error="reranker timed out"))
        return bundle, SimpleNamespace(iteration=0, policy_decision=accept)

    async def _answer(*args, **kwargs):
        artifact = AnswerArtifact(content="Use it.", rendered_text="Use it.", abstained=False, generation=generation)
        return "Use it.", AnswerProvenance(), artifact

    orchestrator = MedSwinOrchestrator(embedding_client=_Embedder(), reranker_client=None, pipeline=PipelineId.TWO_STAGE)
    orchestrator.session_repo = _Sessions()
    orchestrator.trace_repo = _Traces()
    orchestrator.normalizer = _Normalizer()
    orchestrator._retrieve_with_sufficiency = _retrieve
    orchestrator.synthesis_agent.synthesize_with_artifact = _answer
    return asyncio.run(orchestrator.chat(query="q", user_id="u1", org_id="org1"))


def test_a_failed_rerank_marks_the_answer_degraded():
    assert _chat(rerank_error=True).degraded_mode.get("rerank") is True


def test_a_healthy_rerank_does_not_mark_the_answer_degraded():
    assert not _chat().degraded_mode.get("rerank")


# REL-05: a streamed reply whose response format was dropped by the gateway is flagged, as on the
# non-streamed path.


def test_a_streamed_reply_with_a_dropped_response_format_is_flagged():
    generation = {"finish_reason": "stop", "schema_constrained": None, "response_format_dropped": True}
    assert _chat(generation=generation).degraded_mode.get("generation") is True


def test_a_streamed_reply_held_to_its_format_is_not_flagged():
    generation = {"finish_reason": "stop", "schema_constrained": None, "response_format_dropped": False}
    assert not _chat(generation=generation).degraded_mode.get("generation")


def test_local_batch_embed_runs_off_the_event_loop(monkeypatch):
    seen = {}

    def fake_local(texts, normalize):
        seen["thread"] = threading.get_ident()
        return [[0.1, 0.2] for _ in texts], 2

    monkeypatch.setattr(embedding, "_local_embed", fake_local)
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    monkeypatch.setattr(embedding.caller_quota, "check", lambda *a, **k: None)

    async def call():
        loop_thread = threading.get_ident()
        await embedding.embed_texts_batch(embedding.BatchEmbeddingRequest(texts=["a", "b"]), _http_request())
        return loop_thread

    loop_thread = asyncio.run(call())
    assert seen["thread"] != loop_thread


def test_both_chat_pages_name_the_reranker_check():
    root = Path(__file__).resolve().parents[1]
    sentence = "The reranker did not run, so the evidence was not scored for relevance."
    for page in ("web/src/answer.ts", "web/public/index.html"):
        assert sentence in (root / page).read_text(encoding="utf-8"), page
