from app.services.prompts.structured import extract_json_object, schema_instruction


def test_extract_json_object_skips_schema_echo_and_reads_the_payload():
    text = (
        'Schema: {"type":"object","properties":{"claims":{"type":"array"}}}\n'
        'Here is the result: {"claims":[{"facet":"safety","claim":"avoid","chunk_id":"c1"}],"notes":[]}'
    )
    parsed = extract_json_object(text)
    assert parsed["claims"][0]["chunk_id"] == "c1"


def test_a_schema_echo_marks_the_specialist_degraded():
    import asyncio

    from app.agents.base import call_claim_agent
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage

    class _Client:
        backend = "bedrock"

        def __init__(self, content: str):
            self.content = content

        async def call_llm(self, messages, json_schema=None, **kwargs):
            return {"content": self.content}

    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline recommendation.",
    )
    echo = asyncio.run(
        call_claim_agent(
            _Client('{"type":"object","properties":{"claims":{"type":"array"}}}'),
            "safety",
            "Read the safety passage.",
            "Check the allergy.",
            [passage],
        )
    )
    assert echo.degraded is True
    assert echo.error == "schema_echo_only"
    assert echo.claims == []

    empty = asyncio.run(
        call_claim_agent(_Client("   "), "safety", "Read the safety passage.", "Check the allergy.", [passage])
    )
    assert empty.degraded is True
    assert empty.error == "schema_echo_only"

    real = asyncio.run(
        call_claim_agent(
            _Client('{"claims":[{"facet":"safety","claim":"Avoid","polarity":"safety","chunk_id":"c1","confidence":0.9}],"notes":[]}'),
            "safety",
            "Read the safety passage.",
            "Check the allergy.",
            [passage],
        )
    )
    assert real.degraded is False
    assert real.claims[0].chunk_id == "c1"

    unknown = asyncio.run(
        call_claim_agent(
            _Client('{"claims":[{"facet":"safety","claim":"Avoid","polarity":"safety","chunk_id":"missing","confidence":0.9}],"notes":[]}'),
            "safety",
            "Read the safety passage.",
            "Check the allergy.",
            [passage],
        )
    )
    assert unknown.degraded is True
    assert unknown.error == "uncited_claims"
    assert unknown.claims == []

    class _Broken(_Client):
        async def call_llm(self, messages, json_schema=None, **kwargs):
            raise RuntimeError("prompt text 555-234-5678")

    failed = asyncio.run(
        call_claim_agent(_Broken(""), "safety", "Read the safety passage.", "Check the allergy.", [passage])
    )
    assert failed.degraded is True
    assert failed.error == "RuntimeError"
    assert "555-234-5678" not in (failed.error or "")


def test_a_local_synthesis_failure_does_not_become_the_answer():
    import asyncio

    from app.agents.synthesis import SynthesisAgent
    from app.schemas.evidence import EvidenceBundle

    class _Client:
        def __init__(self, content: str, backend: str = "medswin_local"):
            self.content = content
            self.backend = backend

        async def call_llm(self, messages, json_schema=None, **kwargs):
            return {"content": self.content}

    bundle = EvidenceBundle(passages=[], total_tokens=0, cpg_count=0, emr_count=0, lit_count=0)
    rendered, provenance, artifact = asyncio.run(
        SynthesisAgent(_Client("Give apixaban 5 mg. Phone 555-234-5678")).synthesize_with_artifact("dose?", bundle)
    )
    assert artifact.abstained is True
    assert provenance.cited_chunk_ids == []
    assert "555-234-5678" not in rendered
    assert "apixaban" not in rendered
    assert "structured clinical answer" in rendered

    kept, _kept_provenance, kept_artifact = asyncio.run(
        SynthesisAgent(
            _Client('{"answer":"See the guideline.","evidence_used":[],"insufficient_evidence":false}')
        ).synthesize_with_artifact("dose?", bundle)
    )
    assert kept_artifact.abstained is False
    assert "See the guideline." in kept

    # A hosted model's unreadable reply is retried once, then ends in an abstention, not an error.
    hosted, _hosted_provenance, hosted_artifact = asyncio.run(
        SynthesisAgent(_Client("not json", backend="bedrock")).synthesize_with_artifact("dose?", bundle)
    )
    assert hosted_artifact.abstained is True
    assert "structured clinical answer" in hosted


def test_a_hosted_empty_answer_is_retried_once_then_withheld():
    import asyncio

    from app.agents.synthesis import SynthesisAgent
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage, EvidenceBundle

    class _Client:
        backend = "openai_compat"

        def __init__(self):
            self.calls = 0

        async def call_llm(self, messages, json_schema=None, **kwargs):
            self.calls += 1
            return {
                "content": '{"answer":"","evidence_used":[],"insufficient_evidence":false}',
                "generation": {"finish_reason": "length"},
            }

    passage = CandidatePassage(
        chunk_id="29399171#0",
        doc_id="29399171",
        source_type=SourceType.LIT,
        text="Pim-1 proto-oncogene, serine/threonine kinase (PIM-1) phosphorylates a series of substrates.",
        calibrated_score=0.97,
    )
    bundle = EvidenceBundle(passages=[passage], total_tokens=20, cpg_count=0, emr_count=0, lit_count=1)
    client = _Client()
    rendered, _provenance, artifact = asyncio.run(
        SynthesisAgent(client).synthesize_with_artifact("Is Pim-1 a protein phosphatase?", bundle)
    )
    assert client.calls == 2
    assert artifact.abstained is True
    assert "structured clinical answer" in rendered
    assert artifact.content.strip() != ""


def test_a_hosted_empty_answer_keeps_the_retry_when_it_returns_text():
    import asyncio

    from app.agents.synthesis import SynthesisAgent
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage, EvidenceBundle

    class _Client:
        backend = "openai_compat"

        def __init__(self):
            self.calls = 0

        async def call_llm(self, messages, json_schema=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"content": '{"answer":"","evidence_used":[],"insufficient_evidence":false}'}
            return {
                "content": '{"answer":"No. Pim-1 is a serine/threonine kinase.","evidence_used":[{"chunk_id":"29399171#0","use":"states the kinase class"}],"insufficient_evidence":false}'
            }

    passage = CandidatePassage(
        chunk_id="29399171#0",
        doc_id="29399171",
        source_type=SourceType.LIT,
        text="Pim-1 proto-oncogene, serine/threonine kinase (PIM-1) phosphorylates a series of substrates.",
        calibrated_score=0.97,
    )
    bundle = EvidenceBundle(passages=[passage], total_tokens=20, cpg_count=0, emr_count=0, lit_count=1)
    client = _Client()
    rendered, provenance, artifact = asyncio.run(
        SynthesisAgent(client).synthesize_with_artifact("Is Pim-1 a protein phosphatase?", bundle)
    )
    assert client.calls == 2
    assert artifact.abstained is False
    assert "serine/threonine kinase" in rendered
    assert provenance.cited_chunk_ids == ["29399171#0"]


def test_a_local_specialist_asks_for_more_than_96_tokens():
    import asyncio

    from app.agents.base import call_claim_agent
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage

    seen = {}

    class _Client:
        backend = "medswin_local"

        async def call_llm(self, messages, json_schema=None, max_tokens=None, **kwargs):
            seen["max_tokens"] = max_tokens
            return {"content": '{"claims":[],"notes":[]}'}

    passage = CandidatePassage(
        chunk_id="c1",
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline recommendation.",
    )
    asyncio.run(call_claim_agent(_Client(), "critic", "Review the conflict.", "Check both passages.", [passage]))
    assert seen["max_tokens"] == 384


def test_schema_instruction_adds_a_concrete_claim_example():
    instruction = schema_instruction({"type": "object", "properties": {"claims": {}, "notes": {}}})
    assert '"chunk_id":"id#0"' in instruction
    assert "Example:" in instruction
