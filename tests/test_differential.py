import pytest

from app.medswin.differential import (
    DifferentialItem,
    add_checklist,
    build_items,
    presentation_facet,
)
from app.safety.redflags import REVIEWED, check_red_flags, merge_alerts


def test_red_flags_fire_on_presentation_wording():
    names = {d["diagnosis"] for a in check_red_flags("62-year-old with central chest pain and sweating") for d in a["diagnoses"]}
    assert {"Acute coronary syndrome", "Aortic dissection", "Pulmonary embolism"} <= names


def test_thunderclap_headache_raises_subarachnoid_haemorrhage():
    alerts = check_red_flags("Sudden severe headache, worst headache of her life")
    assert any(a["rule_id"] == "rf-thunderclap" for a in alerts)


def test_a_plain_headache_does_not_raise_the_thunderclap_rule():
    assert not any(a["rule_id"] == "rf-thunderclap" for a in check_red_flags("Mild tension-type headache for two days"))


def test_back_pain_needs_a_neurological_or_systemic_feature():
    assert not check_red_flags("Mechanical low back pain after lifting")
    assert any(a["rule_id"] == "rf-back-pain" for a in check_red_flags("Back pain with urinary retention and saddle numbness"))


def test_checklist_is_marked_unreviewed():
    assert REVIEWED is False
    assert all(a["reviewed"] is False for a in check_red_flags("chest pain"))


def test_merge_alerts_lists_each_diagnosis_once():
    alerts = check_red_flags("chest pain and shortness of breath")
    merged = merge_alerts(alerts)
    names = [m["diagnosis"] for m in merged]
    assert names.count("Pulmonary embolism") == 1


PASSAGES = {
    "c1": "Pulmonary embolism presents with pleuritic chest pain, tachycardia and hypoxia. D-dimer is used to exclude low-risk cases.",
    "c2": "Pneumonia presents with fever, productive cough and focal crackles.",
}


def test_invalid_citations_are_dropped_and_unsupported_most_likely_is_demoted():
    raw = {
        "most_likely": [
            {"diagnosis": "Pulmonary embolism", "rationale": "Pleuritic pain and tachycardia fit.", "evidence_ids": ["c1", "made-up"]},
            {"diagnosis": "Costochondritis", "rationale": "Reproducible tenderness.", "evidence_ids": ["nope"]},
        ],
        "expanded": [{"diagnosis": "Pneumonia", "rationale": "Fever and cough.", "evidence_ids": ["c2"]}],
        "cant_miss": [],
    }
    tiers = build_items(raw, PASSAGES, ["Pleuritic chest pain, tachycardia."])
    assert [i.diagnosis for i in tiers["most_likely"]] == ["Pulmonary embolism"]
    assert tiers["most_likely"][0].evidence_ids == ["c1"]
    expanded = {i.diagnosis: i for i in tiers["expanded"]}
    assert "Costochondritis" in expanded and expanded["Costochondritis"].supported is False


def test_invented_numbers_and_drugs_are_removed_from_rationales():
    raw = {"most_likely": [{"diagnosis": "Pulmonary embolism", "rationale": "Tachycardia fits. Give apixaban 10 mg twice daily.", "evidence_ids": ["c1"]}], "expanded": [], "cant_miss": []}
    item = build_items(raw, PASSAGES, ["tachycardia"])["most_likely"][0]
    assert "apixaban" not in item.rationale and "10 mg" not in item.rationale
    assert item.removed_sentences == 1


def test_a_citation_must_be_about_its_diagnosis():
    raw = {"most_likely": [{"diagnosis": "Pulmonary embolism", "rationale": "Fits.", "evidence_ids": ["c1", "c2"]}], "expanded": [], "cant_miss": []}
    item = build_items(raw, PASSAGES, [])["most_likely"][0]
    assert item.evidence_ids == ["c1"]


def test_a_cited_passage_about_something_else_demotes_the_diagnosis():
    raw = {"most_likely": [{"diagnosis": "Pulmonary embolism", "rationale": "Fits.", "evidence_ids": ["c2"]}], "expanded": [], "cant_miss": []}
    tiers = build_items(raw, PASSAGES, [])
    assert tiers["most_likely"] == [] and tiers["expanded"][0].supported is False


def test_findings_must_appear_in_the_case():
    raw = {
        "most_likely": [
            {
                "diagnosis": "Pulmonary embolism",
                "rationale": "Fits.",
                "evidence_ids": ["c1"],
                "findings_for": ["pleuritic chest pain", "unilateral leg swelling"],
                "findings_against": ["recent surgery"],
            }
        ],
        "expanded": [],
        "cant_miss": [],
    }
    item = build_items(raw, PASSAGES, ["Sudden pleuritic chest pain and tachycardia."])["most_likely"][0]
    assert item.findings_for == ["pleuritic chest pain"]
    assert item.findings_against == []
    assert item.removed_sentences == 2


def test_duplicates_across_tiers_collapse():
    raw = {
        "most_likely": [{"diagnosis": "Pulmonary embolism", "rationale": "Fits.", "evidence_ids": ["c1"]}],
        "expanded": [{"diagnosis": "Pulmonary embolism (PE)", "rationale": "Fits.", "evidence_ids": ["c1"]}],
        "cant_miss": [],
    }
    tiers = build_items(raw, PASSAGES, [])
    assert len(tiers["most_likely"]) == 1 and tiers["expanded"] == []


def test_checklist_adds_only_diagnoses_the_model_missed():
    tiers = {
        "most_likely": [DifferentialItem(diagnosis="Pulmonary embolism", supported=True)],
        "expanded": [],
        "cant_miss": [],
    }
    add_checklist(tiers, check_red_flags("chest pain"))
    cant = [i.diagnosis for i in tiers["cant_miss"]]
    assert "Aortic dissection" in cant and "Pulmonary embolism" not in cant
    assert tiers["most_likely"][0].why  # reason recorded on the model's own item
    assert all(i.source == "checklist" for i in tiers["cant_miss"])


def test_presentation_facet_uses_the_named_findings_and_caps_them():
    facet = presentation_facet("A long case note about a patient", ["Melena", " aortic stenosis ", "", "a", "b", "c", "d"])
    assert facet.keywords == ["melena", "aortic stenosis", "a", "b"]


def test_presentation_facet_without_findings_has_no_terms():
    assert presentation_facet("transferred reportedly yesterday").keywords == []


def test_named_findings_reject_high_scoring_passages_about_another_problem():
    from app.medswin.topical import topical_coverage
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage

    passages = [
        CandidatePassage(
            chunk_id="p1",
            doc_id="p1",
            source_type=SourceType.LIT,
            text="Community-acquired pneumonia is treated according to CURB-65 severity.",
            calibrated_score=0.95,
        )
    ]
    named = topical_coverage(presentation_facet("black stool", ["melena"]), passages, 0.55)
    unnamed = topical_coverage(presentation_facet("black stool").model_copy(update={"keywords": []}), passages, 0.55)
    assert named.status != "satisfied"
    assert unnamed.coverage_probability > named.coverage_probability


def test_negated_red_flag_wording_does_not_fire():
    assert not any(a["rule_id"] == "rf-syncope" for a in check_red_flags("Fell. No head trauma or loss of consciousness."))
    assert not check_red_flags("Denies chest pain.")
    assert any(a["rule_id"] == "rf-syncope" for a in check_red_flags("Collapsed at home with brief loss of consciousness."))


def test_differential_endpoint_answers_429_when_all_slots_are_busy():
    import asyncio

    from fastapi import HTTPException
    from starlette.requests import Request

    from app.api.v1.endpoints import differential as ep

    async def go():
        from app.api.admission import differential_pool

        held = differential_pool.in_use
        differential_pool.in_use = differential_pool.limit
        req = Request({"type": "http", "headers": [], "state": {}})
        try:
            await ep.differential(ep.DifferentialRequest(presentation="a" * 20, user_id="u", org_id="o"), req)
        except HTTPException as exc:
            return exc.status_code, exc.headers["Retry-After"]
        finally:
            differential_pool.in_use = held

    assert asyncio.run(go()) == (429, "30")


def test_items_nested_inside_a_copy_of_the_schema_are_unwrapped():
    raw = {
        "most_likely": [{"type": "array", "items": [{"diagnosis": "Pulmonary embolism", "rationale": "Fits.", "evidence_ids": ["c1"]}]}],
        "expanded": [],
        "cant_miss": [],
    }
    item = build_items(raw, PASSAGES, [])["most_likely"][0]
    assert item.diagnosis == "Pulmonary embolism" and item.evidence_ids == ["c1"]


def test_a_differential_request_is_counted_in_metrics(monkeypatch):
    import asyncio as _asyncio

    from app.api.v1.endpoints import differential as ep
    from app.core import telemetry
    from app.medswin.differential import DifferentialResponse

    class Service:
        def __init__(self, *_a, **_k):
            pass

        async def run(self, *_a, **_k):
            return DifferentialResponse(trace_id="t", abstained=True, reason="Evidence remains insufficient.", degraded_mode={"local_model_low_reliability": True})

    monkeypatch.setattr(ep, "DifferentialService", Service)
    monkeypatch.setattr(ep, "get_two_stage", lambda: None)
    monkeypatch.setattr(ep, "bind_tenant", lambda _r, u, o: (u, o))
    telemetry.reset()
    req = ep.DifferentialRequest(presentation="Chest pain for two hours.", user_id="u", org_id="o")
    _asyncio.run(ep.differential(req, None))
    text = telemetry.render()
    assert 'medswin_requests_total{pipeline="differential",outcome="abstained",reason="insufficient_evidence"} 1' in text
    assert 'flag="local_model_low_reliability"' in text


def test_gather_drops_weak_passages_orders_by_score_and_traces_queries():
    import asyncio as _asyncio
    from types import SimpleNamespace

    from app.medswin.differential import DifferentialService
    from app.schemas.evidence import CandidatePassage, SourceType
    from app.schemas.traces import AuditTrace

    def passage(cid, score):
        return CandidatePassage(chunk_id=cid, doc_id=cid, source_type=SourceType.LIT, text=cid, calibrated_score=score)

    by_query = {
        "melaena": [passage("gi-bleed", 0.97), passage("ulcer", 0.6)],
        "rehab after surgery": [passage("hip-fracture", 0.12)],
        "no reranker": [passage("unscored", None)],
    }

    class Retriever:
        async def retrieve(self, query, **_k):
            return by_query[query], None

        async def rerank(self, _focus, candidates):
            return candidates, None

    class Embed:
        async def embed(self, texts):
            return [[0.0]]

    svc = DifferentialService.__new__(DifferentialService)
    svc.o = SimpleNamespace(retriever=Retriever(), embedding_client=Embed())
    trace = AuditTrace(trace_id="t", session_id="s", user_id="u", org_id="o", query="q")
    ordered = _asyncio.run(svc._gather(list(by_query), "case", "o", None, trace, []))
    ids = [p.chunk_id for p in ordered]
    assert "hip-fracture" not in ids  # below the floor
    assert ids[0] == "gi-bleed"  # strongest first within the round
    assert "unscored" in ids  # reranker failed open: kept
    assert sum(tc.tool_name == "differential.retrieve" for tc in trace.tool_calls) == 3


def test_differential_does_not_abstain_when_named_findings_are_in_unreranked_passages():
    import asyncio as _asyncio
    from types import SimpleNamespace

    from app.medswin.differential import DifferentialItem, DifferentialService
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage

    passage = CandidatePassage(
        chunk_id="p1",
        doc_id="p1",
        source_type=SourceType.LIT,
        text="Melena is black tarry stool from upper gastrointestinal bleeding.",
        fusion_score=0.88,
        dense_score=0.84,
    )

    async def represent(_presentation):
        return "Black stool", ["melena"], ["upper gastrointestinal bleed"]

    async def gather(*_a, **_k):
        return [passage]

    async def generate(*_a, **_k):
        item = DifferentialItem(
            diagnosis="Upper gastrointestinal bleed",
            why="Melena is black tarry stool.",
            evidence_ids=["p1"],
        )
        return {"most_likely": [item], "expanded": [], "cant_miss": []}, {}

    async def persist(*_args, **_kwargs):
        return None

    svc = DifferentialService.__new__(DifferentialService)
    svc.o = SimpleNamespace(pipeline="two-stage", supervisor=SimpleNamespace(backend="test"), _persist_trace=persist)
    svc._represent = represent
    svc._gather = gather
    svc._generate = generate
    response = _asyncio.run(svc.run("black stool", "u", "o"))
    assert response.abstained is False
    assert response.most_likely[0].diagnosis == "Upper gastrointestinal bleed"


def test_differential_still_abstains_when_unreranked_passages_are_about_another_problem():
    import asyncio as _asyncio
    from types import SimpleNamespace

    from app.medswin.differential import DifferentialService
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage

    passage = CandidatePassage(
        chunk_id="p1",
        doc_id="p1",
        source_type=SourceType.LIT,
        text="Community-acquired pneumonia is treated according to CURB-65 severity.",
        fusion_score=0.95,
        dense_score=0.94,
    )

    async def represent(_presentation):
        return "Black stool", ["melena"], ["upper gastrointestinal bleed"]

    async def gather(*_a, **_k):
        return [passage]

    async def generate(*_a, **_k):
        raise AssertionError("generate should not run")

    async def persist(*_args, **_kwargs):
        return None

    svc = DifferentialService.__new__(DifferentialService)
    svc.o = SimpleNamespace(pipeline="two-stage", supervisor=SimpleNamespace(backend="test"), _persist_trace=persist)
    svc._represent = represent
    svc._gather = gather
    svc._generate = generate
    response = _asyncio.run(svc.run("black stool", "u", "o"))
    assert response.abstained is True


def test_differential_past_its_budget_ends_in_a_deadline_abstention(monkeypatch):
    import asyncio as _asyncio
    from types import SimpleNamespace

    from app.core.config import settings
    from app.medswin.differential import DifferentialService

    monkeypatch.setattr(settings, "CHAT_DEADLINE_S", 0.2)

    async def slow_represent(_presentation):
        await _asyncio.sleep(5)
        return "late", [], []

    async def persist(*_args, **_kwargs):
        return None

    svc = DifferentialService.__new__(DifferentialService)
    svc.o = SimpleNamespace(pipeline="two-stage", supervisor=SimpleNamespace(backend="test"), _persist_trace=persist)
    svc._represent = slow_represent
    response = _asyncio.run(svc.run("chest pain", "u", "o"))
    assert response.degraded_mode.get("deadline") is True
    assert response.abstained is True
    assert "time allowed" in (response.reason or "")
