import time

from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.test_auth import _token

from app.api.auth import AuthMiddleware
from app.api.cds import get_card_lookup, get_cds_chat, get_feedback_recorder, router
from app.core.config import settings
from app.medswin.cds import cards_from_chat, feedback_documents
from app.schemas.enums import PolicyAction, SourceType
from app.schemas.evidence import AnswerArtifact, CandidatePassage, EvidenceBundle, PolicyDecision
from app.schemas.traces import ChatResponse


def _response(*, accepted: bool, unresolved: bool = False) -> ChatResponse:
    passage = CandidatePassage(
        chunk_id="chunk-1",
        doc_id="doc-1",
        source_type=SourceType.CPG,
        text="Guideline text.",
    )
    decision = PolicyDecision(
        passed=accepted and not unresolved,
        action=PolicyAction.ACCEPT if accepted and not unresolved else PolicyAction.INSUFFICIENT_EVIDENCE,
        reason="The gate recorded this reason.",
        missing_facets=[] if accepted else ["safety_contraindications"],
        unresolved_critical_conflicts=unresolved,
    )
    return ChatResponse(
        answer="Amoxicillin is listed in the cited guideline passage.",
        answer_artifact=AnswerArtifact(
            content="Amoxicillin is listed in the cited guideline passage.",
            rendered_text="Amoxicillin is listed in the cited guideline passage.",
            abstained=not accepted or unresolved,
        ),
        evidence_bundle=EvidenceBundle(
            passages=[passage],
            total_tokens=12,
            cpg_count=1,
            emr_count=0,
            lit_count=0,
        ),
        trace_id="trace-1",
        policy_decision=decision,
    )


def _app(chat):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_cds_chat] = lambda: chat
    return TestClient(app)


def test_a_card_is_a_cds_hooks_card():
    import json
    from pathlib import Path

    card = cards_from_chat(
        _response(accepted=True),
        hook_instance="hook-1",
        patient_id="pt-1",
    )[0]
    assert set(card) == {"uuid", "summary", "indicator", "source", "detail", "extension"}
    assert "resourceType" not in card
    assert "GuidanceResponse" not in json.dumps(card)
    hits = [
        str(path.relative_to(Path("app")))
        for path in Path("app").rglob("*.py")
        if "GuidanceResponse" in path.read_text(encoding="utf-8")
    ]
    assert hits == []


def test_the_card_uuid_is_the_trace_id():
    response = _response(accepted=True)
    card = cards_from_chat(response, hook_instance="hook-1", patient_id="pt-1")[0]
    assert card["uuid"] == response.trace_id
    assert card["extension"]["trace_id"] == response.trace_id
    assert card["extension"]["hookInstance"] == "hook-1"
    assert card["extension"]["patientId"] == "pt-1"


def test_a_blank_trace_id_does_not_claim_a_stored_trace():
    response = _response(accepted=True).model_copy(update={"trace_id": ""})
    card = cards_from_chat(response, hook_instance="hook-1", patient_id="pt-1")[0]
    assert card["uuid"]
    assert "trace_id" not in card["extension"]


def test_cds_evidence_openapi_documents_429():
    from app.main import app

    app.openapi_schema = None
    spec = app.openapi()
    responses = spec["paths"]["/cds-services/{service_id}"]["post"]["responses"]
    assert "429" in responses


def test_discovery_names_the_evidence_service():
    response = _app(None).get("/cds-services")
    assert response.status_code == 200
    service = response.json()["services"][0]
    assert service["id"] == "medswin-evidence"
    assert service["hook"] == "patient-view"


def test_missing_question_returns_a_warning_card_and_does_not_call_chat():
    calls = []

    async def chat(**kwargs):
        calls.append(kwargs)
        raise AssertionError("chat should not run")

    response = _app(chat).post(
        "/cds-services/medswin-evidence",
        json={"hook": "patient-view", "hookInstance": "hook-1", "context": {"patientId": "p1"}},
    )
    assert response.status_code == 200
    card = response.json()["cards"][0]
    assert card["indicator"] == "warning"
    assert "No clinical question" in card["summary"]
    assert "p1" in card["detail"]
    assert calls == []


def test_card_summary_skips_the_decision_support_boundary():
    response = _response(accepted=True).model_copy(
        update={
            "answer": (
                "Clinician decision support only: this response supports clinical review and "
                "does not establish a final diagnosis. Amoxicillin is listed in the cited guideline passage."
            )
        }
    )
    card = cards_from_chat(response)[0]
    assert card["summary"].startswith("Amoxicillin is listed")
    assert "Clinician decision support only" not in card["summary"]
    assert card["detail"].endswith(
        "Clinician decision support only. This card does not establish a diagnosis or a treatment order."
    )


def test_accepted_decision_returns_an_info_card():
    async def chat(**kwargs):
        assert kwargs["question"] == "What is the first-line antibiotic?"
        assert kwargs["user_id"] == "clinician-1"
        assert kwargs["org_id"] == "demo-org"
        assert kwargs["patient_id"] == "patient-1"
        return _response(accepted=True)

    response = _app(chat).post(
        "/cds-services/medswin-evidence",
        json={
            "hook": "patient-view",
            "hookInstance": "hook-1",
            "context": {
                "question": "What is the first-line antibiotic?",
                "userId": "clinician-1",
                "orgId": "demo-org",
                "patientId": "patient-1",
            },
        },
    )
    assert response.status_code == 200
    card = response.json()["cards"][0]
    assert card["indicator"] == "info"
    assert card["source"]["label"] == "MedSwin"
    assert len(card["summary"]) <= 140
    assert "chunk-1" in card["detail"]
    assert "Clinician decision support only" in card["detail"]


def test_a_crashed_check_returns_a_critical_card():
    response = _response(accepted=False).model_copy(
        update={
            "policy_decision": None,
            "degraded_mode": {"error": True},
            "trace_id": "trace-crash",
        }
    )
    card = cards_from_chat(response, hook_instance="hook-9", patient_id="pt-1")[0]
    assert card["indicator"] == "critical"
    assert card["uuid"] == "trace-crash"
    assert card["summary"] == "MedSwin could not complete the evidence check."
    assert card["extension"] == {
        "trace_id": "trace-crash",
        "hookInstance": "hook-9",
        "patientId": "pt-1",
    }


def test_a_passed_gate_with_an_unstructured_answer_is_not_called_insufficient():
    response = _response(accepted=True).model_copy(
        update={
            "answer": "The model did not return a structured clinical answer.",
            "answer_artifact": AnswerArtifact(
                content="The model did not return a structured clinical answer.",
                rendered_text="The model did not return a structured clinical answer.",
                abstained=True,
            ),
            "degraded_mode": {"synthesis": True},
        }
    )
    card = cards_from_chat(response)[0]
    assert card["indicator"] == "warning"
    assert card["summary"] == "The model did not return a structured clinical answer."
    assert "The evidence gate accepted the passages." in card["detail"]
    assert "did not accept" not in card["detail"]
    withheld = response.model_copy(
        update={
            "policy_decision": PolicyDecision(
                passed=False,
                action=PolicyAction.INSUFFICIENT_EVIDENCE,
                reason=(
                    "The evidence gate accepted the passages. "
                    "The model did not return a structured clinical answer."
                ),
            ),
        }
    )
    withheld_card = cards_from_chat(withheld)[0]
    assert withheld_card["summary"] == card["summary"]
    assert "did not accept" not in withheld_card["detail"]


def test_the_warning_card_names_the_caution_drug():
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=False)
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="caution",
            doc_id="doc-caution",
            source_type=SourceType.SAFETY,
            text="Avoid apixaban.",
        )
    )
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="caution",
            severity="low",
            reason="Same-drug caution qualifies this recommendation.",
        )
    ]
    card = cards_from_chat(response)[0]
    assert card["indicator"] == "warning"
    assert card["summary"] == "An unresolved caution qualifies apixaban."
    assert "apixaban" in card["detail"].lower()
    assert "Avoid apixaban." in card["detail"]


def test_a_low_caution_is_named_on_the_warning_card():
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=False)
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="cpg",
            chunk_id_b="caution",
            severity="low",
            reason="Same-drug caution qualifies this recommendation.",
        )
    ]
    card = cards_from_chat(response)[0]
    assert card["indicator"] == "warning"
    assert card["summary"] == "An unresolved caution qualifies this recommendation."
    assert "unresolved caution" in card["detail"].lower()
    assert "high-severity" not in card["summary"].lower()


def test_insufficient_decision_returns_a_warning_card():
    cards = cards_from_chat(_response(accepted=False))
    assert cards[0]["indicator"] == "warning"
    assert cards[0]["summary"] == "The available evidence is insufficient."
    assert "safety warnings and contraindications" in cards[0]["detail"]
    assert "safety_contraindications" not in cards[0]["detail"]


def test_unresolved_conflict_returns_a_critical_card():
    cards = cards_from_chat(_response(accepted=True, unresolved=True))
    assert cards[0]["indicator"] == "critical"


def test_a_medium_avoid_warning_does_not_say_qualifies():
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=False)
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="caution",
            doc_id="doc-caution",
            source_type=SourceType.SAFETY,
            text="Avoid apixaban.",
        )
    )
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="caution",
            severity="medium",
            reason="Same-drug safety warning conflicts with this recommendation for apixaban.",
        )
    ]
    card = cards_from_chat(response)[0]
    assert card["indicator"] == "warning"
    assert card["summary"] == "An unresolved caution conflicts with apixaban."
    assert "qualifies" not in card["summary"].lower()
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="qualify",
            doc_id="doc-qualify",
            source_type=SourceType.CPG,
            text="Use metformin with caution.",
        )
    )
    response.contradictions.append(
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="qualify",
            severity="low",
            reason="Same-drug caution qualifies this recommendation for metformin.",
        )
    )
    both = cards_from_chat(response)[0]
    assert "conflicts with apixaban" in both["summary"]
    assert "qualifies metformin" in both["summary"]
    assert "qualifies apixaban" not in both["summary"]


def test_a_chart_caution_is_on_the_critical_card():
    from app.medswin.ledger import PATIENT_CHART_ID
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=True, unresolved=True)
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b=PATIENT_CHART_ID,
            severity="high",
            reason=(
                "Chart caution: Avoid apixaban. | "
                "Same-drug safety warning conflicts with this recommendation for apixaban."
            ),
        )
    ]
    card = cards_from_chat(response)[0]
    assert card["indicator"] == "critical"
    assert card["summary"] == "Unresolved evidence conflicts for apixaban need clinician review."
    assert "Chart caution: Avoid apixaban." in card["detail"]
    assert "patient-chart" not in card["summary"]


def test_a_high_chart_order_stays_on_the_card_when_a_qualifier_comes_first():
    from app.medswin.ledger import PATIENT_CHART_ID
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=True, unresolved=True)
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="apx",
            chunk_id_b=PATIENT_CHART_ID,
            severity="low",
            reason=(
                "Chart caution: Use apixaban with caution. | "
                "Same-drug caution qualifies this recommendation for apixaban."
            ),
        ),
        ContradictionPair(
            facet="safety_contraindications",
            chunk_id_a=PATIENT_CHART_ID,
            chunk_id_b="war",
            severity="high",
            reason=(
                "Chart recommendation: Warfarin is recommended. | "
                "Same-drug safety warning conflicts with this recommendation for warfarin."
            ),
        ),
    ]
    card = cards_from_chat(response)[0]
    assert card["indicator"] == "critical"
    assert card["summary"] == "Unresolved evidence conflicts for warfarin need clinician review."
    assert "Chart recommendation: Warfarin is recommended." in card["detail"]
    assert "Chart caution: Use apixaban with caution." not in card["detail"]


def test_both_high_chart_lines_stay_on_the_card():
    from app.medswin.ledger import PATIENT_CHART_ID
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=True, unresolved=True)
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="war",
            doc_id="war",
            source_type=SourceType.SAFETY,
            text="Avoid warfarin.",
        )
    )
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="apx",
            chunk_id_b=PATIENT_CHART_ID,
            severity="high",
            reason=(
                "Chart caution: Avoid apixaban. | "
                "Same-drug safety warning conflicts with this recommendation for apixaban."
            ),
        ),
        ContradictionPair(
            facet="safety_contraindications",
            chunk_id_a=PATIENT_CHART_ID,
            chunk_id_b="war",
            severity="high",
            reason=(
                "Chart recommendation: Warfarin is recommended. | "
                "Same-drug safety warning conflicts with this recommendation for warfarin."
            ),
        ),
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="met",
            chunk_id_b=PATIENT_CHART_ID,
            severity="low",
            reason=(
                "Chart caution: Use metformin with caution. | "
                "Same-drug caution qualifies this recommendation for metformin."
            ),
        ),
    ]
    card = cards_from_chat(response)[0]
    assert card["summary"] == "Unresolved evidence conflicts for warfarin, apixaban need clinician review."
    assert "Chart caution: Avoid apixaban." in card["detail"]
    assert "Chart recommendation: Warfarin is recommended." in card["detail"]
    assert "Use metformin with caution" not in card["detail"]


def test_the_card_names_the_warning_drug_not_the_recommendation():
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=True, unresolved=True)
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="caution",
            doc_id="doc-caution",
            source_type=SourceType.SAFETY,
            text="Apixaban is recommended. Avoid warfarin.",
        )
    )
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="caution",
            severity="high",
            reason="Same-drug safety warning conflicts with this recommendation for warfarin.",
        )
    ]
    card = cards_from_chat(response)[0]
    assert card["summary"] == "Unresolved evidence conflicts for warfarin need clinician review."
    assert "apixaban" not in card["summary"].lower()


def test_the_card_names_the_conflict_drug_when_the_note_warns_about_another_drug():
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=True, unresolved=True)
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="caution",
            doc_id="doc-caution",
            source_type=SourceType.LIT,
            text="Apixaban is recommended. Avoid warfarin.",
        )
    )
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="caution",
            severity="high",
            reason="Same-drug safety warning conflicts with this recommendation for apixaban.",
        )
    ]
    card = cards_from_chat(response)[0]
    assert card["summary"] == "Unresolved evidence conflicts for apixaban need clinician review."
    assert "warfarin" not in card["summary"].lower()


def test_a_critical_card_names_the_conflict_drug():
    from app.schemas.evidence import ContradictionPair

    response = _response(accepted=True, unresolved=True)
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="caution",
            doc_id="doc-caution",
            source_type=SourceType.SAFETY,
            text="Avoid apixaban.",
        )
    )
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="caution",
            severity="high",
            reason="The sources conflict on apixaban.",
        )
    ]
    card = cards_from_chat(response)[0]
    assert card["indicator"] == "critical"
    assert card["summary"] == "Unresolved evidence conflicts for apixaban need clinician review."
    assert "apixaban" in card["detail"].lower()
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="warfarin",
            doc_id="doc-warfarin",
            source_type=SourceType.SAFETY,
            text="Avoid warfarin.",
        )
    )
    response.contradictions.append(
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="warfarin",
            severity="medium",
            reason="Same-drug safety warning conflicts with this recommendation for warfarin.",
        )
    )
    beside = cards_from_chat(response)[0]
    assert beside["summary"] == "Unresolved evidence conflicts for apixaban need clinician review."
    assert "conflicts with warfarin" in beside["detail"].lower()


def test_a_long_conflict_list_keeps_every_drug_name():
    from app.schemas.evidence import ContradictionPair

    drugs = [
        "apixaban",
        "dabigatran",
        "rivaroxaban",
        "edoxaban",
        "warfarin",
        "heparin",
        "enoxaparin",
        "aspirin",
        "metformin",
        "ibuprofen",
        "ketorolac",
    ]
    response = _response(accepted=True, unresolved=True)
    response.evidence_bundle.passages.append(
        CandidatePassage(
            chunk_id="caution",
            doc_id="doc-caution",
            source_type=SourceType.SAFETY,
            text="Avoid " + ", ".join(drugs) + ".",
        )
    )
    response.contradictions = [
        ContradictionPair(
            facet="guideline_concordance",
            chunk_id_a="chunk-1",
            chunk_id_b="caution",
            severity="high",
            reason="The sources conflict.",
        )
    ]
    card = cards_from_chat(response)[0]
    assert len(card["summary"]) <= 140
    for drug in drugs:
        assert drug in card["summary"]
    assert card["summary"].endswith(".")


def test_unknown_service_is_not_found():
    response = _app(None).post(
        "/cds-services/other",
        json={"hook": "patient-view", "hookInstance": "hook-1", "context": {}},
    )
    assert response.status_code == 404


def test_cds_discovery_stays_open_when_auth_is_on(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", None)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)
    response = TestClient(app).get("/cds-services")
    assert response.status_code == 200
    assert "medswin-evidence" in {item["id"] for item in response.json()["services"]}


def test_cds_service_accepts_a_fhir_user_reference(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "clinical-secret-value")
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    seen = {}

    async def chat(**kwargs):
        seen.update(kwargs)
        return _response(accepted=True)

    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)
    app.dependency_overrides[get_cds_chat] = lambda: chat
    now = int(time.time())
    token = _token(
        "clinical-secret-value",
        {"sub": "dr-chen", "org_id": "st-vincent-cdss", "role": "clinician", "exp": now + 60},
    )
    response = TestClient(app).post(
        "/cds-services/medswin-evidence",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "hook": "patient-view",
            "hookInstance": "hook-1",
            "context": {
                "userId": "Practitioner/dr-chen",
                "patientId": "Patient/pt-1",
                "orgId": "st-vincent-cdss",
                "clinicalQuestion": "Which anticoagulant is safer?",
            },
        },
    )
    assert response.status_code == 200
    assert response.json()["cards"]
    assert seen["user_id"] == "dr-chen"
    assert seen["patient_id"] == "pt-1"
    assert seen["question"] == "Which anticoagulant is safer?"
    assert seen["hook_instance"] == "hook-1"


def test_cds_service_requires_a_token_when_auth_is_on(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", None)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)
    response = TestClient(app).post(
        "/cds-services/medswin-evidence",
        json={"hook": "patient-view", "hookInstance": "hook-1", "context": {}},
    )
    assert response.status_code == 401


def test_feedback_requires_a_signed_caller():
    recorded = []

    async def record(service_id, documents):
        recorded.append((service_id, documents))

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_feedback_recorder] = lambda: record
    response = TestClient(app).post(
        "/cds-services/medswin-evidence/feedback",
        json={
            "feedback": [
                {
                    "card": "card-1",
                    "outcome": "overridden",
                    "acceptedSuggestions": [{"id": "sug-1"}],
                    "overrideReason": {
                        "reason": {"code": "clinical-judgement"},
                        "userComment": "The local protocol differs.",
                    },
                    "outcomeTimestamp": "2026-11-24T00:00:00Z",
                }
            ]
        },
    )
    assert response.status_code == 401
    assert recorded == []


def test_feedback_rejects_an_unknown_outcome():
    response = _app(None).post(
        "/cds-services/medswin-evidence/feedback",
        json={"feedback": [{"card": "card-1", "outcome": "ignored"}]},
    )
    assert response.status_code == 422


def test_feedback_unknown_service_is_not_found():
    response = _app(None).post(
        "/cds-services/other/feedback",
        json={"feedback": [{"card": "card-1", "outcome": "accepted"}]},
    )
    assert response.status_code == 404


def test_feedback_document_keeps_the_audit_fields():
    from app.api.cds import FeedbackItem

    item = FeedbackItem(card="card-9", outcome="accepted")
    documents = feedback_documents("medswin-evidence", [item], "2026-11-24T00:00:00+00:00")
    assert len(documents[0].pop("feedback_key")) == 64
    assert documents == [
        {
            "service_id": "medswin-evidence",
            "card": "card-9",
            "outcome": "accepted",
            "accepted_suggestions": [],
            "override_code": None,
            "override_comment": None,
            "outcome_timestamp": None,
            "recorded_at": "2026-11-24T00:00:00+00:00",
        }
    ]


def test_authenticated_feedback_binds_caller_and_redacts_phi(monkeypatch):
    import base64
    import hashlib
    import hmac
    import json
    import time

    def _sign(secret: str, payload: dict) -> str:
        def _enc(obj):
            return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()

        head = _enc({"alg": "HS256", "typ": "JWT"})
        body = _enc(payload)
        sig = hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
        return f"{head}.{body}.{base64.urlsafe_b64encode(sig).rstrip(b'=').decode()}"

    secret = "cds-audit-secret"
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "ENABLE_RBAC", False)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", secret)
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    recorded = []

    async def record(service_id, documents):
        recorded.append((service_id, documents))

    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router)
    app.dependency_overrides[get_feedback_recorder] = lambda: record

    async def lookup(card_id: str):
        if card_id == "card-2":
            return {"trace_id": card_id, "user_id": "clinician-7", "org_id": "org-a"}
        return None

    app.dependency_overrides[get_card_lookup] = lambda: lookup
    client = TestClient(app)

    good = _sign(secret, {"sub": "clinician-7", "org_id": "org-a", "exp": int(time.time()) + 60})
    response = client.post(
        "/cds-services/medswin-evidence/feedback",
        headers={"Authorization": f"Bearer {good}"},
        json={
            "feedback": [
                {
                    "card": "card-2",
                    "outcome": "overridden",
                    "overrideReason": {
                        "reason": {"code": "patient-allergy"},
                        "userComment": "Patient MRN: 123456 reported rash; email jane@example.com.",
                    },
                }
            ]
        },
    )
    assert response.status_code == 200
    doc = recorded[0][1][0]
    assert doc["user_id"] == "clinician-7"
    assert doc["org_id"] == "org-a"
    assert "123456" not in doc["override_comment"]
    assert "jane@example.com" not in doc["override_comment"]
    assert "[REDACTED_PATIENT_ID]" in doc["override_comment"]
    assert "[REDACTED_EMAIL]" in doc["override_comment"]

    foreign = client.post(
        "/cds-services/medswin-evidence/feedback",
        headers={"Authorization": f"Bearer {good}"},
        json={"feedback": [{"card": "card-foreign", "outcome": "accepted"}]},
    )
    assert foreign.status_code == 403
    assert len(recorded) == 1

    no_org = _sign(secret, {"sub": "clinician-7", "exp": int(time.time()) + 60})
    denied = client.post(
        "/cds-services/medswin-evidence/feedback",
        headers={"Authorization": f"Bearer {no_org}"},
        json={"feedback": [{"card": "card-3", "outcome": "accepted"}]},
    )
    assert denied.status_code == 403
    assert len(recorded) == 1

    wrong_org = client.post(
        "/cds-services/medswin-evidence",
        headers={"Authorization": f"Bearer {good}"},
        json={"hook": "patient-view", "hookInstance": "hook-2", "context": {"orgId": "org-b"}},
    )
    assert wrong_org.status_code == 403


def _bundle(*resources):
    return {"resourceType": "Bundle", "entry": [{"resource": item} for item in resources]}


def _order(drug, status="draft", rid="mr-1"):
    return {"resourceType": "MedicationRequest", "id": rid, "status": status, "medicationCodeableConcept": {"text": drug}}


def test_discovery_lists_one_hook_per_medication_service():
    services = _app(None).get("/cds-services").json()["services"]
    ids = [service["id"] for service in services]
    assert len(ids) == len(set(ids))
    hooks = {service["id"]: service["hook"] for service in services}
    assert hooks["medswin-medication-safety"] == "order-sign"
    assert hooks["medswin-medication-safety-select"] == "order-select"
    assert "medications" in services[1]["prefetch"]


def test_order_sign_returns_a_critical_card_without_calling_a_model():
    async def chat(**kwargs):
        raise AssertionError("the medication service must not call the model")

    response = _app(chat).post(
        "/cds-services/medswin-medication-safety",
        json={
            "hook": "order-sign",
            "hookInstance": "hook-9",
            "context": {"patientId": "Patient/p1", "userId": "Practitioner/d1", "draftOrders": _bundle(_order("Clarithromycin 500 MG Oral Tablet"))},
            "prefetch": {
                "medications": _bundle(_order("Simvastatin 40 MG Oral Tablet", status="active", rid="mr-0")),
                "allergies": _bundle(),
            },
        },
    )
    assert response.status_code == 200
    cards = response.json()["cards"]
    assert len(cards) == 1
    assert cards[0]["indicator"] == "critical"
    assert "clarithromycin" in cards[0]["summary"] and "simvastatin" in cards[0]["summary"]
    assert cards[0]["extension"]["rule_id"] == "onc12-11"
    assert "Phansalkar 2012" in cards[0]["detail"]
    assert cards[0]["overrideReasons"]


def test_order_sign_with_a_same_class_allergy():
    response = _app(None).post(
        "/cds-services/medswin-medication-safety",
        json={
            "hook": "order-sign",
            "hookInstance": "hook-10",
            "context": {"patientId": "p1", "draftOrders": _bundle(_order("Amoxicillin 500 MG"))},
            "prefetch": {
                "allergies": _bundle(
                    {"resourceType": "AllergyIntolerance", "clinicalStatus": {"coding": [{"code": "active"}]}, "code": {"text": "Penicillin"}}
                )
            },
        },
    )
    cards = response.json()["cards"]
    assert [card["indicator"] for card in cards] == ["critical"]
    assert cards[0]["summary"].startswith("Allergy:")


def test_a_clean_order_returns_no_cards():
    response = _app(None).post(
        "/cds-services/medswin-medication-safety",
        json={"hook": "order-sign", "hookInstance": "h", "context": {"patientId": "p1", "draftOrders": _bundle(_order("Paracetamol 1 g"))}, "prefetch": {}},
    )
    assert response.json() == {"cards": []}


def test_the_medication_service_refuses_the_wrong_hook():
    response = _app(None).post(
        "/cds-services/medswin-medication-safety",
        json={"hook": "patient-view", "hookInstance": "h", "context": {"patientId": "p1"}},
    )
    assert response.status_code == 400


def test_passive_pairs_share_one_info_card():
    response = _app(None).post(
        "/cds-services/medswin-medication-safety-select",
        json={
            "hook": "order-select",
            "hookInstance": "h",
            "context": {"patientId": "p1", "draftOrders": _bundle(_order("Ibuprofen 400 MG"))},
            "prefetch": {"medications": _bundle(_order("Metoprolol 50 MG", status="active", rid="a"), _order("Ramipril 5 MG", status="active", rid="b"))},
        },
    )
    cards = response.json()["cards"]
    assert [card["indicator"] for card in cards] == ["info"]
    assert "2 minor interactions" in cards[0]["summary"]


def test_a_card_says_when_its_yes_or_no_was_not_independently_checked():
    """CDS calls are about one patient, whose yes/no questions never go to the hosted check (ADR 0006)."""
    response = _response(accepted=True)
    response.answer_artifact.decision_check = {"status": "not_checked", "reason": "patient_specific", "verdict": None}
    card = cards_from_chat(response, patient_id="patient-1")[0]
    assert "the local model's alone and was not independently checked" in card["detail"]
    response.answer_artifact.decision_check = {"status": "decided", "verdict": "no", "probability": 0.91}
    assert 'decided "no" (probability 0.91)' in cards_from_chat(response)[0]["detail"]
    response.answer_artifact.decision_check = None
    assert "independent" not in cards_from_chat(response)[0]["detail"]
    refused = _response(accepted=False)
    refused.answer_artifact.decision_check = {"status": "not_checked", "reason": "patient_specific", "verdict": None}
    assert "independent" not in cards_from_chat(refused)[0]["detail"]


def test_a_verdict_decided_from_the_patient_fact_list_says_the_chart_was_not_sent():
    from app.medswin.cds import _verdict_check_line

    line = _verdict_check_line({"status": "decided", "verdict": "no", "probability": 0.9, "basis": "patient_facts"})
    assert 'decided "no"' in line and "not the chart" in line
    assert "not the chart" not in _verdict_check_line({"status": "decided", "verdict": "no", "probability": 0.9})
