"""UI audit F10: a clinician can accept or override an answer from the web page."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.cds import get_feedback_recorder
from app.api.v1.endpoints import feedback as fb
from app.main import app

ROOT = Path(__file__).resolve().parents[1]


def _client(stored, trace):
    async def record(service_id, documents):
        new = []
        for d in documents:
            fresh = d["feedback_key"] not in {x["feedback_key"] for x in stored}
            if fresh:
                stored.append(d)
            new.append(fresh)
        return new

    async def lookup(trace_id, org_id):
        return trace if trace and trace["trace_id"] == trace_id and trace["org_id"] == org_id else None

    app.dependency_overrides[get_feedback_recorder] = lambda: record
    app.dependency_overrides[fb.get_trace_lookup] = lambda: lookup
    return TestClient(app)


def test_an_override_is_stored_once_with_its_coded_reason():
    stored = []
    client = _client(stored, {"trace_id": "t1", "org_id": "o", "user_id": "clinician-1"})
    body = {"user_id": "clinician-1", "org_id": "o", "outcome": "overridden", "reason_code": "outdated",
            "comment": "Superseded by the 2026 guideline", "outcome_timestamp": "2026-12-12T09:00:00Z"}
    try:
        first = client.post("/api/v1/pipelines/traces/t1/feedback", json=body)
        again = client.post("/api/v1/pipelines/traces/t1/feedback", json=body)
    finally:
        app.dependency_overrides.clear()
    assert first.status_code == 200 and first.json() == {"recorded": True, "duplicate": False}
    assert again.json()["duplicate"] is True and len(stored) == 1
    assert stored[0]["service_id"] == "medswin-web" and stored[0]["override_code"] == "outdated"
    assert stored[0]["card"] == "t1" and stored[0]["user_id"] == "clinician-1"


def test_an_override_needs_a_reason_and_another_users_trace_is_not_found():
    client = _client([], {"trace_id": "t1", "org_id": "o", "user_id": "someone-else"})
    try:
        no_reason = client.post("/api/v1/pipelines/traces/t1/feedback", json={"user_id": "clinician-1", "org_id": "o", "outcome": "overridden"})
        foreign = client.post("/api/v1/pipelines/traces/t1/feedback", json={"user_id": "clinician-1", "org_id": "o", "outcome": "accepted"})
        bad_code = client.post("/api/v1/pipelines/traces/t1/feedback", json={"user_id": "clinician-1", "org_id": "o", "outcome": "overridden", "reason_code": "because"})
    finally:
        app.dependency_overrides.clear()
    assert no_reason.status_code == 422
    assert foreign.status_code == 404
    assert bad_code.status_code == 422


def test_both_pages_offer_exactly_the_server_reason_codes():
    for page in ("web/src/components/FeedbackBar.tsx", "web/public/index.html"):
        text = (ROOT / page).read_text(encoding="utf-8")
        block = text[text.index("const OVERRIDE_REASONS") :]
        block = block[: block.index("];")]
        offered = set(re.findall(r"""\[\s*["']([a-z-]+)["'],\s*["']""", block))
        assert offered == set(fb.OVERRIDE_REASONS), page


def test_both_pages_send_the_signed_in_token_and_take_identity_from_it():
    """UI audit F9."""
    for page in ("web/src/api.ts", "web/public/index.html"):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert "medswin-token" in text and "sessionStorage" in text, page
        assert "Authorization: `Bearer ${token}`" in text, page
        assert "claims.org_id ?? claims.org" in text, page


def test_the_two_clinician_pages_keep_the_same_behaviour():
    """UI audit F8: the safety wording must not drift apart. The React app is a conversation and the
    fallback page a single question, so their controls differ."""
    react = "\n".join(p.read_text(encoding="utf-8") for p in sorted((ROOT / "web/src").rglob("*.ts*")))
    fallback = (ROOT / "web/public/index.html").read_text(encoding="utf-8")

    def removal_codes(text):
        block = text[text.index("REMOVAL_TEXT") :]
        block = block[: block.index("}")]
        return set(re.findall(r"([a-z_]+):\s*['\"]", block))

    assert removal_codes(react) == removal_codes(fallback) != set()
    shared = [
        "Reference: ",
        "Retrieved, not cited",
        "Which passage backs each statement",
        "Is this answer right for your patient?",
        "Your feedback is recorded against this answer.",
        "Sign in with an access token",
        "You need to sign in",
        "Kept for this browser tab only.",
        "Verdict checked: an independent model read the same evidence and decided",
        "patient-specific questions are not sent for an independent check",
        "the independent verdict check is turned off",
        "The evidence found covers this question well",
        "The evidence found covers most of this question",
        "Limited answer: the evidence found covers only part of this question",
        "Gaps in the evidence",
        "Anything not covered here was not assessed; this does not mean it is absent.",
    ]
    for phrase in shared:
        assert phrase in react, f"React app lacks: {phrase}"
        assert phrase in fallback, f"fallback page lacks: {phrase}"


def test_signing_out_clears_the_last_answer_on_both_pages():
    """Review finding: the previous answer, chart passages included, stayed on screen after sign-out."""
    react = (ROOT / "web/src/App.tsx").read_text(encoding="utf-8")
    fallback = (ROOT / "web/public/index.html").read_text(encoding="utf-8")
    react_out = react[react.index("Signed out: the next person"):]
    react_out = react_out[: react_out.index("setSignedIn(identity)")]
    for step in ("clear()", 'setDraft("")'):
        assert step in react_out, step
    # What clear() does: end the request, then drop every turn and the patient.
    hook = (ROOT / "web/src/useConversation.ts").read_text(encoding="utf-8")
    hook_clear = hook[hook.index("clear() {") :]
    assert "cancel()" in hook_clear and 'dispatch({ type: "clear" })' in hook_clear
    cancelling = hook[hook.index("function cancel()") :]
    assert "cancelRun(" in cancelling[: cancelling.index("async function")] and "abort()" in cancelling[: cancelling.index("async function")]
    state = (ROOT / "web/src/conversation.ts").read_text(encoding="utf-8")
    assert re.search(r'case "clear":\s*return emptyConversation\(\);', state)
    fallback_out = fallback[fallback.index("function signOut()"):]
    fallback_out = fallback_out[: fallback_out.index("showIdentity();\n    }")]
    for step in ("ticket++", "abort()", "out.innerHTML", "getElementById('query').value = ''"):
        assert step in fallback_out, step
