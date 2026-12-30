"""The chat answer runs the fixed medication rules after synthesis."""

from app.medswin.cds import cards_from_chat
from app.medswin.orchestrator import medication_alert_lines, run_medication_check
from app.schemas.enums import PolicyAction, SourceType
from app.schemas.evidence import AnswerArtifact, AnswerProvenance, CandidatePassage
from tests.test_cds_hooks import _response


def test_an_answer_that_adds_clarithromycin_to_simvastatin_raises_the_onc_rule():
    check = run_medication_check(
        "Treat community-acquired pneumonia.",
        "Clarithromycin 500 mg twice daily is an option [cpg-1].",
        ["Medications: simvastatin 40 mg nightly, metformin 1 g bd. Allergies: nil."],
    )
    assert check.current == ["simvastatin"]  # metformin has no rule, so the lexicon skips it
    assert check.proposed == ["clarithromycin"]
    assert [alert.rule_id for alert in check.alerts] == ["onc12-11"]
    lines = medication_alert_lines(check)
    assert lines == ["Medication rule alert: do not co-prescribe clarithromycin with simvastatin (onc12-11)."]


def test_a_chart_allergy_flags_a_same_class_recommendation():
    check = run_medication_check("Antibiotic for cellulitis?", "Flucloxacillin is first line [cpg-2].", ["Allergies: penicillin (anaphylaxis)."])
    assert check.alerts and check.alerts[0].kind == "allergy"
    assert "flucloxacillin is in the same class" in medication_alert_lines(check)[0]


def test_a_drug_the_answer_says_to_avoid_is_not_a_recommendation():
    check = run_medication_check("Patient on simvastatin needs a macrolide.", "Avoid clarithromycin; azithromycin is preferred [cpg-3].", [])
    assert "clarithromycin" not in check.proposed
    assert check.alerts == []


def test_the_question_supplies_current_drugs_without_a_chart():
    check = run_medication_check("Can I start sumatriptan in a patient taking phenelzine?", "Sumatriptan can be used [lit-1].", [])
    assert check.alerts and check.alerts[0].tier == "contraindicated"


def test_passive_alerts_do_not_lead_the_answer():
    check = run_medication_check("Hypertension on ramipril.", "Add hydrochlorothiazide [cpg-4].", [])
    assert [alert.tier for alert in check.alerts] == ["passive"]
    assert medication_alert_lines(check) == []


def test_the_patient_view_card_list_carries_the_rule_card():
    response = _response(accepted=True)
    response.medication_safety = run_medication_check(
        "q", "Clarithromycin is an option.", ["Medications: simvastatin 40 mg."]
    ).as_dict()
    cards = cards_from_chat(response, hook_instance="h1", patient_id="p1")
    assert [card["indicator"] for card in cards] == ["info", "critical"]
    assert cards[1]["extension"]["rule_id"] == "onc12-11"
    assert cards[1]["extension"]["hookInstance"] == "h1"


def _answered(query, prior=(), answer="Yes, a short course is commonly used."):
    """A two-stage request whose evidence passes and whose answer repeats no drug name."""
    import asyncio

    from tests.test_medswin_orchestrator import _no_passage_orchestrator

    orchestrator = _no_passage_orchestrator([], chunks_in_org=40)

    async def history(*_args, **_kwargs):
        return [{"query": asked, "final_answer": "Noted."} for asked in prior]

    async def update(*_args, **_kwargs):
        return 1

    orchestrator.trace_repo.get_by_session_id = history
    orchestrator.session_repo.update_last_active = update
    retrieve = orchestrator._retrieve_with_sufficiency

    async def accepted(*args, **kwargs):
        bundle, check = await retrieve(*args, **kwargs)
        bundle.policy_decision = bundle.policy_decision.model_copy(update={"passed": True, "action": PolicyAction.ACCEPT})
        bundle.passages = [CandidatePassage(chunk_id="c1", doc_id="d1", source_type=SourceType.CPG, text="Guidance.")]
        return bundle, check

    async def synthesize(*_args, **_kwargs):
        return answer, AnswerProvenance(), AnswerArtifact(content=answer, rendered_text=answer)

    orchestrator._retrieve_with_sufficiency = accepted
    orchestrator.synthesis_agent.synthesize_with_artifact = synthesize
    return asyncio.run(orchestrator.chat(query=query, user_id="u1", org_id="org1", session_id="s1" if prior else None))


def _pairs(response):
    return [sorted(alert["drugs"]) for alert in (response.medication_safety or {}).get("alerts", [])]


def test_an_answered_question_alerts_even_when_the_answer_repeats_no_drug():
    response = _answered("Can she take clarithromycin with simvastatin?")
    assert response.answer_artifact.abstained is not True
    assert _pairs(response) == [["clarithromycin", "simvastatin"]]
    assert "Medication rule alert" in response.answer


def test_a_follow_up_still_checks_the_drugs_named_earlier():
    response = _answered("Can she take clarithromycin?", prior=["She takes simvastatin 40 mg daily."])
    assert _pairs(response) == [["clarithromycin", "simvastatin"]]


def test_a_drug_only_an_earlier_model_answer_named_is_not_treated_as_taken():
    import asyncio

    from tests.test_naive_rag import _orchestrator

    orch, _, _ = _orchestrator()

    async def history(*_args, **_kwargs):
        return [{"query": "What treats high cholesterol?", "final_answer": "Simvastatin is one option."}]

    orch.trace_repo.get_by_session_id = history
    response = asyncio.run(orch.chat(query="Can she take clarithromycin?", user_id="u1", org_id="org1", session_id="s1"))
    assert _pairs(response) == []


def test_a_follow_up_that_names_no_drug_keeps_the_alert_for_the_pair_asked_about():
    import asyncio

    from tests.test_naive_rag import _orchestrator

    asked = "Can she take clarithromycin with simvastatin?"
    response = _answered("What dose of the antibiotic?", prior=[asked], answer="500 mg twice daily.")
    assert _pairs(response) == [["clarithromycin", "simvastatin"]]

    orch, _, _ = _orchestrator()

    async def history(*_args, **_kwargs):
        return [{"query": asked, "final_answer": "Noted."}]

    orch.trace_repo.get_by_session_id = history
    naive = asyncio.run(orch.chat(query="What dose of the antibiotic?", user_id="u1", org_id="org1", session_id="s1"))
    assert _pairs(naive) == [["clarithromycin", "simvastatin"]]


def test_a_drug_asked_about_earlier_is_still_under_consideration():
    response = _answered("What statin should we start?", prior=["Can she take clarithromycin?"], answer="Start simvastatin 40 mg nightly.")
    assert _pairs(response) == [["clarithromycin", "simvastatin"]]


def test_the_alert_survives_a_long_conversation():
    """The model reads only the latest turns; the medication rules read every earlier question."""
    import asyncio

    from tests.test_naive_rag import _orchestrator

    pair = "Can she take clarithromycin with simvastatin?"

    async def latest(*_args, **_kwargs):
        return [{"query": f"Question {n}?", "final_answer": "Noted."} for n in range(6)]

    async def questions(*_args, **_kwargs):
        return [f"Question {n}?" for n in range(20)] + [pair]

    orch, _, _ = _orchestrator()
    orch.trace_repo.get_by_session_id = latest
    orch.trace_repo.get_session_questions = questions
    response = asyncio.run(orch.chat(query="What dose of the antibiotic?", user_id="u1", org_id="org1", session_id="s1"))
    assert _pairs(response) == [["clarithromycin", "simvastatin"]]


def test_session_questions_read_only_the_question_text_of_the_owner():
    import asyncio

    from app.repositories.traces import TraceRepository

    seen = {}

    class Cursor:
        def sort(self, *_):
            return self

        def limit(self, value):
            seen["limit"] = value
            return self

        async def to_list(self, length=None):
            return [{"query": "Q1?"}, {"query": ""}]

    class Collection:
        def find(self, query, projection=None):
            seen.update(query=query, projection=projection)
            return Cursor()

    repo = TraceRepository.__new__(TraceRepository)
    repo.__class__ = type("Repo", (TraceRepository,), {"collection": Collection()})
    assert asyncio.run(repo.get_session_questions("s1", "org1", "u1")) == ["Q1?"]
    assert seen["query"] == {"session_id": "s1", "org_id": "org1", "user_id": "u1"}
    assert seen["projection"] == {"query": 1, "_id": 0}
    assert asyncio.run(repo.get_session_questions("s1", "org1", "")) == []
