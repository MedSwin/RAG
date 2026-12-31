"""A patient's name, or the mark left where it was removed, must not decide the answer.

The ranking model scores a passage against the words of the question. On 31 December 2026 the same passages
scored 0.005 for "can mr wexford take apixaban?", 0.391 for the redacted form and 0.895 for "can the patient
take apixaban?", with the inclusion threshold at 0.55.
"""

import pytest

from app.medswin.orchestrator import follow_up_for_model
from app.safety import patient_text
from app.safety.deidentify import speak_of_the_patient


@pytest.mark.parametrize("asked, searched", [
    ("can mr wexford take apixaban?", "can the patient take apixaban?"),
    ("Can Mr Wexford take apixaban?", "Can the patient take apixaban?"),
    ("can mr [REDACTED_NAME] take apixaban?", "can the patient take apixaban?"),
    ("can [REDACTED_NAME] take apixaban?", "can the patient take apixaban?"),
    ("Does Mrs Ward's eGFR of 48 matter?", "Does the patient's eGFR of 48 matter?"),
    ("[REDACTED_NAME] is 80. Should the dose drop?", "The patient is 80. Should the dose drop?"),
    ("My patient [REDACTED_NAME] takes warfarin.", "My patient takes warfarin."),
    ("Her daughter [REDACTED_NAME]'s history of clots matters?", "Her daughter's history of clots matters?"),
    ("Dr [REDACTED_NAME] asked about apixaban.", "The doctor asked about apixaban."),
    ("Is the [REDACTED_NAME] dose right?", "Is the patient dose right?"),
])
def test_a_person_is_searched_for_as_the_patient(asked, searched):
    assert speak_of_the_patient(asked) == searched


@pytest.mark.parametrize("question", [
    "Does Parkinson disease change the apixaban dose?",
    "Is the Cockcroft-Gault equation valid at this weight?",
    "Is severe MR an exclusion for apixaban?",
    "Can a patient on apixaban miss a dose?",
    "What is the dose of modified release metformin?",
    "What does the Sister Mary Joseph nodule indicate?",
])
def test_clinical_wording_is_left_alone(question):
    assert speak_of_the_patient(question) == question


class _NoHistory:
    async def get_by_session_id(self, *args, **kwargs):
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["openai_compat", None])
async def test_both_pipelines_search_without_the_name(backend):
    await patient_text.start(backend, None, "org", None)
    query = await follow_up_for_model(_NoHistory(), "can mr wexford take apixaban?", "s1", "org", "u1")
    assert query == "can the patient take apixaban?"
