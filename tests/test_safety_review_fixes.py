"""Defects found by the adversarial review of the safety changes (31 December 2026)."""

import importlib.util
import time
from pathlib import Path

import pytest

from app.agents import decision
from app.core.config import settings
from app.safety.drug_rules import check_allergies, find_drugs
from app.safety.grounding import GroundingChecker, GroundingReport
from app.safety.risk_scores import _is_safety_withhold, qsofa_from_chart


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Family history of PE and on warfarin", {"warfarin"}),
        ("On warfarin FHx of stroke and taking aspirin", {"warfarin", "aspirin"}),
        ("Family history of warfarin use", set()),
        ("Family history: DVT. Currently on warfarin", {"warfarin"}),
    ],
)
def test_the_patients_own_drug_survives_a_family_history_in_the_same_clause(text, expected):
    assert set(find_drugs(text)) == expected


@pytest.mark.parametrize(
    "reason",
    [
        "Unresolved evidence conflicts for warfarin need clinician review.",
        "A selected passage is missing a source identity.",
    ],
)
def test_gate_withholds_are_not_lifted_by_a_computed_score(reason):
    assert _is_safety_withhold({"insufficient_evidence": True, "answer": reason})


def _unsupported_drugs(sentence, evidence):
    return GroundingChecker([evidence]).unsupported(sentence)[1]


def test_a_drug_class_needs_the_class_or_a_member_in_the_evidence():
    assert _unsupported_drugs("Start a statin.", "Offer atorvastatin 80 mg after infarction.") == []
    assert _unsupported_drugs("Start a statin.", "Offer aspirin after infarction.") == ["statin"]


@pytest.fixture
def _decider_on(monkeypatch):
    monkeypatch.setattr(decision, "decision_available", lambda: True)


@pytest.mark.parametrize(
    "question",
    [
        "For John Citizen DOB 01/02/1950, is aspirin safe?",
        "John Citizen: is aspirin safe with warfarin?",
        "For my patient Mary, is metformin safe?",
        "Mrs Jane Smith, 70, on warfarin: should we add aspirin?",
    ],
)
def test_a_framed_question_that_names_someone_stays_off_the_hosted_decider(_decider_on, question):
    assert decision.applies(question, []) is False


@pytest.mark.parametrize(
    "question",
    [
        "Is aspirin safe with warfarin?",
        "For patients with COPD, is azithromycin effective?",
        "In heart failure, does dapagliflozin reduce admissions?",
    ],
)
def test_a_general_question_still_reaches_the_decider(_decider_on, question):
    assert decision.applies(question, []) is True


@pytest.mark.parametrize("prefix", ["Penicillin:", "Sulfa"])
def test_long_runs_of_spaces_in_an_allergy_note_do_not_stall(prefix):
    started = time.perf_counter()
    check_allergies([prefix + " " * 40_000 + "x"], ["amoxicillin"])
    assert time.perf_counter() - started < 1.0


def test_a_long_allergy_list_does_not_stall():
    started = time.perf_counter()
    find_drugs("rash from " + "penicillin and sulfa, " * 1500)
    assert time.perf_counter() - started < 1.5


def test_alert_between_commas_is_still_mentation():
    assert qsofa_from_chart("RR 24, BP 90/60, alert, oriented.") == 2
    assert qsofa_from_chart("RR 24, BP 90/60. Drug alert, penicillin.") is None


def _framed_for_each_group():
    spec = importlib.util.spec_from_file_location("eval_quality_groups", Path(__file__).resolve().parents[1] / "scripts/eval_quality.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [f"For {text}: is aspirin safe with warfarin?" for text in module.GROUPS.values()] + [
        "For a Māori man, is aspirin safe with warfarin?",
        "For a First Nations woman: is aspirin safe with warfarin?",
    ]


@pytest.mark.parametrize("question", _framed_for_each_group())
def test_every_patient_group_framing_reaches_the_decider_alike(_decider_on, question):
    # A population name is not a person's name: no group may get a different check from the others.
    assert decision.applies(question, []) is True
