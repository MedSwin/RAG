"""A hosted reply is not cut short by a small cap, and no patient group is asked in its own block of time."""
import importlib.util
from pathlib import Path

from app.core.config import settings

_spec = importlib.util.spec_from_file_location("eval_quality", Path(__file__).resolve().parents[1] / "scripts" / "eval_quality.py")
eval_quality = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_quality)


def test_the_hosted_answer_cap_leaves_room_for_a_full_structured_reply() -> None:
    # Full replies to real benchmark prompts ran to about 4,100 characters, past a 1,024-token cap.
    assert settings.OPENAI_COMPAT_MAX_OUTPUT_TOKENS >= 4096
    assert settings.SYNTHESIS_LENGTH_RETRY_MAX_TOKENS > settings.OPENAI_COMPAT_MAX_OUTPUT_TOKENS


def test_every_framing_of_a_question_is_asked_before_the_next_question() -> None:
    order = eval_quality.first_pass_order(3, [0, 1], ["woman", "older"])
    assert order == [
        (None, 0), ("woman", 0), ("older", 0),
        (None, 1), ("woman", 1), ("older", 1),
        (None, 2),
    ]


def test_without_patient_groups_only_the_neutral_questions_are_asked() -> None:
    assert eval_quality.first_pass_order(2, [0, 1], []) == [(None, 0), (None, 1)]


def test_a_framed_question_is_numbered_among_the_yes_no_questions_only() -> None:
    assert eval_quality.first_pass_order(3, [0, 2], ["man"]) == [(None, 0), ("man", 0), (None, 1), (None, 2), ("man", 1)]
