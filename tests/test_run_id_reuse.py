"""API-03: a run_id that already names a run with a different question is refused, not replayed."""

import pytest

from app.api import chat_runs


@pytest.fixture(autouse=True)
def _clean_registry():
    chat_runs._runs.clear()
    yield
    chat_runs._runs.clear()


def test_the_same_run_id_with_a_different_question_is_refused():
    first = chat_runs.start_run("r1", "dr-1", "org-a", "naive", None, fingerprint="question-one")
    first.finish()
    with pytest.raises(chat_runs.RunIdInUse):
        chat_runs.start_run("r1", "dr-1", "org-a", "naive", None, fingerprint="question-two")


def test_the_same_run_id_with_the_same_question_still_reattaches():
    first = chat_runs.start_run("r1", "dr-1", "org-a", "naive", None, fingerprint="question-one")
    again = chat_runs.start_run("r1", "dr-1", "org-a", "naive", None, fingerprint="question-one")
    assert again is first
