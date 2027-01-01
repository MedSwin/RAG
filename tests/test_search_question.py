"""With a chart, a model writes a short search question so the ranker sees the deciding fact."""

import asyncio

import pytest

from app.core.config import settings
from app.medswin.search_question import search_question

CHART = "34-year-old man with asthma. Current medications: salbutamol, metformin, warfarin. Allergy: aspirin (wheeze)."


class Model:
    backend = "openai_compat"

    def __init__(self, reply):
        self.reply = reply
        self.sent = None

    async def call_llm(self, messages, **kwargs):
        self.sent = messages
        if isinstance(self.reply, Exception):
            raise self.reply
        if self.reply == "slow":
            await asyncio.sleep(5)
        return {"content": self.reply}


def _ask(reply, question="Can he start propranolol?"):
    model = Model(reply)
    return asyncio.run(search_question(model, question, CHART)), model


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setattr(settings, "SEARCH_REWRITE_ENABLED", True)
    monkeypatch.setattr(settings, "SEARCH_REWRITE_TIMEOUT_S", 0.2)


def test_the_first_line_of_the_reply_is_the_search_question():
    rewritten, model = _ask('"Can a patient with asthma start propranolol?"\nBecause the chart says so.')
    assert rewritten == "Can a patient with asthma start propranolol?"
    # The chart and the question are sent as data.
    assert "asthma" in model.sent[-1]["content"] and "propranolol" in model.sent[-1]["content"]


def test_a_drug_the_question_and_chart_never_named_is_refused():
    assert _ask("Can a patient with asthma start propranolol with clarithromycin?")[0] is None


def test_the_question_s_own_name_may_not_be_swapped_or_dropped():
    question = "Can mervantine-xr be combined with her warfarin?"
    assert _ask("Can metformin be combined with warfarin in a patient?", question)[0] is None
    assert _ask("Can mervantine-xr be combined with warfarin in a patient with asthma?", question)[0]


def test_only_the_follow_up_must_keep_its_names():
    question = "Earlier in this conversation:\nClinician: Can he start propranolol?\nFollow-up: What instead?"
    assert _ask("What can a patient with asthma take instead of propranolol?", question)[0]


@pytest.mark.parametrize("reply", ["", "Yes.", " ".join(["word"] * 60), RuntimeError("down"), "slow"])
def test_an_unusable_reply_leaves_the_search_as_it_was(reply):
    assert _ask(reply)[0] is None


def test_the_step_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(settings, "SEARCH_REWRITE_ENABLED", False)
    rewritten, model = _ask("Can a patient with asthma start propranolol?")
    assert rewritten is None and model.sent is None
