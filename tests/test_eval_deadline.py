"""The quality eval must not cut a gate-accepted answer while synthesis is still running."""

from argparse import Namespace
from pathlib import Path

from scripts.eval_quality import EVAL_CLIENT_TIMEOUT_S, eval_api_env


def test_eval_deadline_covers_two_hosted_calls_after_retrieval():
    env = eval_api_env(
        Namespace(backend="openai_compat", db="medswin_quality_eval", model="fr-fast", llm_url="", max_tokens=384),
        Path("/tmp/medswin-eval-deadline"),
    )
    llm_timeout = int(env["LLM_TIMEOUT_S"])
    deadline = float(env["CHAT_DEADLINE_S"])
    # A yes/no answer can spend one timeout on the decision and one on synthesis.
    # Retrieval on this corpus has already taken more than two minutes.
    assert deadline >= llm_timeout * 2 + 120
    assert EVAL_CLIENT_TIMEOUT_S > deadline
