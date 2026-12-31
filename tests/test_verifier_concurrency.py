"""Two answers checked at once share one tokenizer, and a fast tokenizer refuses to be entered twice.

The change gate lost a request to "RuntimeError: Already borrowed": the verifier sized its inputs
outside the lock that guards its own batch encoding.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from app.safety import verifier as verifier_module


class _Borrowed:
    """A tokenizer that fails, as the Rust one does, when a second thread enters while one is inside."""

    eos_token = "</s>"

    def __init__(self) -> None:
        self._inside = threading.Lock()

    def __call__(self, texts, *args, **kwargs):
        if not self._inside.acquire(blocking=False):
            raise RuntimeError("Already borrowed")
        try:
            time.sleep(0.002)
            if isinstance(texts, str):
                return {"input_ids": [0] * len(texts.split())}
            return _Batch(input_ids=torch.ones((len(texts), 2), dtype=torch.long))
        finally:
            self._inside.release()


class _Batch(dict):
    def to(self, device):
        return self


def _model(**inputs):
    return SimpleNamespace(logits=torch.zeros((inputs["input_ids"].shape[0], 1, max(verifier_module._LABEL_IDS) + 1)))


def test_two_answers_checked_at_once_do_not_collide_in_the_tokenizer() -> None:
    checker = verifier_module.ClaimVerifier()
    checker._tokenizer, checker._model, checker._device = _Borrowed(), _model, torch.device("cpu")

    def check(_):
        return checker.support(["a passage about one drug"], ["the drug works", "the drug is safe"])

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(check, range(8))) == [[0.5, 0.5]] * 8


def test_preprocessing_counts_tokens_on_its_own_copy_of_the_tokenizer() -> None:
    """Counting tokens switches truncation off, which would change the embedder's tokenizer under it."""
    from app.services.preprocessing import PreprocessingService

    class _Shared:
        truncation = True

        def encode(self, text, add_special_tokens=True):
            self.truncation = False
            return text.split()

    shared = _Shared()
    service = PreprocessingService(shared)
    assert service._count_tokens("two words") == 2
    assert shared.truncation is True
