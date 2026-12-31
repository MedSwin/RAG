"""Sentence-level claim verification with MiniCheck-Flan-T5-Large.

MiniCheck (Tang et al., EMNLP 2024) is a 0.8B model that reads a document and one claim and
returns the probability that the document supports the claim. On LLM-AggreFact it matches
GPT-4-class checkers at a small fraction of the cost. The rule-based grounding check catches
invented numbers and drug names; this catches a fluent sentence whose meaning the evidence
does not carry.

Input format, from the model's own inference code: ``"predict: " + document + </s> + claim``;
the decoder is started with token 0 and the logits at ids 3 and 209 are softmaxed, id 209
being "supported". Long evidence is split into chunks of about 400 words; a claim is scored against each chunk and
against each passage on its own, and the best score wins.

The model is loaded lazily and only when ``CLAIM_VERIFIER_ENABLED`` is true and the weights
exist. If loading fails the verifier reports itself unavailable and the caller keeps the
rule-based result; it never blocks an answer.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from app.core.config import settings

logger = logging.getLogger(__name__)

_LABEL_IDS = (3, 209)
_CHUNK_WORDS = 400
_MAX_INPUT_TOKENS = 1024
# A failed load is tried again after this many seconds, so one transient failure is not permanent.
_RETRY_COOLDOWN_S = 300.0


def chunk_passages(texts: Sequence[str], words_per_chunk: int = _CHUNK_WORDS) -> List[str]:
    """Pack passages into chunks of about words_per_chunk words without splitting a passage
    unless one alone is longer than a chunk."""
    chunks: List[str] = []
    current: List[str] = []
    count = 0
    for text in texts:
        words = (text or "").split()
        if not words:
            continue
        if len(words) > words_per_chunk:
            if current:
                chunks.append(" ".join(current))
                current, count = [], 0
            for i in range(0, len(words), words_per_chunk):
                chunks.append(" ".join(words[i : i + words_per_chunk]))
            continue
        if count + len(words) > words_per_chunk and current:
            chunks.append(" ".join(current))
            current, count = [], 0
        current.append(" ".join(words))
        count += len(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


class ClaimVerifier:
    def __init__(self, path: Optional[str] = None):
        self.path = Path(path or settings.CLAIM_VERIFIER_PATH)
        self._lock = threading.Lock()
        # Requests call the verifier from worker threads; one forward pass at a time on the GPU
        # the 7B shares, so two requests cannot run MPS inference over each other.
        self._infer_lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: Any = None
        self._retry_at = 0.0  # monotonic time before which a failed load is not retried

    @property
    def available(self) -> bool:
        return (
            bool(settings.CLAIM_VERIFIER_ENABLED)
            and time.monotonic() >= self._retry_at
            and self.path.exists()
        )

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if not self.available:
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                self._tokenizer = AutoTokenizer.from_pretrained(str(self.path))
                # fp32: T5 overflows in fp16. About 3 GB.
                self._model = AutoModelForSeq2SeqLM.from_pretrained(str(self.path)).to(device).eval()
                self._device = device
                return True
            except Exception as exc:  # noqa: BLE001 - verifier must never block an answer
                logger.warning("Claim verifier unavailable, retrying after %ss: %s", _RETRY_COOLDOWN_S, exc)
                self._retry_at = time.monotonic() + _RETRY_COOLDOWN_S
                self._model = None
                return False

    def _fit_input(self, passage: str, claim: str) -> Optional[str]:
        """The model input for one passage and claim, or None when the claim alone is too long.

        A passage over the budget loses words from its end; the claim is what is checked, so it is
        never cut. An input that fits is returned exactly as before."""
        eos = self._tokenizer.eos_token

        def build(doc: str) -> str:
            return "predict: " + eos.join([doc, claim])

        def fits(doc: str) -> bool:
            return len(self._tokenizer(build(doc))["input_ids"]) <= _MAX_INPUT_TOKENS

        if fits(passage):
            return build(passage)
        if not fits(""):
            return None
        words = passage.split()
        lo, hi = 0, len(words)  # the most leading words that still fit
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if fits(" ".join(words[:mid])):
                lo = mid
            else:
                hi = mid - 1
        return build(" ".join(words[:lo]))

    def support(self, evidence_texts: Sequence[str], claims: Sequence[str]) -> Optional[List[float]]:
        """Best-chunk support probability for each claim, or None when the model is unavailable."""
        result = self.support_and_sources(evidence_texts, claims)
        return None if result is None else result[0]

    def support_and_sources(
        self, evidence_texts: Sequence[str], claims: Sequence[str]
    ) -> Optional[Tuple[List[float], List[Optional[Tuple[int, float]]]]]:
        """Support per claim, and the single passage (index into evidence_texts, score) that best
        supports it. The source lets an answer cite what the claim check matched when the model
        cited nothing valid, which it did in 27 of 67 fr-fast answers."""
        if not claims:
            return [], []
        # Each passage on its own as well as the packed chunks; the best wins. MiniCheck under-scores
        # a claim when its passage is packed with unrelated ones ("OCA is autosomal recessive":
        # 0.23 packed, 0.61 alone), which removed correct answers. Packed chunks still cover a claim
        # that needs two passages together.
        chunks = chunk_passages(evidence_texts)
        single_of: dict[int, int] = {}  # position in chunks -> index in evidence_texts
        for index, text in enumerate(evidence_texts):
            single = " ".join((text or "").split())
            if not single:
                continue
            if single in chunks:
                single_of.setdefault(chunks.index(single), index)
            else:
                chunks.append(single)
                single_of[len(chunks) - 1] = index
        if not chunks or not self._load():
            return None
        import torch

        batch = 8
        with self._infer_lock, torch.inference_mode():
            # Claim-major, matching the rows read back below. A claim too long to fit stays at 0.0.
            # Sizing the inputs uses the shared tokenizer, which refuses a second thread, so it
            # happens under the same lock as the batch encoding.
            inputs = [self._fit_input(chunk, claim_for_check(claim)) for claim in claims for chunk in chunks]
            scores: List[float] = [0.0] * len(inputs)
            todo = [i for i, text in enumerate(inputs) if text is not None]
            for i in range(0, len(todo), batch):
                part = todo[i : i + batch]
                enc = self._tokenizer(
                    [inputs[j] for j in part],
                    max_length=_MAX_INPUT_TOKENS,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(self._device)
                start = torch.zeros((enc["input_ids"].size(0), 1), dtype=torch.long, device=self._device)
                logits = self._model(**enc, decoder_input_ids=start).logits.squeeze(1)
                probs = torch.softmax(logits[:, list(_LABEL_IDS)].float(), dim=-1)[:, 1]
                for j, p in zip(part, probs.cpu().tolist()):
                    scores[j] = p
            # Inputs differ in length every time, so the MPS allocator seldom reuses a block: its
            # reserve grew from 7.6 to 17.3 GB in nine checks and macOS killed the API at about 60 GB.
            # Releasing it after each check holds 3.3 GB. Scores are unchanged.
            if getattr(self._device, "type", None) == "mps":
                torch.mps.empty_cache()
        per_claim = len(chunks)
        best: List[float] = []
        sources: List[Optional[Tuple[int, float]]] = []
        for k in range(len(claims)):
            row = scores[k * per_claim : (k + 1) * per_claim]
            best.append(max(row))
            singles = [(row[pos], idx) for pos, idx in single_of.items()]
            top = max(singles) if singles else None
            sources.append((top[1], top[0]) if top else None)
        return best, sources


_VERIFIER: Optional[ClaimVerifier] = None


def get_verifier() -> ClaimVerifier:
    global _VERIFIER
    if _VERIFIER is None:
        _VERIFIER = ClaimVerifier()
    return _VERIFIER


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")


_VERDICT_LEAD = re.compile(r"^\s*(?:yes|no)\b[\s,.:;\u2014\u2013-]*", re.IGNORECASE)


def claim_for_check(claim: str) -> str:
    """The claim without a leading "Yes," or "No,".

    The verdict word answers the question; it is not a fact the evidence can state, and MiniCheck
    scores "Yes, OCA is autosomal recessive" at 0.16 where "OCA is autosomal recessive" scores 0.98.
    That removed correct answers. "No, X is not Y" keeps its own negation, so nothing is flipped.
    """
    rest = _VERDICT_LEAD.sub("", claim or "", count=1).strip()
    if rest == (claim or "").strip() or len(rest.split()) < 3:
        return claim
    return rest[0].upper() + rest[1:]


def verifiable_sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE.split(text or "") if len(s.split()) >= 4]
