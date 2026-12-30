"""Drop answer sentences whose doses, numbers, or drug names the evidence does not contain.

This is a deterministic check that runs after generation. It does not judge
meaning. It asks a narrower question that small models fail often: does every
number and every named drug in a sentence appear in the text the model was
shown? A sentence that names a dose the evidence never mentions is removed,
and the removal is recorded. Citation recall work in medicine (MedCite, ACL
2025) and SourceCheckup (Nature Communications 2025) both found that a large
share of LLM medical statements are not supported by the cited sources.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.safety.drug_rules import find_drugs

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])|\n+")
_BRACKET = re.compile(r"\[[^\[\]]*\]")
# Ids such as cpg-1, lit_7, or COVID-19 are not quantities.
_ID_TOKEN = re.compile(r"\b[A-Za-z]+[\-_:][A-Za-z0-9_\-:.#]*")
# Enumerators such as "(1)" or "2)" inside a sentence number a list, not a quantity.
_ENUMERATOR = re.compile(r"(?:(?<=\s)|^)\(?\d{1,2}\)(?=\s)")
_NUMBER = re.compile(r"(?<![A-Za-z0-9.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)(?![A-Za-z0-9])")
_LIST_MARKER = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")

# Words that look like drug suffix hits but are not drugs.
_EXTRA_NOT_DRUGS = frozenset({"guideline", "routine", "medicine", "examine", "determine", "baseline", "online", "decline"})

# Drug classes name a group, not a drug. "Avoid NSAIDs with warfarin" is supported when the evidence
# names ibuprofen, so a class word is supported by the word itself or by a member. "Start a statin" is
# not supported by evidence that names no statin. A specific drug and any number are still checked.
_CLASS_WORDS = frozenset({
    "nsaid", "statin", "azole", "sartan", "olol", "pril", "nib", "ssri", "snri", "anticoagulant",
    "antiplatelet", "antibiotic", "antifungal", "antiviral", "benzodiazepine", "opioid", "diuretic",
    "bisphosphonate", "fibrate", "gliflozin", "gliptin", "glitazone", "triptan", "biologic",
})


def _is_class_word(name: str) -> bool:
    return name in _CLASS_WORDS or (name.endswith("s") and name[:-1] in _CLASS_WORDS)


# A member of these classes ends in the class word: atorvastatin, losartan, ramipril.
_SUFFIX_CLASSES = frozenset({"statin", "azole", "sartan", "olol", "pril", "nib", "gliflozin", "gliptin", "glitazone", "triptan"})


def _class_members(name: str) -> Set[str]:
    from app.safety.drug_rules import ALLERGY_CLASSES, CLASSES

    return set(CLASSES.get(name, ())) | set(ALLERGY_CLASSES.get(name, ()))


def _numbers(text: str) -> Set[str]:
    out: Set[str] = set()
    for match in _NUMBER.finditer(_ENUMERATOR.sub(" ", _ID_TOKEN.sub(" ", text or ""))):
        value = match.group(1).replace(",", "")
        try:
            number = float(value)
        except ValueError:
            continue
        out.add(f"{number:g}")
    return out


def _drugs(text: str) -> Set[str]:
    from app.medswin.ledger import intervention_tokens

    names = set(find_drugs(text, skip_negated=False))
    names.update(intervention_tokens(text))
    return {name for name in names if name not in _EXTRA_NOT_DRUGS}


def split_sentences(text: str) -> List[str]:
    return [part.strip() for part in _SENTENCE.split(text or "") if part and part.strip()]


# A sentence that leaned on a removed one now opens on nothing, or worse, on an earlier drug or finding.
_CONNECTIVE = re.compile(
    r"^(?:however|additionally|furthermore|moreover|also|therefore|thus|consequently|hence|similarly|conversely|"
    r"nevertheless|nonetheless|for example|for instance|in addition|in contrast|as a result|on the other hand)\s*,\s*",
    re.I,
)
_POINTS_BACK = re.compile(
    r"^(?:this|these|those|such|they|their|its|both|the latter|the former|that(?!\s+said))\b(?!\s+(?:response|answer)\b)"
    r"|^it\b(?!\s+(?:is|remains)\s+(?:also\s+)?(?:important|recommended|essential|advisable|unclear|unknown|possible|"
    r"not\s+(?:clear|known|established))\b)",
    re.I,
)
UNANCHORED = "Check what this refers to, as the sentence before it was removed: "


def mark_orphans(sentences: Sequence[str], gone: Sequence[bool]) -> List[Tuple[int, str]]:
    """The surviving answer sentences as (position, text).

    Right after a removal a leading connective is dropped, and a sentence that opens with a pronoun or
    "these ..." says that what it referred to is gone. Nothing is deleted for pointing back: it may be
    a warning, and no list of warning words is complete.
    """
    kept: List[Tuple[int, str]] = []
    after_removal = False
    for position, sentence in enumerate(sentences):
        if gone[position]:
            after_removal = True
            continue
        if after_removal:
            marker = _LIST_MARKER.match(sentence)
            lead = marker.group(0) if marker else ""
            body = _CONNECTIVE.sub("", sentence[len(lead):])
            note = UNANCHORED if _POINTS_BACK.match(body) else ""
            sentence = lead + note + body[:1].upper() + body[1:]
            after_removal = False
        kept.append((position, sentence))
    return kept


def drop_questions(answer_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Remove answer sentences that are questions.

    The local 7B sometimes answers by repeating the question. A question asserts nothing, yet the
    claim verifier scores a copied question as supported (0.97 against its own passages), so it
    reached clinicians as if it were an answer. If only questions were written, the answer is empty
    and the caller abstains.
    """
    removed: List[Dict[str, Any]] = []
    if not isinstance(answer_data, dict) or not isinstance(answer_data.get("answer"), str):
        return answer_data, removed
    kept = []
    for sentence in split_sentences(answer_data["answer"]):
        if sentence.rstrip().endswith("?"):
            removed.append({"field": "answer", "sentence": sentence, "reason": "question_not_claim"})
        else:
            kept.append(sentence)
    if not removed:
        return answer_data, removed
    result = dict(answer_data)
    result["answer"] = " ".join(kept)
    return result, removed


@dataclass
class GroundingReport:
    removed: List[Dict[str, Any]] = field(default_factory=list)
    checked: int = 0

    @property
    def changed(self) -> bool:
        return bool(self.removed)

    def as_dict(self) -> Dict[str, Any]:
        return {"checked_sentences": self.checked, "removed": list(self.removed)}


class GroundingChecker:
    """Hold the evidence vocabulary once and test sentences against it."""

    def __init__(self, evidence_texts: Sequence[str], context_texts: Iterable[str] = ()):
        corpus = "\n".join(list(evidence_texts) + list(context_texts))
        # "thirty days" in a passage is the same quantity as "30 days" in the answer.
        from app.safety.risk_numbers import _plain

        self.numbers = _numbers(corpus) | _numbers(_plain(corpus))
        self.drugs = _drugs(corpus)
        self._lower = corpus.lower()

    def unsupported(self, sentence: str) -> Tuple[List[str], List[str]]:
        """Return the numbers and the drugs in ``sentence`` that the evidence lacks."""
        body = _LIST_MARKER.sub("", _BRACKET.sub(" ", sentence or ""))
        numbers = sorted(n for n in _numbers(body) if n not in self.numbers)
        drugs = sorted(
            d for d in _drugs(body)
            if d not in self.drugs and not self._evidence_names(d)
        )
        return numbers, drugs

    def _evidence_names(self, drug: str) -> bool:
        if re.search(rf"(?<![a-z]){re.escape(drug)}", self._lower):
            return True
        if not _is_class_word(drug):
            return False
        name = drug if drug in _CLASS_WORDS else drug[:-1]
        if name in _SUFFIX_CLASSES and re.search(rf"{name}s?(?![a-z])", self._lower):
            return True
        members = _class_members(name)
        if any(re.search(rf"(?<![a-z]){re.escape(member)}", self._lower) for member in members):
            return True
        # A class with no member list and no shared ending cannot be checked by name.
        return not members and name not in _SUFFIX_CLASSES

    def filter_text(self, text: str, field_name: str, report: GroundingReport) -> str:
        sentences = split_sentences(text)
        gone: List[bool] = []
        for sentence in sentences:
            report.checked += 1
            numbers, drugs = self.unsupported(sentence)
            gone.append(bool(numbers or drugs))
            if numbers or drugs:
                report.removed.append(
                    {"field": field_name, "sentence": sentence, "numbers": numbers, "drugs": drugs}
                )
        if field_name != "answer":  # list items stand on their own
            return " ".join(s for s, dropped in zip(sentences, gone) if not dropped)
        return " ".join(s for _, s in mark_orphans(sentences, gone))


def ground_answer(
    answer_data: Dict[str, Any],
    evidence_texts: Sequence[str],
    context_texts: Iterable[str] = (),
) -> Tuple[Dict[str, Any], GroundingReport]:
    """Return a copy of the model's answer with unsupported sentences removed."""
    report = GroundingReport()
    if not isinstance(answer_data, dict):
        return answer_data, report
    checker = GroundingChecker(evidence_texts, context_texts)
    grounded = dict(answer_data)
    if isinstance(grounded.get("answer"), str):
        grounded["answer"] = checker.filter_text(grounded["answer"], "answer", report)
    for list_field in ("contraindications_risks", "next_steps"):
        items = grounded.get(list_field)
        if isinstance(items, str):
            items = [items]
        if not isinstance(items, list):
            continue
        kept_items = []
        for item in items:
            text = checker.filter_text(str(item or ""), list_field, report)
            if text:
                kept_items.append(text)
        grounded[list_field] = kept_items
    return grounded, report


# Advice and hedges assert nothing the evidence must carry, so they are not claim-checked.
_ADVISORY = re.compile(
    r"^\s*(?:please\s+)?(?:consult|verify|confirm|monitor|discuss|seek|review|consider|ensure|"
    r"clinical review|clinician (?:review|decision)|this (?:response|answer) (?:supports|is)|"
    r"decision support|do not|the available evidence is insufficient)\b",
    re.I,
)


def verify_answer(
    answer_data: Dict[str, Any],
    evidence_texts: Sequence[str],
    scorer: Callable[[Sequence[str], Sequence[str]], Optional[List[float]]],
    min_support: float,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Drop sentences a claim verifier says the evidence does not support.

    ``scorer(evidence_texts, claims)`` returns one support probability per claim, or None when
    the verifier is unavailable, in which case nothing is removed. The answer and the risks are
    checked. Next steps and the uncertainty note are checked when they name a drug or a number,
    and so is advice ("Consider ...", "Do not ..."): "Consider ibuprofen 400 mg" asserts that
    the dose is appropriate, which the evidence must carry.
    """
    removed: List[Dict[str, Any]] = []
    if not isinstance(answer_data, dict) or not evidence_texts:
        return answer_data, removed
    fields: List[Tuple[str, List[str]]] = []
    answer = answer_data.get("answer")
    if isinstance(answer, str):
        fields.append(("answer", split_sentences(answer)))
    risks = answer_data.get("contraindications_risks")
    if isinstance(risks, list):
        fields.append(("contraindications_risks", [str(r or "") for r in risks]))
    elif isinstance(risks, str):
        fields.append(("contraindications_risks", split_sentences(risks)))
    steps = answer_data.get("next_steps")
    if isinstance(steps, list):
        fields.append(("next_steps", [str(step or "") for step in steps]))
    uncertainty = answer_data.get("uncertainty")
    if isinstance(uncertainty, str) and uncertainty.strip():
        fields.append(("uncertainty", split_sentences(uncertainty)))
    shapes = {name: type(answer_data.get(name)) for name, _ in fields}

    def _claim(sentence: str, field: str) -> Optional[str]:
        body = _LIST_MARKER.sub("", _BRACKET.sub(" ", sentence or "")).strip()
        if len(body.split()) < 4:
            return None
        specific = bool(_drugs(body) or _numbers(body))
        if not specific and (field in ("next_steps", "uncertainty") or _ADVISORY.match(body)):
            return None
        return body

    claims = list(dict.fromkeys(c for name, sents in fields for c in (_claim(x, name) for x in sents) if c))
    scores = scorer(list(evidence_texts), claims) if claims else []
    if scores is None:
        return answer_data, removed
    sources: Dict[str, Any] = {}
    if isinstance(scores, tuple):
        # (scores, sources): the scorer also named the passage that best supports each claim.
        scores, found = scores
        sources = dict(zip(claims, found))
    if len(scores) != len(claims):
        # A short score list would leave the unscored claims in as if supported. This is a bug,
        # not an outage, so the request fails and is withheld rather than answered unchecked.
        raise RuntimeError(f"claim verifier returned {len(scores)} scores for {len(claims)} claims")
    support = dict(zip(claims, scores))
    result = dict(answer_data)
    for name, sents in fields:
        claims_of = [_claim(sentence, name) for sentence in sents]
        gone = [claim is not None and support.get(claim, 1.0) < min_support for claim in claims_of]
        for sentence, claim, dropped in zip(sents, claims_of, gone):
            if dropped:
                removed.append({"field": name, "sentence": sentence, "support": round(support[claim], 3), "reason": "claim_verifier"})
        if name == "answer":
            survivors = mark_orphans(sents, gone)
        else:
            survivors = [(position, s) for position, s in enumerate(sents) if not gone[position]]
        kept = []
        for position, sentence in survivors:
            claim = claims_of[position]
            kept.append(sentence)
            source = sources.get(claim) if claim is not None else None
            if name == "answer" and source and source[1] >= min_support:
                result.setdefault("_matched_sources", []).append(
                    {"index": source[0], "support": round(source[1], 3), "sentence": sentence}
                )
        if shapes[name] is list:
            result[name] = kept
        else:
            result[name] = " ".join(kept)
    return result, removed
