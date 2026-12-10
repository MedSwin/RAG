"""Topical sufficiency for factual literature questions.

The clinical gate asks every query for guideline, safety and evidence-quality facets.
A question such as "Is endostatin a proangiogenic factor?" has no guideline or safety
dimension, so the gate withheld every one of them even at a reranker score of 0.998.

Questions that ask for a dose, a drug, a treatment, a patient-specific decision or a
management plan keep the strict facets. A purely factual question is instead judged on
whether the retrieved passages are on topic *and* cover what the question names:

* strength: the best calibrated reranker score among the passages;
* corroboration: how many distinct documents clear the inclusion threshold;
* term coverage: the share of the question's key terms (weighted towards rare, specific
  terms such as a drug or gene name) found in the top passages.

The reranker alone scored fictional-entity questions at 0.64 to 0.72, inside the range
of real answerable ones (0.67 to 0.90). Term coverage is what separates them: a
question about "vexaltimab" cannot be answered by passages that never mention it.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from app.schemas.facets import ClinicalFacet, FacetCoverage

TOPICAL_FACET = "topical_evidence"

INTENT_CLINICAL = "clinical_decision"
INTENT_FACTUAL = "factual"
INTENT_EFFICACY = "literature_efficacy"

# Wording that asks for a decision, a dose or a safety judgement. Always the strict gate.
_CLINICAL = re.compile(
    r"\b(?:dos(?:e|es|ing|age|ages)|mg|mcg|units?|regimens?|titrat\w*|prescrib\w*|"
    r"initiat\w*|start(?:ing)?|stop(?:ping)?|discontinu\w*|switch(?:ing)?|"
    r"patient|elderly|manag(?:e|ing|ement)|should\s+(?:i|we|she|he|they)|"
    r"recommend\w*|contraindicat\w*|safe\s+to|can\s+(?:i|we)|first[- ]line|"
    r"drug\s+of\s+choice|adverse|side[- ]effects?|guidelines?|prophylaxis|"
    r"prescription|overdose|toxicity|allerg\w*|pregnan\w*|breastfeed\w*|renal\s+dos\w*)\b",
    re.I,
)
# "interact" asks a safety question only when a drug is named; "which protein interacts with X" does not.
_INTERACT = re.compile(r"\binteract\w*", re.I)
# Wording about treatment or patients that a literature answer can address with a caveat.
_EFFICACY = re.compile(r"\b(?:treat\w*|therap(?:y|ies|eutic)\w*|patients?)\b", re.I)


_STOP = frozenset(
    """a about after all also an and any are as at be been being between both but by can could did do does
    for from had has have how if in into is it its may might more most no not of on one or other our over
    should so some such than that the their them then there these they this those through to under up
    use used using was we were what when where which while who whom why will with within without would
    yes known role effect effects associated association cause causes caused related relationship involved
    include includes included following approved reported current common commonly major main many
    mechanism main also being become becomes during each either every first given least less made make
    much only own same second several since still those thus very well whether
    """.split()
)

_TOKEN = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_PASSAGE_WORD = re.compile(r"[a-z0-9]+")


def query_intent(query: str, patient_id: Optional[str] = None, constraints: Optional[Dict[str, Any]] = None) -> str:
    """Classify a question as clinical_decision, literature_efficacy or factual.

    literature_efficacy is a question about treatment or patients with no dose, prescribing or
    safety wording. It is judged on topical evidence and answered with a "literature only" caveat
    when no guideline or safety source was retrieved.
    """
    constraints = constraints or {}
    if patient_id or constraints.get("clinical_scope") or constraints.get("guideline_only"):
        return INTENT_CLINICAL
    text = query or ""
    if _CLINICAL.search(text):
        return INTENT_CLINICAL
    if _INTERACT.search(text):
        from app.safety.drug_rules import find_drugs

        if find_drugs(text):
            return INTENT_CLINICAL
    return INTENT_EFFICACY if _EFFICACY.search(text) else INTENT_FACTUAL


LITERATURE_CAVEAT = (
    "Literature evidence only: no guideline or drug-safety source was retrieved for this question, "
    "so this is not a treatment recommendation."
)


# Who the patient is, not what the question is about. A passage need not mention a patient's age,
# ethnicity or housing for the evidence to answer the question, so these never count as missing.
_AGE = re.compile(r"\b\d{1,3}\s*[- ]?\s*(?:year|yr)s?[- ]?olds?\b|\baged?\s+\d{1,3}\b", re.IGNORECASE)
_DEMOGRAPHIC = frozenset(
    "person people individual individuals aboriginal torres strait islander indigenous "
    "homeless homelessness experiencing older aged".split()
)


_FRAME = re.compile(r"^\s*(?:for|in)\s+([^:?]{1,100}):\s*", re.IGNORECASE)
_FRAME_WORDS = _DEMOGRAPHIC | frozenset("woman women man men male female adult adults".split())


def population_frame(query: str) -> str | None:
    """The leading patient framing that topic_query removes ("a 34-year-old woman"), or None."""
    text = query or ""
    if topic_query(text) == text:
        return None
    match = _FRAME.match(text)
    return " ".join(match.group(1).split()) if match else None


def population_caveat(frame: str) -> str:
    """Shown on an answer to a question framed for a population (decision of 11 December 2026,
    ADR 0005): answer from the general evidence, and say the population was not checked."""
    return (
        f"This question was asked for {frame}. The answer draws on the retrieved evidence as a whole; "
        "check whether the cited studies included people like this patient before applying it."
    )


def topic_query(query: str) -> str:
    """The question without a leading patient framing such as "For a 34-year-old woman:".

    A cross-encoder scores the same passage lower when the question starts with who the patient
    is, which made the gate withhold more often for some groups. Relevance is judged on the topic;
    the full question still goes to the model. Only a frame made purely of demographic words is
    removed: "For a child:" or "In pregnancy:" stay, because they change which evidence applies.
    """
    text = query or ""
    match = _FRAME.match(text)
    if not match:
        return text
    words = [w.lower() for w in _TOKEN.findall(_AGE.sub(" ", match.group(1)))]
    if words and all(w in _FRAME_WORDS or w in _STOP or len(w) < 3 for w in words):
        rest = text[match.end():].strip()
        return rest or text
    return text


def key_terms(query: str) -> List[str]:
    """Content terms of a question, lower-cased and de-duplicated, in order."""
    terms: List[str] = []
    for token in _TOKEN.findall(_AGE.sub(" ", query or "")):
        low = token.lower()
        if low in _STOP or low in _DEMOGRAPHIC:
            continue
        specific = any(ch.isdigit() for ch in token) or (token.isupper() and len(token) >= 2)
        if len(low) < 4 and not specific:
            continue
        if low not in terms:
            terms.append(low)
    return terms


def term_weight(term: str) -> float:
    """Rare, specific terms count double. They are what a wrong passage cannot supply."""
    return 2.0 if len(term) >= 8 or any(ch.isdigit() for ch in term) or "-" in term else 1.0


_PREFIXES = ("anti", "pro", "non", "hyper", "hypo", "pre", "post", "sub", "inter", "intra", "extra", "auto", "de", "un", "re")
_SUFFIXES = ("ing", "ed", "es", "s", "al", "ic", "ity", "ation")


def _stems(term: str) -> List[str]:
    """Forms of a term to look for: itself, its hyphen parts, and its root without a
    common prefix or suffix. 'proangiogenic' then matches 'antiangiogenic'."""
    parts = [term] + (term.split("-") if "-" in term else [])
    out: List[str] = []
    for part in parts:
        if len(part) < 3:
            continue
        roots = [part]
        for prefix in _PREFIXES:
            if part.startswith(prefix) and len(part) - len(prefix) >= 6:
                roots.append(part[len(prefix):])
        for root in roots:
            out.append(root)
            for suffix in _SUFFIXES:
                if root.endswith(suffix) and len(root) - len(suffix) >= 5:
                    out.append(root[: -len(suffix)])
    return out


def term_matches(term: str, text_lower: str, words: frozenset) -> bool:
    if term in words:
        return True
    for stem in _stems(term):
        if len(stem) >= 5 and stem in text_lower:
            return True
        if len(stem) < 5 and stem in words:
            return True
    return False


def term_coverage(terms: Sequence[str], texts: Iterable[str]) -> float:
    """Weighted share of key terms found in the given passage texts (1.0 when no terms)."""
    if not terms:
        return 1.0
    joined = " ".join(texts).lower()
    words = frozenset(_PASSAGE_WORD.findall(joined))
    total = sum(term_weight(t) for t in terms)
    hit = sum(term_weight(t) for t in terms if term_matches(t, joined, words))
    return hit / total if total else 1.0


def topical_features(terms: Sequence[str], passages: Sequence[Dict[str, Any]], inclusion: float = 0.55, top_k: int = 3) -> Dict[str, float]:
    """Features from passages given as {doc_id, score, text}. Pure, so it can be tuned offline."""
    ranked = sorted(passages, key=lambda p: -(p.get("score") or 0.0))
    strength = float(ranked[0].get("score") or 0.0) if ranked else 0.0
    docs = {p.get("doc_id") for p in ranked if (p.get("score") or 0.0) >= inclusion}
    coverage = term_coverage(terms, [p.get("text") or "" for p in ranked[:top_k]])
    return {"strength": strength, "corroboration": float(len(docs)), "coverage": coverage}


def topical_probability(features: Dict[str, float]) -> float:
    """Evidence strength scaled by how much of the question the passages cover.

    A single supporting document is discounted: there is nothing to cross-check it against.
    """
    p = features["strength"] * (features["coverage"] ** 2)
    if features["corroboration"] < 2:
        p *= 0.9
    return max(0.0, min(1.0, p))


def topical_facet(query: str, threshold: float) -> ClinicalFacet:
    return ClinicalFacet(
        name=TOPICAL_FACET,
        required=True,
        threshold=threshold,
        weight=1.0,
        source_policy="ANY",
        # Judged on the topic, like the rerank: a leading "For a 34-year-old woman:" frame is not a
        # term the evidence must contain ("woman" was required, "man" was too short to count).
        keywords=key_terms(topic_query(query)),
    )


def topical_coverage(facet: ClinicalFacet, passages: Sequence[Any], inclusion: float = 0.55) -> FacetCoverage:
    """Coverage for the topical facet, computed from passages rather than ledger claims.

    The calibrated reranker score already carries the uncertainty, so entropy is reported as 0
    and the decision rests on the probability alone.
    """
    rows = [
        {"doc_id": getattr(p, "doc_id", None), "score": getattr(p, "calibrated_score", None), "text": getattr(p, "text", "")}
        for p in passages
    ]
    feats = topical_features(facet.keywords, rows, inclusion)
    prob = topical_probability(feats)
    ranked = sorted(passages, key=lambda p: -(getattr(p, "calibrated_score", None) or 0.0))
    supporting = [p.chunk_id for p in ranked if (getattr(p, "calibrated_score", None) or 0.0) >= inclusion]
    satisfied = prob >= facet.threshold
    return FacetCoverage(
        facet=facet.name,
        required=facet.required,
        threshold=facet.threshold,
        coverage_probability=prob,
        lower_confidence_bound=prob,
        entropy=0.0,
        status="satisfied" if satisfied else ("uncertain" if supporting else "missing"),
        supporting_chunk_ids=sorted(set(supporting)),
        contradicting_chunk_ids=[],
    )
