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
  terms such as a drug or gene name) found in the supplied passages.

The reranker alone scored fictional-entity questions at 0.64 to 0.72, inside the range
of real answerable ones (0.67 to 0.90). Term coverage is what separates them: a
question about "vexaltimab" cannot be answered by passages that never mention it.
"""

from __future__ import annotations

import gzip
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from app.schemas.enums import SourceType
from app.schemas.facets import ClinicalFacet, FacetCoverage

TOPICAL_FACET = "topical_evidence"

# What a clinician reads instead of an internal facet name.
_FACET_LABELS = {
    "guideline_concordance": "clinical guideline recommendations",
    "safety_contraindications": "safety warnings and contraindications",
    "patient_applicability": "information from the patient's record",
    "evidence_quality": "the strength of the evidence",
    TOPICAL_FACET: "published evidence on this topic",
}


def facet_label(name: str) -> str:
    return _FACET_LABELS.get(name) or (name or "").replace("_", " ")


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
# Holding a drug, or asking whether one drug changes another's effect, is a prescribing decision.
_HOLD = re.compile(r"\b(?:hold(?:ing)?|held)\b", re.I)
_DRUG_EFFECT = re.compile(r"\b(?:increas\w*|decreas\w*|reduc\w*|rais\w*|lower(?:s|ed|ing)?)\b", re.I)
# Decision verbs and dose words. They put a question on the clinical gate, but they are not the topic.
# Subject words such as "pregnancy" stay: dropping them withheld a 0.99 isotretinoin passage.
_DECISION_ONLY = re.compile(
    r"^(?:dos(?:e|es|ing|age|ages)|mg|mcg|units?|regimens?|titrat\w*|prescrib\w*|"
    r"initiat\w*|start(?:ing)?|stop(?:ping)?|discontinu\w*|switch(?:ing)?|"
    r"manag(?:e|ing|ement)|should|recommend\w*|guidelines?|"
    r"treat\w*|therap(?:y|ies|eutic)\w*|patients?|safe|take|"
    r"contraindicat\w*|indicat\w*|prevent\w*|first-line|firstline|"
    r"interact\w*|continu\w*|hold(?:ing)?|held|increas\w*|decreas\w*|reduc\w*|needed)$",
    re.I,
)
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


def _fold(text: str) -> str:
    """Drop accents so Behcet matches Behçet. The letters stay; only the marks go."""
    decomposed = unicodedata.normalize("NFKD", text or "")
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))
_MEDICAL_WORD = re.compile(
    r"(?:itis|osis|emia|aemia|pathy|oma|ectomy|otomy|plasty|algia|uria|penia|megaly|scopy)$",
    re.I,
)
_REDACTED = re.compile(r"\[REDACTED_\w+\]")


def query_intent(query: str, patient_id: Optional[str] = None, constraints: Optional[Dict[str, Any]] = None) -> str:
    """Classify a question as clinical_decision, literature_efficacy or factual.

    literature_efficacy is a question about treatment or patients with no dose, prescribing or
    safety wording. It is judged on topical evidence and answered with a "literature only" caveat
    when no guideline or safety source was retrieved.
    """
    constraints = constraints or {}
    if patient_id or constraints.get("clinical_scope") or constraints.get("guideline_only"):
        return INTENT_CLINICAL
    from app.safety.risk_numbers import without_state_instructions

    text = without_state_instructions(query or "") or (query or "")
    if _CLINICAL.search(text):
        return INTENT_CLINICAL
    if _INTERACT.search(text) or _HOLD.search(text) or _DRUG_EFFECT.search(text):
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
    """Content terms of a question, lower-cased and de-duplicated, in order.

    A de-identification mark such as [REDACTED_NAME] is not a term: no passage contains it, so
    counting it would withhold every question that named the patient.
    """
    from app.safety.risk_numbers import without_state_instructions

    terms: List[str] = []
    asked = without_state_instructions(query or "") or (query or "")
    asked = _fold(asked)
    asked = re.sub(r"\bheart attacks?\b", "heart-attack", asked, flags=re.I)
    asked = re.sub(r"\bmyocardial infarctions?\b", "heart-attack", asked, flags=re.I)
    asked = re.sub(r"\bbeta[\s-]+blockers?\b", "beta-blockers", asked, flags=re.I)
    asked = re.sub(r"\btype\s*(?:2|ii)\s+diabetes(?:\s+mellitus)?\b", "diabetes", asked, flags=re.I)
    asked = re.sub(r"\bt2dm\b", "diabetes", asked, flags=re.I)
    for token in _TOKEN.findall(_AGE.sub(" ", _REDACTED.sub(" ", asked))):
        low = token.lower()
        if low in _STOP or low in _DEMOGRAPHIC:
            continue
        specific = any(ch.isdigit() for ch in token) or (token.isupper() and len(token) >= 2)
        # Short gene symbols such as myc are names. Ordinary three-letter English is not.
        if len(low) < 4 and not specific and not (low.isalpha() and not _ordinary_english(low)):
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


def _latin_forms(term: str) -> List[str]:
    """Singular and plural Latin endings used for the same structure or organism."""
    if len(term) < 8 or not term.isalpha():
        return []
    forms = []
    if term.endswith("ium"):
        forms.extend((term[:-3] + "ia", term[:-3] + "ion"))
    elif term.endswith("ion"):
        forms.extend((term[:-3] + "ia", term[:-3] + "ium"))
    elif term.endswith("ia"):
        forms.extend((term[:-2] + "ium", term[:-2] + "ion"))
    return forms


_CYP_ISOFORM = re.compile(r"^(cyp\d+[a-z])\d+$")


def _cyp_family(term: str) -> str:
    """CYP3A4 is often written CYP3A in a paper that assayed the family."""
    match = _CYP_ISOFORM.fullmatch(term)
    return match.group(1) if match else ""


def _one_letter_apart_in(term: str, words: frozenset) -> bool:
    """True when a long alphabetic term differs by one letter from a word in ``words``."""
    if len(term) < 8 or not term.isalpha() or not words:
        return False
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    for i, ch in enumerate(term):
        for other in alphabet:
            if other != ch and (term[:i] + other + term[i + 1 :]) in words:
                return True
    return False


_ROMAN_TO_ARABIC = {
    "iii": "3",
    "vii": "7",
    "viii": "8",
    "xiii": "13",
}


_CLINICAL_SPELLINGS = (
    ("anaemia", "anemia"), ("oedema", "edema"), ("haemorrhage", "hemorrhage"),
    ("leukaemia", "leukemia"), ("paediatric", "pediatric"), ("oestrogen", "estrogen"),
    ("foetal", "fetal"), ("tumour", "tumor"), ("tumours", "tumors"),
)


def _spelling_forms(term: str) -> List[str]:
    """British and American spellings of the same clinical word."""
    if not term.isalpha():
        return []
    forms = []
    if "ae" in term:
        forms.append(term.replace("ae", "e"))
    if "oe" in term:
        forms.append(term.replace("oe", "e"))
    if term.endswith("our") and len(term) > 4:
        forms.append(term[:-3] + "or")
    if term.endswith("or") and len(term) > 4 and not term.endswith("our"):
        forms.append(term[:-2] + "our")
    if "e" in term and "ae" not in term:
        # Reverse only the common clinical pairs, not every "e".
        for british, american in _CLINICAL_SPELLINGS:
            if term == british:
                forms.append(american)
            elif term == american:
                forms.append(british)
    return forms


def _class_members(term: str) -> frozenset:
    """Member drugs of a class word such as NSAID or statin. Empty when the term is not a class."""
    from app.safety.drug_rules import ALLERGY_CLASSES, ALLERGY_CLASS_WORDS, CLASSES

    aliases = {
        **ALLERGY_CLASS_WORDS,
        "ppi": "ppi",
        "ppis": "ppi",
        "ssri": "ssri",
        "ssris": "ssri",
        "anticoagulant": "anticoagulant",
        "anticoagulants": "anticoagulant",
        "beta-blocker": "beta_blocker",
        "beta-blockers": "beta_blocker",
        "betablocker": "beta_blocker",
        "betablockers": "beta_blocker",
        "antibiotic": "antibiotic",
        "antibiotics": "antibiotic",
    }
    key = aliases.get(term)
    if not key:
        return frozenset()
    if key == "antibiotic":
        return (
            ALLERGY_CLASSES["penicillin"]
            | ALLERGY_CLASSES["cephalosporin"]
            | ALLERGY_CLASSES["sulfonamide_antibiotic"]
            | ALLERGY_CLASSES["macrolide"]
            | ALLERGY_CLASSES["quinolone"]
            | frozenset({"doxycycline", "trimethoprim", "nitrofurantoin", "metronidazole", "vancomycin", "gentamicin"})
        )
    return frozenset(ALLERGY_CLASSES.get(key) or CLASSES.get(key) or ())


def _member_named(member: str, text_lower: str, words: frozenset) -> bool:
    if " " in member or "-" in member:
        return member in (text_lower or "")
    return member in words


def term_matches(term: str, text_lower: str, words: frozenset) -> bool:
    term = _fold(term).lower()
    text_lower = _fold(text_lower).lower()
    words = frozenset(_PASSAGE_WORD.findall(text_lower)) | frozenset(_fold(w).lower() for w in words)
    if term in words:
        return True
    # Short acronyms are stored as whole words. "RNAs" must match "RNA"; the
    # general stemmer keeps a root of at least five letters, so it misses them.
    if term.endswith("s") and len(term) <= 6 and term[:-1] in words:
        return True
    members = _class_members(term)
    if members and any(_member_named(member, text_lower, words) for member in members):
        return True
    if term in {"heart-attack", "heart-attacks"}:
        return any(
            form in (text_lower or "")
            for form in ("heart attack", "myocardial infarction", "stemi", "nstemi")
        )
    if term in {"diabetes", "t2dm"}:
        return any(
            form in (text_lower or "")
            for form in ("diabetes", "t2dm", "type 2 diabetes", "type ii diabetes")
        )
    if term in {"liver", "hepatic"}:
        return any(form in words for form in ("liver", "hepatic"))
    if term in {"kidney", "kidneys", "renal"}:
        return any(form in words for form in ("kidney", "kidneys", "renal"))
    if term in {"hepadnaviral", "hepadnavirus", "hepadnaviruses"}:
        return (
            any(form in words for form in ("hbv", "hepadnavirus", "hepadnaviral", "hepadnaviruses"))
            or "hepatitis b" in (text_lower or "")
        )
    if term in {"5hmc", "5-hmc"}:
        return any(
            form in (text_lower or "")
            for form in ("5hmc", "5-hmc", "5-hydroxymethylcytosine", "hydroxymethylcytosine")
        )
    if term == "scuba":
        return "diving" in words or "scuba" in words
    if term in {"ifng", "ifn-g", "ifn-gamma"}:
        return any(
            form in (text_lower or "")
            for form in ("ifng", "ifn-g", "ifn-gamma", "ifn gamma", "interferon gamma", "interferon-gamma")
        )
    if term in {"monitor", "monitoring", "monitored", "monitors"}:
        return any(
            form in words
            for form in (
                "monitor", "monitoring", "monitored", "monitors",
                "check", "checked", "checking", "checks",
                "measure", "measured", "measuring", "measures",
                "inr",
            )
        )
    arabic = _ROMAN_TO_ARABIC.get(term)
    if arabic and arabic in words:
        return True
    # Passage tokens split on hyphens, so "L-4F" is stored as "l" and "4f". The
    # hyphenated form still has to match the same name in the evidence.
    if "-" in term and term in (text_lower or ""):
        return True
    compact = term.replace("-", "")
    if compact != term and (compact in words or (len(compact) >= 3 and compact in text_lower)):
        return True
    if "-" in term:
        parts = [part for part in term.split("-") if part]
        named = [part for part in parts if not _ordinary_english(part) and part not in _STOP]
        if named and all(term_matches(part, text_lower, words) for part in named):
            return True
    for form in _latin_forms(term) + _spelling_forms(term):
        if form in words or form in text_lower:
            return True
    family = _cyp_family(term)
    if family and (family in words or family in text_lower):
        return True
    if _one_letter_apart_in(term, words):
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
    joined = _fold(" ".join(texts)).lower()
    words = frozenset(_PASSAGE_WORD.findall(joined))
    total = sum(term_weight(t) for t in terms)
    hit = sum(term_weight(t) for t in terms if term_matches(t, joined, words))
    return hit / total if total else 1.0


def topical_features(
    terms: Sequence[str],
    passages: Sequence[Dict[str, Any]],
    inclusion: float = 0.55,
    top_k: Optional[int] = None,
) -> Dict[str, float]:
    """Features from passages given as {doc_id, score, text}. Pure, so it can be tuned offline.

    Coverage uses every supplied passage. A term that appears only in the fourth included
    passage is still part of the evidence the gate accepted.
    """
    ranked = sorted(passages, key=lambda p: -(p.get("score") or 0.0))
    strength = float(ranked[0].get("score") or 0.0) if ranked else 0.0
    docs = {p.get("doc_id") for p in ranked if (p.get("score") or 0.0) >= inclusion}
    covered = ranked if top_k is None else ranked[:top_k]
    coverage = term_coverage(terms, [p.get("text") or "" for p in covered])
    return {"strength": strength, "corroboration": float(len(docs)), "coverage": coverage}


def topical_probability(features: Dict[str, float]) -> float:
    """Evidence strength scaled by how much of the question the passages cover.

    Coverage is raised to 1.5, not 2, so one absent word out of three costs less (strength 0.92:
    0.368 before, 0.50 now). Two cases fix the exponent. A floor such as max(coverage, 0.5) would
    give 0.46 for an off-topic passage with no query term (strength 0.92), which passes the 0.40
    floor. Linear coverage (exponent 1) gives 0.46 for one shared drug name in a two-term question,
    which fails the off-topic clinical tests. Exponent 1.5 gives 0.33 for that case (strength 0.92) and keeps it out.

    A single supporting document is discounted: there is nothing to cross-check it against.
    """
    p = features["strength"] * (features["coverage"] ** 1.5)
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


_ONE_PATIENT = re.compile(r"\b(?:this|my|our|the)\s+patient\b", re.I)
# A literature question may say "this patient". A question about that patient's own
# record, schedule, results or tonight's decision still needs the chart.
_PARTICULAR_PATIENT = re.compile(r"\b(?:this|my|our|the)\s+patient\b|\bpatient's\b", re.I)
_CHART_DEPENDENT = re.compile(
    r"\b(?:chart|allerg\w*|ecg|ekg|x-?rays?|cultures?|procedures?|eligible|due for|"
    r"tonight|tomorrow|this week|this afternoon|usual medication|booked|"
    r"last|latest|current|level|hba1c|potassium|clinic|ward)\b",
    re.I,
)


def asks_for_chart_fact(query: str) -> bool:
    """True when the question asks for this patient's own record or a decision that needs it."""
    text = query or ""
    return bool(_PARTICULAR_PATIENT.search(text) and _CHART_DEPENDENT.search(text))


# Ordinary words of eight letters or more that a clinical question uses without naming its subject:
# question words, and class words such as "antibiotic" whose members a passage may name instead
# ("amoxicillin"). Length alone used to make each one a name the evidence had to contain, so "appropriate"
# could withhold an answer the evidence supported. A word missing from this list only makes the
# check stricter.
_ORDINARY = frozenset(
    """according additional adequate adjustment adjustments administered administration alternative
    alternatives analgesic analgesics antibiotic antibiotics anticoagulant anticoagulants antidepressant
    antidepressants antiemetic antiemetics antifungal antifungals antihypertensive antihypertensives
    antimicrobial antimicrobials antiplatelet antiviral antivirals apparent apparently appropriate
    approximately associated available carefully clinical clinically combination combined commonly
    comparison complications concerned concerning condition conditions consider considered continue
    continued controlled corticosteroid corticosteroids currently decrease decreased determine developed
    diagnosis different directly disorder disorders diuretic diuretics effective effectively effectiveness
    especially estimated evaluation evidence expected experience findings following frequency generally
    guidelines important improve improved improvement include included includes including increase
    increased increases indication indications individual individuals infection infections information
    initial initially interaction interactions laboratory limited long-term management maximum measured
    measurement measures medical medication medications medicine medicines minimum monitor monitored
    monitoring normally obtained opioid opioids options outcomes particular particularly patients possible
    possibly potential potentially preferred presence presented prevent prevention previous previously
    probably problems procedure procedures prognosis progression provided question questions randomised
    randomized reaction reactions received receiving recommend recommendations recommended reduce reduced
    reduction regarding relative relevant reported require required requires response responses schedule
    scheduled severity significant significantly specifically standard statin statins subsequent suggested
    suitable symptoms
    systematic themselves therapeutic therapies therefore throughout tolerated treatment treatments
    usually various whether without worsening
    polyclonal monoclonal""".split()
)


# Vendored copy of the Webster's Second word list (see app/resources/english_words.SOURCE.md).
# Shipping it keeps scope and required-name checks identical on every machine, including the
# python:3.12-slim image, which has no system dictionary. A missing file must fail loudly.
_WORD_LIST_PATH = Path(__file__).resolve().parents[1] / "resources" / "english_words.txt.gz"


@lru_cache(maxsize=1)
def _english_words() -> frozenset:
    with gzip.open(_WORD_LIST_PATH, "rt", encoding="utf-8") as handle:
        return frozenset(line.strip() for line in handle if line.strip())


def _ordinary_english(term: str) -> bool:
    """True when the term is an ordinary English word, including a simple inflection.

    The system word list stores lemmas, so "documented" and "developing" are absent even
    though "document" and "develop" are present. Length alone then treated those inflections
    as names the evidence had to contain.
    """
    if term in _ORDINARY:
        return True
    if not term.isalpha():
        return False
    words = _english_words()
    # macOS ships an American word list, so "tumor" is ordinary and "tumour" is not.
    # A listed clinical spelling is ordinary when its other form is.
    for british, american in _CLINICAL_SPELLINGS:
        other = american if term == british else british if term == american else ""
        if other and (other in _ORDINARY or other in words):
            return True
    if not words:
        return False
    if term in words:
        return True
    stems = []
    if term.endswith("ies") and len(term) > 4:
        stems.append(term[:-3] + "y")
    if term.endswith("es") and len(term) > 3:
        stems.append(term[:-2])
    if term.endswith("s") and len(term) > 3:
        stems.append(term[:-1])
    if term.endswith("ied") and len(term) > 4:
        stems.append(term[:-3] + "y")
    if term.endswith("ed") and len(term) > 4:
        stems.extend((term[:-2], term[:-1], term[:-2] + "e"))
        if len(term) > 5 and term[-3] == term[-4]:
            stems.append(term[:-3])
    if term.endswith("ing") and len(term) > 5:
        stems.extend((term[:-3], term[:-3] + "e"))
        if len(term) > 6 and term[-4] == term[-5]:
            stems.append(term[:-4])
    if term.endswith("ly") and len(term) > 4:
        stems.append(term[:-2])
    if any(stem in words or stem in _ORDINARY for stem in stems):
        return True
    # A one-letter misspelling of a dictionary word is still ordinary English, not a coined name.
    # "brucillosis" is absent from the word list; "brucellosis" is present. Coined probe names
    # such as quorvanil have no dictionary neighbour, so they stay required.
    return _one_letter_apart_in(term, words)


# Another way a passage may write a drug that the word list also knows as an ordinary word.
_DRUG_FORMS = {
    "adrenaline": r"\bepinephrine\b",
    "amphetamine": r"amfetamine",
    "caffeine": r"\bcoffee\b",
    "codeine": r"\bco-?codamol\b",
    # "ASA" is also an anaesthetic grade, and "5-ASA" is mesalazine.
    "aspirin": r"\bacetylsalicylic\b|(?<![\w-])asa\b(?!\s*(?:class|grade|physical|score|status|[1-5]\b|i{1,3}\b|iv\b))",
    "benzylpenicillin": r"\bpenicillin g\b",
    "coumadin": r"\bwarfarin\b",
    "digitalis": r"\bdig(?:oxin|itoxin)\b",
    "ergometrine": r"ergonovine",
    "ergonovine": r"ergometrine",
    "heparin": r"\b(?:lmwh|enoxaparin|dalteparin|tinzaparin|nadroparin)\b",
    "hypericum": r"\bst\.? john",
    "insulin": r"\binsulins?\b|\b(?:glargine|detemir|degludec|lispro)\b",
    "niacin": r"\bnicotinic\b",
    "opium": r"\bopiates?\b",
    "staphylex": r"\bflucloxacillin\b",
    "sulfadiazine": r"\bsulphadiazine\b",
    "tocopherol": r"\bvitamin e\b",
    "tramal": r"\btramadol\b",
}


# Common drugs the safety rules have no entry for, so their lexicon does not list them.
_OTHER_DRUGS = frozenset(
    "adrenaline atropine caffeine chloroquine cocaine digitalis ephedrine ketamine lithium nicotine "
    "opium oxytocin quinidine quinine streptomycin".split()
)


# Also foods, ions and laboratory values: "calcium channel blocker" and "iron deficiency" are not
# questions about a drug the evidence must name.
_MINERALS = frozenset("calcium iron magnesium potassium zinc".split())


@lru_cache(maxsize=1)
def _drug_names() -> frozenset:
    """One-word drug names that evidence must contain. "asa" is also an anaesthetic grade."""
    from app.safety.drug_rules import ALIASES, ALLERGY_CLASSES, CLASSES

    names = set(ALIASES) | _OTHER_DRUGS
    for members in (*CLASSES.values(), *ALLERGY_CLASSES.values()):
        names.update(members)
    return frozenset(name for name in names if " " not in name and name != "asa") - _MINERALS


def _drug_name(term: str) -> str | None:
    """The listed drug a term names, in the singular, or None."""
    for form in (term, term[:-1] if term.endswith("s") else ""):
        if form in _drug_names():
            return form
    return None


# Chart shorthand for age and sex ("72F", "58M", "45yo"): it says who the patient is, not what is asked.
_AGE_SHORTHAND = re.compile(r"(?:1[01]\d|[1-9]?\d)(?:f|m|y|yr|yo|yof|yom)")


def _must_appear(term: str) -> bool:
    """A name the evidence must contain: a drug, gene, trial or coined name, or a year such as 2029.

    A dose or a patient's age ("70", "10mg") need not appear, and neither does an ordinary word.
    A listed drug name is required even when the word list also has it, as with aspirin.
    """
    if term.isdigit():
        return len(term) == 4
    if term in _ROMAN_TO_ARABIC or _AGE_SHORTHAND.fullmatch(term):
        return False
    if _drug_name(term):
        return True
    if _ordinary_english(term):
        return False
    if any(ch.isdigit() for ch in term):
        return True
    if "-" in term:
        # "long-term" is ordinary; "blenzatrol-7" and "mervantine-xr" are names.
        return not all(
            _ordinary_english(part) or part in _STOP or len(part) < 4 for part in term.split("-")
        )
    from app.medswin.ledger import intervention_tokens

    if intervention_tokens(term):
        return True
    # Disease words such as cardiomyopathy are often absent from the host dictionary.
    if _MEDICAL_WORD.search(term):
        return False
    if 3 <= len(term) <= 7 and term.isalpha() and not _ordinary_english(term):
        return True
    return len(term) >= 8


def clinical_evidence_is_relevant(
    query: str, passages: Sequence[Any], threshold: float, inclusion: float = 0.55
) -> bool:
    """Whether evidence that misses a guideline or safety source is still about a clinical question.

    Same strength x term-coverage test as a factual question, with two stricter conditions. Every
    specific term must appear, because a real clinical frame around an invented drug otherwise covers
    most of the question. A question about one particular patient needs that patient's record.
    """
    if asks_for_chart_fact(query) and not any(p.source_type == SourceType.EMR for p in passages):
        return False
    facet = topical_facet(query, threshold)
    # "dose", "recommended" and "treatment" ask for a decision. They do not say what it is about.
    facet.keywords = [t for t in facet.keywords if not _DECISION_ONLY.fullmatch(t)]
    if not facet.keywords:
        return False
    text = _fold(" ".join(p.text or "" for p in passages)).lower()
    words = frozenset(_PASSAGE_WORD.findall(text))
    if any(_must_appear(t) and not _name_present(t, query, text, words) for t in facet.keywords):
        return False
    return topical_coverage(facet, passages, inclusion).status == "satisfied"


_PAREN_ALIAS = re.compile(
    r"([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)\s*\(\s*([A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)\s*\)"
)


def _alias_groups(query: str) -> Dict[str, frozenset]:
    """A name written with its other form in parentheses is one name, not two."""
    groups: Dict[str, set] = {}
    for left, right in _PAREN_ALIAS.findall(query or ""):
        pair = {left.lower(), right.lower()}
        for term in pair:
            groups.setdefault(term, set()).update(pair)
    return {term: frozenset(forms) for term, forms in groups.items()}


def _name_present(term: str, query: str, text: str, words: frozenset) -> bool:
    forms = _alias_groups(query).get(term, frozenset({term}))
    if any(term_matches(form, text, words) for form in forms):
        return True
    drug = _drug_name(term)
    if not drug:
        return False
    if drug != term and term_matches(drug, text, words):
        return True
    pattern = _DRUG_FORMS.get(drug)
    return bool(pattern and re.search(pattern, text))


# Ordinary English that still marks a biomedical or clinical question. A CDSS
# question made only of everyday words such as "capital" and "Australia" is out
# of scope; "incontinence" and "cardiac" are not.
_BIOMEDICAL = frozenset(
    word.lower()
    for word in """abdomen abdominal abortion abscess ache acne adenoma adenovirus adhesion
    adjuvant admission adrenaline albumin allergy alopecia alveoli alzheimer
    amino amputation amyloid anaemia anal analgesia anatomy androgen anemia
    anesthesia aneurysm angina angiography angioplasty anorexia antibiotic
    antibody antigen antimicrobial anus anxiety aorta apnea apoptosis arrhythmia
    arterial artery arthritis ascites aspirin asthma astrocyte ataxia atrium
    atrophy autism autoimmune autopsy axon bacillus bacteria basal benign
    bile biliary biopsy bladder bleed bleeding blood bone bowel bradycardia
    brain breast bronchial bronchitis bronchus bruise calcium cancer capillary
    carbohydrate carcinoma cardiac cardiomyopathy cardiovascular cartilage
    cataract catheter cell cellular cerebellum cerebral cervix chemotherapy
    chest cholesterol chromosome chronic cirrhosis clinical clot coagulation
    cocaine cochlea cognition colitis collagen colon colonoscopy colorectal
    coma concussion congenital conjunctiva constipation contrast coronary
    cortex cortisol cough cranial creatinine cyst cystic cytokine cytology
    cytoplasm defibrillation dehydration delirium dementia dengue dental
    depression dermatitis diabetes diagnosis dialysis diaphragm diarrhoea
    diarrhea diastolic diet digestion disease dislocation diuretic dizziness
    dna dopamine dose drug duodenal duodenum dyspnoea dyspnea ear eczema edema
    oedema eeg effusion electrolyte embolism embryo embryonic encephalitis
    endocrine endoscopy enema enzyme eosinophil epidemic epidermis epidural
    epilepsy epinephrine epithelium erythrocyte esophagus estrogen
    exacerbation excision exercise exon expectoration eye faecal fallopian
    falls fascia fatigue fatty femur fertility fetal fetus fever fibre
    fibrillation fibrosis fistula fluid folate fracture fungus gallbladder
    ganglion gastric gastritis gastrointestinal gene genetic genome genomic
    gestation gland glaucoma glioma glomerular glucose glycerol gout graft
    gram granuloma groin gut gynaecology haematology haematoma haemoglobin
    haemorrhage haemostasis hair hallucination headache hearing heart
    Helicobacter hematoma hematuria hemodialysis haemoglobin hemorrhage
    heparin hepatic hepatitis hernia herpes histology hiv hives homeostasis
    hormone hospice hospital hpv humerus hydrocephalus hygiene hypertension
    hypertrophy hypnosis hypoxia hysterectomy ibuprofen icu ileum ileus
    immune immunity immunoassay immunization immunodeficiency immunoglobulin
    immunology immunosuppression implant incontinence infarct infection
    infertility inflammation influenza infusion inhalation inhibitor injection
    injury innervation inpatient insulin insulinoma interferon interleukin
    intestine intoxication intracranial intraocular iodine ion iris iron
    ischaemia ischemia islet jaundice jaw jejunum joint jugular kidney
    kinase knee labour labyrinth lactate lactation laparoscopic larynx
    laser laxative lesion leukaemia leukemia leukocyte levodopa ligament
    limb lipase lipid liver lobe lumbar lumen lung lupus lymph lymphoma
    macrophage magnesium malaria malignant malnutrition mammogram mandible
    marrow mastectomy maternal measles mediastinum medical medication
    medicine medulla melanoma membrane meningitis menopause menstrual
    metabolism metastasis metformin microbiota microbe microRNA migraine
    mitochondria mitral molecule monoclonal monocyte morbidity mortality
    motor mri mucosa mucus multiple myeloma myocardial myocardium myopathy
    nausea necrosis needle neonatal neonate neoplasm nephritis nephron
    nerve neural neurone neuron neuropathy neutrophil nicotine nitrogen
    nodule norepinephrine nose nsaid nuclear nucleus nurse nursing
    nutrition obesity obstetrics oedema oesophagus oncology oocyte
    ophthalmology opioid optic oral orbit organ organism orthopaedic
    osteoarthritis osteomyelitis osteoporosis otitis ovary overdose
    ovulation oxaliplatin oxidation oxygen oxytocin pacemaker paediatrics
    pain palate palliative pancreas pancreatitis papilloedema paralysis
    parasite parathyroid paresis Parkinson's parkinson pathogen pathology
    patient pediatric pelvis penicillin peptic peptide percussion
    perforation pericardium perinatal perineum periodontal periosteum
    peripheral peritoneum pH phagocyte pharmacist pharmacology pharynx
    phenotype phenytoin phobia phosphate physician physiology pigment
    pituitary placenta plasma platelet pleura pneumonia pneumothorax
    poison poisoning pollen polyp pons potassium pregnancy premature
    prenatal prevalence prognosis prolactin promoter prostate prosthesis
    protease protein proteinuria protocol proton psychiatry psychology
    psychosis puberty pulmonary pulse pupil pus pyrexia qt radiation
    radiotherapy radius rash receptor rectum reflex reflux regeneration
    rehabilitation relapse remission renal respiration respiratory
    retina rhesus rheumatoid rhinitis ribosome rickets rna rodent
    salicylate saliva salmonella sarcoma scabies scan schizophrenia
    sciatica sclera sclerosis screening seizure semen sepsis septum
    serotonin serum shock shoulder shunt sickle sinus skeleton skin
    skull sleep smoking snoring sodium spasm specimen sperm spinal
    spine spleen splice splicing sputum statin stem stent steroid
    stethoscope stomach stool strain streptococcus stress stroke
    stupor subcutaneous suture swallow sweat synapse syndrome synovial
    syphilis syringe systemic systole systolic tachycardia tamoxifen
    tear tendon testis testosterone tetanus thalamus therapy thorax
    thrombin thrombocytopenia thrombosis thrombus thyroid tibia tissue
    tobacco tongue tonsil tooth tourniquet toxicity toxin trachea
    traction transcription transfusion transplant trauma tremor triage
    tricuspid triglyceride trisomy troponin tuberculosis tumour tumor
    ulcer ultrasound umbilical urea ureter urethra uric urine urology
    urticaria uterus vaccine vagina vagus valve varicella vascular
    vasculitis vasectomy vein vena venous ventilation ventricle
    vertebra vertigo vesicle vessel vestibular villus viral virology
    virus vitamin vitreous vocal vomit vomiting warfarin wart wheeze
    white withdrawal womb wound wrist yeast zinc zygote
    adenoma enhancer enhancers promoter promoters microbiota saponin
    saponins protamine protamines arrhythmia arrhythmias apnea
    astronaut astronauts athlete athletes incontinence synonymous
    trichotillomania inositol chocolate jelly microbiota irradiation
    radiotherapy myocardial infarction metabolic cardiovascular
    carcinoma oncology chemotherapy immunotherapy biomarker biomarkers
    cytokine cytokines chemokine chemokines angiogenesis apoptotic
    methylation acetylation phosphorylation transcription translation
    ribosomal histone histones chromatin nucleotide nucleotides
    polymorphism polymorphisms allele alleles genotype phenotype
    sequencing microarray western blot elisa pcr assay assays
    cohort randomized randomised placebo prognosis prevalence
    incidence mortality morbidity comorbidity comorbidities
    contraindication contraindications prophylaxis prognosis
    """.split()
)


# Country and capital names. A word the dictionary lacks may be a coined drug or gene name, but not one of these.
_PLACES = frozenset(
    """
    afghanistan albania algeria andorra angola argentina armenia australia austria azerbaijan bahamas bahrain
    bangladesh barbados belarus belgium belize benin bhutan bolivia bosnia botswana brazil brunei bulgaria
    burkina burundi cambodia cameroon canada chile china colombia comoros congo croatia cuba cyprus czechia
    denmark djibouti dominica ecuador egypt eritrea estonia eswatini ethiopia fiji finland france gabon gambia
    germany ghana greece grenada guatemala guyana haiti honduras hungary iceland india indonesia iran iraq
    ireland israel italy jamaica japan kazakhstan kenya kiribati kosovo kuwait kyrgyzstan laos latvia lebanon
    lesotho liberia libya liechtenstein lithuania luxembourg madagascar malawi malaysia maldives malta mauritania
    mauritius mexico micronesia moldova monaco mongolia montenegro morocco mozambique myanmar namibia nauru nepal
    netherlands zealand nicaragua nigeria norway oman pakistan palau palestine panama papua paraguay peru
    philippines poland portugal qatar romania russia rwanda samoa senegal serbia seychelles singapore slovakia
    slovenia somalia spain sudan suriname sweden switzerland syria taiwan tajikistan tanzania thailand togo tonga
    trinidad tunisia turkmenistan tuvalu uganda ukraine uruguay uzbekistan vanuatu venezuela vietnam yemen
    zambia zimbabwe england scotland wales britain america korea africa europe asia emirates
    canberra sydney melbourne brisbane perth adelaide wellington auckland london paris berlin madrid rome lisbon
    dublin ottawa washington tokyo beijing delhi seoul bangkok jakarta manila hanoi cairo nairobi pretoria
    moscow kyiv warsaw vienna brussels amsterdam stockholm oslo copenhagen helsinki athens ankara tehran baghdad
    riyadh dubai lima santiago bogota caracas havana brasilia buenos aires
    """.split()
)


def question_in_scope(query: str) -> bool:
    """Whether a question belongs in a clinical decision-support system.

    Dose, treatment and patient questions stay in scope. A factual question stays
    in scope when it names a drug, gene, coined entity, disease word, or an
    ordinary biomedical term. Geography, sport, recipes and similar questions
    do not.
    """
    if query_intent(query) != INTENT_FACTUAL:
        return True
    from app.safety.drug_rules import find_drugs

    if find_drugs(query or ""):
        return True
    terms = key_terms(query)
    # A year or a place name is not a medical name, though the dictionary may lack the place.
    names = [term for term in terms if term not in _PLACES and not term.isdigit()]
    if any(_must_appear(term) for term in names) or any(_MEDICAL_WORD.search(term) for term in terms):
        return True
    if any(term.isalpha() and not _ordinary_english(term) for term in names):
        return True
    return any(term in _BIOMEDICAL or any(part in _BIOMEDICAL for part in term.split("-")) for term in terms)


def names_missing_from(query: str, passages: Sequence[Any]) -> List[str]:
    """The names in a clinical question that no usable passage contains.

    Facet coverage is scored on generic words such as "recommended" and "trial", so evidence about
    other drugs can cover every facet. A question naming "apixaban in 2029" is not answered by it.
    """
    terms = [t for t in topical_facet(query, 0.0).keywords if not _DECISION_ONLY.fullmatch(t)]
    text = _fold(" ".join(p.text or "" for p in passages)).lower()
    words = frozenset(_PASSAGE_WORD.findall(text))
    required = [t for t in terms if _must_appear(t)]
    missing = [t for t in required if not _name_present(t, query, text, words)]
    # A viral-class adjective is the claim under test ("adenoviral"), not the entity.
    # When a capitalised product or gene in the question is already in the evidence,
    # the opposite class in the passage can still answer the question.
    named_entities = {
        token.lower()
        for token in _TOKEN.findall(query or "")
        if token[:1].isupper() and token.lower() in required
    }
    if named_entities and not (named_entities & set(missing)):
        missing = [t for t in missing if not t.endswith("viral")]
    return missing
