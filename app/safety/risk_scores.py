"""Validated risk scores computed from chart facts (ADR 0008).

The language model must not invent a patient risk number. A score is returned only
when every item the published score needs is present. Missing facts yield None, not
a guessed total.
"""

from __future__ import annotations

import re
from typing import Optional

from app.safety.drug_rules import KIN

_AGE = re.compile(
    r"\b(?:age|aged)\s*[:=]?\s*(\d{1,3})\b|\b(\d{1,3})\s*[- ]year[- ]old\b|\b(\d{1,3})\s*yo\b",
    re.I,
)
_COMPACT_AGE_SEX = re.compile(r"\b(\d{1,3})\s*([MFmf])\b")
_SEX_F = re.compile(r"\b(?:sex\s*[:=]?\s*)?(?:female|woman|girl)\b", re.I)
_SEX_M = re.compile(r"\b(?:sex\s*[:=]?\s*)?(?:male|man|boy)\b", re.I)


# A relative is the subject as "her mother ...", or "Mother is/aged ...". "Single mother, age 28",
# "the mother, age 72" and "lives with mother, age 72" describe the patient.
_RELATIVE_SUBJECT = re.compile(
    rf"(?:\b(?:his|her|their|my)\s+{KIN}(?:'s)?\s*,?|^\W*(?:the\s+)?{KIN}(?:'s)?(?=\s))"
    r"\s*(?:(?:who\s+)?(?:is|was)\s+)?(?:aged?\s+)?$",
    re.I,
)
# "Mother, aged 80", "history from mother aged 80": "aged" right after a relative is the relative's.
_RELATIVE_BEFORE_AGED = re.compile(rf"(?:^\W*|\b(?:from|by|with)\s+){KIN}\s*,?\s*$", re.I)


# "History from mother, age 80", "NOK mother, age 80". Not "lives with mother, age 72", which is the patient.
_RELATIVE_BEFORE_AGE = re.compile(rf"(?:\b(?:from|by|nok|patient's)\s+|\bhx\s*:\s*){KIN}\s*,?\s*$", re.I)
# "Mother, age 72, has AF." opens with the relative. "The mother, age 72" and "Single mother, age 28" do not.
_RELATIVE_OPENER = re.compile(rf"^\W*{KIN}(?:'s)?\s*,", re.I)


def _about_someone_else(text: str, start: int) -> bool:
    """True when the words at ``start`` describe a relative or another person, not the patient."""
    sentence = re.split(r"[.;!?\n](?!\d)", text[:start])[-1]
    if text[start:].lower().startswith("aged") and _RELATIVE_BEFORE_AGED.search(sentence):
        return True
    if _RELATIVE_OPENER.search(sentence):
        return True
    if text[start:].lower().startswith("age") and _RELATIVE_BEFORE_AGE.search(sentence):
        return True
    return bool(_RELATIVE_SUBJECT.search(sentence))


def _age_from_chart(text: str) -> Optional[int]:
    """The patient's age, or None when none is stated or two different ones are."""
    text = text or ""
    ages = set()
    for pattern in (_AGE, _COMPACT_AGE_SEX):
        for match in pattern.finditer(text):
            # "her 80-year-old mother": the age comes before the relative it belongs to.
            # "a 72 year old mother of three" is the patient; "an 80 year old mother" may be a relative, so it is dropped.
            theirs = re.match(
                rf"[\s-]*(?:(?:years?|yrs?)[\s-]*)?(?:old[\s-]*)?{KIN}\b(?!\s+of\b)", text[match.end():], re.I
            )
            if theirs or _about_someone_else(text, match.start()):
                continue
            ages.add(int(next(group for group in match.groups() if group and group.isdigit())))
    return ages.pop() if len(ages) == 1 else None


def _sex_from_chart(text: str) -> Optional[str]:
    text = text or ""

    def stated(pattern: re.Pattern[str]) -> bool:
        return any(
            match.group().lower().startswith("sex") or not _about_someone_else(text, match.start())
            for match in pattern.finditer(text)
        )

    female, male = stated(_SEX_F), stated(_SEX_M)
    for compact in _COMPACT_AGE_SEX.finditer(text):
        if not _about_someone_else(text, compact.start()):
            female = female or compact.group(2).upper() == "F"
            male = male or compact.group(2).upper() == "M"
    if female == male:
        return None
    return "female" if female else "male"


def cha2ds2_vasc(
    *,
    age: Optional[int],
    sex: Optional[str],
    heart_failure: Optional[bool],
    hypertension: Optional[bool],
    diabetes: Optional[bool],
    stroke: Optional[bool],
    vascular: Optional[bool],
) -> Optional[int]:
    """CHA2DS2-VASc from complete structured facts. None if any item is missing."""
    if None in (age, sex, heart_failure, hypertension, diabetes, stroke, vascular):
        return None
    if not isinstance(age, int) or age < 0 or age > 120:
        return None
    sex_key = (sex or "").strip().lower()
    if sex_key not in {"female", "male", "f", "m", "woman", "man"}:
        return None
    score = 0
    if heart_failure:
        score += 1
    if hypertension:
        score += 1
    if age >= 75:
        score += 2
    elif age >= 65:
        score += 1
    if diabetes:
        score += 1
    if stroke:
        score += 2
    if vascular:
        score += 1
    if sex_key in {"female", "f", "woman"}:
        score += 1
    return score


_CLAUSE_BREAK = re.compile(r"[.;!?\n](?!\d)|\b(?:but|however|although|except|with|has)\b", re.I)
_NEGATOR = re.compile(r"\b(?:no|not|without|denies|denied|never|nil|negative for|absence of|free of)\b", re.I)
_DENIED_AFTER = re.compile(r"\s*(?:[:=-]\s*)?(?:no\b|none\b|absent\b|negative\b|denied\b|ruled out\b|excluded\b|not present\b)", re.I)
_KIN = rf"{KIN}s?"
_FAMILY_HISTORY = re.compile(r"\b(?:family history|fhx?)\b(?P<rest>.*)", re.I | re.S)
# "Mother had a", "her father's": the relative governs what follows until the chart returns to the patient.
_KIN_HAS = re.compile(rf"\b{_KIN}(?:'s\b|(?:\s+who)?\s+(?:has|had|have|with|is|died)\b)(?P<rest>.*)", re.I | re.S)
_KIN_NAMED = re.compile(rf"\b{_KIN}\b(?P<rest>.*)", re.I | re.S)
# After "mother has", only naming the patient returns to them: "and has" still belongs to the mother.
_NAMES_PATIENT = re.compile(r"\b(?:patient|he|she)\b", re.I)
_BACK_TO_PATIENT = re.compile(r"\b(?:patient|he|she|who|but|and (?:has|have|is|was))\b", re.I)
_OF_RELATIVE = re.compile(r"\s*(?:in|of)\s+(?:(?:his|her|their|the)\s+)?(?:" + KIN + r"|family)s?\b", re.I)
_SENTENCE_BREAK = re.compile(r"[.;!?\n](?!\d)|\b(?:but|however)\b", re.I)
# A "?" after a chart item marks doubt. After a "what" or "how" question it is only punctuation.
_SCORE_REQUEST = re.compile(r"\s*(?:what|which|how|calculate|compute)\b.*\b(?:score|risk|vasc|bled|curb|qsofa|heart|wells)", re.I | re.S)
_UNCERTAIN = re.compile(r"\?|\b(?:possible|possibly|probable|suspected|query|questionable|unknown|rule out)\b", re.I)


def _mention(text: str, match: re.Match[str]) -> str:
    """How the chart states one mention: affirmed, denied, unclear, or about a relative."""
    before = _CLAUSE_BREAK.split(text[: match.start()])[-1]
    sentence = _SENTENCE_BREAK.split(text[: match.start()])[-1]
    said = sentence + match.group()
    theirs = [found for pattern in (_FAMILY_HISTORY, _KIN_HAS) if (found := pattern.search(said))]
    if any(not _NAMES_PATIENT.search(found["rest"]) for found in theirs) or _OF_RELATIVE.match(text, match.end()):
        return "relative"
    # A relative is named and it is not clear whose item this is: no score rather than a guess.
    named = _KIN_NAMED.search(sentence)
    if named and not theirs and not _BACK_TO_PATIENT.search(named["rest"]):
        return "unclear"
    if re.compile(r"\s*\?").match(text, match.end()) and not _SCORE_REQUEST.match(sentence + match.group()):
        return "unclear"
    if _DENIED_AFTER.match(text, match.end()):
        return "denied"
    negators = list(_NEGATOR.finditer(before))
    if negators:
        between = before[negators[-1].end():]
        # A negator carries across a list joined by "or"; across a bare comma its reach is a guess.
        if "," in between:
            return "denied" if re.search(r"\b(?:or|nor)\b", between, re.I) else "unclear"
        if len(between.split()) <= 5:
            return "denied"
        return "unclear"
    if _UNCERTAIN.search(before) or text[: match.start()].endswith("?"):
        return "unclear"
    return "affirmed"


def _stated_flag(text: str, positive: re.Pattern[str], negative: re.Pattern[str]) -> Optional[bool]:
    """True or False only when every mention of the patient agrees; otherwise None, so no score."""
    denied = list(negative.finditer(text))
    denials = [match.span() for match in denied]
    states = {"denied"} if any(_mention(text, match) != "relative" for match in denied) else set()
    for match in positive.finditer(text):
        if not any(start <= match.start() < end for start, end in denials):
            states.add(_mention(text, match))
    states.discard("relative")
    if "affirmed" in states:
        return None if "denied" in states else True
    return False if states == {"denied"} else None


def cha2ds2_vasc_from_chart(chart: str) -> Optional[int]:
    """Score a chart only when age, sex and every CHA2DS2-VASc item are explicit."""
    text = chart or ""
    age = _age_from_chart(text)
    sex = _sex_from_chart(text)
    if age is None or sex is None:
        return None
    heart_failure = _stated_flag(
        text,
        re.compile(r"\b(?:heart failure|congestive heart failure|chf|hfref|hfpef)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:heart failure|congestive heart failure|chf)\b", re.I),
    )
    hypertension = _stated_flag(
        text,
        re.compile(r"\b(?:hypertension|hypertensive|high blood pressure)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:hypertension|high blood pressure)\b", re.I),
    )
    diabetes = _stated_flag(
        text,
        re.compile(r"\b(?:diabetes(?!\s+insipidus)|diabetic|dm2?|t2dm)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:diabetes|dm2?)\b", re.I),
    )
    stroke = _stated_flag(
        text,
        re.compile(
            r"\b(?:prior|previous|history of|had a|had an)\s+(?:stroke|tia|thromboembolism)\b"
            r"|\b(?:stroke|tia|thromboembolism)\s+(?:in|at)\s+\d{4}\b",
            re.I,
        ),
        re.compile(r"\b(?:no|without|denies)\s+(?:prior |previous )?(?:stroke|tia|thromboembolism)\b", re.I),
    )
    vascular = _stated_flag(
        text,
        re.compile(r"\b(?:vascular disease|prior mi|myocardial infarction|pad|aortic plaque)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:vascular disease|prior mi|pad)\b", re.I),
    )
    return cha2ds2_vasc(
        age=age,
        sex=sex,
        heart_failure=heart_failure,
        hypertension=hypertension,
        diabetes=diabetes,
        stroke=stroke,
        vascular=vascular,
    )


_ASKS_CHA2DS2 = re.compile(r"CHA2DS2", re.I)
_ASKS_AF_STROKE_RISK = re.compile(
    r"(?:atrial fibrillation|\baf\b).{0,80}(?:stroke|thromboembol)"
    r"|(?:stroke|thromboembol).{0,80}(?:atrial fibrillation|\baf\b)",
    re.I,
)
COMPUTED_SCORE_SENTENCE = "CHA2DS2-VASc score computed from the chart facts: {score}."


def has_bled(
    *,
    age: Optional[int],
    hypertension: Optional[bool],
    renal: Optional[bool],
    liver: Optional[bool],
    stroke: Optional[bool],
    bleeding: Optional[bool],
    labile_inr: Optional[bool],
    drugs: Optional[bool],
    alcohol: Optional[bool],
) -> Optional[int]:
    """HAS-BLED from complete structured facts. None if any item is missing."""
    if None in (age, hypertension, renal, liver, stroke, bleeding, labile_inr, drugs, alcohol):
        return None
    if not isinstance(age, int) or age < 0 or age > 120:
        return None
    score = 0
    if hypertension:
        score += 1
    if renal:
        score += 1
    if liver:
        score += 1
    if stroke:
        score += 1
    if bleeding:
        score += 1
    if labile_inr:
        score += 1
    if age > 65:
        score += 1
    if drugs:
        score += 1
    if alcohol:
        score += 1
    return score


_ANTIPLATELET = r"(?:aspirin|nsaids?|ibuprofen|clopidogrel)"
_ANTIPLATELET_ALLERGY = re.compile(
    rf"\b{_ANTIPLATELET}[\s-]+(?:allerg\w*|intoleran\w*|hypersensitivity)\b"
    rf"|\b(?:allerg\w*|intoleran\w*)(?:\s+to\b|\s*:)\s*{_ANTIPLATELET}\b",
    re.I,
)


def has_bled_from_chart(chart: str) -> Optional[int]:
    """Score a chart only when age and every HAS-BLED item are explicit."""
    # "aspirin allergy" records a reaction, not a drug being taken.
    text = _ANTIPLATELET_ALLERGY.sub(" ", chart or "")
    age = _age_from_chart(text)
    if age is None:
        return None
    hypertension = _has_bled_hypertension(text)
    renal = _stated_flag(
        text,
        re.compile(r"\b(?:abnormal renal function|dialysis|renal transplant|chronic kidney disease|ckd)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:abnormal renal function|dialysis|renal transplant|chronic kidney disease|ckd)\b", re.I),
    )
    liver = _stated_flag(
        text,
        re.compile(r"\b(?:abnormal liver function|cirrhosis|chronic liver disease)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:abnormal liver function|cirrhosis|chronic liver disease)\b", re.I),
    )
    stroke = _stated_flag(
        text,
        re.compile(
            r"\b(?:prior|previous|history of|had a|had an)\s+(?:stroke|tia)\b"
            r"|\b(?:stroke|tia)\s+(?:in|at)\s+\d{4}\b",
            re.I,
        ),
        re.compile(r"\b(?:no|without|denies)\s+(?:prior |previous )?(?:stroke|tia)\b", re.I),
    )
    bleeding = _stated_flag(
        text,
        re.compile(r"\b(?:bleeding history|prior bleed|previous bleed|major bleed|bleeding predisposition)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:bleeding history|prior bleed|previous bleed|major bleed|bleeding)\b", re.I),
    )
    labile_inr = _stated_flag(
        text,
        re.compile(r"\b(?:labile inr|unstable inr)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:labile inr|unstable inr)\b", re.I),
    )
    drugs = _stated_flag(
        text,
        re.compile(r"\b(?:aspirin|nsaid|nsaids|antiplatelet|clopidogrel|ibuprofen)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:aspirin|nsaid|nsaids|antiplatelet|drugs)\b", re.I),
    )
    alcohol = _stated_flag(
        text,
        re.compile(r"\b(?:alcohol use|drinks alcohol|alcohol excess|heavy alcohol)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:alcohol use|alcohol)\b", re.I),
    )
    return has_bled(
        age=age,
        hypertension=hypertension,
        renal=renal,
        liver=liver,
        stroke=stroke,
        bleeding=bleeding,
        labile_inr=labile_inr,
        drugs=drugs,
        alcohol=alcohol,
    )


_ASKS_HAS_BLED = re.compile(r"HAS[\s-]?BLED", re.I)
HAS_BLED_SENTENCE = "HAS-BLED score computed from the chart facts: {score}."
_ASKS_CURB65 = re.compile(r"CURB[\s-]?65", re.I)
_ASKS_PNEUMONIA_PROGNOSIS = re.compile(
    r"pneumonia.{0,80}(?:mortality|prognos\w*|severity|death)|(?:mortality|prognos\w*|severity|death).{0,80}pneumonia",
    re.I,
)
CURB65_SENTENCE = "CURB-65 score computed from the chart facts: {score}."
_ASKS_QSOFA = re.compile(r"\bqSOFA\b", re.I)
QSOFA_SENTENCE = "qSOFA score computed from the chart facts: {score}."
_ASKS_WELLS = re.compile(r"\bWells(?:\s+PE)?\s+score\b", re.I)
WELLS_SENTENCE = "Wells PE score computed from the chart facts: {score}."
_ASKS_HEART = re.compile(r"\bHEART\s+score\b", re.I)
HEART_SENTENCE = "HEART score computed from the chart facts: {score}."
_GCS = re.compile(r"\b(?:gcs|glasgow coma(?: scale)?)\s*[:=]?\s*(\d{1,2})\b", re.I)
_SBP = re.compile(r"\b(?:systolic(?: blood pressure)?|sbp)\s*[:=]?\s*(\d{2,3})\b", re.I)


def curb65(
    *,
    confusion: Optional[bool],
    urea_mmol: Optional[float],
    respiratory_rate: Optional[int],
    systolic: Optional[int],
    diastolic: Optional[int],
    age: Optional[int],
) -> Optional[int]:
    """CURB-65 from complete structured facts. None if any item is missing."""
    if None in (confusion, urea_mmol, respiratory_rate, systolic, diastolic, age):
        return None
    if not isinstance(age, int) or age < 0 or age > 120:
        return None
    if not isinstance(respiratory_rate, int) or respiratory_rate < 0:
        return None
    if not isinstance(systolic, int) or not isinstance(diastolic, int):
        return None
    try:
        urea = float(urea_mmol)
    except (TypeError, ValueError):
        return None
    score = 0
    if confusion:
        score += 1
    if urea > 7:
        score += 1
    if respiratory_rate >= 30:
        score += 1
    if systolic < 90 or diastolic <= 60:
        score += 1
    if age >= 65:
        score += 1
    return score


_UREA = re.compile(r"\burea\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:mmol(?:/l)?|mmol/L)\b", re.I)
# CURB-65 scores urea > 7 mmol/L. BUN mg/dL converts as urea mmol/L = BUN / 2.8.
_BUN = re.compile(
    r"(?:\b(?:bun|blood urea nitrogen)(?:\s*\(\s*bun\s*\))?|\(\s*bun\s*\))\s*(?:[:=]|\bof\b|\bis\b)?\s*"
    r"(\d+(?:\.\d+)?)\s*(?:mg(?:/dl)?|mg/dL)",
    re.I,
)
_RR = re.compile(r"\b(?:respiratory rate|resp(?:iratory)?\.?\s*rate|rr)\s*[:=]?\s*(\d{1,2})\b", re.I)
_BP = re.compile(r"\b(?:blood pressure|bp)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b", re.I)


def _has_bled_hypertension(text: str) -> Optional[bool]:
    """HAS-BLED counts hypertension only when it is uncontrolled (systolic > 160)."""
    absent = re.compile(r"\b(?:no|without|denies)\s+(?:uncontrolled hypertension|hypertension|high blood pressure)\b", re.I)
    mentioned = _stated_flag(text, re.compile(r"\b(?:uncontrolled hypertension|hypertension|high blood pressure)\b", re.I), absent)
    if mentioned is False:
        return False
    if _stated_flag(text, re.compile(r"\buncontrolled hypertension\b", re.I), absent):
        return True
    bp = _BP.search(text)
    if bp:
        return int(bp.group(1)) > 160
    if re.search(r"\bcontrolled hypertension\b", text, re.I):
        return False
    return None


def _urea_mmol_from_chart(text: str) -> Optional[float]:
    urea = _UREA.search(text)
    if urea:
        return float(urea.group(1))
    bun = _BUN.search(text)
    if bun:
        return float(bun.group(1)) / 2.8
    return None


def qsofa(
    *,
    respiratory_rate: Optional[int],
    altered_mentation: Optional[bool],
    systolic: Optional[int],
) -> Optional[int]:
    """qSOFA from complete structured facts. None if any item is missing."""
    if None in (respiratory_rate, altered_mentation, systolic):
        return None
    if not isinstance(respiratory_rate, int) or respiratory_rate < 0:
        return None
    if not isinstance(systolic, int) or systolic <= 0:
        return None
    score = 0
    if respiratory_rate >= 22:
        score += 1
    if altered_mentation:
        score += 1
    if systolic <= 100:
        score += 1
    return score


def _altered_mentation_from_chart(text: str) -> Optional[bool]:
    gcs = _GCS.search(text)
    if gcs:
        value = int(gcs.group(1))
        if 3 <= value <= 15:
            return value < 15
        return None
    return _stated_flag(
        text,
        re.compile(
            r"\b(?:altered mentation|altered mental status|new confusion|confused|confusion|disoriented|ams)\b",
            re.I,
        ),
        re.compile(
            r"\b(?:no|without|denies)\s+(?:altered mentation|altered mental status|new confusion|confusion)\b"
            r"|\balert and orient|\bnot confused\b"
            r"|\b(?:patient|pt|is|was|remains|remained|still|now|fully|she|he)\s+alert\b"
            r"|(?:^|[.;\n])\s*alert\b(?!\s*:)"
            r"|,\s*alert\b(?=\s*(?:[,.;]|and\b|$))",
            re.I,
        ),
    )


def _systolic_from_chart(text: str) -> Optional[int]:
    bp = _BP.search(text)
    if bp:
        return int(bp.group(1))
    sbp = _SBP.search(text)
    if sbp:
        return int(sbp.group(1))
    return None


def qsofa_from_chart(chart: str) -> Optional[int]:
    """Score a chart only when respiratory rate, mentation and systolic pressure are explicit."""
    text = chart or ""
    rr_match = _RR.search(text)
    return qsofa(
        respiratory_rate=int(rr_match.group(1)) if rr_match else None,
        altered_mentation=_altered_mentation_from_chart(text),
        systolic=_systolic_from_chart(text),
    )


def curb65_from_chart(chart: str) -> Optional[int]:
    """Score a chart only when age and every CURB-65 item are explicit."""
    text = chart or ""
    age = _age_from_chart(text)
    urea_mmol = _urea_mmol_from_chart(text)
    rr_match = _RR.search(text)
    bp_match = _BP.search(text)
    if not (age is not None and urea_mmol is not None and rr_match and bp_match):
        return None
    confusion = _stated_flag(
        text,
        re.compile(r"\b(?:new confusion|confused|confusion|disoriented|ams)\b", re.I),
        re.compile(r"\b(?:no|without|denies)\s+(?:new )?confusion\b|\balert and orient|\bnot confused\b", re.I),
    )
    return curb65(
        confusion=confusion,
        urea_mmol=urea_mmol,
        respiratory_rate=int(rr_match.group(1)),
        systolic=int(bp_match.group(1)),
        diastolic=int(bp_match.group(2)),
        age=age,
    )


def heart_score(
    *,
    history: Optional[int],
    ecg: Optional[int],
    age_points: Optional[int],
    risk_factors: Optional[int],
    troponin: Optional[int],
) -> Optional[int]:
    """HEART score from complete 0-2 items. None if any item is missing or out of range."""
    items = (history, ecg, age_points, risk_factors, troponin)
    if None in items:
        return None
    if any(not isinstance(item, int) or item not in (0, 1, 2) for item in items):
        return None
    return history + ecg + age_points + risk_factors + troponin


def _unique_points(text: str, options: tuple[tuple[re.Pattern[str], int], ...]) -> Optional[int]:
    found = set()
    for pattern, points in options:
        for match in pattern.finditer(text):
            state = _mention(text, match)
            if state == "unclear":
                return None
            if state == "affirmed":
                found.add(points)
    if len(found) != 1:
        return None
    return found.pop()


def heart_score_from_chart(chart: str) -> Optional[int]:
    """Score a chart only when every HEART item is explicit."""
    text = chart or ""
    history = _unique_points(
        text,
        (
            (re.compile(r"\bslightly suspicious\b", re.I), 0),
            (re.compile(r"\bmoderately suspicious\b", re.I), 1),
            (re.compile(r"\bhighly suspicious\b", re.I), 2),
        ),
    )
    ecg = _unique_points(
        text,
        (
            (re.compile(r"\b(?:ecg|ekg)\s+(?:is\s+)?normal\b|\bnormal\s+(?:ecg|ekg)\b", re.I), 0),
            (
                re.compile(
                    r"\b(?:nonspecific (?:repolarisation|repolarization)|lbbb|lvh|repolarisation abnormalit(?:y|ies)|repolarization abnormalit(?:y|ies))\b",
                    re.I,
                ),
                1,
            ),
            (re.compile(r"\b(?:significant )?st[- ]depression\b", re.I), 2),
        ),
    )
    age = _age_from_chart(text)
    age_points = None if age is None else (0 if age < 45 else 1 if age < 65 else 2)
    risk_factors = _unique_points(
        text,
        (
            (re.compile(r"\bno (?:known )?risk factors?\b", re.I), 0),
            (re.compile(r"\b(?:one|1|two|2)\s+risk factors?\b", re.I), 1),
            (
                re.compile(
                    r"\b(?:three or more|3 or more|>=\s*3|≥\s*3)\s+risk factors?\b|\b(?:history of atherosclerotic disease|known cad|prior (?:mi|myocardial infarction))\b",
                    re.I,
                ),
                2,
            ),
        ),
    )
    troponin = _unique_points(
        text,
        (
            (re.compile(r"\btroponin\s+(?:is\s+)?(?:normal|within normal(?: limits)?|<=?\s*normal)\b|\bnormal troponin\b", re.I), 0),
            (re.compile(r"\btroponin\s+(?:is\s+)?(?:1\s*[-–to]+\s*3|mildly elevated)\b", re.I), 1),
            (re.compile(r"\btroponin\s+(?:is\s+)?(?:>|above|over)\s*3|\btroponin\s+(?:is\s+)?markedly elevated\b", re.I), 2),
        ),
    )
    return heart_score(
        history=history,
        ecg=ecg,
        age_points=age_points,
        risk_factors=risk_factors,
        troponin=troponin,
    )


def wells_pe(
    *,
    dvt_signs: Optional[bool],
    pe_most_likely: Optional[bool],
    heart_rate_over_100: Optional[bool],
    immobilization_or_surgery: Optional[bool],
    previous_pe_or_dvt: Optional[bool],
    hemoptysis: Optional[bool],
    malignancy: Optional[bool],
) -> Optional[float]:
    """Wells PE score from complete structured facts. None if any item is missing.

    Original Wells 2000 points: DVT signs 3, PE most likely 3, heart rate over 100 1.5,
    immobilization or surgery 1.5, previous PE or DVT 1.5, hemoptysis 1, malignancy 1.
    """
    items = (
        dvt_signs,
        pe_most_likely,
        heart_rate_over_100,
        immobilization_or_surgery,
        previous_pe_or_dvt,
        hemoptysis,
        malignancy,
    )
    if None in items:
        return None
    score = 0.0
    if dvt_signs:
        score += 3.0
    if pe_most_likely:
        score += 3.0
    if heart_rate_over_100:
        score += 1.5
    if immobilization_or_surgery:
        score += 1.5
    if previous_pe_or_dvt:
        score += 1.5
    if hemoptysis:
        score += 1.0
    if malignancy:
        score += 1.0
    return score


_SURGERY_OR_REST = re.compile(r"\b(?:immobili[sz]\w+|bedridden|surgery)\b", re.I)
_CANCER = re.compile(r"\b(?:malignancy|cancer|chemotherapy|palliative)\b", re.I)
_OLD_SURGERY = re.compile(
    r"\bsurgery\b[^.;\n]{0,30}\b(?:(?:\d+|several|many)\s+(?:months?|years?)|(?:[5-9]|\d{2,})\s+weeks?)\s+ago\b", re.I
)
_NOT_ACTIVE_CANCER = re.compile(
    r"\b(?:cancer|malignancy) screening\b|\bcured\b|\bin remission\b|\bhistory of (?:\w+ )?(?:cancer|malignancy)\b"
    r"|\b(?:cancer|malignancy|chemotherapy)\b[^.;\n]{0,30}\b(?:19\d\d|20[01]\d|years? ago)\b",
    re.I,
)


_UNDER_TREATMENT = re.compile(
    r"(?<!\bnot )(?<!\bno )\b(?:currently|ongoing|active|recurren\w*|undergoing|on (?:chemotherapy|tamoxifen|treatment))\b", re.I
)


def _only_old(text: str, item: re.Pattern[str], old: re.Pattern[str]) -> bool:
    """Every sentence that names the item places it in the past, so none says it applies now."""
    named = [sentence for sentence in re.split(r"[.;!?\n](?!\d)", text) if item.search(sentence)]
    return bool(named) and all(old.search(sentence) and not _UNDER_TREATMENT.search(sentence) for sentence in named)


def wells_pe_from_chart(chart: str) -> Optional[float]:
    """Score a chart only when every Wells PE item is explicit."""
    text = chart or ""
    hr = re.search(r"\b(?:heart rate|hr|pulse)\s*[:=]?\s*(\d{2,3})\b", text, re.I)
    heart_rate_over_100 = None
    if hr:
        heart_rate_over_100 = int(hr.group(1)) > 100
    else:
        heart_rate_over_100 = _stated_flag(
            text,
            re.compile(r"\b(?:heart rate|hr|pulse)\s+(?:over|above|>)\s*100\b|\btachycardi\w*\b", re.I),
            re.compile(r"\b(?:heart rate|hr|pulse)\s+(?:under|below|at most|<=?)\s*100\b|\bno tachycardi\w*\b", re.I),
        )
    items = dict(
        dvt_signs=_stated_flag(
            text,
            re.compile(r"\b(?:clinical signs(?: and symptoms)? of dvt|dvt signs|leg swelling|unilateral leg swelling)\b", re.I),
            re.compile(r"\b(?:no|without|denies)\s+(?:clinical signs(?: and symptoms)? of dvt|dvt signs|leg swelling)\b", re.I),
        ),
        pe_most_likely=_stated_flag(
            text,
            re.compile(r"\b(?:pe|pulmonary embolism)\s+is\s+(?:the\s+)?(?:most likely|equally likely)\b|\bpe most likely\b", re.I),
            re.compile(r"\b(?:pe|pulmonary embolism)\s+is\s+not\s+(?:the\s+)?(?:most likely|equally likely)\b|\balternative diagnosis more likely\b", re.I),
        ),
        heart_rate_over_100=heart_rate_over_100,
        immobilization_or_surgery=_stated_flag(
            text,
            re.compile(
                r"\b(?:immobilis(?:ed|ation)|immobiliz(?:ed|ation)|bedridden|surgery in the previous 4 weeks|recent surgery)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:no|without|denies)\s+(?:immobilis(?:ed|ation)|immobiliz(?:ed|ation)|bedridden|surgery in the previous 4 weeks|recent surgery)\b",
                re.I,
            ),
        ),
        previous_pe_or_dvt=_stated_flag(
            text,
            re.compile(r"\b(?:previous|prior|history of)\s+(?:pe|pulmonary embolism|dvt|deep vein thrombosis)\b", re.I),
            re.compile(r"\b(?:no|without|denies)\s+(?:previous |prior )?(?:pe|pulmonary embolism|dvt|deep vein thrombosis)\b", re.I),
        ),
        hemoptysis=_stated_flag(
            text,
            re.compile(r"\b(?:haemoptysis|hemoptysis)\b", re.I),
            re.compile(r"\b(?:no|without|denies)\s+(?:haemoptysis|hemoptysis)\b", re.I),
        ),
        malignancy=_stated_flag(
            text,
            re.compile(r"\b(?:malignancy|cancer|chemotherapy|palliative)\b", re.I),
            re.compile(r"\b(?:no|without|denies)\s+(?:malignancy|cancer)\b", re.I),
        ),
    )
    # The surgery item means the previous 4 weeks, and the cancer item means disease under treatment.
    if items["immobilization_or_surgery"] and _only_old(text, _SURGERY_OR_REST, _OLD_SURGERY):
        items["immobilization_or_surgery"] = None
    if items["malignancy"] and _only_old(text, _CANCER, _NOT_ACTIVE_CANCER):
        items["malignancy"] = None
    return wells_pe(**items)


def chart_texts_for_scores(query: str, chart_texts: list[str]) -> list[str]:
    """Chart passages plus the question, which may itself state the chart facts."""
    texts = [text for text in chart_texts if text]
    if query:
        texts.append(query)
    return texts


def computed_score_context(chart: str) -> list[str]:
    """Facts the grounding check may treat as present because score code computed them."""
    facts = []
    cha = cha2ds2_vasc_from_chart(chart)
    if cha is not None:
        facts.append(f"CHA2DS2-VASc {cha}")
    bled = has_bled_from_chart(chart)
    if bled is not None:
        facts.append(f"HAS-BLED {bled}")
    curb = curb65_from_chart(chart)
    if curb is not None:
        facts.append(f"CURB-65 {curb}")
    sofa = qsofa_from_chart(chart)
    if sofa is not None:
        facts.append(f"qSOFA {sofa}")
    wells = wells_pe_from_chart(chart)
    if wells is not None:
        facts.append(f"Wells PE {wells:g}")
    heart = heart_score_from_chart(chart)
    if heart is not None:
        facts.append(f"HEART {heart}")
    return facts


# A withhold for a drug, allergy or contradiction reason is a safety decision. A computed score must not lift it.
_SAFETY_WITHHOLD = re.compile(
    r"contradicted|drug interaction|contraindicat|allergy alert|safety withhold|evidence conflicts|source identity", re.I
)


def _is_safety_withhold(answer_data: dict) -> bool:
    if answer_data.get("safety_withhold"):
        return True
    return bool(answer_data.get("insufficient_evidence")) and bool(_SAFETY_WITHHOLD.search(str(answer_data.get("answer") or "")))


def attach_computed_score(answer_data: dict, query: str, chart_texts: list[str]) -> dict:
    """State a chart-computed score when the question asks for it.

    The language model must not invent this number. Score code writes it after the
    answer checks, so a missing or wrong model figure cannot hide the chart result.
    """
    if not isinstance(answer_data, dict):
        return answer_data
    chart = " ".join(chart_texts)
    asked = []
    if _ASKS_CHA2DS2.search(query or "") or _ASKS_AF_STROKE_RISK.search(query or ""):
        asked.append((cha2ds2_vasc_from_chart(chart), COMPUTED_SCORE_SENTENCE, r"CHA2DS2[\s-]*VASc?"))
    if _ASKS_HAS_BLED.search(query or ""):
        asked.append((has_bled_from_chart(chart), HAS_BLED_SENTENCE, r"HAS[\s-]?BLED"))
    if _ASKS_CURB65.search(query or "") or _ASKS_PNEUMONIA_PROGNOSIS.search(query or ""):
        asked.append((curb65_from_chart(chart), CURB65_SENTENCE, r"CURB[\s-]?65"))
    if _ASKS_QSOFA.search(query or ""):
        asked.append((qsofa_from_chart(chart), QSOFA_SENTENCE, r"qSOFA"))
    if _ASKS_WELLS.search(query or ""):
        asked.append((wells_pe_from_chart(chart), WELLS_SENTENCE, r"Wells"))
    if _ASKS_HEART.search(query or ""):
        asked.append((heart_score_from_chart(chart), HEART_SENTENCE, r"HEART"))
    result = answer_data
    for score, template, pattern in asked:
        if score is None:
            continue
        sentence = template.format(score=score)
        answer = str(result.get("answer") or "").strip()
        already = bool(re.search(rf"{pattern}.{{0,40}}\b{score}\b", answer, re.I))
        if already and not result.get("insufficient_evidence"):
            continue
        if not answer:
            result = {**result, "answer": sentence, "insufficient_evidence": False}
        else:
            # Keep a withhold or a literature answer, and add the chart-computed score beside it.
            # An evidence withhold is answered by the score; a safety withhold stays withheld.
            result = {**result, "answer": f"{answer} {sentence}", "insufficient_evidence": _is_safety_withhold(result)}
    return result
