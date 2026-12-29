"""Validated risk scores computed from chart facts (ADR 0008).

The language model must not invent a patient risk number. A score is returned only
when every item the published score needs is present. Missing facts yield None, not
a guessed total.
"""

from __future__ import annotations

import re
from typing import Optional

_AGE = re.compile(
    r"\b(?:age|aged)\s*[:=]?\s*(\d{1,3})\b|\b(\d{1,3})\s*[- ]year[- ]old\b|\b(\d{1,3})\s*yo\b",
    re.I,
)
_COMPACT_AGE_SEX = re.compile(r"\b(\d{1,3})\s*([MFmf])\b")
_SEX_F = re.compile(r"\b(?:sex\s*[:=]?\s*)?(?:female|woman|girl)\b", re.I)
_SEX_M = re.compile(r"\b(?:sex\s*[:=]?\s*)?(?:male|man|boy)\b", re.I)


def _age_from_chart(text: str) -> Optional[int]:
    match = _AGE.search(text or "")
    if match:
        return int(match.group(1) or match.group(2) or match.group(3))
    compact = _COMPACT_AGE_SEX.search(text or "")
    if compact:
        return int(compact.group(1))
    return None


def _sex_from_chart(text: str) -> Optional[str]:
    female = bool(_SEX_F.search(text or ""))
    male = bool(_SEX_M.search(text or ""))
    compact = _COMPACT_AGE_SEX.search(text or "")
    if compact:
        letter = compact.group(2).upper()
        female = female or letter == "F"
        male = male or letter == "M"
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


def _stated_flag(text: str, positive: re.Pattern[str], negative: re.Pattern[str]) -> Optional[bool]:
    if negative.search(text):
        return False
    if positive.search(text):
        return True
    return None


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
        re.compile(r"\b(?:diabetes|diabetic|dm2?|t2dm)\b", re.I),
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


def has_bled_from_chart(chart: str) -> Optional[int]:
    """Score a chart only when age and every HAS-BLED item are explicit."""
    text = chart or ""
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
_BUN = re.compile(r"\b(?:bun|blood urea nitrogen)\s*[:=]?\s*(\d+(?:\.\d+)?)\s*(?:mg(?:/dl)?|mg/dL)\b", re.I)
_RR = re.compile(r"\b(?:respiratory rate|resp(?:iratory)?\.?\s*rate|rr)\s*[:=]?\s*(\d{1,2})\b", re.I)
_BP = re.compile(r"\b(?:blood pressure|bp)\s*[:=]?\s*(\d{2,3})\s*/\s*(\d{2,3})\b", re.I)


def _has_bled_hypertension(text: str) -> Optional[bool]:
    """HAS-BLED counts hypertension only when it is uncontrolled (systolic > 160)."""
    if re.search(r"\b(?:no|without|denies)\s+(?:uncontrolled hypertension|hypertension|high blood pressure)\b", text, re.I):
        return False
    if re.search(r"\buncontrolled hypertension\b", text, re.I):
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
            r"|\balert and orient|\bnot confused\b|\balert\b",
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
    return facts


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
            result = {**result, "answer": f"{answer} {sentence}", "insufficient_evidence": False}
    return result
