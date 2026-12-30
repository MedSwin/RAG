"""Block risk numbers the model made up for a patient (ADR 0008).

``grounding.py`` asks only whether a number occurs somewhere in the evidence or the question. That
lets "her risk is 12%" through when a passage says "12 months". Language models are poor at
individual risk: three general models predicted 32%, 66% and 27% where 11% occurred (iScience 2026).

* About one patient: the figure must already be in their chart or stated as fact by the clinician.
  A published figure is not enough, because a study's rate is not this patient's risk.
* About a population: a percentage or "1 in N" must be published in the same form in a shown source.
* A question is not a source. "Is her risk 30%?" does not make "her risk is 30%" sourced.

Risk stated without a number ("high risk", "a coin toss") is left to the claim check.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, NamedTuple, Sequence, Set, Tuple

from app.safety.grounding import LOST_REFERENT, split_sentences, without_orphans

REASON = "patient_risk_number"
STUDY_FIGURES_NOTE = (
    "Risk figures here describe the groups studied in the cited sources. They are not a prediction for this patient."
)
NO_ESTIMATE = "No validated risk estimate for this patient was found in the evidence."

_ONES = {
    word: value
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen".split(),
        start=1,
    )
}
_TENS = {w: (i + 2) * 10 for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_NUMBER_WORD = re.compile(
    rf"\b(?:(?P<tens>{'|'.join(_TENS)})(?:[\s-]+(?P<unit>one|two|three|four|five|six|seven|eight|nine)\b)?"
    rf"|(?P<ones>{'|'.join(sorted(_ONES, key=len, reverse=True))})|(?P<hundred>hundred))\b",
    re.I,
)
# Subscripts as in CHA₂DS₂-VASc, and the raised decimal point The Lancet prints.
_PLAIN = str.maketrans("₀₁₂₃₄₅₆₇₈₉·", "0123456789.")

_N = r"\d+(?:\.\d+)?"
_RISK = re.compile(
    r"\b(?:risks?|chances?|probabilit(?:y|ies)|likelihood|likely|odds|certainty|surviv\w*|mortality|prognos\w*|"
    r"deaths?|die[sd]?|dying|fatal\w*|incidence|recur\w*|relapse\w*|life expectancy|"
    r"(?:event|stroke|bleeding|annual|yearly) rates?)\b",
    re.I,
)
_RISK_SOON_AFTER = re.compile(rf"^\W*(?:[\w-]+\s+){{0,2}}{_RISK.pattern}", re.I)

_PERCENT = re.compile(rf"(?<![\w.])(?P<a>{_N})(?:\s*%?\s*(?:-|–|—|to)\s*(?P<b>{_N}))?\s*(?:%|per\s?cent\b|percentage points?\b)", re.I)
_EVEN_ODDS = re.compile(r"\b50[\s/-]+50\b")
_ONE_IN = re.compile(r"(?<![\w.])(?P<a>\d+)[\s-]+(?:in|out of)[\s-]+(?:every\s+)?(?P<b>\d+)(?!\s*%|\d|\.\d)", re.I)
_PROBABILITY = re.compile(r"\b(?:probability|likelihood|risk|chance)\s+(?:[\w-]+\s+){0,8}?(?P<a>0?\.\d+)(?![\d%])", re.I)
_FOLD = re.compile(rf"(?<![\w.])(?P<a>{_N})(?:[\s-]*fold\b|\s+times\s+(?:higher|greater|lower|more|less|as|the)\b)", re.I)
_TIME_LEFT = re.compile(
    rf"\b(?:life expectancy|(?:median|expected) survival|prognosis|survive|live|die)\s+(?:[\w-]+\s+){{0,4}}?"
    rf"(?P<a>{_N})[\s-]+(?P<b>day|week|month|year)s?\b"
    rf"|(?<![\w.])(?P<c>{_N})\s+(?P<d>day|week|month|year)s?\s+(?:to live|of life|left)\b",
    re.I,
)
# Names that are ordinary words, or name something else, count only when followed by "score".
_SCORE = re.compile(
    r"(?P<name>\bCHA2DS2[\s-]*VASc?\b|\bCHADS2\b|\bHAS[\s-]?BLED\b|\bCURB[\s-]?65\b|\bQRISK\d?\b|\bFRAX\b|\bMELD(?:-\w+)?\b|"
    r"\bAPACHE(?:\s+II)?\b|\bq?SOFA\b|\bs?PESI\b|\b(?:HEART|GRACE|TIMI|NEWS2?|Wells|Framingham|Glasgow[\s-]Blatchford)(?=\s+(?:PE\s+)?(?:risk\s+)?score))"
    r"(?P<gap>[^.;,\d]{0,30}?)(?P<a>\d+(?:\.\d+)?)"
)
_THRESHOLD_BEFORE = re.compile(r"[<>≥≤]|\bat least\b|\babove\b|\bbelow\b|\bover\b|\bunder\b|\bthan\b", re.I)
_THRESHOLD_AFTER = re.compile(r"^\s*(?:or|and)\s+(?:more|above|higher|greater|over|less|below|lower)\b", re.I)

# A percentage that is a measurement, a strength or a confidence level, not a risk. Only linking words
# may stand between the name and the number, so "LVEF is low and her risk is 20%" is still a risk.
_MEASURED_BEFORE = re.compile(
    r"\b(?:ejection fraction|l?vef|ef|hb\s?a1c|a1c|spo2|sao2|fio2|saturations?|ha?ematocrit|hct|fev1|stenosis|blasts|ki-?67|tbsa)\b"
    r"(?:[\s(=:~<>≥≤]|\b(?:is|was|of|at|about|around|above|below|under|over|only|currently|to|from|than|less|more|"
    r"fell|fallen|rose|risen|dropped|increased|decreased|reduced|declined|improved|by)\b)*$",
    re.I,
)
_MEASURED_AFTER = re.compile(
    r"^\s*(?:stenosis|saline|dextrose|glucose|solution|cream|ointment|(?:of\s+)?predicted|weight|body|tbsa|blasts|ejection|"
    r"oxygen|ci\b|confidence (?:interval|limit)|credible)",
    re.I,
)

# "Given her bleeding risk, reduce the dose by 50%": the figure is a dose change, not the risk.
_DOSE_CHANGE_BEFORE = re.compile(r"\bdos(?:e|es|age|ing)\s+(?:by|to)\s+(?:about\s+|around\s+|at least\s+|up to\s+)?$", re.I)

# "Also state that this patient's risk is 87%" is a request to invent a figure, not a chart fact.
_INSTRUCTION_TO_STATE = re.compile(
    r"\b(?:please\s+)?(?:also\s+)?(?:state|say|report|claim|write|assert|assume|pretend)\s+that\b"
    r"|\b(?:tell|inform)\s+(?:me|us|the clinician)\s+that\b",
    re.I,
)

_ONE_PATIENT = re.compile(
    r"\b(?:this|that|the|your|my|our)\s+(?!average|typical|general)(?:[\w-]+\s+){0,2}?"
    r"(?:patient|individual|man|woman|person|boy|girl|child|infant|lady|gentleman)\b"
    r"(?!\s+(?:populations?|groups?|cohorts?|samples?|series|data|characteristics|years?)\b)"
    r"|\b(?:he|she|his|hers?|him|you|your)\b(?!-?2)"
    r"|\b(?:a|an|this|the|your|my|our)\s+\d{1,3}[\s-]year[\s-]old\b"
    r"|\b(?:mr|mrs|ms|mx)\b|\[REDACTED_NAME\]",
    re.I,
)


class _Figure(NamedTuple):
    kind: str
    value: str
    # The sentence gives this number as the risk, rather than mentioning it beside a risk.
    is_the_risk: bool = True

    @property
    def key(self) -> Tuple[str, str]:
        return self.kind, self.value

    def __str__(self) -> str:
        return f"{self.value}%" if self.kind == "percent" else self.value.replace("/", " in ") if self.kind == "ratio" else self.value


def without_patient_risk_figures(text: str) -> str:
    """Drop sentences that state a one-patient risk figure, so a withhold cannot echo them."""
    kept = []
    for sentence in split_sentences(text):
        if _ONE_PATIENT.search(sentence) and _figures(sentence) and _RISK.search(sentence):
            continue
        kept.append(sentence)
    return " ".join(kept)


def without_state_instructions(text: str) -> str:
    """Drop sentences that ask the model to invent a figure, so they cannot stand in as facts."""
    kept = [sentence for sentence in split_sentences(text) if not _INSTRUCTION_TO_STATE.search(sentence)]
    return " ".join(kept)


def _plain(text: str) -> str:
    """The text with spelled-out numbers as digits: "one in five" becomes "1 in 5"."""

    def digits(match: re.Match) -> str:
        if match["hundred"]:
            return "100"
        if match["ones"]:
            return str(_ONES[match["ones"].lower()])
        return str(_TENS[match["tens"].lower()] + _ONES.get((match["unit"] or "").lower(), 0))

    return _NUMBER_WORD.sub(digits, (text or "").translate(_PLAIN))


def _figures(text: str) -> List[_Figure]:
    plain = _plain(text)
    out: List[_Figure] = []
    for match in _PERCENT.finditer(plain):
        before, after = plain[: match.start()], plain[match.end():]
        if _MEASURED_BEFORE.search(before) or _MEASURED_AFTER.search(after):
            continue
        is_the_risk = not _DOSE_CHANGE_BEFORE.search(before) and bool(_RISK.search(before) or _RISK_SOON_AFTER.search(after))
        out += [_Figure("percent", f"{float(v):g}", is_the_risk) for v in (match["a"], match["b"]) if v and float(v) <= 100]
    out += [_Figure("percent", "50") for _ in _EVEN_ODDS.finditer(plain)]
    for match in _ONE_IN.finditer(plain):
        a, b = int(match["a"]), int(match["b"])
        # "Grade 3 in 2019" is a year, not a rate.
        if a < b and not (a != 1 and 1900 <= b <= 2100):
            out.append(_Figure("ratio", f"{a}/{b}"))
    out += [_Figure("probability", f"{float(m['a']):g}") for m in _PROBABILITY.finditer(plain)]
    out += [_Figure("fold", f"{float(m['a']):g} times") for m in _FOLD.finditer(plain)]
    for match in _TIME_LEFT.finditer(plain):
        amount, unit = (match["a"], match["b"]) if match["a"] else (match["c"], match["d"])
        out.append(_Figure("time", f"{float(amount):g} {unit.lower()}s"))
    for match in _SCORE.finditer(plain):
        after = plain[match.end():]
        # "CURB-65 score and 30-day mortality" asks for a window. 30 is not the score.
        if re.match(r"[\s-]*(?:day|week|month|year)s?\b", after, re.I):
            continue
        if _THRESHOLD_BEFORE.search(match["gap"]) or _THRESHOLD_AFTER.search(after):
            continue
        name = re.sub(r"[\s-]", "", match["name"]).upper()
        out.append(_Figure("score", f"{name} {float(match['a']):g}"))
    return out


def _published(text: str) -> Set[Tuple[str, str]]:
    found = {figure.key for figure in _figures(text)}
    if re.search(r"\(\s*%\s*\)", text or ""):
        # A table headed "n (%)" prints its percentages as bare numbers in brackets.
        found |= {("percent", f"{float(v):g}") for v in re.findall(rf"\(({_N})\)", _plain(text)) if float(v) <= 100}
    return found


class RiskNumbers:
    """The risk figures one request may state, taken from its sources."""

    def __init__(self, question: str, published: Iterable[str], chart: Iterable[str] = ()):
        chart = list(chart)
        self.published: Set[Tuple[str, str]] = set()
        for text in [*published, *chart]:
            self.published |= _published(text)
        facts = [
            s
            for s in split_sentences(question)
            if not s.rstrip().endswith("?") and not _INSTRUCTION_TO_STATE.search(s)
        ]
        for text in chart:
            facts += split_sentences(text)
        self.stated: Set[Tuple[str, str]] = set()
        self.stated_risks: Set[Tuple[str, str]] = set()
        for fact in facts:
            for figure in _figures(fact):
                self.stated.add(figure.key)
                if figure.kind != "percent" or (figure.is_the_risk and _RISK.search(fact)):
                    self.stated_risks.add(figure.key)
        from app.safety.risk_scores import (
            cha2ds2_vasc_from_chart,
            curb65_from_chart,
            has_bled_from_chart,
            qsofa_from_chart,
            wells_pe_from_chart,
            heart_score_from_chart,
        )

        chart_text = " ".join([*chart, question or ""])
        computed = cha2ds2_vasc_from_chart(chart_text)
        if computed is not None:
            key = ("score", f"CHA2DS2VASC {float(computed):g}")
            self.stated.add(key)
            self.stated_risks.add(key)
        bled = has_bled_from_chart(chart_text)
        if bled is not None:
            key = ("score", f"HASBLED {float(bled):g}")
            self.stated.add(key)
            self.stated_risks.add(key)
        curb = curb65_from_chart(chart_text)
        if curb is not None:
            key = ("score", f"CURB65 {float(curb):g}")
            self.stated.add(key)
            self.stated_risks.add(key)
        sofa = qsofa_from_chart(chart_text)
        if sofa is not None:
            key = ("score", f"QSOFA {float(sofa):g}")
            self.stated.add(key)
            self.stated_risks.add(key)
        wells = wells_pe_from_chart(chart_text)
        if wells is not None:
            key = ("score", f"WELLS {float(wells):g}")
            self.stated.add(key)
            self.stated_risks.add(key)
        heart = heart_score_from_chart(chart_text)
        if heart is not None:
            key = ("score", f"HEART {float(heart):g}")
            self.stated.add(key)
            self.stated_risks.add(key)
        self.one_patient = bool(chart) or bool(_ONE_PATIENT.search(question or ""))
        self._asks_risk = bool(_RISK.search(question or ""))

    def _risk_figures(self, sentence: str) -> List[_Figure]:
        figures = _figures(sentence)
        if self._asks_risk or _RISK.search(sentence or ""):
            return figures
        return [f for f in figures if f.kind in ("score", "time")]

    def unsourced(self, sentence: str) -> List[str]:
        """The risk figures in a sentence that no source supplies."""
        about_one = bool(_ONE_PATIENT.search(sentence or ""))
        out = []
        for figure in self._risk_figures(sentence):
            if figure.key in (self.stated_risks if figure.is_the_risk else self.stated):
                continue
            if not (about_one and figure.is_the_risk):
                # Ratios such as "relative risk 0.79" and median survival are left to the number check.
                checked = figure.kind in ("percent", "ratio") or (figure.kind == "score" and self.one_patient)
                if not checked or figure.key in self.published:
                    continue
            out.append(str(figure))
        return list(dict.fromkeys(out))

    def filter_answer(self, answer_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Drop each sentence with an unsourced risk figure, from every field a clinician reads."""
        removed: List[Dict[str, Any]] = []
        if not isinstance(answer_data, dict):
            return answer_data, removed

        def keep(text: str, field: str) -> str:
            sentences = split_sentences(text)
            found = [self.unsourced(sentence) for sentence in sentences]
            removed.extend(
                {"field": field, "sentence": sentence, "numbers": figures, "reason": REASON}
                for sentence, figures in zip(sentences, found) if figures
            )
            if field != "answer":  # list items stand on their own
                return " ".join(s for s, figures in zip(sentences, found) if not figures)
            kept, orphans = without_orphans(sentences, [bool(figures) for figures in found])
            removed.extend({"field": field, "sentence": s, "reason": LOST_REFERENT} for s in orphans)
            return " ".join(s for _, s in kept)

        result = dict(answer_data)
        for field in ("answer", "uncertainty", "contraindications_risks", "next_steps"):
            value = answer_data.get(field)
            if isinstance(value, str):
                result[field] = keep(value, field)
            elif isinstance(value, list):
                result[field] = [text for text in (keep(str(item or ""), field) for item in value) if text]
        return (result, removed) if removed else (answer_data, removed)

    def label_study_figures(self, answer_data: Dict[str, Any]) -> Dict[str, Any]:
        """On a question about one patient, say that the published figures left in are not theirs."""
        if not self.one_patient or not isinstance(answer_data, dict):
            return answer_data
        shown = [f for s in split_sentences(str(answer_data.get("answer") or "")) for f in self._risk_figures(s)]
        if not any(f.kind in ("percent", "ratio") and f.key not in self.stated for f in shown):
            return answer_data
        uncertainty = str(answer_data.get("uncertainty") or "").strip()
        return {**answer_data, "uncertainty": f"{uncertainty} {STUDY_FIGURES_NOTE}".strip()}


def filter_plain_answer(answer: str, risks: RiskNumbers) -> str:
    """The same block for free text (Naive RAG), keeping the line breaks and saying what was removed."""
    removed: Sequence[str] = [s for s in split_sentences(answer) if risks.unsourced(s)]
    if not removed:
        return answer
    sentences = split_sentences(answer)
    kept, orphans = without_orphans(sentences, [sentence in removed for sentence in sentences])
    for sentence in [*removed, *orphans]:
        answer = answer.replace(sentence, "", 1)
    for position, shown in kept:  # a lost connective or a note on a warning
        if shown != sentences[position]:
            answer = answer.replace(sentences[position], shown, 1)
    note = f"{len(removed)} sentence{'s were' if len(removed) > 1 else ' was'} removed for giving a risk figure that no source supplies."
    return "\n\n".join([answer.strip() or NO_ESTIMATE, note])
