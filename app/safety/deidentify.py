"""Remove patient identifiers from text. Standard library only, so it can run and be tested anywhere.

``redact_phi_text`` is the shared redactor: it also runs on literature passages, reranker inputs and
embedded text, so it removes only direct identifiers with an unmistakable shape.

``deidentify_patient_text`` is for patient text (the question and the chart) that is about to leave the
machine. It also removes names, addresses, facilities and full dates. Do not run it on literature: it
would remove author names, trial sites and publication dates. It works by labels, titles, sentence
patterns and names already found in the chart, not by recognising every possible name, so it lowers the
risk of re-identification and does not remove it. What it can miss:

* a name with no label, title or sentence cue, when it is not also in ``known`` and not in the given-name list ("Zelda needs a dose");
* misspelt names, nicknames, initials, and a name that is also a common word written in lower case;
* a suburb or facility named in passing, or by its initials ("RMH"), and lower-case addresses;
* month and year ("ceased in January 2025"), years, times, ages over 89, occupations and rare events.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List, Tuple

from app.safety.drug_rules import find_drugs

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<![\w.])(?:\+?\d[\d .()-]{7,}\d)\b")
# Number shapes the phone pattern also matches but that carry clinical meaning. Redacting them
# hid "INR 2.0 - 3.0", "95% CI 0.82-0.91", "1 000 000 units" and "2019-2021" from the model,
# the reranker and the embedder, because this redaction runs on every passage and prompt.
_DECIMAL = re.compile(r"\d\.\d")
_THOUSANDS = re.compile(r"^\d{1,3}(?:[ ,]\d{3})+$")
_YEAR_RANGE = re.compile(r"^(?:1[89]|20)\d{2}\s*[-–]\s*(?:1[89]|20)\d{2}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$|^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$")


def _redact_phone(match: "re.Match[str]") -> str:
    """Redact a phone number; leave decimals, ranges, grouped counts and year spans alone."""
    text = match.group(0)
    digits = sum(ch.isdigit() for ch in text)
    if _ISO_DATE.match(text.strip()):
        return "[REDACTED_DATE]"
    if (
        digits < 8
        or digits > 15
        or _DECIMAL.search(text)
        or _THOUSANDS.match(text.strip())
        or _YEAR_RANGE.match(text.strip())
    ):
        return text
    return "[REDACTED_PHONE]"


# A labelled value ("MRN: 1234", "patient: AB-12") is redacted. Without ":" or "#" the value must
# hold a digit and follow an ID label, so ordinary words such as "patient-specific" or
# "patient-applicability" are left alone. URN, UR and IHI are Australian hospital and national IDs.
_MRN_RE = re.compile(
    r"\b(?:"
    r"(?:MRN|URN|UR|IHI|medicare|patient(?:\s+id)?)\s*[:#]\s*[A-Z0-9-]{4,}"
    r"|(?:MRN|URN|UR|IHI|patient\s+id|medicare(?:\s+(?:no|number))?)[\s-]*(?=[A-Z0-9-]*\d)[A-Z0-9-]{4,}"
    r")\b",
    re.IGNORECASE,
)
_DOB_RE = re.compile(r"\b(?:DOB|D\.O\.B\.?|date of birth)\s*[:#-]?\s*\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b", re.IGNORECASE)


def redact_phi_text(text: str) -> str:
    """Redact common direct identifiers from trace/log text."""
    if not text:
        return text
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    # Labelled IDs first: a long Medicare or IHI number also looks like a phone number.
    redacted = _MRN_RE.sub("[REDACTED_PATIENT_ID]", redacted)
    redacted = _PHONE_RE.sub(_redact_phone, redacted)
    redacted = _DOB_RE.sub("[REDACTED_DOB]", redacted)
    return redacted


# ---- Strict de-identification of patient text bound for a hosted model ----

def _words(text: str) -> frozenset:
    return frozenset(text.split())


# Words that end a name or are never one: chart labels, and words that open a clinical phrase.
_NOT_NAME = _words("""
    a an the and or of in on at to for from by with no not nil none unknown unable self as above see same is was are has had
    he she they it his her their this that these those there we i you who which what when where why how if then can could does
    do did should would will may might must is be been being also but after before since during until while because
    name names surname dob mrn urn ur ihi crn dva medicare phone mobile tel telephone fax email address suburb postcode
    sex gender age aged male female man woman boy girl lady gentleman person patient patients client next kin nok gp doctor
    dr mr mrs ms miss mx prof professor carer guardian contact emergency relationship date time admitted admission
    discharged discharge transferred presented presents referred reviewed seen ward bed unit room hospital clinic
    allergies allergy medications medication medicines medicine meds current past history hx problems problem diagnosis
    diagnoses dx plan review notes note recorded documented provided applicable declined pending stable unwell well alert
    elderly young adult middle known pleasant independent mother father parent parents sister brother son daughter husband
    wife spouse partner family continue commence start stop cease increase decrease reduce repeat check monitor consider
    advise please call give take avoid hold withhold restart refer arrange follow discuss ensure given currently today
    yesterday tomorrow recent recently new old left right both dose frequency route result results test tests type class
    grade stage score level total daily nocte mane weekly monthly monday tuesday wednesday thursday friday saturday sunday
    have were any all both each some every there here about for commenced started takes taking took says
    january february march april june july august september october november december however although therefore
""")
# Words that mark a capitalised phrase as clinical or generic, so it is neither a name nor an identifying place.
_CLINICAL = _words("""
    lithium digoxin clozapine valproate gentamicin cough fever nausea rash
    acute chronic severe mild moderate primary secondary ischaemic ischemic congestive coronary heart cardiac renal kidney
    liver hepatic lung pulmonary breast bowel colon prostate skin blood brain bone joint back chest abdominal pain cancer
    carcinoma disease disorder syndrome failure stroke attack diabetes mellitus hypertension hypotension asthma copd
    depression anxiety dementia epilepsy infection sepsis fracture falls memory pressure rate function injury ulcer
    health questionnaire scale index criteria criterion reported outcome global assessment controlled analgesia activated
    management care palliative aged residential nursing home rehabilitation medical medicine general surgical surgery
    intensive high dependency emergency department outpatient outpatients inpatient day short stay community public private
    base district regional rural local teaching tertiary university maternity mental women's womens men's children's
    childrens hospital hospice service services centre center clinic practice pharmacy infirmary theatre recovery triage
    team specialist consultant registrar resident intern nurse practitioner physician diabetic warfarin inr lipid
    wound pre-admission anticoagulation antenatal diabetes stoma pacemaker sleep allied social work precautions
    information education leaflet consent safety summary mg mcg ml units tablet tablets capsule insulin vitamin iron oxygen
    covid influenza vaccine vaccination x-ray scan ultrasound angiography echo ct mri mra ecg eeg bp hr
    af ckd chf ccf ihd ami acs dvt pe vte tia cva uti urti gord gerd ibs ibd adhd ptsd stemi nstemi cabg pci icu ccu hdu ed
    lupus gout sle ms hiv eczema haemophilia hemophilia autism bipolar migraine migraines obesity alcoholism polyps polycystic
    tuberculosis positive negative vascular ambulance shopping poisons deceased smoker
    sodium potassium chloride calcium magnesium phosphate bicarbonate urea urate creatinine albumin bilirubin glucose lactate
    troponin ferritin cholesterol haemoglobin hemoglobin platelet platelets neutrophil neutrophils lymphocytes haematocrit
    hematocrit weight height temperature saturation saturations rehab pt aptt ot cnc
    nicu picu egfr hba1c ldl hdl tsh fbc uec lft crp esr nkda nad prn tds bd qid
""")
_CLINICAL_SUFFIX = re.compile(
    r"(?:olog(?:y|ist|ical)|iatr(?:y|ist|ic|ics)|therap(?:y|ist|ies)|surg(?:ery|eon|ical)|itis|osis|[ae]mia|"
    r"path(?:y|ic)|ectomy|uria|algia|statin|sartan|prazole|cillin|mycin|floxacin|gliptin|gliflozin|dipine|"
    r"olol|xaban|parin|oxetine|mab|tinib|paratide|glutide|oma|iasis|philia|phrenia|ism|trophy)$"
)
# People's names that mean a disease, score or sign. Not taken as a person without a label or title.
_EPONYMS = _words("""
    parkinson parkinsons crohn crohns hodgkin hodgkins graves wells child pugh alzheimer alzheimers huntington huntingtons
    cushing cushings addison addisons hashimoto hashimotos bell bells down downs marfan sjogren sjögren raynaud raynauds
    wilson wilsons paget pagets meniere menieres ménière kawasaki guillain barre barré tourette tourettes barrett barretts
    glasgow ranson duke framingham apgar bishop braden waterlow barthel charlson gleason breslow babinski murphy mcburney
    dupuytren peyronie lewy wernicke korsakoff behcet behçet turner klinefelter burkitt kaposi hartmann colles karnofsky
    duchenne becker lynch charcot ehlers danlos gilbert wolff brugada
    rockall blatchford centor ottawa norton killip fitzpatrick bristol edinburgh montreal cockcroft gault
""")
# What follows an eponym when it is used as a clinical term ("Wells score", "Graves' disease", "Child-Pugh").
_EPONYM_USE = re.compile(
    r"(?:['’]?s?['’]?\s+(?:disease|syndrome|score|criteria|lymphoma|thyroiditis|sign|palsy|scale|class|grade|index|test|"
    r"dementia|ophthalmopathy|orbitopathy|chorea|phenomenon|contracture|esophagus|oesophagus|sarcoma|fracture|rule|body|bodies)\b"
    r"|\s*-\s*(?:pugh|barr[eé]|gault|korsakoff|blatchford)\b)",
    re.IGNORECASE,
)
# Names that are also ordinary words. They are removed only when capitalised inside a sentence.
_COMMON_WORDS = _words("""
    an do to so no my long short may june april august summer dawn eve grace hope faith joy rose lily ivy iris daisy violet
    heather hazel olive amber ruby pearl crystal jade gem sky star white black brown green gray grey young old small little
    large strong sharp swift wise good best rich poor price cost day week month weeks weekes winter frost snow rain field
    fields wood woods stone rock hill banks brook lake rivers ford bridge church bishop king prince pope cook baker butler
    carpenter mason miller potter shepherd fisher hunter gardner taylor smith page read reid reading write wright hand foot
    head heart body bone back low high hale hardy hurt pain payne sick well wells bell ball bush bird fox wolf lamb bull cox
    rush lane street park parks west east north south english french german welsh major minor marsh moss reed berry sage
    basil pepper ginger rice bean mark frank grant will bill rob drew pat jack dean chance case ray gene art miles guy max
    skip chase love lord law laws power powers sands still early late more less much many moody noble power walker child
    childs ward garden gardener care carer curry dose test cross means hall house home newton watt joule li
""")
_PARTICLES = _words("van von der den de da del della di du dos la le bin binti bint binte ibn thi al el ter")
_PROTECTED = _EPONYMS | _COMMON_WORDS

# A capitalised word before one of these is a condition ("Duchenne muscular dystrophy"), not a relative.
_CONDITION_NEXT = re.compile(r"[ \t]+(?:disease|syndrome|muscular|dystrophy|lymphoma|sarcoma|palsy|mutation|deficiency|carrier|score|criteria)\b", re.IGNORECASE)

_UP = r"[A-ZÀ-ÖØ-ÞĀ-Ž]"
_LETTER = r"[^\W\d_]"
_WORD_RE = re.compile(rf"{_LETTER}+(?:['’\-]{_LETTER}+)*\.?")
_CAP = rf"{_UP}{_LETTER}*(?:['’\-]{_LETTER}+)*"
# Only a short word keeps its full stop ("St. Mary"); after a longer one the sentence has ended.
_CAP_RUN = rf"(?:(?:{_CAP}|{_UP}{_LETTER}{{0,2}}\.)[ \t]+)"
_NAME_MARK = "[REDACTED_NAME]"
_PREFIXED_SURNAME = re.compile(rf"(?:(?:[Aa]l|[Ee]l)-|[Dd]['’]){_UP}")
_NAME_PREFIX = r"(?:(?:al|el|d)[-'’])"  # "al-Rashid", "d'Angelo"
# Given names that are not ordinary English, months, or clinical words. Used only on patient
# text, so "Margaret needs a dose" is redacted even when the chart never labelled the name.
# Months and words such as May stay out of this list.
_GIVEN_NAME = _words("""
    margaret thanh aroha declan priya mehmet siobhan kwame ines rangi yuki bronwyn
    harold joan susan pieter elena fatima aisha omar hassan chen wei li mei
    nguyen tran pham le huynh vo dang bui do ngo duong dinh
    olivia charlotte amelia isla mia ava grace chloe sophie emily hannah
    jack noah william oliver james lucas henry thomas charlie leo
    mohammed ahmed ali fatimah zainab yusuf ibrahim
    anika arjun deepa kavya rohan sanjay
    niamh aoife ciara eoin padraig
    tane ariana manaia
    xavier ximena mateo sofia lucia diego
""")


_FRAMED_LOWER = re.compile(
    r"\b(?:[Ff]or|[Aa]bout|[Rr]egarding)[ \t]+(?P<name>[a-z]+)(?:[ \t]+(?P<family>[a-z]+))?(?=\s*(?:,|['’]s\b))"
)


# Field names that may follow a titled name before their colon: "Mr Lee Age: 70".
_CHART_LABELS = _words("""
    address age alcohol allergies allergy assessment background bloods bmi bp complaint diagnosis diet discharge ecg
    exam examination family follow height history hospital hr imaging impression investigations labs medication
    medications meds mobility notes obs observations plan presentation problems progress reason results review room
    rr sats sex smoking social spo summary temp today unit vitals ward weight xray
""")


_SURNAME_WORDS = _words("april bed call day high home june may short ward will young")


def _unaccented(word: str) -> str:
    plain = "".join(c for c in unicodedata.normalize("NFKD", word) if not unicodedata.combining(c))
    return plain.replace("đ", "d").replace("Đ", "D")


def _bare(word: str) -> str:
    """Lower case, without a final full stop or possessive."""
    return re.sub(r"['’]s?$", "", word.rstrip(".").replace("’", "'").lower())


def _is_clinical(word: str) -> bool:
    bare = _bare(word)
    return bare in _CLINICAL or (len(bare) >= 7 and bool(_CLINICAL_SUFFIX.search(bare))) or bool(find_drugs(bare, skip_negated=False, structured=True))


def _name_run(text: str, start: int, *, labelled: bool, titled: bool = False, lower_ok: bool = False, limit: int = 5) -> Tuple[int, List[str]]:
    """Read a person's name at ``start``: (where it ends, its words). No words when it does not read as one.

    ``labelled`` means a label or title says a name comes next, so an eponym or a common word can be one.
    """
    words: List[str] = []
    end = pos = start
    lower_name = False
    while len(words) < limit:
        match = _WORD_RE.match(text, pos)
        if not match:
            break
        raw = match.group(0)
        bare = _bare(raw)
        # "Mr Young", "Mrs Ward": directly after a title, these everyday words are surnames.
        surname_word = titled and not words and bare in _SURNAME_WORDS and bool(re.match(_UP, raw))
        if bare in _NOT_NAME and not surname_word and bare not in _PARTICLES:  # "de Souza": judged below
            break
        if re.match(r"[ \t]*[:=]", text[match.end():]):
            # "Age:" is a chart label. After a title, "Mrs Wexford:" is still her name.
            # Directly after the title it can only be a name: Ward is a common surname.
            if titled and re.match(_UP, raw) and not raw.isupper() and (not words or (bare not in _CHART_LABELS and not _is_clinical(raw))):
                words.append(raw)
                end = match.end()
            break
        capital = bool(re.match(rf"{_NAME_PREFIX}?{_UP}", raw))
        if bare in _PARTICLES and not capital or (words and bare in _PARTICLES):
            # "van der Merwe": a particle counts only when a surname follows the run of particles.
            follows = re.match(rf"(?:[ \t]+(?:{'|'.join(sorted(_PARTICLES))}))*[ \t]+({_LETTER}+)", text[match.end():])
            surname = follows.group(1) if follows else ""
            if not surname or not (re.match(_UP, surname) or lower_name) or _bare(surname) in _NOT_NAME:
                break
            pos = match.end() + 1
            continue
        if not capital:
            if not (lower_ok and (not words or lower_name)):
                break
            lower_name = True
        if _is_clinical(raw) and not surname_word:
            # "Ischaemic Heart Disease" is not a person; a clinical word after a name only ends it.
            return (start, []) if not words or not labelled else (end, words)
        if not labelled and not words and bare in _PROTECTED and not re.match(rf"[ \t]+{_UP}{_LETTER}+", text[match.end():]):
            return start, []
        if not labelled and bare in _EPONYMS and _EPONYM_USE.match(text, match.start() + len(bare)):
            return start, []
        if not labelled and not words and raw.isupper() and 1 < len(raw.rstrip(".")) <= 5:  # "sister SLE"
            return start, []
        words.append(raw)
        end = match.end()
        if re.search(r"['’]s$", raw):  # "Mrs Nguyen's INR"
            break
        if raw.endswith(".") and len(raw) > 3:  # "Rautenbach. Warfarin": the sentence ended, "K." did not
            end -= 1
            break
        gap = re.match(r",?[ \t]{1,2}", text[end:])
        if not gap or ("," in gap.group(0) and not (labelled and len(words) == 1)):
            break
        pos = end + gap.end()
    if re.search(r"['’]s$", text[start:end]):
        end -= 2
    if words and not labelled and _CONDITION_NEXT.match(text, end):
        return start, []
    # "Name: Eliquis 5 mg" is a medicine, whatever its label says.
    if words and re.match(r"\s*\d+(?:\.\d+)?\s*(?:mg|mcg|microg\w*|g|ml|units?|iu|%)\b", text[end:], re.IGNORECASE):
        return start, []
    return end, words


_TITLE = r"(?:Dr|DR|Doctor|Prof|PROF|Professor|A/Prof|Assoc\.?[ \t]+Prof(?:essor)?|Associate[ \t]+Professor|Mr|Mrs|MRS|Ms|Miss|Mx|Master|Sister|Nurse|RN|Rev|Fr|Aunty|Auntie|Uncle)"
# A chart wraps lines: "Mr" can end one and the name start the next. "Plan:" on the next line is a heading.
_TITLE_GAP = r"(?:[ \t]+|[ \t]*\r?\n[ \t]*(?![^\W\d_]+[ \t]*:))"
_TITLES_RE = re.compile(rf"(?:{_TITLE}\b\.?{_TITLE_GAP}){{1,4}}")
# A title typed without its capital, or in all capitals: "mr smith", "CAN MRS NGUYEN". "ms" and "miss"
# are left out: multiple sclerosis and the verb. "mr" and "dr" are also clinical abbreviations (mitral
# regurgitation, modified release, diabetic retinopathy), so one counts as a title only at the start of
# the text or after a word that can introduce a person.
_UNCASED_TITLED = re.compile(r"(?<![\w/])(?i:mr|mrs|mx|dr)\b\.?[ \t]+(?=[^\W\d_])")
_INTRODUCES_A_PERSON = frozenset(
    "can could should would will is does did for of about to and with saw see tell ask from by when if my our patient".split()
)
_NOT_AFTER_UNCASED_TITLE = frozenset(
    "severe moderate mild trivial primary secondary functional ischaemic ischemic degenerative repair grade jet "
    "severity volume quantification patient patients imaging scan spectroscopy safe conditional due "
    "tablet tablets dose formulation release antagonist antagonists progression screening "
    "inr bp hr rr egfr copd ckd af hf ecg ct "
    "take takes need needs have has start starts stop stops use uses continue receive get "
    "ask asks say says said think thinks want wants recommend recommends recommended prescribed started "
    "suggest suggests report reports reported gave give given".split()
)


def _uncased_titled_spans(text: str) -> List[Tuple[int, int, List[str]]]:
    """Up to two words after a title that was typed without its capital."""
    spans: List[Tuple[int, int, List[str]]] = []
    for match in _UNCASED_TITLED.finditer(text):
        title = match.group(0).split()[0].rstrip(".")
        if not (title.islower() or title.isupper()):
            continue  # "Mr", "Mrs" and "Dr" are read by the titled pattern
        before = re.findall(_LETTER + "+", text[: match.start()])
        if before and before[-1].lower() not in _INTRODUCES_A_PERSON:
            continue
        words: List[str] = []
        begin = end = pos = match.end()
        while sum(_bare(item) not in _PARTICLES for item in words) < 2:
            if words and _bare(words[0]) in _PARTICLES and _bare(words[-1]) not in _PARTICLES:
                break  # "de la cruz" is one surname
            word = _WORD_RE.match(text, pos)
            if not word:
                break
            bare = _bare(word.group(0))
            if bare in _NOT_NAME or bare in _NOT_AFTER_UNCASED_TITLE or _is_clinical(word.group(0)):
                break
            # "DR Nguyen INR": an all-capital word after a mixed-case name is an abbreviation.
            if words and word.group(0).isupper() and not words[0].isupper():
                break
            words.append(word.group(0))
            end = word.end()
            gap = re.match(r"[ \t]+", text[end:])
            if not gap or word.group(0).endswith("."):
                break
            pos = end + gap.end()
        if words:
            spans.append((begin, end, words))
    return spans
# "Name:" and next of kin: whatever follows is a name, even in lower case.
_STRONG_LABEL = re.compile(
    r"\b(?:(?:first|last|given|family|middle|preferred|full|maiden|patient(?:['’]s)?|client)[ \t]+names?|surname|names?|"
    r"next[ \t]+of[ \t]+kin|NOK|emergency[ \t]+contact|(?:primary[ \t]+)?carer|guardian|enduring[ \t]+power[ \t]+of[ \t]+attorney|EPOA)"
    r"(?:[ \t]+(?:name|is))?[ \t]*(?:\([^)\n]{1,20}\)[ \t]*)?(?:[:=][ \t]*(?:\n[ \t]*)?|[ \t][-–][ \t]+)",
    re.IGNORECASE,
)
_NOT_A_PERSON_BEFORE = re.compile(
    r"(?:medication|medicine|drug|brand|generic|trade|product|proprietary|test|trial|study|device|procedure|file|"
    r"common|scientific|organism|ingredient|vaccine)s?[ \t]+$",
    re.IGNORECASE,
)
_ROLES = (
    r"(?:G\.?P\.?|general[ \t]+practitioner|(?:(?:referring|treating|attending|admitting|responsible|usual|family)[ \t]+)?"
    r"(?:doctor|clinician|consultant|specialist|physician|surgeon|practitioner)|"
    r"(?:cardi|neur|onc|haemat|hemat|gastroenter|nephr|ur|dermat|endocrin|rheumat)ologist|"
    r"psychiatrist|registrar|pharmacist|physio(?:therapist)?|dietitian|midwife|social[ \t]+worker|author|signed(?:[ \t]+by)?|patient|client|(?-i:Pt))"
)
# "For this patient: Is ..." introduces a question, not a name.
_ROLE_LABEL = re.compile(rf"(?<!this )(?<!the )(?<!my )(?<!our )(?<!that )(?<!a )\b(?:{_ROLES}|attending)[ \t]*(?:[:=][ \t]*|[ \t][-–][ \t]+)", re.IGNORECASE)
_RELATION = (
    r"(?:husband|wife|spouse|partner|son|daughter|mother|father|mum|dad|brother|sister|niece|nephew|aunt|uncle|cousin|"
    r"grandson|granddaughter|grandmother|grandfather|friend|neighbour|carer|son-in-law|daughter-in-law)"
)
# Words that introduce a person in a sentence. The name itself must be capitalised.
_CUE = re.compile(
    rf"\b(?:(?:patient|client|full)[ \t]+name|{_ROLES}|{_RELATION}|(?:named|(?:man|woman|boy|girl|lady|gentleman|person)[ \t]+called|name[ \t]+is|named[ \t]+as|seeing|saw|met[ \t]+with|under[ \t]+the[ \t]+care[ \t]+of|"
    r"care[ \t]+of|(?:reviewed|seen|referred|assessed|admitted|accompanied|attended|prescribed|written|documented|operated[ \t]+on)[ \t]+by|"
    r"discussed[ \t]+with|d/w|spoke[ \t]+(?:to|with)|regards|sincerely))[ \t]*,?[ \t\n]+",
    re.IGNORECASE,
)
# "Daughter (Aroha)", "Son: Rangi 0491 570 313": without the bracket or number it reads as family history.
_RELATIVE = re.compile(rf"\b(?i:{_RELATION})[ \t]*(?:\((?={_CAP}(?:[ \t]+{_CAP})?\))|[:\-–][ \t]*(?={_CAP}(?:[ \t]+{_CAP})?[ \t,(]*(?:ph|mob|\+61|0\d|\[REDACTED_PHONE)))")
_TITLED = re.compile(
    rf"(?<![\w/]){_TITLE}\b\.?{_TITLE_GAP}(?=(?:(?:{'|'.join(sorted(_PARTICLES))})[ \t]+)*{_NAME_PREFIX}?{_UP})"
)
# "Margaret Castellano is a 67-year-old", "Thanh Rautenbach, 54M", "Aroha Hale (DOB".
_INTRODUCED = re.compile(
    rf"(?<![\w'’\-])(?={_UP})(?P<name>{_CAP_RUN}{{0,3}}{_CAP})"
    r"(?=,?[ \t]+(?:(?:is|was)[ \t]+)?(?:an?[ \t]+|the[ \t]+)?(?:aged[ \t]+)?\d{1,3}[ \t-]*(?:years?\b|yrs?\b|yo\b|y/o\b|y\.o|[MF]\b)"
    r"|,?[ \t]+aged[ \t]+\d|[ \t]*\((?:DOB|MRN|UR|aged|\d{1,3}[ \t]*(?:[MFmf]|yo|years?)\b))"
)


# A record field after the pair shows a person. A verb or "post-op" also follows a clinical list
# ("Oedema, Ascites post-op"), so it counts only with a family name in capitals, an initial or a known name.
_LISTED = re.compile(
    rf"(?m)^[ \t]*(?:[-•*][ \t]*)?(?P<family>{_CAP}),[ \t]+(?P<given>{_CAP}|{_UP}\.)(?:[ \t]+{_UP}\.)?"
    r"(?:(?P<record>(?=[ \t]*[,(]?[ \t]*(?:DOB\b|d\.o\.b|MRN\b|URN?\b|\d{1,3}[ \t]*(?:[MF]\b|yo\b|y/o\b|y\.o|years?[ \t]+old\b)|aged\b)))"
    r"|(?=[ \t]+(?:post-?op\b|(?:(?:was|is)[ \t]+)?(?:seen|reviewed|presented|presents|attended|admitted|discharged)\b)))"
)


def _listed_spans(text: str) -> List[Tuple[int, int, List[str]]]:
    spans: List[Tuple[int, int, List[str]]] = []
    for match in _LISTED.finditer(text):
        family, given = match.group("family"), match.group("given")
        initial = given.endswith(".")
        if match.group("record") is None and not (initial or family.isupper() or _bare(given) in _GIVEN_NAME):
            continue
        words = [family] if initial else [family, given]
        if any(_bare(word) in _NOT_NAME or _is_clinical(word) for word in words):
            continue
        spans.append((match.start("family"), match.end(), words))
    return spans


def _framed_given_spans(text: str) -> List[Tuple[int, int, List[str]]]:
    """A known given name typed in lower case in a framing clause: "for margaret, is ...?"."""
    spans: List[Tuple[int, int, List[str]]] = []
    for match in _FRAMED_LOWER.finditer(text):
        name, family = match.group("name"), match.group("family")
        if name not in _GIVEN_NAME:
            continue
        if family and (family in _NOT_NAME or _is_clinical(family)):
            family = None
        spans.append((match.start("name"), match.end("family" if family else "name"), [name, family] if family else [name]))
    return spans


def has_lower_given_name(text: str) -> bool:
    """Whether a framing clause holds a known given name typed in lower case."""
    return bool(_framed_given_spans(text or ""))


def _name_spans(text: str) -> List[Tuple[int, int, List[str]]]:
    """Every place where a label, title or sentence pattern shows a person's name."""
    spans: List[Tuple[int, int, List[str]]] = []

    def take(start: int, labelled: bool, lower_ok: bool = False) -> None:
        titles = _TITLES_RE.match(text, start)
        begin = titles.end() if titles else start
        end, words = _name_run(text, begin, labelled=labelled or bool(titles), titled=bool(titles), lower_ok=lower_ok)
        if not words:
            return
        if titles and "\n" in titles.group(0) and (find_drugs(words[0], skip_negated=False) or text[end : end + 1].isdigit()):
            return
        spans.append((begin, end, words))
        also = re.match(r"[ \t]+(?:and|&)[ \t]+(?=" + _UP + ")", text[end:])  # "Mary and John Citizen"
        if also:
            take(end + also.end(), False)

    for match in _STRONG_LABEL.finditer(text):
        if _NOT_A_PERSON_BEFORE.search(text, max(0, match.start() - 24), match.start()):
            continue
        take(match.end(), labelled=True, lower_ok=True)
    for match in _ROLE_LABEL.finditer(text):
        take(match.end(), labelled=True)
    for match in _TITLED.finditer(text):
        take(match.start(), labelled=True)
    spans.extend(_uncased_titled_spans(text))
    spans.extend(_framed_given_spans(text))
    spans.extend(_listed_spans(text))
    for pattern in (_CUE, _RELATIVE):
        for match in pattern.finditer(text):
            take(match.end(), labelled=False)
    for match in _INTRODUCED.finditer(text):
        # Leading words such as "Today" belong to the sentence; the name is what follows them.
        begin = match.start()
        for word in _WORD_RE.finditer(text, match.start(), match.end()):
            if _bare(word.group(0)) not in _NOT_NAME:
                begin = word.start()
                break
        else:
            continue
        take(begin, labelled=False)
    return spans


_TITLES_BEFORE = re.compile(rf"(?<![\w/])(?:(?:{_TITLE}|(?i:mr|mrs|mx|dr))\b\.?{_TITLE_GAP}){{1,4}}$")
_LOOK_BACK = 80  # characters before a name that can hold its titles and the word that introduces it
_PATIENT_TITLE = re.compile(r"(?i:mr|mrs|ms|miss|mx)\b")
# The unmarked names that are replaced. "Sister", "Nurse" and "Master" also begin named signs and tests.
_SEARCHED_TITLE = re.compile(r"(?:(?i:mr|mrs|ms|miss|mx|dr)|Doctor|Prof|PROF|Professor)\b")
_PERSON_BEFORE = re.compile(rf"\b(?i:patient|pt|client|{_RELATION})[ \t]*,?[ \t]+$")
_NAMED_THING_NEXT = re.compile(
    r"(?:['’]s)?[ \t]+(?:sign|syndrome|score|criteria|nodule|reflex|manoeuvre|maneuver|classification)\b", re.IGNORECASE
)
_DETERMINER_BEFORE = re.compile(r"\b(?i:the|a|an|this|that|my|our|his|her|their|your)[ \t]+$")


_JOINS_PEOPLE = re.compile(r"\s*(?:,|&|/|\band\b|\bor\b|\bwith\b|\bversus\b|\bvs\.?)\s*(?:(?:and|or)\s+)?", re.IGNORECASE)


def speak_of_the_patient(text: str) -> str:
    """The question as the search and ranking models read it: a person is "the patient".

    The ranking model scores a passage against the words of the question. No passage holds a patient's name,
    or the mark left where one was removed, and either drags every score under the inclusion threshold. Only a
    marked name, or one after a patient's or doctor's title, is replaced, so eponyms keep their wording. The
    medication rules read the clinician's own words instead.
    """
    if not text:
        return text
    def titles_before(start: int):
        return _TITLES_BEFORE.search(text, max(0, start - _LOOK_BACK), start)

    found = [(match.start(), match.end()) for match in re.finditer(re.escape(_NAME_MARK), text)]
    for start, end, _ in _name_spans(text):
        titles = titles_before(start)
        if titles and _SEARCHED_TITLE.match(titles.group(0)) and not _NAMED_THING_NEXT.match(text, end):
            found.append((start, end))
    people: List[List[int]] = []
    for start, end in sorted(found):
        titles = titles_before(start)
        start = titles.start() if titles else start
        if people and (start <= people[-1][1] or not text[people[-1][1] : start].strip()):
            people[-1][1] = max(people[-1][1], end)  # two marks or two readings of one name
        else:
            people.append([start, end])
    parts: List[str] = []
    done = 0
    for start, end in people:
        low = max(0, start - _LOOK_BACK)
        if _PERSON_BEFORE.search(text, low, start):  # "my patient Jane" needs no second noun
            parts.append(text[done:start].rstrip())
            done = end
            continue
        titled = text[start:end]
        clinician = _TITLES_RE.match(titled) and not _PATIENT_TITLE.match(titled)
        noun = "doctor" if clinician or titled[:3].lower() in ("dr ", "dr.") else "patient"
        # "Mr A and Mrs B" are two people, though both marks read the same.
        second = noun == "patient" and parts and parts[-1].lower().endswith("patient") and _JOINS_PEOPLE.fullmatch(text[done:start])
        if second:
            noun = "another patient"
        elif not _DETERMINER_BEFORE.search(text, low, start):
            noun = "the " + noun
        lead = text[low:start].rstrip()
        if (not lead and low == 0) or lead.endswith((".", "?", "!")):
            noun = noun[0].upper() + noun[1:]
        parts += [text[done:start], noun]
        done = end
    return "".join(parts) + text[done:]


def collect_identifiers(*texts: str) -> Tuple[str, ...]:
    """The words of every person's name that a label, title or sentence pattern shows in ``texts``.

    Read them from the whole chart, then pass them as ``known`` when the question or a cut-down chart is
    de-identified, so that "Can Margaret take ibuprofen?" loses the name the chart gave.
    """
    found = set()
    for text in texts:
        for _, _, words in _name_spans(unicodedata.normalize("NFC", text or "")):
            for word in words:
                word = re.sub(r"['’]s$", "", word.rstrip("."))
                for part in {word, *word.split("-")}:
                    bare = _bare(part)
                    if len(bare) > 1 and bare not in _NOT_NAME and bare not in _PARTICLES and not _is_clinical(part):
                        found.update((part, _unaccented(part)))
    return tuple(sorted(found, key=lambda item: (-len(item), item)))


def remove_known_names(text: str, known: Iterable[str]) -> str:
    """Remove names already known from the chart, in any case, except where the word is used clinically."""
    names = {str(item).strip().replace("’", "'").lower() for item in known if item and len(str(item).strip()) > 1}
    if not names:
        return text
    pattern = re.compile(
        r"(?<![\w\[])(?:" + "|".join(re.escape(n).replace("'", "['’]?") for n in sorted(names, key=lambda n: (-len(n), n))) + r")(?![^\W_])",
        re.IGNORECASE,
    )

    def replace(match: "re.Match[str]") -> str:
        word, bare = match.group(0), match.group(0).lower()
        if bare in _EPONYMS and (_EPONYM_USE.match(text, match.end()) or re.match(r"['’]s\b", text[match.end():])):
            return word
        if bare in _PROTECTED or len(bare) <= 2:
            before = text[:match.start()].rstrip(" \t")
            titled = re.search(rf"(?:{_TITLE}\.?|\[REDACTED_NAME\]|\b(?:{'|'.join(re.escape(n) for n in names)}))$", before, re.IGNORECASE)
            sentence_start = not before or before[-1] in ".!?:;\n-•"
            if not titled and (not word[0].isupper() or sentence_start or text[match.end():match.end() + 1] == "-"):
                return word
        return _NAME_MARK

    return pattern.sub(replace, text)


_MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?"
_YEAR = r"(?:19|20)\d{2}"
_NOT_DOSE = r"(?![\d/]|[ \t]*(?:mg|mcg|microg|g|ml|units?|iu|mmol|%|minutes?|mins?|hours?|days?|weeks?|months?|tablets?)\b)"
_DATE_WORDS = re.compile(
    rf"\b(?:{_DAY}[ \t]*(?:-|–|to|and)[ \t]*)?{_DAY}(?:[ \t]+of)?[ \t\-/.]*{_MONTH}\b\.?,?[ \t\-/]*(?:{_YEAR}|['’]\d{{2}})\b"
    rf"|\b{_MONTH}\.?[ \t]+{_DAY},?[ \t]+{_YEAR}\b",
    re.IGNORECASE,
)
# Without a year the month must be capitalised, so "may 10 minutes later" stays.
_DAY_MONTH = re.compile(
    rf"\b(?:{_DAY}[ \t]*(?:-|–|to)[ \t]*)?{_DAY}(?:[ \t]+of)?[ \t\-]+(?:{_MONTH}|{_MONTH.upper()})\b"
    rf"|\b{_MONTH}[ \t]+{_DAY}\b{_NOT_DOSE}"
)
_NUMERIC_DATE = re.compile(
    rf"(?<![\w./-])(?:{_YEAR}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])"
    rf"|(?:0?[1-9]|[12]\d|3[01])(?P<sep>[-/.])(?:0?[1-9]|[12]\d|3[01])(?P=sep){_YEAR}"
    r"|(?:0?[1-9]|[12]\d|3[01])/(?:0?[1-9]|[12]\d|3[01])/\d{2}"
    rf"|(?:0[1-9]|[12]\d|3[01])-(?:0[1-9]|1[0-2])-\d{{2}})(?![\d/]){_NOT_DOSE}"
)
# Next to an admission, discharge or birth label a month and year, or a day and month, is identifying too.
_EVENT = r"(?:admi(?:tted|ssion)|discharged?|separation|transferred|DOB|D\.O\.B\.?|date[ \t]+of[ \t]+(?:birth|admission|discharge)|born|(?:mon|tues|wednes|thurs|fri|satur|sun)day)"
_EVENT_DATE = re.compile(
    rf"(\b{_EVENT}(?:[ \t]+date)?(?:[ \t]*[:=\-][ \t]*|[ \t]+(?:on|in)[ \t]+|[ \t]+))"
    rf"(?:{_MONTH}[ \t]+{_YEAR}|\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?(?![\d/])(?![ \t]*(?:ago|later|post|after|course|of)\b))",
    re.IGNORECASE,
)

_STATES = (
    (r"VIC(?:TORIA)?", r"(?:3|8)\d{3}"), (r"NSW|New[ \t]+South[ \t]+Wales", r"[12]\d{3}"), (r"QLD|Queensland", r"[49]\d{3}"),
    (r"TAS(?:MANIA)?", r"7\d{3}"), (r"SA|South[ \t]+Australia", r"5\d{3}"), (r"WA|Western[ \t]+Australia", r"6\d{3}"),
    (r"NT|Northern[ \t]+Territory", r"0[89]\d{2}"), (r"ACT|Australian[ \t]+Capital[ \t]+Territory", r"(?:02\d{2}|26\d{2}|29\d{2})"),
)
_STATE_POSTCODE = "(?:" + "|".join(rf"(?:{state})[ \t,]+{code}" for state, code in _STATES) + r")(?![\d-])"
_STATE_ONLY = "(?:" + "|".join(state for state, _ in _STATES) + ")"
_PLACE = rf"{_CAP_RUN}{{0,3}}{_CAP}"
_SUBURB = re.compile(rf"(?:(?<![\w\[]){_PLACE},?[ \t]+)?\b(?i:{_STATE_POSTCODE})")
_STREET_TYPE = (
    r"(?:Street|St|Road|Rd|Avenue|Ave|Av|Crescent|Cres|Cr|Lane|Ln|Drive|Dr|Court|Crt|Ct|Place|Pl|Parade|Pde|Grove|Gr|Highway|Hwy|"
    r"Terrace|Tce|Close|Boulevard|Blvd|Bvd|Way|Circuit|Cct|Esplanade|Esp|Square|Sq|Mews|Rise|View|Walk|Loop|Quay|Row|Track|"
    r"Gardens|Gdns|Green|Hill|Ridge|Vista|Promenade|Broadway)"
)
_NUMBER = r"(?:(?:Unit|Flat|Apartment|Apt|Level|Lot|Shop|U)[ \t]*\d+[A-Za-z]?[ \t,/]+)?\d+[A-Za-z]?(?:[ \t]*[/-][ \t]*\d+[A-Za-z]?)?"
_AFTER_STREET = rf"(?:,?[ \t]+{_PLACE})?(?:,?[ \t]+(?i:{_STATE_ONLY})\b)?(?:,?[ \t]+\d{{4}}\b)?"
_NOT_STREET = r"(?:Minutes?|Mins?|Hours?|Days?|Weeks?|Months?|Years?|Metres?|Meters?|Step|Point|Lead)\b"
_STREET = re.compile(
    rf"\b{_NUMBER},?[ \t]+(?!{_NOT_STREET})(?:(?:The[ \t]+)?{_UP}{_LETTER}{{2,}}(?:['’\-]{_LETTER}+)*[ \t]+|St\.?[ \t]+){{1,3}}{_STREET_TYPE}\b\.?"
    rf"(?P<rest>{_AFTER_STREET})"
    r"|\b\d+[a-z]?[ \t]+(?!(?i:minutes?|mins?|hours?|days?|weeks?|months?|years?)\b)[a-z]{3,}[ \t]+(?:street|avenue|crescent|parade|highway|esplanade)\b"
)
_PO_BOX = re.compile(r"\b(?:G?P\.?[ \t]?O\.?|Locked)[ \t]+(?:Box|Bag)[ \t]+\d+", re.IGNORECASE)
# The value of a labelled place ends at the postcode, the next "Label:", a wide gap, a full stop or the line end.
_PLACE_LABEL = re.compile(
    r"\b(?P<label>(?:(?:home|street|postal|residential|mailing|current)[ \t]+)?address|suburb|town|city|post[ \t]?code|"
    r"hospital|facility|practice|clinic|pharmacy|nursing[ \t]+home)(?:[ \t]+name)?[ \t]*[:=](?![ \t]*(?:\[|nil\b|none\b|unknown\b|not\b|as\b|no\b))[ \t]*"
    r"(?P<value>(?=\S)[^\n;]{2,}?)"
    r"(?=[ \t]{2,}|[ \t]*\n|[ \t]*;|\.(?:[ \t]|$)|[ \t]*$|[ \t]+(?:[A-Z][\w']*[ \t]+){0,1}(?:[\w']+[ \t]+){0,2}[\w']+[ \t]*:)",
    re.IGNORECASE,
)
_LIVES = re.compile(
    rf"\b((?i:lives?|living|resides?|residing|resident|moved|relocated|home)(?:[ \t]+(?!(?i:in|at|of|from|to)\b)[a-z]+){{0,3}}[ \t]+(?:in|at|of|from|to|near)[ \t]+)({_PLACE})"
)
_FACILITY_TYPE = (
    r"(?:Hospital|Health[ \t]+(?:Service|Centre|Center|Network|Care)|Healthcare|Medical[ \t]+(?:Cent(?:re|er)|Practice|Clinic)|"
    r"(?:Family|General|Group)[ \t]+Practice|Clinic|Nursing[ \t]+Home|Aged[ \t]+Care|Retirement[ \t]+Village|Hospice|Infirmary|"
    r"Pharmacy|Chemist|Day[ \t]+Surgery|Specialist[ \t]+Centre|Pathology|Radiology|Imaging)"
)
_FACILITY = re.compile(
    rf"(?<![\w\[])(?P<lead>(?:{_CAP}\.?[ \t]+(?:(?:of|the|and|for|&)[ \t]+)*){{1,5}}){_FACILITY_TYPE}\b(?:[ \t]+(?:for|of)[ \t]+(?:Sick[ \t]+)?{_CAP})?(?![ \t]+(?i:score|scale|anxiety|criteria))"
)
_WENT_TO = re.compile(
    rf"\b((?i:admitted|transferred|presented|discharged|referred|admission|transfer|presentation|inpatient|outpatient|attends|attended)[ \t]+(?:back[ \t]+)?(?:to|from|at)[ \t]+(?:the[ \t]+)?)({_PLACE})"
)

_THEN_TO = re.compile(rf"(\[REDACTED_FACILITY\][ \t]+to[ \t]+)({_PLACE})")
_SAINT = re.compile(rf"(?<![\w\[])(?:St\.?|Saint|Mt|Mount)[ \t]+{_CAP}['’]s\b(?![ \t]+[Ww]ort)")

_ID_LABEL = (
    r"(?:MRN|URN|UR|IHI|CRN|DVA|medicare|patient[ \t]+(?:id|identifier)|NHI|"
    r"(?:hospital|record|medical[ \t]+record|unit[ \t]+record|admission|episode|encounter|accession|visit|prov(?:ider)?|prescriber|"
    r"healthcare[ \t]+identifier|pension(?:er)?|concession|health[ \t]+fund|membership|driver['’]?s?[ \t]+licen[cs]e|passport|claim|policy)[ \t]+(?:number|no\b\.?|id|\#))"
)
_ID = re.compile(
    rf"\b{_ID_LABEL}(?:[ \t]+(?:card|file|number|no\b\.?|id|identifier|\#))*[ \t]*[:#=\-]*[ \t]*"
    r"(?:8003(?:[ \-]?\d{4}){3}|\d{4}[ \-]?\d{5}[ \-]?\d(?:[ ]?[/\-][ ]?\d)?(?![\d])|\d{3}(?:[ ]\d{3}){1,2}(?!\d)|(?=[A-Z0-9\-]*\d)(?!\d{1,3}-(?:year|yr|yo|day|week|month))[A-Z0-9\-/]{4,})",
    re.IGNORECASE,
)
_LABELLED_PHONE = re.compile(r"(\b(?:phone|ph|mobile|mob|tel|telephone|fax|contact[ \t]+(?:number|no\.?)|home|work)[ \t]*[:.#][ \t]*)\+?\(?\d[\d \t()\-]{4,}\d\b", re.IGNORECASE)


def _redact_id(match: "re.Match[str]") -> str:
    """The shared rule also takes "Patient: 67-year-old" and "Patient: presents" as a record number."""
    value = re.split(r"[:#]", match.group(0), maxsplit=1)[-1].strip()
    if re.match(r"(?i)patient\s*[:#]", match.group(0)) and (not any(ch.isdigit() for ch in value) or re.match(r"(?i)\d{1,3}-?(?:year|yr|yo|day|week|month|[mf]\b)", value)):
        return match.group(0)
    return "[REDACTED_PATIENT_ID]"


def _split_place(run: str) -> Tuple[str, str]:
    """(leading ordinary words, the place) of a capitalised run; the place is empty when all of it is generic."""
    words = list(re.finditer(r"\S+", run))
    for index, word in enumerate(words):
        bare = _bare(word.group(0).strip(","))
        if bare in _NOT_NAME or bare in ("the", "of", "and", "for"):
            continue
        rest = [w.group(0).strip(",") for w in words[index:]]
        if all(_is_clinical(w) or _bare(w) in _NOT_NAME or _bare(w) in ("of", "the", "and", "for", "&") for w in rest):
            return run, ""
        return run[: word.start()], run[word.start():]
    return run, ""


def _redact_facility(match: "re.Match[str]") -> str:
    lead, place = _split_place(match.group("lead"))
    named_for = re.search(r"(?:Hospital|Hospice)[ \t]+(?:for|of)[ \t]+", match.group(0))
    if not place and not named_for:
        return match.group(0)
    return ("" if not place else lead) + "[REDACTED_FACILITY]"


def _redact_visited(match: "re.Match[str]") -> str:
    lead, place = _split_place(match.group(2))
    return match.group(0) if not place or lead else f"{match.group(1)}[REDACTED_FACILITY]"


def _redact_lives(match: "re.Match[str]") -> str:
    lead, place = _split_place(match.group(2))
    return match.group(0) if not place or lead else f"{match.group(1)}[REDACTED_ADDRESS]"


def _redact_place_label(match: "re.Match[str]") -> str:
    value = match.group("value")
    if "[REDACTED" in value and not re.sub(r"\[REDACTED_\w+\]|[\s,.]", "", value):
        return match.group(0)
    if re.search(r"(?i)e-?mail[ \t]+$", match.string[max(0, match.start() - 8): match.start()]):
        return match.group(0)
    mark = "[REDACTED_ADDRESS]" if re.search(r"(?i)address|suburb|town|city|code", match.group("label")) else "[REDACTED_FACILITY]"
    return match.group(0)[: match.start("value") - match.start()] + mark


_ADDRESS_NEXT = re.compile(r",?[ \t]+(?:of|from|at)[ \t]+\[REDACTED_ADDRESS\]")
_ASKED_ABOUT = re.compile(r"\b(?:can|could|should|may|will|would|does|did)[ \t]+$", re.IGNORECASE)
_PERSON_VERB = re.compile(r"[ \t]+(?:take|receive|drink)\b")


def _redact_unlabelled_given_names(text: str) -> str:
    """Redact a capitalised given name that has no label, title or sentence cue.

    The next words go too only when the sentence shows they are a surname: a particle ("van der"), an
    address right after ("... of 5 High Street") or a person as the subject ("Can ... take"). A capitalised
    word alone may as well be a brand ("Give Thomas Clexane"), and losing the medicine is worse.
    """
    particles = "|".join(sorted(_PARTICLES))
    surname = re.compile(rf"(?:[ \t]+(?:{particles}))*[ \t]+({_CAP})")
    out, done = [], 0
    for match in re.finditer(rf"\b{_UP}{_LETTER}{{2,}}\b", text):
        word = match.group(0)
        bare = _bare(word)
        if match.start() < done or _unaccented(bare) not in _GIVEN_NAME or bare in _NOT_NAME or _is_clinical(word):
            continue
        end = match.end()
        particle = False
        for _ in range(2):  # a middle name and a surname
            follows = surname.match(text, end)
            # Abbreviations (INR), clinical words and ordinary words are not part of the name.
            if not follows or follows.group(1).isupper():
                break
            if _bare(follows.group(1)) in _NOT_NAME or _is_clinical(follows.group(1)):
                break
            particle = (
                particle
                or follows.start(1) - follows.start() > 1
                or _unaccented(_bare(follows.group(1))) in _PARTICLES
                or bool(_PREFIXED_SURNAME.match(follows.group(1)))  # "Al-Zahra", "D'Angelo"; not "Al-hydroxide"
            )
            end = follows.end()
        if end > match.end() and not (
            particle
            or _ADDRESS_NEXT.match(text, end)
            or (_ASKED_ABOUT.search(text, max(0, match.start() - 8), match.start()) and _PERSON_VERB.match(text, end))
        ):
            end = match.end()
        tail = re.match(rf"-{_UP}[a-zà-ž]+(?![\w-])", text[end:])  # "Wei-Lin", not the cell line "MIA-PaCa-2"
        if tail:
            end += tail.end()
        out += [text[done : match.start()], _NAME_MARK]
        done = end
    return "".join(out) + text[done:]


def deidentify_patient_text(text: str, known: Iterable[str] = ()) -> str:
    """Remove identifiers from patient text before it goes to a hosted model.

    ``known`` is ``collect_identifiers(<the whole chart>)``. Names shown in ``text`` itself are always
    used. This lowers the risk of re-identification; it does not make the text anonymous (module docstring).
    """
    if not text:
        return text
    out = unicodedata.normalize("NFC", text)
    names = {*known, *collect_identifiers(out)}
    # Names first, while their labels and titles are intact. Overlapping finds are merged.
    spans: List[List[int]] = []
    for begin, end, _ in sorted(_name_spans(out)):
        if spans and begin <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([begin, end])
    for begin, end in reversed(spans):
        out = out[:begin] + _NAME_MARK + out[end:]
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)
    out = _ID.sub("[REDACTED_PATIENT_ID]", out)
    out = _LABELLED_PHONE.sub(r"\1[REDACTED_PHONE]", out)
    out = _EVENT_DATE.sub(r"\1[REDACTED_DATE]", out)
    for pattern in (_DATE_WORDS, _NUMERIC_DATE, _DAY_MONTH):
        out = pattern.sub("[REDACTED_DATE]", out)
    out = _STREET.sub("[REDACTED_ADDRESS]", out)
    out = _PO_BOX.sub("[REDACTED_ADDRESS]", out)
    out = _SUBURB.sub("[REDACTED_ADDRESS]", out)
    out = _FACILITY.sub(_redact_facility, out)
    out = _PLACE_LABEL.sub(_redact_place_label, out)
    out = _SAINT.sub("[REDACTED_FACILITY]", out)
    out = _WENT_TO.sub(_redact_visited, out)
    out = _THEN_TO.sub(_redact_visited, out)
    out = _LIVES.sub(_redact_lives, out)
    # Known names after places: "Hale Street" goes as an address, not as "[REDACTED_NAME] Street".
    out = remove_known_names(out, names)
    out = _redact_unlabelled_given_names(out)
    # Then the shared rules, so nothing they remove is missed.
    out = _MRN_RE.sub(_redact_id, out)
    out = _PHONE_RE.sub(_redact_phone, out)
    out = _DOB_RE.sub("[REDACTED_DOB]", out)
    return re.sub(r"\[REDACTED_NAME\](?:[ \t,\-]+\[REDACTED_NAME\])+", _NAME_MARK, out)
