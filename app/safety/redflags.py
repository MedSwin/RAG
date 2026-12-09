"""Deterministic must-not-miss checklist for the differential mode.

DXplain ranks by harm-if-missed as well as likelihood, and Glass Health lists a separate
"can't miss" tier. A language model cannot be relied on to raise a rare, lethal cause, so these
reminders come from a fixed table that fires on the wording of the presentation, exactly as the
drug-interaction rules fire on drug names. They do not need retrieved evidence and they never
state that a patient has the condition. They prompt the clinician to rule it out.

STATUS: DRAFT. The entries follow the standard emergency-medicine must-not-miss lists for each
presentation, but they have not been reviewed by a clinical safety officer. Review and sign-off
are required before any clinical use. ``REVIEWED`` stays False until that happens and is returned
with every alert.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

REVIEWED = False
SOURCE = "MedSwin must-not-miss checklist (draft, not clinically reviewed)"


@dataclass(frozen=True)
class RedFlagRule:
    rule_id: str
    presentation: str
    # Every group must match; a group matches when any of its patterns does.
    all_of: Tuple[Tuple[str, ...], ...]
    diagnoses: Tuple[Tuple[str, str], ...]


def _r(rule_id: str, presentation: str, all_of: Sequence[Sequence[str]], diagnoses: Sequence[Tuple[str, str]]) -> RedFlagRule:
    return RedFlagRule(rule_id, presentation, tuple(tuple(g) for g in all_of), tuple(diagnoses))


_CHEST = (r"chest (?:pain|pressure|tightness|discomfort)", r"\bangina\b", r"retrosternal")
_DYSPNOEA = (r"short(?:ness)? of breath", r"dyspn(?:o)?ea", r"breathless\w*", r"difficulty breathing")
_ABDO = (r"abdominal pain", r"\bbelly pain\b", r"stomach pain", r"epigastric pain", r"flank pain")
_HEADACHE = (r"headache", r"head pain")
_FEVER = (r"\bfever\w*", r"\bpyrexi\w*", r"temperature of 3[89]")
_PREG = (r"\bpregnan\w*", r"\bgestation\w*", r"weeks pregnant", r"missed (?:period|menses)")

RULES: Tuple[RedFlagRule, ...] = (
    _r("rf-chest-pain", "chest pain", [_CHEST], [
        ("Acute coronary syndrome", "time-critical; ECG and troponin"),
        ("Pulmonary embolism", "especially with pleuritic pain, tachycardia, hypoxia or risk factors"),
        ("Aortic dissection", "tearing pain, pulse or blood-pressure differential, wide mediastinum"),
        ("Tension pneumothorax", "unilateral absent breath sounds, haemodynamic compromise"),
        ("Oesophageal rupture", "after vomiting or instrumentation"),
        ("Pericardial tamponade", "hypotension, raised JVP, muffled heart sounds"),
    ]),
    _r("rf-dyspnoea", "shortness of breath", [_DYSPNOEA], [
        ("Pulmonary embolism", "sudden onset, pleuritic pain, risk factors"),
        ("Acute coronary syndrome or acute heart failure", "orthopnoea, oedema, chest pain"),
        ("Tension pneumothorax", "unilateral signs, trauma or ventilation"),
        ("Anaphylaxis", "recent exposure, urticaria, wheeze, hypotension"),
        ("Severe asthma or COPD exacerbation", "silent chest, exhaustion"),
        ("Pneumonia with sepsis", "fever, productive cough, hypoxia"),
    ]),
    _r("rf-thunderclap", "sudden severe headache", [_HEADACHE, (r"thunderclap", r"worst headache", r"sudden(?:ly)? onset", r"sudden severe")], [
        ("Subarachnoid haemorrhage", "CT head, then lumbar puncture or CT angiography per local pathway"),
        ("Intracerebral haemorrhage", "focal deficit, reduced consciousness"),
        ("Cerebral venous sinus thrombosis", "pregnancy or postpartum, thrombophilia"),
    ]),
    _r("rf-meningism", "headache with fever or neck stiffness", [_HEADACHE, (r"neck stiffness", r"stiff neck", r"photophobia", r"meningis\w*", r"non-?blanching", r"petechia\w*", r"purpur\w*")], [
        ("Bacterial meningitis", "do not delay antibiotics for imaging when suspicion is high"),
        ("Meningococcal septicaemia", "non-blanching rash, shock"),
        ("Herpes simplex encephalitis", "altered behaviour, seizures"),
    ]),
    _r("rf-gca", "headache with visual or jaw symptoms in older adults", [_HEADACHE, (r"jaw claudication", r"visual (?:loss|disturbance)", r"temporal (?:artery|tenderness)", r"scalp tenderness")], [
        ("Giant cell arteritis", "urgent ESR/CRP; steroids should not wait for biopsy when suspected"),
    ]),
    _r("rf-abdo-pain", "abdominal pain", [_ABDO], [
        ("Ruptured or leaking abdominal aortic aneurysm", "older adults, hypotension, pulsatile mass"),
        ("Mesenteric ischaemia", "pain out of proportion to examination, atrial fibrillation"),
        ("Bowel obstruction or perforation", "distension, vomiting, peritonism"),
        ("Appendicitis", "migratory right iliac fossa pain"),
        ("Ectopic pregnancy", "any person who could be pregnant, with pain or bleeding"),
    ]),
    _r("rf-ectopic", "pregnancy with pain or bleeding", [_PREG, (r"bleeding", r"abdominal pain", r"pelvic pain", r"shoulder tip", r"collapse")], [
        ("Ectopic pregnancy", "haemodynamic instability may follow rupture"),
        ("Placental abruption", "third trimester, painful bleeding, tense uterus"),
        ("Miscarriage with haemorrhage", "heavy bleeding, tachycardia"),
    ]),
    _r("rf-syncope", "syncope or collapse", [(r"syncop\w*", r"collapse[d]?", r"blackout", r"faint(?:ed|ing)", r"loss of consciousness")], [
        ("Arrhythmia including complete heart block", "ECG, exertional or palpitation prodrome"),
        ("Pulmonary embolism", "dyspnoea, tachycardia, hypoxia"),
        ("Acute blood loss, including gastrointestinal bleeding or ruptured aneurysm", "pallor, melaena, anticoagulants"),
        ("Aortic stenosis or hypertrophic cardiomyopathy", "exertional syncope, murmur"),
        ("Subarachnoid haemorrhage", "headache with collapse"),
    ]),
    _r("rf-back-pain", "back pain with neurological or systemic features", [(r"back pain",), (r"saddle", r"urinary retention", r"bladder", r"bowel (?:incontinence|dysfunction)", r"leg weakness", r"bilateral", r"fever", r"cancer", r"intravenous drug", r"immunosuppress\w*")], [
        ("Cauda equina syndrome", "saddle anaesthesia, retention, bilateral symptoms; emergency MRI"),
        ("Spinal epidural abscess or vertebral infection", "fever, injecting drug use, immunosuppression"),
        ("Spinal metastasis with cord compression", "known cancer, progressive weakness"),
    ]),
    _r("rf-leg-swelling", "unilateral leg swelling or calf pain", [(r"(?:unilateral|one|left|right) (?:leg|calf)", r"calf (?:pain|swelling|tenderness)", r"leg swelling")], [
        ("Deep vein thrombosis", "risk factors, immobility, malignancy; with chest symptoms consider pulmonary embolism"),
    ]),
    _r("rf-stroke", "focal neurological deficit", [(r"facial droop", r"face droop", r"slurred speech", r"dysphasia", r"aphasia", r"unilateral weakness", r"hemipar\w*", r"sudden (?:loss of vision|weakness|numbness)", r"arm weakness")], [
        ("Acute stroke or intracerebral haemorrhage", "time-critical; establish last-known-well and image urgently"),
        ("Hypoglycaemia", "check capillary glucose first"),
        ("Todd paresis after seizure", "witnessed seizure"),
    ]),
    _r("rf-dka", "vomiting or abdominal pain in a person with diabetes", [(r"diabet\w*", r"\bT1DM\b", r"\bT2DM\b", r"insulin"), (r"vomit\w*", r"abdominal pain", r"polyuria", r"polydipsia", r"kussmaul", r"fruity")], [
        ("Diabetic ketoacidosis", "capillary ketones and venous gas"),
        ("Hyperosmolar hyperglycaemic state", "older adults, marked dehydration"),
        ("Sepsis as the precipitant", "look for a source"),
    ]),
    _r("rf-confusion", "acute confusion or altered mental state", [(r"confus\w*", r"altered mental", r"delirium", r"drowsy", r"reduced (?:consciousness|GCS)", r"agitat\w*")], [
        ("Hypoglycaemia", "check capillary glucose first"),
        ("Sepsis or meningoencephalitis", "fever, source, neck stiffness"),
        ("Intracranial haemorrhage", "head injury, anticoagulants, headache"),
        ("Overdose or poisoning", "paracetamol and opioids are common; ask and check levels"),
        ("Wernicke encephalopathy", "alcohol use, malnutrition; give thiamine early"),
    ]),
    _r("rf-febrile-immunocompromised", "fever in an immunocompromised or neutropenic patient", [_FEVER, (r"neutropeni\w*", r"chemotherapy", r"immunosuppress\w*", r"transplant", r"HIV", r"asplen\w*")], [
        ("Neutropenic or overwhelming sepsis", "treat as an emergency; local febrile-neutropenia pathway"),
    ]),
    _r("rf-red-eye", "painful red eye with visual symptoms", [(r"red eye", r"eye pain", r"painful eye"), (r"vision (?:loss|blur\w*)", r"blurred vision", r"halos", r"visual (?:loss|disturbance)", r"nausea")], [
        ("Acute angle-closure glaucoma", "same-day ophthalmology"),
        ("Orbital cellulitis or endophthalmitis", "fever, proptosis, reduced eye movement"),
    ]),
    _r("rf-testicular", "acute scrotal or testicular pain", [(r"testic\w*", r"scrotal", r"scrotum", r"groin pain")], [
        ("Testicular torsion", "surgical emergency; salvage falls after about six hours"),
    ]),
    _r("rf-gi-bleed", "haematemesis or melaena", [(r"haematemesis", r"hematemesis", r"melaena", r"melena", r"vomit\w* blood", r"black (?:tarry )?stools?", r"rectal bleeding")], [
        ("Major upper gastrointestinal haemorrhage", "resuscitate; oesophageal varices if liver disease"),
    ]),
)


_NEGATION = re.compile(
    r"\b(?:no|not|nil|denies|denied|denying|without|negative for|absent|free of|ruled out|no history of|no evidence of)\b"
    r"(?:\W+\w+){0,3}\W*$",
    re.I,
)


def _present(pattern: str, body: str) -> bool:
    """True when the pattern appears in the text and at least one match is not negated.

    "No head trauma or loss of consciousness" must not raise a syncope reminder.
    """
    for match in re.finditer(pattern, body, re.I):
        if not _NEGATION.search(body[max(0, match.start() - 40) : match.start()]):
            return True
    return False


def check_red_flags(text: str) -> List[Dict[str, object]]:
    """Return the must-not-miss reminders whose wording appears in ``text``."""
    body = text or ""
    alerts: List[Dict[str, object]] = []
    for rule in RULES:
        if all(any(_present(p, body) for p in group) for group in rule.all_of):
            alerts.append(
                {
                    "rule_id": rule.rule_id,
                    "presentation": rule.presentation,
                    "diagnoses": [{"diagnosis": d, "why": why} for d, why in rule.diagnoses],
                    "source": SOURCE,
                    "reviewed": REVIEWED,
                }
            )
    return alerts


def merge_alerts(alerts: Sequence[Dict[str, object]]) -> List[Dict[str, str]]:
    """One line per distinct diagnosis across alerts, keeping the first reason."""
    seen: Dict[str, Dict[str, str]] = {}
    for alert in alerts:
        for item in alert["diagnoses"]:  # type: ignore[index]
            name = item["diagnosis"]
            if name not in seen:
                seen[name] = {"diagnosis": name, "why": item["why"], "rule_id": str(alert["rule_id"])}
    return list(seen.values())
