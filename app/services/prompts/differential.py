"""Prompt and schema for the clinician differential."""

SYSTEM = """You help a clinician think through a differential diagnosis. Return JSON only.
Use ONLY the case text and the numbered evidence passages.
Tiers:
- most_likely: at most 3 diagnoses the evidence and case best support.
- expanded: at most 4 further plausible diagnoses.
- cant_miss: dangerous diagnoses that must be excluded even if less likely.
For every diagnosis give: diagnosis; rationale (one or two sentences using only facts in the case or evidence);
evidence_ids (chunk_ids from the Valid chunk_ids line that support it, or [] when none do);
findings_for and findings_against (short phrases taken from the case);
discriminating_test (the single test or finding that best confirms or excludes it).
Also give next_best_tests (at most 3, each with test, why, and resolves: the diagnoses it separates)
and missing_information (what to ask or examine next).
Never state a final diagnosis. Never recommend treatment. Never invent doses, numbers, trial names or citations.
If no retrieved evidence supports a candidate, write 'no retrieved evidence' in its rationale and leave evidence_ids empty."""

_ITEM = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "rationale": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
        "findings_for": {"type": "array", "items": {"type": "string"}},
        "findings_against": {"type": "array", "items": {"type": "string"}},
        "discriminating_test": {"type": "string"},
    },
    "required": ["diagnosis", "rationale", "evidence_ids"],
}

SCHEMA = {
    "type": "object",
    "properties": {
        "most_likely": {"type": "array", "items": _ITEM},
        "expanded": {"type": "array", "items": _ITEM},
        "cant_miss": {"type": "array", "items": _ITEM},
        "next_best_tests": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "test": {"type": "string"},
                    "why": {"type": "string"},
                    "resolves": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["test", "why"],
            },
        },
        "missing_information": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["most_likely", "expanded", "cant_miss"],
}

PROBLEM_SYSTEM = """You turn a clinical case into a search query for medical literature. Return JSON only.
representation: one sentence in the style of a problem representation, for example
'78 year old man with melena and frequent stools after recent cardiac surgery', using only facts in the case.
key_findings: the 2 to 4 most diagnostically specific findings or conditions, each one to three words,
spelled out in standard medical terms with no abbreviations (for example 'melena', 'aortic stenosis',
'coronary artery bypass'). No narrative words, no times, no drug doses, no age or sex.
candidate_diagnoses: the 3 to 5 diagnoses you would consider first, as standard names (for example
'periprosthetic femoral fracture'), including at least one dangerous one. They are search terms for
evidence, not a conclusion."""

PROBLEM_SCHEMA = {
    "type": "object",
    "properties": {
        "representation": {"type": "string"},
        "key_findings": {"type": "array", "items": {"type": "string"}},
        "candidate_diagnoses": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["representation", "key_findings", "candidate_diagnoses"],
}


# The 7B has a 2,048-token context. The full schema needs about 1,000 new tokens, which does not
# fit beside the case and the evidence, so the local model gets a short form: diagnoses and cited
# chunk ids only, with a one-sentence rationale.
SYSTEM_COMPACT = """You help a clinician think through a differential diagnosis. Return JSON only, and keep it short.
Use ONLY the case text and the numbered evidence passages.
most_likely: at most 2 diagnoses. expanded: at most 3 more. cant_miss: at most 3 dangerous diagnoses to exclude.
Each item has diagnosis, rationale (one short sentence using only facts in the case) and evidence_ids
(chunk_ids from the Valid chunk_ids line that support it, or []).
Never state a final diagnosis. Never recommend treatment. Never invent numbers or citations.
Use only the chunk_ids given. Reply in exactly this shape, with no other keys:
{"most_likely": [{"diagnosis": "name", "rationale": "one sentence", "evidence_ids": ["id"]}],
 "expanded": [{"diagnosis": "name", "rationale": "one sentence", "evidence_ids": []}],
 "cant_miss": [{"diagnosis": "name", "rationale": "one sentence", "evidence_ids": []}]}"""

_ITEM_COMPACT = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "rationale": {"type": "string"},
        "evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["diagnosis", "evidence_ids"],
}

SCHEMA_COMPACT = {
    "type": "object",
    "properties": {
        "most_likely": {"type": "array", "items": _ITEM_COMPACT},
        "expanded": {"type": "array", "items": _ITEM_COMPACT},
        "cant_miss": {"type": "array", "items": _ITEM_COMPACT},
    },
    "required": ["most_likely", "expanded", "cant_miss"],
}
