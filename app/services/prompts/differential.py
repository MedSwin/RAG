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
