"""Prompt for the hosted yes/no decision (FreeRouter Decisions API, ADR 0006).

The wording below is what the 12 December 2026 probe measured (fr-decider, 173 BioASQ yes/no
questions, 112 of 122 decisive answers right). Changing it changes the release stamp's prompt hash,
and the decision should be re-measured before release.
"""

PASSAGES = 6
PASSAGE_CHARS = 600

INSTRUCTIONS = (
    "Judge the claim the yes/no question assumes, using only the evidence. Many questions assume "
    "something the evidence shows is false or not established; do not assume the claim is true "
    "because the passages discuss the topic."
)

CHOICES = [
    {"value": "supports", "description": "The evidence shows the claim in the question is true"},
    {"value": "refutes", "description": "The evidence shows the claim is false, or that the effect was not found"},
    {"value": "mixed", "description": "The passages disagree"},
    {"value": "not_addressed", "description": "No passage tests the claim"},
]

# Added to the local model's answer prompt. The 7B followed a stance note closely in the premise
# probe, so the decision is passed as an instruction, not a hint.
GUIDANCE = {
    "yes": (
        "\n\nAn independent check of the evidence judged that it supports the claim in the question. "
        "Begin the answer with 'Yes', then explain what the passages show."
    ),
    "no": (
        "\n\nAn independent check of the evidence judged that it does not support the claim in the "
        "question: the claim is false or not shown. Begin the answer with 'No', then explain what the "
        "passages show."
    ),
    None: (
        "\n\nAn independent check found that the passages do not settle the question. Do not begin "
        "with 'Yes' or 'No'. Say that the evidence shown does not settle it, then summarise what the "
        "passages do show."
    ),
}

# Story S-verdict-3: the second request when the written answer contradicted the decision. The
# model rewrites from the same passages; the answer is then grounded and claim-checked again.
REPAIR = {
    "yes": (
        "Your answer contradicts the independent check, which judged that the evidence supports the "
        "claim in the question. Write the answer again in the same JSON form. Begin the answer with "
        "'Yes', then explain only what the passages show."
    ),
    "no": (
        "Your answer contradicts the independent check, which judged that the evidence does not "
        "support the claim in the question: the claim is false or not shown. Write the answer again "
        "in the same JSON form. Begin the answer with 'No', then explain only what the passages show."
    ),
    None: (
        "Your answer gives a verdict, but the independent check found that the passages do not "
        "settle the question. Write the answer again in the same JSON form. Do not begin with 'Yes' "
        "or 'No'. Say that the evidence shown does not settle it, then summarise what the passages show."
    ),
}
