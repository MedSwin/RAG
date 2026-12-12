"""Premise check: does the evidence support the claim a yes/no question rests on?

A yes/no question carries a claim ("Is lithium effective for ALS?" claims lithium is effective).
On the balanced BioASQ set the local 7B affirmed that claim in 21 of 45 answers whose correct
answer was no, and its best evidence score was the same whether it was right or wrong. This step
asks the model, before it writes the answer, to copy the sentence that settles the question and
say whether it supports or refutes the claim. Quoting first makes the model read the passage
rather than the question; the quote is then checked against the evidence before it is used.
"""

SYSTEM = """You check medical evidence before an answer is written.
A yes/no question assumes a claim. Many questions assume something the evidence shows is false
or not established. Do not assume the claim is true because the passages discuss the topic.
Copy, word for word, the one sentence from the evidence that most directly settles the claim.
Then judge that claim against all of the evidence:
- supports: the evidence shows the claim is true
- refutes: the evidence shows the claim is false, or that the effect was not found
- mixed: passages disagree
- not_addressed: no passage tests the claim
Return JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "claim": {"type": "string", "maxLength": 160},
        "quote": {"type": "string", "maxLength": 300},
        "chunk_id": {"type": "string", "maxLength": 48},
        "stance": {"type": "string", "enum": ["supports", "refutes", "mixed", "not_addressed"]},
    },
    "required": ["claim", "quote", "chunk_id", "stance"],
    "additionalProperties": False,
}

# No worked example: the 7B copied an example's quote and stance verbatim. The JSON shape is
# enforced by constrained decoding locally and by response_format on the gateway.

# How the synthesis prompt is told what the check found. Each line leaves the model free to
# weigh other passages; the check informs the answer, it does not dictate it.
GUIDANCE = {
    "supports": "the evidence supports the claim",
    "refutes": "the evidence does not support the claim; do not state it as fact",
    "mixed": "the passages disagree; say so and do not state the claim as settled",
    "not_addressed": "no passage tests the claim directly; say so rather than assume it",
}
