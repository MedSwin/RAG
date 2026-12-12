# 0006. Yes/no verdicts from a hosted decision model; the local model still writes

Status: Accepted (12 December 2026, decided by the product owner). Amends ADR 0001.

## Context
The local MedSwin 7B's yes/no judgement is near chance. On the balanced 200 BioASQ yes/no questions it was right in 0.588 of answered questions, with a yes bias. Asked to quote the evidence and state its stance first, it was right in 19 of 34 (the premise check, now off). Prompting did not fix it.

FreeRouter's Decisions API (`POST /v1/decisions`, model `fr-decider`) returns a probability for each option instead of free text. On the same questions and the same evidence (173 questions with evidence), it was right in 112 of 122 decisive answers (0.918), and in 104 of 110 when its chosen option had probability 0.8 or more. On the 51 it did not call, both it and the 7B were at chance.

## Decision
- For a general yes/no question, `fr-decider` decides whether the evidence supports or refutes the question's claim. At probability 0.8 or more the verdict is yes or no; below that, or when it finds the evidence mixed or silent, the verdict is withheld and the answer says the evidence does not settle the question.
- The local 7B still writes the whole answer. Its prompt is told the decision and how to begin.
- When the written answer still opens with the opposite verdict (or with a verdict when the decision did not settle it), the model is asked once more with the decision stated, and the rewrite goes through the same grounding and claim checks. If it still contradicts the decision, the answer is withheld. The trace shows the first answer as a removed sentence with reason `contradicts_decision`, and `decision_check.repair` says `repaired` or `withheld` (story S-verdict-3, added 12 December 2026).
- What leaves the machine: the question and up to six evidence passages (600 characters each), PHI-redacted. Questions that carry the patient chart, and evidence that includes chart passages, are not sent; the local model decides those alone.
- If the call fails, the local model decides alone and `degraded_mode.decision` is set. Without a FreeRouter key the step is off, and the release stamp says `decision: off`.
- The release stamp records the decision model and threshold; the trace records each decision as `decision.yes_no` with the model that answered.

This is the one exception to ADR 0001: the decision model returns probabilities over fixed options, not clinical text, and the product owner accepted the cross-border disclosure of redacted, non-patient question text and literature passages (Australian Privacy Principle 8) on 12 December 2026.

## Consequences
- Yes/no accuracy should rise from near chance to about 0.9 on general questions, measured end to end on the balanced 200 before release (`decision_accuracy`, `decision_text_agreement` and `verdicts_withheld` in `scripts/eval_quality.py`).
- Answers depend on FreeRouter's availability and on which model `fr-decider` routes to (Gemini 3.5 Flash-Lite and gpt-oss-120b in the probe). The resolved model is in the trace; a routing change can change behaviour without a code change.
- Patient-specific yes/no questions keep the local model's weaker judgement.
- Tests: `tests/test_decision_model.py`.
