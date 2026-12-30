# 0006. Yes/no verdicts from a hosted decision model; the local model still writes

Status: Accepted (12 December 2026, decided by the product owner). Amends ADR 0001. Amended 13 December 2026 (patient fact list, below).

## Context
The local MedSwin 7B's yes/no judgement is near chance. On the balanced 200 BioASQ yes/no questions it was right in 0.588 of answered questions, with a yes bias. Asked to quote the evidence and state its stance first, it was right in 19 of 34 (the premise check, now off). Prompting did not fix it.

FreeRouter's Decisions API (`POST /v1/decisions`, model `fr-decider`) returns a probability for each option instead of free text. On the same questions and the same evidence (173 questions with evidence), it was right in 112 of 122 decisive answers (0.918), and in 104 of 110 when its chosen option had probability 0.8 or more. On the 51 it did not call, both it and the 7B were at chance.

## Decision
- For a general yes/no question, `fr-decider` decides whether the evidence supports or refutes the question's claim. At probability 0.8 or more the verdict is yes or no; below that, or when it finds the evidence mixed or silent, the verdict is withheld and the answer says the evidence does not settle the question.
- The local 7B still writes the whole answer. Its prompt is told the decision and how to begin.
- When the written answer still opens with the opposite verdict (or with a verdict when the decision did not settle it), the model is asked once more with the decision stated, and the rewrite goes through the same grounding and claim checks. If it still contradicts the decision, the answer is withheld. The trace shows the first answer as a removed sentence with reason `contradicts_decision`, and `decision_check.repair` says `repaired` or `withheld` (story S-verdict-3, added 12 December 2026).
- What leaves the machine: the question and up to six evidence passages (600 characters each), PHI-redacted. Questions that carry the patient chart, and evidence that includes chart passages, are not sent; the local model decides those alone.
- Amendment, 13 December 2026 (decided by the product owner): a patient-specific yes/no question may also be sent, **without the chart**. The chart is read locally and reduced to a fixed list of facts: age in a ten-year band, sex, current medicines and allergies as generic names from the drug tables in `app/safety/drug_rules.py` (a drug the chart says was stopped within 30 days counts as current). The question, that list, and up to six non-chart evidence passages are sent; no chart text, name, address, date, identifier or free-text problem list is. The request is not sent, and the question stays with the local model, when no fact could be extracted, when the question contains a word from a name, next-of-kin or GP line of the chart, or when no non-chart evidence passage remains. Measured on synthetic charts (`docs/EVALUATION.md`, 13 December 2026): right on 103 of 110 interaction cases it decided (0.936) with no identifiers in any payload; sending redacted chart text instead put names, addresses and hospitals in every payload, so that is not allowed. `fr-decider` does not decide "no interaction found" cases reliably, so medication alerts stay with the deterministic rules. `DECISION_PATIENT_FACTS_ENABLED=false` turns this path off.
- If the call fails, the local model decides alone and `degraded_mode.decision` is set. Without a FreeRouter key the step is off, and the release stamp says `decision: off`.
- The release stamp records the decision model and threshold; the trace records each decision as `decision.yes_no` with the model that answered.

This is the one exception to ADR 0001: the decision model returns probabilities over fixed options, not clinical text, and the product owner accepted the cross-border disclosure of redacted, non-patient question text and literature passages (Australian Privacy Principle 8) on 12 December 2026.

- Amendment, 30 December 2026 (decided by the product owner): the decider is pinned to `jev/jev-latest` instead of the `fr-decider` alias, and is never a Gemini model. The alias moved between models from call to call; on nearly unchanged code the change gate's right verdicts fell from 27 to 15 as routing shifted to a model that rarely settles. On 80 balanced yes/no questions with the evidence MedSwin had retrieved, `jev/jev-latest` was right on 45 of the 46 it settled with no failed call; two NIM deciders were rate-limited on most calls. The payload is unchanged, but the recipient is now TypeSafe and each call spends its account credits. `jev-latest` can itself change version.

## Consequences
- Yes/no accuracy should rise from near chance to about 0.9 on general questions, measured end to end on the balanced 200 before release (`decision_accuracy`, `decision_text_agreement` and `verdicts_withheld` in `scripts/eval_quality.py`).
- Answers depend on FreeRouter's availability and on which model `fr-decider` routes to (Gemini 3.5 Flash-Lite and gpt-oss-120b in the probe). The resolved model is in the trace; a routing change can change behaviour without a code change.
- Patient-specific yes/no questions keep the local model's weaker judgement unless the fact-list path above applies; the trace and both pages say when a verdict was decided from the fact list.
- Tests: `tests/test_decision_model.py`.
