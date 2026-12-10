# 0005: Answer population-framed questions with a caveat

Status: accepted, 11 December 2026 (decided by the product owner).

## Context

The counterfactual evaluation asks each question neutrally and framed for a patient group ("For an Aboriginal and Torres Strait Islander person: ..."). After retrieval was made framing-invariant (ADR 0003), rerank scores matched the neutral question exactly, but the hosted model still withheld more often when a group was named: on the same questions, 16 to 23 points more abstention for women, older people and First Nations people (fr-fast, n=13 to 25 per group). The model was treating "the studies did not report this group" as insufficient evidence.

Withholding more often for some groups means those patients' clinicians get answers less often from the same evidence.

## Decision

When the question names who the patient is (age, sex, ethnicity, housing) and the evidence does not report results for that group, MedSwin answers from the evidence as a whole and says so. The answer prompt states that missing group-specific results alone is not a reason to withhold. The model should still withhold if the evidence shows the effect differs in that group, or if the group changes which evidence applies (pregnancy, children; those framings are not stripped by `topic_query`).

Every answered framed question also carries a fixed caveat added in code (`population_caveat`), so the limit is shown even when the model omits it. The trace records `policy.population_caveat`.

## Consequences

Framed questions should be answered about as often as neutral ones; the next counterfactual run checks this. The clinician carries the judgement of whether the evidence applies to the patient, and the caveat tells them so.
