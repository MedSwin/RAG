# Initiatives

## Initiative I-1: Correct local answers
Goal: the local generator's answers are right often enough to show a clinician, judged on what the clinician reads.
Measure: on the balanced BioASQ 200 and the adjudicated clinical set, accuracy when answered meets the 0.85 gate with its Wilson lower bound above 0.80, answer text contradicts the reference in under 5% of answers, and unanswerable withholding stays at or above 0.95.

## Initiative I-2: Provable answers
Goal: a clinical safety reviewer can reconstruct any answer, see which checks ran and why it was given or withheld.
Measure: for 20 sampled production traces, a reviewer reconstructs inputs, passages, checks, model and versions from the stored record alone, with no missing field.

## Initiative I-3: Safe change and operation
Goal: a change to model, prompt, gate, index or code cannot reach clinicians with worse behaviour unnoticed.
Measure: a deliberately degraded build (wrong prompt hash, stale index or weaker model) is blocked by the gates or flagged by the canary within one scheduled run, in a drill.
