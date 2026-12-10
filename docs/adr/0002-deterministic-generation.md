# 0002. Clinical generation at temperature 0

Status: Accepted (10 December 2026)

## Context
Synthesis, query normalisation and the claim checks passed no temperature, so they sampled at 0.7. On fr-fast, 3 runs of 25 questions agreed on the yes/no verdict 87.5% of the time.

## Decision
`GENERATION_TEMPERATURE` defaults to 0 and applies to every generation call that does not set its own temperature.

## Consequences
Verdict agreement rose to 93.8% in the same test; the sample is small. Hosted models still vary at temperature 0. The local 7B on MPS was already greedy. Consistency is measured with `eval_quality.py --repeats`.
