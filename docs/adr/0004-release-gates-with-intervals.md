# 0004. Release gates report inconclusive on small samples

Status: Accepted (10 December 2026)

## Context
Gates in `docs/eval_gates.json` compared point estimates from 25-question runs, where one question moves a rate by 4 points.

## Decision
`scripts/check_eval_gates.py` reports pass only when the measured value meets the limit and the 95% interval (Wilson; a two-sample normal interval for the abstention gap) is on the passing side. It reports inconclusive when the value meets the limit but the interval still reaches it. It reports fail when the value misses the limit. A gate with no measured sample is inconclusive when its value meets the limit, and fail when it does not. A missing metric never passes.

## Consequences
Small runs cannot pass a release on noise. Decisive runs need several hundred questions per comparison.
