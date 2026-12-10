# 0004. Release gates report inconclusive on small samples

Status: Accepted (10 December 2026)

## Context
Gates in `docs/eval_gates.json` compared point estimates from 25-question runs, where one question moves a rate by 4 points.

## Decision
`scripts/check_eval_gates.py` reports pass or fail only when the 95% Wilson interval (a two-sample normal interval for the abstention gap) is on one side of the limit, and inconclusive otherwise. A missing metric never passes.

## Consequences
Small runs cannot pass a release on noise. Decisive runs need several hundred questions per comparison.
