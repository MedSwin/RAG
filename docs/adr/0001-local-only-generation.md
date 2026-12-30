# 0001. Local-only generation, no cloud fallback

Status: Accepted (10 December 2026). Amended by ADR 0006 (12 December 2026): general yes/no verdicts come from a hosted decision model. Superseded for generation by ADR 0007 once that is implemented (accepted 28 December 2026; not yet implemented).

## Context
The local MedSwin 7B can fail or be unavailable. A fallback to a hosted model would keep answering, but it would send patient data off the machine, which raises Australian Privacy Principle 8 (cross-border disclosure) questions.

## Decision
When the local model fails, the request ends in an abstention or a typed degraded state. No request falls back to a hosted model, including an Australian-region one. FreeRouter is an evaluation backend chosen by configuration only. Bedrock is never used.

## Consequences
Availability depends on one machine. A dead local server gives withheld answers, not wrong ones. Enforced in code since 12 December 2026: the app and the LLM client refuse a hosted generator or cloud retrieval unless `ALLOW_HOSTED_MODELS` is set, which only evaluation runs do. Test: `tests/test_local_failure_stays_local.py`.
