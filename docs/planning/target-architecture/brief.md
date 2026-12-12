# MedSwin target architecture: brief

## Restated goal

MedSwin should give a clinician an answer they can trust, check and act on, or say plainly that it
cannot answer and why. It should do that with generation kept on the local machine. Today the
pipeline around the model is sound (errors 0%, citation precision 0.955, repeatable decisions),
but the local 7B answers only 59% of the yes/no questions it attempts correctly, against a 0.85
gate, and its answer text affirms a false premise in about half of the questions whose answer is
no. The work is to raise answer correctness without making the system a brittle rule engine,
and to make every answer, change and failure provable to a clinical safety reviewer.

Out of scope, inferred: cloud generation in production (ADR 0001), licensed guideline content,
EHR-native embedding, a US market submission.

The question that would shift the plan most: will AXION supply MedSwin to clinicians in Australia
in the next year, and so need the TGA route decided (exempt with notification, or ARTG Class IIa)?
That decides how much of the quality-system work in epic `safety-case` comes first.

## Problem

1. Correctness of the generator. Local 7B accuracy when answered is 0.588 (n=114); its text
   contradicts the reference in 25% of answers; 15 of 114 answers had no usable verdict. fr-fast
   (hosted, evaluation only) is 0.88 when answered on clean questions, so the pipeline can support
   a good model.
2. Evidence of correctness. The gates rest on BioASQ, whose gold answers and passage lists are
   incomplete; the answer-text judge is itself an LLM not yet checked against clinicians.
3. Change and operation. A full evaluation takes 5 hours on one GPU, so changes ship on small
   samples; there are no alerts, no canary set and no incident log.
4. The surfaces a clinician and an integrator touch (API, CDS Hooks, web UI) were built for a
   prototype; findings from the API, agentic and UI audits of 12 December are in `audits.md`.

## Users

- Clinicians asking evidence questions and reading differential support (primary).
- Clinical safety officer reviewing hazards, cards and releases.
- AXION engineers operating one Mac deployment and evaluating releases.
- EHR integrators calling CDS Hooks.

## Goals

- Local answers pass the release gates in `docs/eval_gates.json` on the balanced 200 and on an
  adjudicated clinical set, with intervals that clear the thresholds.
- Every answer carries what a reviewer needs to reconstruct it: inputs, passages, checks run,
  their outcomes, the model and versions.
- A regression in correctness, safety or drift is caught before a clinician sees it.

## Non-goals

- Cloud fallback for local generation (ADR 0001).
- Replacing model judgement with fixed clinical rules beyond drug interactions and red flags
  (decision of 12 December 2026: accuracy over latency, model steps over rigid rules).
- Licensed publisher content.

## Sources

- `docs/EVALUATION.md` (runs to 12 December 2026), `docs/operations/open-gaps-2026-12-11.md`,
  `docs/safety/hazard-register.md`, `docs/adr/0001` to `0005`.
- `reports/Enterprise CDSS features and standards.md`, `reports/Elite CDSS methods for MedSwin.md`.
- Audits of 12 December 2026 (API, agentic code, web UI and QA): `audits.md`.
- Premise-check probe on the local 7B, 12 December 2026.

## Size and risk

An initiative with several epics: the outcomes (correct local answers, provable answers, safe
change) are separate and each ships on its own. Risk is high: clinical harm from a wrong answer
that looks supported, and a regulatory route not yet chosen. Hence measures on every initiative
and a `Verify:` step tied to an evaluation or a reviewer's check on every story.
