# Design: shared decisions

## Model steps own judgement; code owns checks and records
- Serves CAP-01, CAP-05, CAP-06
- Judgements (is the evidence for or against the claim, is a sentence supported) are made by a model step whose accuracy is measured: the hosted decider for yes/no verdicts, MiniCheck for sentence and specialist-claim support. Code verifies, bounds and records them: it never invents a verdict, and a model's self-reported confidence is never a gate input.
- Each model step returns a typed status (decided, not settled, error) that becomes a trace tool call and, on failure, a named `degraded_mode` flag. The UI shows degraded flags in plain words.

## What may leave the machine
- Serves CAP-01, CAP-12
- Generation and retrieval are local (ADR 0001), enforced at startup and in the LLM client. The only hosted call in production is the yes/no decision (ADR 0006): PHI-redacted general question and up to six literature passages; no chart text.

## One record per answer
- Serves CAP-05, CAP-11
- The stored trace and the response carry the release stamp: git SHA (with `-dirty`), prompt hash over both prompt folders, gate hash including every switch, generator, model files, calibration, index fingerprint and decision model. Two answers with equal stamps came from the same logic and models.

## Evaluation is the release gate
- Serves CAP-02, CAP-03, CAP-04, CAP-08
- `scripts/eval_quality.py` writes one artefact per run; `scripts/check_eval_gates.py` applies `docs/eval_gates.json` with Wilson intervals; `scripts/judge_answer_text.py` scores the text a clinician reads. A withheld yes/no verdict counts as declining that question and is reported as `verdicts_withheld`.

## The web UI states what was asked and what failed
- Serves CAP-06
- Each result restates the question, patient and pipeline it answers; a pipeline error is a system-error state with the trace ID; Naive RAG is labelled ungated. The React app and the fallback page behave the same.
