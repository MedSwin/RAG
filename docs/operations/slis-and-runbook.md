# Service indicators and runbook (draft)

Targets are not set. AXION must choose them; the values below are the indicators to measure, from `/metrics`.

## Journeys and indicators

| Journey | Good event | Valid event | Indicator from /metrics |
|---|---|---|---|
| Clinician question (two-stage, full) | answered or abstained with a reason other than `error` | every request | `medswin_requests_total` by `outcome` and `reason`; `error` share is the failure rate |
| Clinician question latency | finished under the chosen target | every request | `medswin_request_latency_ms` histogram (buckets 1 to 600 s, matching `CHAT_DEADLINE_S`) |
| Differential | answered or abstained | every request | `medswin_requests_total{pipeline="differential"}`; refusals under load show as `outcome="refused"` |
| CDS Hooks card | card returned | every patient-view hook call | `medswin_requests_total{pipeline="cds-hooks"}` |
| Degraded answers | no degraded flag | every request | `medswin_degraded_total` by `flag` (synthesis, grounding, retrieval, error and so on) |
| Card usefulness (post-market) | card accepted | every feedback item | `medswin_cds_feedback_total` by `outcome` and `reason`. Override rate = overridden / (accepted + overridden). A rising rate, or many `reason="other"`, is the signal to review cards. Stored feedback in `cds_feedback` holds the card id for case review. |

| Evidence strength (drift) | top evidence score above the gate's inclusion threshold | every request | `medswin_top_evidence_score` histogram. Compare its mean (`_sum / _count`) week on week: a drop means the corpus no longer covers what clinicians ask, or the embedder or reranker changed. The reranker's scores are calibrated (ECE 0.010 on BioASQ), so the value reads as the chance the best passage is relevant. |
| Answer checks (drift) | no sentence removed | every answered request | `medswin_removed_sentences_total` by `reason` (claim_verifier, question_not_claim, patient_risk_number, unsupported_number_or_drug). A rise without a code change points at the generator. |

Every response and audit trace carries a release stamp: git commit, prompt and gate hashes, the generator, a fingerprint of the embedder, reranker and claim verifier, and the calibration version. Compare stamps before and after a shift in these indicators to see what changed.

A rise in `reason="error"` or `flag="error"` means requests are failing inside the pipeline and being withheld. A rise in `flag="synthesis"` with the local 7B means the model is not returning a usable structured answer.

## Runbook: local 7B not answering

1. `curl -s http://127.0.0.1:8000/health`. No reply means the server is down. Start it with `.venv/bin/python scripts/serve-medswin-llm.py` (port 8000, the app's default `MEDSWIN_LLM_URL`; set `MEDSWIN_LLM_PORT` to change it, the `--port` flag is ignored). The eval harness expects port 8765 by default; pass `--llm-url http://127.0.0.1:8000/v1/chat/completions` to use the app's server. The 7B takes about 14 GB in float16, so check memory before running two.
2. HTTP 500 "empty completion" in its log: the model produced nothing usable twice. Set `MEDSWIN_DEBUG_PROMPT_DIR` to capture prompts and the raw text, reproduce, then unset it (captures can hold patient details).
3. HTTP 503 "out of GPU memory": restart the server. A long decode can exhaust MPS memory.
4. HTTP 503 "deadline passed while queued": requests waited longer than `MEDSWIN_REQUEST_DEADLINE_S` (170 s) behind others. The 7B serves one request at a time, so this means more load than it can take; something else on the GPU (an eval's embedder, reranker and verifier) slows it about fourfold.
5. While the 7B is down, requests are withheld. There is no cloud fallback (ADR 0001).

## Drift canary (story S-canary-1)

`scripts/canary.py` asks a fixed question set (`docs/canary/clinical.json`) and compares each question with a baseline recorded on the same deployment: the fall in the best reranker probability, whether the top 10 passages kept at least half of the baseline's, and with `--answers` the change in abstention and the yes/no verdict. Bands are in `docs/canary/bands.json`.

1. After a deliberate release (new index, model or prompts), record a baseline: `.venv/bin/python scripts/canary.py --org <org> --record artifacts/canary/baseline.json` (add `--answers` for the nightly run; it takes about a minute a question on the 7B).
2. Check on a schedule: the same command with `--baseline artifacts/canary/baseline.json`. Retrieval alone takes about a second a question. Nothing is scheduled yet; a `launchd` job or cron entry is the operator's choice.
3. Exit 2 is the alert (a measure left its band), exit 1 means the canary could not run. The report goes to `artifacts/canary/latest.json`, and `/metrics` shows `medswin_canary_in_band` (1 or 0) and `medswin_canary_age_seconds`. Alert when `medswin_canary_in_band == 0`, or when the age passes twice the schedule interval.
4. On an alert, compare `/health` and a trace's release stamp with the baseline's: a changed `index`, `models_hash` or `generator` explains most drops. If the change was deliberate, record a new baseline; if not, roll back.

On 12 December 2026 the canary ran against the evaluation API: the same index was in band (evidence drop 0.0, overlap 1.0 on 16 questions), and another organisation's index raised the alert (drop 0.87, overlap 0). Later that day the measures were changed to count per question (mean absolute change in evidence, share of questions whose abstention flipped), so opposite changes no longer cancel out, and chat requests are sent as the token's user.

## Not covered

No alert manager is configured; this is a single-machine deployment. Log retention is whatever the process supervisor keeps.
