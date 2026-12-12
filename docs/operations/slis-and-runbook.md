# Service indicators and runbook (draft)

Targets are not set. AXION must choose them; the values below are the indicators to measure, from `/metrics`.

## Journeys and indicators

| Journey | Good event | Valid event | Indicator from /metrics |
|---|---|---|---|
| Clinician question (two-stage, full) | answered or abstained with a reason other than `error` | every request | `medswin_requests_total` by `outcome` and `reason`; `error` share is the failure rate |
| Clinician question latency | finished under the chosen target | every request | `medswin_request_latency_ms` histogram (buckets 1 to 120 s) |
| Differential | answered or abstained | every request | `medswin_requests_total{pipeline="differential"}`; refusals under load show as `outcome="refused"` |
| CDS Hooks card | card returned | every patient-view hook call | `medswin_requests_total{pipeline="cds-hooks"}` |
| Degraded answers | no degraded flag | every request | `medswin_degraded_total` by `flag` (synthesis, grounding, retrieval, error and so on) |
| Card usefulness (post-market) | card accepted | every feedback item | `medswin_cds_feedback_total` by `outcome` and `reason`. Override rate = overridden / (accepted + overridden). A rising rate, or many `reason="other"`, is the signal to review cards. Stored feedback in `cds_feedback` holds the card id for case review. |

| Evidence strength (drift) | top evidence score above the gate's inclusion threshold | every request | `medswin_top_evidence_score` histogram. Compare its mean (`_sum / _count`) week on week: a drop means the corpus no longer covers what clinicians ask, or the embedder or reranker changed. The reranker's scores are calibrated (ECE 0.010 on BioASQ), so the value reads as the chance the best passage is relevant. |
| Answer checks (drift) | no sentence removed | every answered request | `medswin_removed_sentences_total` by `reason` (claim_verifier, question_not_claim, unsupported_number_or_drug). A rise without a code change points at the generator. |

Every response and audit trace carries a release stamp: git commit, prompt and gate hashes, the generator, a fingerprint of the embedder, reranker and claim verifier, and the calibration version. Compare stamps before and after a shift in these indicators to see what changed.

A rise in `reason="error"` or `flag="error"` means requests are failing inside the pipeline and being withheld. A rise in `flag="synthesis"` with the local 7B means the model is not returning a usable structured answer.

## Runbook: local 7B not answering

1. `curl -s http://127.0.0.1:8000/health`. No reply means the server is down. Start it with `.venv/bin/python scripts/serve-medswin-llm.py` (port 8000, the app's default `MEDSWIN_LLM_URL`; set `MEDSWIN_LLM_PORT` to change it, the `--port` flag is ignored). The eval harness expects port 8765 by default; pass `--llm-url http://127.0.0.1:8000/v1/chat/completions` to use the app's server. The 7B takes about 14 GB in float16, so check memory before running two.
2. HTTP 500 "empty completion" in its log: the model produced nothing usable twice. Set `MEDSWIN_DEBUG_PROMPT_DIR` to capture prompts and the raw text, reproduce, then unset it (captures can hold patient details).
3. HTTP 503 "out of GPU memory": restart the server. A long decode can exhaust MPS memory.
4. HTTP 503 "deadline passed while queued": requests waited longer than `MEDSWIN_REQUEST_DEADLINE_S` (170 s) behind others. The 7B serves one request at a time, so this means more load than it can take; something else on the GPU (an eval's embedder, reranker and verifier) slows it about fourfold.
5. While the 7B is down, requests are withheld. There is no cloud fallback (ADR 0001).

## Not covered

No alert rules exist; this is a single-machine deployment with no alert manager. Log retention is whatever the process supervisor keeps.
