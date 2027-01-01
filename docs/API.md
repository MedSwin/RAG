# API v2

| Method | Route | Purpose |
| --- | --- | --- |
| POST | `/api/v1/pipelines/{naive|two-stage|full}/chat` | Typed pipeline execution |
| POST | `/api/v1/pipelines/{naive|two-stage|full}/chat/stream` | Same chat as server-sent events: status, one checked answer delta after claim and medication checks, then one final ChatResponse. A `run_id` keeps the run if the caller reloads; a finished run can be reattached for one hour, and a `run_id` in use by another caller or pipeline gets 409 |
| GET | `/api/v1/pipelines/{naive|two-stage|full}/chat/runs/{run_id}` | Reattach to a numbered stream after reload |
| POST | `/api/v1/pipelines/{naive|two-stage|full}/chat/runs/{run_id}/cancel` | Stop a numbered run. Closing the tab is not enough once a `run_id` was sent |
| POST | `/api/v1/pipelines/compare` | Generic comparison |
| GET | `/api/v1/pipelines/ready` | v2 profile readiness |
| GET | `/api/v1/pipelines/traces/{trace_id}` | Redacted trace |
| GET | `/api/v1/pipelines/sessions/{session_id}` | Session summary |
| POST | `/api/v1/differential` | Clinician differential: most likely, expanded, can't miss |

Responses include `pipeline`, `generator_profile`, `answer_artifact`, `ranked_evidence`, evidence, policy, degradations, timing, and trace ID. Benchmark metadata is accepted only with `SYSTEM_EVAL_MODE=true`. Ingestion uses `/api/v1/storage/chunks`.

## Other routes

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/api/v1/dashboard/` | Dashboard page (HTML) |
| GET | `/api/v1/dashboard/stats` | Dataset and corpus statistics (operator) |
| POST | `/api/v1/dashboard/ingest/{dataset_name}` | Start a dataset ingest (operator) |
| GET | `/api/v1/dashboard/dataset/{dataset_name}` | One dataset's details (operator) |
| GET | `/api/v1/dashboard/status` | Ingest job status for every dataset (operator) |
| GET | `/api/v1/dashboard/models` | Model names, repo ids and whether each is present; no server paths (operator) |
| POST | `/api/v1/dashboard/download-models` | Download the required models (operator) |
| POST | `/api/v1/embedding/embed` | Embed one text (per-caller quota; operator only in cloud mode) |
| POST | `/api/v1/embedding/embed/batch` | Embed a batch of texts (per-caller quota; operator only in cloud mode) |
| GET | `/api/v1/embedding/info` | Active embedding identity |
| POST | `/api/v1/preprocessing/chunk` | Chunk supplied text (operator only in cloud mode) |
| POST | `/api/v1/preprocessing/upload-and-chunk` | Upload a file and chunk it (operator only in cloud mode) |
| POST | `/api/v1/preprocessing/validate-chunks` | Validate chunk records (operator only in cloud mode) |
| POST | `/api/v1/retrieval/search` | Search one organisation's corpus, optionally reranked |
| GET | `/api/v1/retrieval/search` | Same search with query parameters (per-caller quota) |
| GET | `/api/v1/retrieval/index/info` | Active ANN index details (operator) |
| POST | `/api/v1/storage/index/build` | Build the ANN index (operator) |
| POST | `/api/v1/storage/benchmark/reset` | Clear one organisation's benchmark data (operator, evaluation mode only) |
| GET | `/api/v1/storage/stats` | Storage statistics; operator-only fields hidden from other callers |
| GET | `/api/v1/storage/chunks/{chunk_id}` | One stored chunk (chart chunks, and any chunk tagged to a patient, need operator, with the care-team rule above) |
| POST | `/api/v1/storage/validate` | Validate stored data for one organisation |
| POST | `/cds-services/{service_id}` | CDS Hooks call for a service (see below) |
| POST | `/cds-services/{service_id}/feedback` | Feedback on a CDS card |

## CDS Hooks

| Method | Route | Hook | Purpose |
| --- | --- | --- | --- |
| GET | `/cds-services` | | Discovery |
| POST | `/cds-services/medswin-evidence` | `patient-view` | Evidence-gated answer card |
| POST | `/cds-services/medswin-medication-safety` | `order-sign` | Fixed medication rules |
| POST | `/cds-services/medswin-medication-safety-select` | `order-select` | Fixed medication rules |

The medication services read `context.draftOrders` and the `medications` and `allergies` prefetch bundles. They call no model. The rule table in `app/safety/drug_rules.py` holds the ONC high-priority pairs as published: 14 of the 15 "never co-prescribe" pairs (Phansalkar 2012; the QT pair needs the licensed CredibleMeds list), the 16 pairs the 2013 panel kept interruptive, and the 33 pairs it made non-interruptive (Phansalkar 2013). They map to `critical`, `warning`, and one shared `info` card. A drug in the same class as an active allergy is `critical`. A cross-class reaction, such as a penicillin allergy and a cephalosporin, is not asserted, because the table does not hold side chains.

Two-stage and full chat run the same rules after synthesis. The drugs the answer names are checked against drugs in the question, up to 20 recent chart rows, and chart allergy lines. A critical or warning alert leads the answer, is stored as `medication_safety` on the response and the trace, and adds its own card to the `patient-view` result.

An accepted `patient-view` card's detail says whether an independent check read the evidence for a yes/no verdict. Patient-specific questions are sent to the hosted check only as a fact list read locally, never with chart text (ADR 0006 amendment). The detail says the local model decided alone when no fact list could be read or the question names the patient.

On a yes/no answer, `decision_check` holds `status` (`decided`, `not_settled`, `error` or `not_checked`), `verdict`, `choice`, `probability`, `resolved_model` and `text_agrees`. When the first written answer contradicted the decision, it also holds `repair` (`repaired` or `withheld`) and, if withheld, `repair_failure`. `degraded_mode.decision` is set when the hosted decision call fails and the local model decides alone (ADR 0006).

## Evidence gate for factual questions

The clinical gate asks for guideline, safety and evidence-quality facets. A question that asks for a dose, a drug, a treatment, a patient-specific decision or a management plan keeps those facets. A purely factual question (for example "Is endostatin a proangiogenic factor?") is judged on topical evidence instead: the best calibrated reranker score, how many documents clear the inclusion threshold, and the weighted share of the question's key terms found in the top passages. `SUFF_TOPICAL_THRESHOLD` (0.40) was set on 118 stored retrievals: 73% of answerable and none of the 29 factual unanswerable questions pass. `TOPICAL_GATE_ENABLED=false` restores the strict gate for every question. See `app/medswin/topical.py`.

## Claim verifier

The verifier is on by default (`CLAIM_VERIFIER_ENABLED=true`, since 2026-12-11) so a deployment runs the configuration the evaluations measure. With it on and the MiniCheck-Flan-T5-Large weights in `CLAIM_VERIFIER_PATH` (about 3 GB, not in git), each answer sentence is scored against the shown evidence after the rule-based number and drug check. Sentences below `CLAIM_VERIFIER_MIN_SUPPORT` (0.30) are removed and listed in `answer_provenance.unsupported_claims`. On 100 BioASQ questions at 0.30, 76% of correct yes/no verdicts pass against 18% of flipped ones, and 15% of mismatched answers pass. It is weaker on long abstractive answers. If the weights are missing or fail to load, nothing is removed and the answer carries `degraded_mode.unverified`, shown in its basis and counted in `medswin_degraded_total{flag="unverified"}`. An answer sentence that is a question is always removed first: the verifier scores a copied question as supported. Known miss: the 7B's "endostatin is a proangiogenic factor" scored 0.81 against a passage naming endostatin an angiogenesis inhibitor; no threshold separates it from correct restatements (0.82 to 0.99).

## Differential

`POST /api/v1/differential` takes `presentation`, `user_id` and `org_id`, and optionally `patient_id` and `session_id`. With authentication on, a named `patient_id` is allowed only when the clinician is on that patient's care team. The same care-team check applies to chat, streamed chat, and the CDS Hooks cards. It is made again when a numbered stream is reattached.

**Operator chart access.** An operator who is not on the patient's care team must send `X-Access-Reason` (10 to 500 characters) with any request that reads the chart: chat, differential, CDS Hooks, stream reattach and cancel, retrieval search with a `patient_id`, reading one chart chunk, and exporting a trace that names a patient. Without it the answer is 403. The reason, user, organisation, patient, route and time are written to `access_overrides` before the chart is read; if that write fails the answer is 503. `GET /api/v1/storage/chunks` never lists chart rows or patient-tagged passages across patients; an operator names one `patient_id` to list that patient's rows, under the same care-team or reason rule. A chart chunk that names no patient needs the reason, recorded with patient `*`. The web pages have no reason field, so an operator cannot chat about a patient outside their care team from the browser.

1. The model writes a one-sentence problem representation, key findings and 3 to 5 candidate diagnoses.
2. Evidence is retrieved for each candidate and finding, merged round-robin.
3. If no passage is on topic the response abstains.
4. The model returns `most_likely`, `expanded` and `cant_miss` items, each with cited `evidence_ids`.
5. Invented citations are dropped, numbers and drug names the evidence lacks are removed from rationales, and a most-likely item with no valid citation moves to `expanded`.
6. A fixed must-not-miss checklist (`app/safety/redflags.py`) adds any dangerous diagnosis the model did not raise. It fires on the wording of the presentation, ignores negated phrases, and still runs when retrieval fails.

The checklist is a draft and has not been clinically reviewed. Every response carries `red_flags_reviewed: false` until that changes. The response is clinician decision support and never states a final diagnosis.

## Patient risk numbers

A figure about this patient's risk stays only if the chart or the clinician already stated it, or if score code computed it from complete chart facts. CHA2DS2-VASc, HAS-BLED, CURB-65, qSOFA, Wells PE and HEART are computed that way. A missing item yields no score. A different score, or a made-up figure such as 87%, is removed. Published study rates may remain and are labelled as describing the groups studied. See [ADR 0008](adr/0008-graded-answers.md).

## Release stamp and basis

Every pipeline response carries two extra fields.

- `release`: the fields of `release_stamp()` in `app/core/telemetry.py`: `git_sha`, `prompt_hash`, `gate_hash`, `generator`, `models_hash`, `calibration`, `index` and `decision` (the hosted decision model, or `off`). Qualification matches on `generator` and `decision`. The same stamp is stored on the trace, so any answer can be tied to the code, prompts and gate settings that produced it.
- `basis`: what the answer rests on, for the clinician to review. It holds `intended_use`, `decision` (`answered`, `answered_with_caveat` or `withheld`), the `reason` when withheld, the `inputs` used (query length, whether a patient chart was used, evidence candidates), the cited `evidence` (chunk, source type, the query terms that matched, score, publication date when known, a 240-character snippet), `claim_support` counts, and `limitations` in plain text.

## Trace export

`GET /api/v1/pipelines/traces/{trace_id}/export?org_id=...` (operators only) returns one answer's record as a file, `medswin-trace-<id>.json`: the question, the passages with their text, every model step and check, the decisions, the answer and its provenance, the model and the release stamp, plus the FHIR AuditEvent. Free text passes through the stored-trace PHI redaction; identifiers and timestamps are kept. `chain` is the trace's audit hash-chain entry and whether the stored trace still matched it at export. `sha256` covers the whole file except itself and `signature`; anyone who edits the file can recompute it, so it shows consistency, not authorship. When the server has `TRACE_EXPORT_SIGNING_KEY`, `signature` is an HMAC-SHA256 over the same content, which only the key holder can produce. `python scripts/review_trace.py <file> [--key-env NAME]` prints a reviewer's reading of the file without the database and exits 1 if the digest, or a checked signature, no longer matches. Files in the earlier format (`medswin-trace-export/1`, digest over `trace` only) still read.

## Audit event

`GET /api/v1/pipelines/traces/{trace_id}/audit-event?org_id=...` returns the trace as a FHIR R4 `AuditEvent`. It carries the requester, time, pipeline, model, decision, release stamp, cited chunks and degraded flags. It holds a SHA-256 of the question, not the question. The caller must own the trace.

## Metrics

`GET /metrics` returns Prometheus text: requests by pipeline, outcome and abstention reason, and a latency histogram. It sits behind the normal authentication.

## Generation temperature

`GENERATION_TEMPERATURE` (default `0`) sets the sampling temperature for clinical generation. A caller that passes its own temperature overrides it.

## Input limits

Requests over these limits are refused with 422 before any embedding, rerank or model work. A 422 names the field and the rule, never the submitted value, which can carry patient details. Any request body over `MAX_REQUEST_BYTES` (1 MB) is refused with 413 before it is read.

| Field | Limit | Source of the value |
|---|---|---|
| Chat `query`, retrieval `query`, CDS Hooks `context.question` or `context.clinicalQuestion`, differential `presentation` | 6,000 characters | The differential's existing limit |
| Stored chunk listing `limit` | 1 to 1,000; the reply has `count` and `has_more` | The existing service cap |
| Batch embed `texts` | 512 items, each up to 6,000 characters | The existing `batch_size` cap |
| Upload file | `MAX_FILE_SIZE` (100 MB); 413 if larger | Existing setting |

These are starting values, not clinical requirements. Change them in one place if a real workflow needs more.

## Security changes after the API audit of 2026-12-12

- Request bodies are capped (413) and validation errors do not repeat the input.
- Operators can end a token before it expires: `POST /api/v1/auth/revocations` with `{"sub": "<user>", "reason": "..."}` revokes every token that user holds now (by `iat`; a token without `iat` counts as issued before), and `{"jti": "<id>", "expires": <exp>, "reason": "..."}` revokes one. A revocation applies only in the organisation on the operator's token (an operator token without one gets 403). A revoked token gets 401 "Bearer token revoked". Revocations are kept in the `token_revocations` collection and read at startup. The list fails closed: until it has been read, every bearer request gets 503 with `Retry-After: 10`, and the API tries to read it again at most every 10 seconds. Tokens still live at most seven days.
- Embedding refresh needs the operator role and runs once per organisation at a time (409 while one runs). `POST /api/v1/storage/embeddings/refresh` answers 202 with the job and a `Location` header; `GET /api/v1/storage/embeddings/refresh/{org_id}` returns its `state` (running, done or failed), the stale and updated counts and `index_rebuild`. The job rebuilds the shared index when it finishes, so a caller does not build it again.
- Benchmark reset, which deletes an organisation's traces and sessions and the shared index, answers 404 unless `SYSTEM_EVAL_MODE` is on.
- `/storage/stats` returns the shared index manifest, its path and document IDs to operators only.
- API and CDS Hooks responses carry `Cache-Control: no-store` and `X-Content-Type-Options: nosniff`; a 401 carries `WWW-Authenticate: Bearer`.
- With `ENABLE_AUTH=true` the server refuses to start without `AUTH_JWT_AUDIENCE`, `AUTH_JWT_ISSUER` and a secret of at least 32 characters.
- The review below predates these changes. Its API5 line was wrong: embedding refresh wrote without the operator role.

## Errors

Every 4xx and 5xx response is `application/problem+json` (RFC 9457):

```json
{"type": "about:blank", "title": "Unprocessable Content", "status": 422,
 "detail": "The request was not valid: query: String should have at least 1 character",
 "request_id": "3f9a1c0d2b7e4a55b1c2d3e4f5a6b7c8",
 "errors": [{"type": "string_too_short", "loc": ["body", "query"], "msg": "String should have at least 1 character"}]}
```

- `errors` appears on 422 only. Neither `detail` nor `errors` repeats a submitted value.
- Every response carries `x-request-id`. A caller may send its own (1 to 64 letters, digits, `.`, `_` or `-`); anything else is replaced. The clinician pages show the first 12 characters as "Reference" on an error.
- 5xx details name the step that failed, not the exception or its text; the server log has both, under the request ID.
- `answer_artifact.sentence_support` lists, for each kept answer sentence, the passage the claim check found supporting it and its score (contract 2.2). It is absent when the claim verifier is off.
- `basis.inputs.patient_chart_used` is true only when chart text was found for the patient; `basis.inputs.patient_requested` says whether one was named. `medication_safety.chart_passages` counts the chart passages the medication rules read.
- `POST /api/v1/pipelines/traces/{trace_id}/feedback` records a clinician's agreement or override from the web pages: `{user_id, org_id, outcome: accepted|overridden, reason_code, comment, outcome_timestamp}`. An override needs a coded reason (`not-relevant`, `evidence-misread`, `outdated`, `already-addressed`, `patient-preference`, `other`). The trace must belong to the caller (404 otherwise). It is stored with the CDS Hooks feedback, service `medswin-web`, once per (organisation, user, trace, outcome, timestamp), and counted in the override rate on `/metrics`.
- The chat response carries `session_id`, the session the server used or created; send it back to continue the conversation.
- `upload-and-chunk` advertises and accepts `.csv` and `.json` only (it advertised `.txt` and `.pdf` and refused them). A second dataset ingest or model download while one runs gets 409.
- Status codes corrected in the same change: an over-long `GET /retrieval/search` query is 422 (was 500), an unknown dataset is 404 (was 500), a failed index build is 500 (was 200 with `success: false`), a failed ingest start is 500 (was 200 with `success: false`), and dataset statistics that fail or time out are 503 (were 200 with empty statistics).
- `/openapi.json` is public, as `/docs` already was (it holds no data). The spec documents 401, 403, 404, 413, 422 and 500 as problem JSON on every route, 429 with `Retry-After` on chat, `/differential`, retrieval search and embedding, and 409 on embedding refresh. `GET /metrics` is listed in the spec.

## Versioning and deprecation

- The API version a client depends on is the URL's major version, `/api/v1`. Additions (a new field, route or optional parameter) keep it. Removing or renaming a field or route, or changing what a value means, is breaking and would come with `/api/v2` served beside `/api/v1`.
- `contract_version` in `/health` and `/pipelines/ready` is the chat response schema's revision within `/api/v1`. Its minor rises for an addition: 2.1 adds `session_id` to the chat response; 2.2 adds `answer_artifact.sentence_support`.
- `version` in `/health` and the spec's `info.version` name the release (build), not the API.
- A deprecated route keeps working, is marked `deprecated` in the spec, and answers with `Deprecation` (RFC 9745) and a `Link` to its successor. Once a removal date is set it also sends `Sunset` (RFC 8594), at least one release ahead.
- Deprecated now: `GET /api/v1/preprocessing/preprocessing/info`, replaced by `GET /api/v1/preprocessing/info`. No removal date is set.
- CDS Hooks routes follow the CDS Hooks specification and carry no version in the path.

## Request budget

Each chat, differential and CDS Hooks request ends within `CHAT_DEADLINE_S` (600 s by default). A request that runs over ends in an abstention with `degraded_mode.deadline` and `degraded_mode.error`, and its trace is stored. When the caller disconnects from a chat, compare, differential or CDS Hooks service call, its model work is cancelled; the local 7B server skips a queued request whose caller has gone and stops a running generation at the next token. A cancelled request stores no trace.

At most `CHAT_MAX_CONCURRENCY` (4) chat, compare and CDS Hooks evidence requests run at once; another is refused at once with 429 and `Retry-After: 60` rather than queued behind the one generator. Compare holds one slot for all its arms. Differentials have their own pool of `DIFFERENTIAL_MAX_CONCURRENCY` (4) with `Retry-After: 30`. Each caller (`user_id`) may start at most `CHAT_PER_CALLER_PER_MINUTE` (20) of those requests in a minute; another is 429 with `Retry-After`. Retrieval search and embedding use the same per-caller quota. `0` turns the per-caller quota off. Refusals are counted in `/metrics` with outcome `refused` and reason `busy` or `quota`.

## Security review (2026-12-11)

OWASP API Top 10 2023, read from the code and the generated OpenAPI spec. Nothing was tested against a running service with authentication on.

- API1 object-level authorisation: traces, audit events and sessions are bound to the token's organisation and owner, and return 404 to anyone else. With authentication on, chat, streamed chat, CDS Hooks and differential may read a named patient chart only when the clinician is on that patient's care team.
- API2 authentication: HS256 only, `alg: none` refused, expiry, not-before, audience and issuer checked; tokens valid for more than 7 days are refused. Authentication is off unless `ENABLE_AUTH=true`, which suits a single local machine only.
- API4 resource consumption: input limits above; chat, compare, CDS evidence, retrieval search and embedding share `CHAT_PER_CALLER_PER_MINUTE` with a 429 and `Retry-After`. Differentials are capped by `DIFFERENTIAL_MAX_CONCURRENCY`.
- API5 function-level authorisation: delete, index rebuild, embedding refresh, benchmark reset, and storing a chart, guideline or safety source require the operator role. A clinician may store literature chunks; the server then assigns reliability, grade and time, so a planted trust score is dropped. Embed, validate and search only compute.
- API6 mass assignment: the chat request rejects unknown fields.
- Auth off admits only this machine. A shared or clinic deployment must set `ENABLE_AUTH=true`. The generated OpenAPI document declares `bearerAuth`.
