# Audit findings of 12 December 2026 and their status

Three read-only audits ran on 12 December 2026: the API (OWASP API Top 10 2023, RFC 9457, versioning), the agentic code (model steps, gates, trace), and the clinician web UI with a QA test plan. The full reports were working files; this table keeps every finding, its status and where it is tracked. "Fixed" means changed in code with a test or a recorded browser check, and committed.

## Agentic code

| ID | Finding | Status |
|---|---|---|
| H1 | A critic saying "not outdated" resolved a conflict and could open the gate | Fixed (c949834): negated stale terms do not count |
| H2 | The premise check accepted a quote that dropped "not" | Fixed (c949834): in-order match with equal negations; the step is off by default |
| H3 | Advice, next steps and uncertainty naming a drug or dose skipped the claim checks | Fixed (c949834) |
| H4 | Nothing in code enforced local-only generation; Compose defaulted to Bedrock | Fixed (2e602ac) |
| H5 | A failed chart read ran the medication rules on an empty chart with no flag | Fixed (cf75772): answer leads with "MEDICATION CHECK INCOMPLETE", degraded flags set |
| M1 | Passage and chart text can pose as instructions to the 7B | Fixed (4e4cc82): markers defused in prompt text; prompts say passages are data |
| M2 | The 7B's self-reported confidence and a default "supports" polarity fed the gate | Fixed (cf75772): MiniCheck support caps each specialist claim; unknown polarity dropped |
| M3 | The premise step was missing from the trace; the stamp missed app/prompts and uncommitted changes | Fixed (163b1a6) |
| M4 | Schema-constrained decoding can silently fall back to free decoding | Built: story S-record-2; true finish_reason, schema_constrained, logged 400 retry, MEDSWIN_REQUIRE_SCHEMA; the live server needs a restart to report them |
| M5 | No overall request deadline or cancellation | Fixed: CHAT_DEADLINE_S (600 s) ends a request in a stored abstention (S-budget-1); a disconnect cancels the model work and the 7B skips or stops it (S-budget-2). The 7B part is not checked live; the running server needs a restart |
| L1 | MiniCheck inference was not serialised | Fixed (c949834) |
| L2 | The verifier failed open on partial results | Fixed (c949834) |
| L3 | Normaliser keywords and weights can widen facet matching | Fixed: model weight clamped to 2; a required facet takes at most six specific model keywords, no generic words. Its effect on the gate alone was not measured, and can no longer be: later changes landed on top of it with no switch to turn it off. Gate changes from now on are compared question by question with `scripts/change_gate.sh` (S-gate-1) |
| L4 | The yes/no detector matches some list questions | Accepted: BioASQ yes/no questions use "Are there any..."; "Can you list" is excluded |
| L5 | Prompt capture directory and unauthenticated 7B server on 127.0.0.1 | Accepted: environment-gated and local only |

## API

| ID | Finding | Status |
|---|---|---|
| F-01 | Auth off, 0.0.0.0 bind, CORS `*` | Fixed (c949834): auth off admits only this machine; local defaults; repo .env set to 127.0.0.1 and no origins |
| F-02 | `collection_name` let a clinician write to any collection | Fixed (c949834) |
| F-03 | Mass assignment of source type, grade, reliability, date and vector | Fixed (c949834) |
| F-04 | Operator delete and benchmark reset can remove audit data and the shared index | Fixed: chunk delete is limited to the chunks collection; benchmark reset only in evaluation mode |
| F-05 | No request body size limit | Fixed (4e4cc82): 413 over 1 MB |
| F-06 | CDS Hooks `clinicalQuestion` bypasses the 6,000-character limit | Fixed (4e4cc82) |
| F-07 | 422 bodies echo the full input, including PHI | Fixed (4e4cc82) |
| F-08 | No admission control or deadline on chat and CDS calls | Fixed: deadline (S-budget-1), cancel on disconnect (S-budget-2), and one admission pool for chat, compare and CDS Hooks calls (429 with Retry-After). Compare stays open to clinicians (decision of 2026-12-12) |
| F-09 | CDS feedback is not idempotent | Fixed: one row per clinician, card, outcome and time; replays not counted; 100 items per body |
| F-10 | Chart text returned to clinicians by retrieval search | Fixed: operators only, as on storage routes; no care-team check exists (decisions.md) |
| F-11 | `/storage/stats` returns the shared index manifest | Fixed: operators only |
| F-12 | Embedding refresh needs no operator role | Fixed: operator only, one per organisation at a time, run as a background job: `POST` answers 202 with a Location to poll, and the job rebuilds the shared index when it finishes |
| F-13 | Inconsistent error bodies and wrong status codes | Fixed: RFC 9457 problem JSON with a request ID on every error; the five wrong codes corrected; no exception class names in details |
| F-14 | docs/API.md security review contradicted by code | Fixed: dated changes section; the old API5 line marked wrong |
| F-15 | Spec lists only 200 and 422 | Fixed: errors documented as problem JSON, 429 with Retry-After, `/openapi.json` public. openapi_lint: 17 warnings to 7 (public routes, two legacy `success` fields) |
| F-16 | JWT `aud`/`iss` unset, no secret strength check | Fixed: refused at start-up with auth on; 401 names Bearer; operators revoke one token (`jti`) or all of a user's current tokens (`sub`) with `POST /api/v1/auth/revocations`, scoped to the operator's organisation, kept in MongoDB and read at startup; an unread list refuses tokens with 503 (fail closed) |
| F-17 | No `no-store` or `nosniff` on PHI responses | Fixed |
| F-18 | Pagination misreports truncation | Fixed: bounded limit, `count` and `has_more` |
| F-19 | Versioning signals disagree | Fixed: policy in docs/API.md (URL major is the API version, contract_version the schema revision, release version the build); Deprecation and Link on the one deprecated route; tag renamed to pipelines |
| F-20 | Small contract defects | Fixed: /preprocessing/info added and the doubled path deprecated; upload types advertised match those parsed; chat returns session_id (contract 2.1); 409 on a second ingest or model download |

## Web UI

| ID | Finding | Status |
|---|---|---|
| F1 | Answer shown under a question it was not computed for | Fixed (1fdc791), checked in the browser on both pages |
| F2 | System failure shown as "insufficient evidence" | Fixed (1fdc791) |
| F3 | Naive RAG marked "accept"; ungated defaults | Fixed (1fdc791): "ungated", Full default, Full first |
| F4 | Withheld sentences, abstention reason and degraded checks invisible | Fixed (1fdc791): count and reasons; text stays in the trace |
| F5 | "Citations" lists every retrieved passage | Fixed (S-basis-3): cited passages first and in full, the rest folded as "Retrieved, not cited" (or "not used" when withheld); each kept sentence links to the passage the claim check matched (`answer_artifact.sentence_support`); missing scores read "not scored" |
| F6 | No progress, elapsed time or cancel on long runs | Fixed: the thinking state names the current stage, shows seconds elapsed, and Stop cancels the server work |
| F7 | Patient context use not shown | Fixed: `basis.inputs.patient_chart_used` is true only when chart text was found; the result says "(chart found)" or "(no chart found: general answer)" |
| F8 | Two different UIs at /app/ | Fixed in part: both pages behave the same and a parity test keeps them so; `start-local.sh` builds the React app when Node is installed and the API logs which page it serves (and a stale build). The fallback page remains for an install without Node |
| F9 | Free-text identity, no authentication | Fixed in part: with authentication on, both pages sign in with an access token (kept for the browser tab), send it on every request and take the user and organisation from it; a 401 opens the sign-in. Free-text identity is left for an auth-off, single-machine install. Single sign-on with the clinic's identity provider is not built |
| F10 | No feedback step in the UI | Fixed: Agree, or Disagree with a coded reason and optional comment, under each answer; `POST /api/v1/pipelines/traces/{trace_id}/feedback` stores it in the CDS feedback collection, once per decision, and counts it in the override rate |
| F11 | "Next steps" read as orders | Fixed: "For the clinician to consider" |
| F12 | Raw error bodies | Fixed (1fdc791): plain messages, Try again, role="alert" |
| F13 | Results not announced to screen readers | Fixed: live region; pipeline group has a legend; fallback labels tied to fields |
| F14 | Developer vocabulary (LCB, π, p̂) | Fixed: "Coverage 0.78, needs 0.70", "Relevance"; run details moved to the audit trace |
| F15 | Contradictions below the fold; medication alerts look like body text | Fixed: "Sources disagree" callout under the verdict; medication alerts in an alert block |
| F16 | Fonts load from Google at runtime | Fixed: system fonts, nothing fetched |
| F17 | Garbled header sentence | Fixed |
| F18 | No reduced-motion branch | Fixed (1fdc791) |
| F19 | Wait cursor on an empty-form button | Fixed: not-allowed |
| F20 | Chip contrast; no require_clarification chip | Fixed: darker warning colour and meta text; contrast computed, not measured with a tool |
| F21 | Small tap targets | Fixed: 44 px minimum on pills and buttons |
| F22 | Ops links in the clinician header; no submit shortcut | Fixed: operator links in the footer; Ctrl or Cmd + Enter |
| F23 | Unescaped class attribute in the fallback page | Fixed (1fdc791) |

## Found while fixing

| ID | Finding | Status |
|---|---|---|
| N1 | torch, faiss and scikit-learn each bundle an OpenMP runtime. Loading faiss before torch's first operation segfaulted the process; torch first aborted with "OMP Error #15" unless scikit-learn had set `KMP_DUPLICATE_LIB_OK`. The app's own import order happened to work | Fixed: faiss loads on first use; the served index is HNSW. A FAISS-backed process still holds two runtimes |
| N2 | The chart medication reader (`find_drugs`) skipped a drug stopped before its mention ("Stopped warfarin") but kept one stopped after it ("tranylcypromine was ceased in January 2025"), so a long-ceased drug still raised interaction alerts | Fixed (13 December 2026): a stop word after the name drops it, as before the name already did. A drug the chart says was stopped within 30 days ("stopped 10 days ago", "ceased in December 2026") stays current, so washout interactions still alert (decided with the user, 13 December 2026); an undated stop is dropped |
| N3 | Schema-constrained decoding on the 7B server allows up to 12 whitespace characters between JSON tokens, so structure whitespace costs tokens from a 2048-token window (a two-field reply took 41 tokens). No truncation shows in m7b-yn200d | Open, low: `max_consecutive_whitespaces` can be lowered in `_schema_constraint`; the change needs a 7B change-gate run, since the default gate uses fr-fast |

## Review of the 12 December 2026 commits

A read-only review of the day's nine commits (feedback, trace export, qualification, canary, verdict repair, refresh job, revocation, sign-in) found eleven defects. All are fixed.

| ID | Finding | Status |
|---|---|---|
| R1 | Revocations lost when MongoDB was down at startup | Fixed (649debc): the list fails closed with 503 until read, and is re-read at most every 10 s |
| R2 | An operator could revoke a same-named user in another organisation | Fixed (649debc): entries carry and match the operator's organisation |
| R3 | A measured gate failure on a small sample counted as inconclusive and qualified | Fixed (8e7c4b4): a measured miss fails; at least 30 questions per gate |
| R4 | A failed index rebuild ended the refresh job as done | Fixed (a792c68) |
| R5 | An answer opening "No trial ..." was read as a "no" verdict | Fixed (71a776f) |
| R6 | The trace export scrambled identifiers with the broad redaction | Fixed (55881e6) |
| R7 | The export digest covered only the trace and proved nothing about authorship | Fixed (55881e6): whole-file digest, optional HMAC seal, audit chain entry |
| R8 | A truncated qualification file stopped startup even in off mode; a mode typo acted as warn | Fixed (8e7c4b4) |
| R9 | The canary's answer mode was refused whenever auth was on | Fixed (491df03) |
| R10 | Opposite canary changes cancelled out | Fixed (491df03): measured per question |
| R11 | CLI re-run advice started a new refresh; a naive canary timestamp failed /metrics; sign-out left the answer on screen; React feedback used the current fields | Fixed (a792c68, acb6133) |

