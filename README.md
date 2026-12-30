# MedSwin 2.0

Evidence-grounded clinical decision support that runs around a local medical model. MedSwin retrieves guideline, safety, literature and patient-record passages, checks whether they are enough, has the MedSwin 7B write an answer from them, checks that answer, and records how it got there. When the evidence does not support an answer, it says so.

It supports a clinician's judgement. It does not diagnose, prescribe or replace that judgement, and it is not qualified for clinical use (see [Evaluation status](#evaluation-status) and [Known limits](#known-limits)).

![A graded answer with numbered citations, stated gaps and facet coverage](docs/images/answer-evidence.png)

## What it does

| Area | Behaviour |
| --- | --- |
| Graded answers | Each answer is **strong**, **moderate**, **limited** or **withheld**, with its gaps and any disagreement between sources ([ADR 0008](docs/adr/0008-graded-answers.md)). |
| Citations | Numbered sources that open the passage, and a list of which passage backs each statement with its claim-check score. |
| Facet coverage | Guideline concordance, safety and contraindications, patient applicability and evidence quality are each scored against a threshold. |
| Contradictions | Conflicts between sources, and between a source and the patient's chart, are kept in a ledger and shown rather than averaged away. |
| Medication safety | Fixed rules for ONC high-priority interaction pairs and allergy classes. Alerts lead the answer. No model is involved. |
| Risk scores | CHA2DS2-VASc, HAS-BLED, CURB-65, qSOFA, Wells PE and HEART are computed by code, and only when the chart states every item. A patient risk number the model invents is removed. |
| Population questions | A question framed for a population gets a caveat that the evidence describes groups studied, not this patient ([ADR 0005](docs/adr/0005-population-framed-questions.md)). |
| Equal relevance | Relevance is judged on the clinical topic, not on the patient's demographics ([ADR 0003](docs/adr/0003-demographic-invariant-relevance.md)). |
| Answer checking | Sentences naming a number or drug the evidence lacks are removed. MiniCheck reads each remaining sentence against the evidence. |
| Yes/no questions | A yes or no verdict is shown only when it is settled. General verdicts come from a hosted decision model when it is configured. Patient-specific verdicts are decided from a fact list (age band, sex, medicines, allergies) when one can be read, and otherwise come from the local model and are labelled as not independently checked ([ADR 0006](docs/adr/0006-hosted-yes-no-decision.md)). |
| Privacy | Identifiers are redacted from prompts, traces and responses. Patient text is redacted before any hosted step; a name that is not labelled, titled or on the given-name list is not removed (see Known limits). |
| Streaming | Live stage progress over server-sent events. A run can be reattached after a reload or cancelled. |
| Audit | Hash-chained traces, export with SHA-256 and HMAC, a FHIR R4 `AuditEvent`, and clinician agree or disagree feedback with a coded reason. |
| Integration | REST API, CDS Hooks (`patient-view`, `order-sign`, `order-select`), a differential support endpoint and Prometheus metrics. |

## Models

| Role | Model | Notes |
| --- | --- | --- |
| Generation | `MedSwin/MedSwin-DaRE-TIES-KD-0.7` | Local 7B, about 14 GB in float16. Writes query normalisation, specialist claims and the final answer. Temperature 0. |
| Embeddings | `abhinand/MedEmbed-large-v0.1` | 1024 dimensions, CLS pooling. |
| Reranker | `BAAI/bge-reranker-v2-m3` | Scores query and passage pairs. |
| Claim verifier | `MiniCheck-Flan-T5-Large` | Sentence-level support check. On by default. |

In the local profile, a failed model ends in a withheld answer or a named degraded state. It never falls back to a hosted model ([ADR 0001](docs/adr/0001-local-only-generation.md)).

One exception is opt-in: an external yes/no decision step ([ADR 0006](docs/adr/0006-hosted-yes-no-decision.md)). It does nothing until you configure an endpoint for it. When it is configured, the redacted question and passages leave the machine for general yes/no questions. For patient questions, only a locally extracted, identifier-free fact list is sent. Set `DECISION_MODEL_ENABLED=false` to keep it off.

## Architecture

### System

```mermaid
flowchart LR
  subgraph Clients
    UI["Clinician web app<br/>React, served at /app/"]
    EHR["EHR<br/>CDS Hooks"]
    CLI["Operator CLI"]
  end

  subgraph API["MedSwin API (FastAPI)"]
    GATE["Auth, care-team access,<br/>quotas, input limits"]
    ORCH["Pipeline orchestrator"]
    RULES["Deterministic safety code<br/>drug rules, risk scores,<br/>grounding, redaction"]
    AUDIT["Audit trace<br/>hash chain"]
  end

  subgraph Models["Local models"]
    LLM["MedSwin 7B"]
    EMB["MedEmbed"]
    RR["bge reranker"]
    VER["MiniCheck"]
  end

  subgraph Data
    DB[("MongoDB<br/>documents, chunks,<br/>sessions, traces")]
    IDX[("Dense index<br/>and lexical index")]
  end

  UI --> GATE
  EHR --> GATE
  CLI --> GATE
  GATE --> ORCH
  ORCH --> LLM
  ORCH --> EMB
  ORCH --> RR
  ORCH --> VER
  ORCH --> RULES
  ORCH --> IDX
  ORCH --> DB
  ORCH --> AUDIT
  AUDIT --> DB
```

### Full pipeline

```mermaid
flowchart TD
  Q["Question, optional patient ID"] --> R1["Redact identifiers,<br/>load prior turns"]
  R1 --> N["Normalise query,<br/>choose clinical facets"]
  N --> S["Hybrid retrieval<br/>dense + BM25"]
  S --> RK["Rerank"]
  RK --> MAC["Specialist claims<br/>(full pipeline only)"]
  MAC --> CK["Check claims against passages,<br/>build evidence ledger"]
  CK --> P["Fuse scores, diversify (MMR),<br/>fit the token budget"]
  P --> C["Detect contradictions,<br/>including against the chart"]
  C --> G{"Evidence gate"}
  G -- "gaps and loops left" --> S
  G -- "withheld" --> W["State why, and what was<br/>and was not found"]
  G -- "strong, moderate, limited" --> SY["MedSwin writes the answer"]
  SY --> V["Grounding, risk-number filter,<br/>claim verifier, verdict repair"]
  V --> M["Medication and allergy rules<br/>lead the answer"]
  W --> M
  M --> T["Audit trace, redacted response"]
```

Retrieval runs at most three times (`MAX_RETRIEVE_LOOPS`). A request has a 600 second deadline (`CHAT_DEADLINE_S`).

### Specialist review (MAC)

The full pipeline calls specialists according to the question and the facets still missing. Each returns claims tied to passages. A claim its passage does not support carries no weight.

```mermaid
flowchart LR
  O["Orchestrator<br/>question, facets, candidates"]
  O --> EMR["EMR<br/>patient applicability"]
  O --> CPG["Guideline<br/>concordance"]
  O --> SAF["Safety<br/>contraindications"]
  O --> QUA["Quality<br/>strength of evidence"]
  O --> CRI["Critic<br/>contradictions"]
  EMR --> L["Claim check and<br/>evidence ledger"]
  CPG --> L
  SAF --> L
  QUA --> L
  CRI --> L
  L --> G["Evidence gate"]
```

### Evidence gate

```mermaid
flowchart TD
  A["Passages, facet coverage,<br/>contradictions"] --> B{"Blocker?<br/>no relevant evidence, serious<br/>unresolved conflict, out of scope,<br/>missing source identity"}
  B -- yes --> W["Withheld"]
  B -- no --> L{"Missing facet, weak passages,<br/>or no guideline or safety source<br/>where one is needed?"}
  L -- yes --> LIM["Limited"]
  L -- no --> M{"Open disagreement or<br/>only partly on topic?"}
  M -- yes --> MOD["Moderate"]
  M -- no --> STR["Strong"]
```

A limited or withheld result triggers another targeted search first, while loops remain.

### Safety layers

```mermaid
flowchart TD
  A["Before the model<br/>PHI redaction<br/>retrieved text treated as untrusted<br/>scores computed from chart facts"]
  B["Evidence<br/>facet sufficiency<br/>contradiction ledger"]
  C["After the model<br/>number and drug-name grounding<br/>invented patient risk numbers removed<br/>claim verifier"]
  D["Medication and allergy rules"]
  A --> B --> C --> D --> E["Clinician review"]
```

### Streaming

```mermaid
sequenceDiagram
  participant B as Browser
  participant A as API
  B->>A: POST /api/v1/pipelines/full/chat/stream (run_id)
  A-->>B: status: understanding
  A-->>B: status: searching
  A-->>B: status: checking_evidence
  A-->>B: status: writing
  A-->>B: status: checking_answer
  A-->>B: the checked answer
  A-->>B: final response with sources, checks and trace ID
  Note over B,A: GET .../chat/runs/{run_id} reattaches, POST .../cancel stops
```

No unchecked model text is streamed. The answer is sent after the claim and medication checks.

## Pipelines

| Pipeline | Retrieval | Evidence gate | Specialist review | Medication rules | Use |
| --- | --- | --- | --- | --- | --- |
| `full` | Hybrid + rerank | Yes | Yes | Yes | Default |
| `two-stage` | Hybrid + rerank | Yes | No | Yes | Same evidence gate, without specialist review |
| `naive` | Dense only | No | No | No | Baseline for comparison, not for care decisions |

**Compare all** runs the three on one question, outside the conversation.

## The web app

Screenshots use a synthetic patient (`SYN-2041`). The interface, evidence gate, contradiction ledger, medication rules, score calculation, grounding and response contract are the real code. The retrieved passages, model text and claim-check scores are scripted, so these show behaviour and not model quality. The current conversation, including the questions, answers and patient ID but not the text of chart passages, is kept in this browser tab's `sessionStorage` so a reload can restore it. Closing the tab clears that store.

**Medication alerts and a withheld answer.** An allergy class conflict and an interaction lead the page. The contradiction ledger pairs the passages that disagree.

![Withheld answer with two medication alerts and a contradiction ledger](docs/images/safety-withheld.png)

**Compare all.** The two checked pipelines withhold and raise alerts. Naive RAG answers without checking.

![Full, two-stage and naive results side by side](docs/images/compare.png)

| Live progress | Pipeline and identity |
| --- | --- |
| ![Five stage progress indicator](docs/images/progress.png) | ![Settings panel with four pipeline choices](docs/images/settings.png) |

| Start | Clinician feedback |
| --- | --- |
| ![Start screen with patient ID](docs/images/start.png) | ![Disagreement form with a coded reason](docs/images/feedback.png) |

On a phone, the medication alerts stay at the top and the answer's alert count stays one tap away:

<img src="docs/images/mobile-safety.png" alt="Medication alerts on a phone screen" width="320">

## Run it locally

You need Python 3.12 (the Dockerfile uses 3.12), Node, MongoDB and the model snapshots.

1. Copy the environment template and set the local profile:

   ```bash
   cp env.example .env
   ```

   In `.env`:

   ```ini
   GENERATION_BACKEND=medswin_local
   CLOUD_MODE=false
   MONGODB_URL=mongodb://localhost:27017
   ```

2. Place the model snapshots at the paths in `env.example`: the MedSwin 7B at `MEDSWIN_MODEL_PATH`, MiniCheck at `CLAIM_VERIFIER_PATH`. MedEmbed and the reranker can be fetched by an operator with `POST /api/v1/dashboard/download-models`, which uses the paths `EMBEDDING_MODEL_PATH` and `RERANKER_MODEL_PATH`.

3. Start the model server and the application in two terminals:

   ```bash
   .venv/bin/python scripts/serve-medswin-llm.py   # MedSwin 7B on port 8000
   ./scripts/start-local.sh serve                  # API and web app on port 8100
   ```

   `serve` builds the web app into `web/dist` when it is stale.

| Page | Address |
| --- | --- |
| Clinician app | <http://127.0.0.1:8100/app/> |
| API reference | <http://127.0.0.1:8100/docs> |
| Ops dashboard | <http://127.0.0.1:8100/api/v1/dashboard/> |

Answers from the 7B can take minutes. One request runs at a time on the local model.

To ask from the terminal:

```bash
./scripts/start-local.sh ask --mode all --question "..."
```

Docker Compose runs MongoDB, the API and nginx together. It refuses to start until `MONGO_ROOT_PASSWORD` is set. See [`docker-compose.yml`](docker-compose.yml).

Sign-in is off by default. Before anyone else can reach the server, set `ENABLE_AUTH=true` with the JWT settings in [`env.example`](env.example). The server then refuses to start without a secret of at least 32 characters.

## Operations

| Concern | How it works | Where |
| --- | --- | --- |
| Access | JWT sign-in, care-team authorisation for patients, optional role checks (`ENABLE_RBAC`), operator-only routes, token revocation by user | [`docs/ADMIN.md`](docs/ADMIN.md), `POST /api/v1/auth/revocations` |
| Quotas and load | 20 chat requests per caller per minute by default; 4 chat runs at once (`CHAT_MAX_CONCURRENCY`); excess requests get 429 with `Retry-After` | `app/core/config.py` |
| Audit | Verify the hash chain for every organisation, or one organisation | `scripts/verify_audit_chain.py` |
| Backup | Gzipped extended JSON per collection with a SHA-256 manifest. Check that a backup restores before relying on it | `scripts/backup_db.py backup`, `check`, `restore` |
| Monitoring | Prometheus metrics: requests by pipeline, outcome and abstention reason, and latency | `GET /metrics` |
| Trace export | One answer's full record as a file, or as a FHIR R4 `AuditEvent` | `GET /api/v1/pipelines/traces/{trace_id}/export`, `/audit-event` |

Patient text is not sent to a hosted service unless the yes/no step is configured, and then only as described above. Hosted models are refused unless `ALLOW_HOSTED_MODELS` is set, which only evaluation runs do.

## API

| Route | Purpose |
| --- | --- |
| `POST /api/v1/pipelines/{naive\|two-stage\|full}/chat` | One answer |
| `POST /api/v1/pipelines/{pipeline}/chat/stream` | The same answer, with live stages |
| `GET /api/v1/pipelines/{pipeline}/chat/runs/{run_id}` | Reattach to a running answer |
| `POST /api/v1/pipelines/{pipeline}/chat/runs/{run_id}/cancel` | Stop a running answer |
| `POST /api/v1/pipelines/compare` | All pipelines on one question |
| `POST /api/v1/differential` | Most likely, expanded and can't-miss diagnoses. The red-flag checklist is a draft that has not been clinically reviewed. |
| `GET /cds-services` | CDS Hooks discovery: evidence card and medication safety |
| `GET /api/v1/pipelines/traces/{trace_id}` | Redacted trace |
| `POST /api/v1/pipelines/traces/{trace_id}/feedback` | Clinician agreement or override with a coded reason |
| `GET /metrics` | Prometheus metrics |

Full detail is in [`docs/API.md`](docs/API.md).

## Evaluation status

Three evaluations, on different configurations. None qualifies MedSwin for clinical use.

**Local 7B, two-stage pipeline** (200 balanced BioASQ yes/no questions and 24 unanswerable ones, 12 December 2026):

| Measure | 7B alone | 7B with the external decision step |
| --- | --- | --- |
| Yes/no accuracy when answered (needs 0.85) | **0.588**, fails | 0.966 (85 of 88) |
| Right out of all 200 | 0.335 | 0.425 |
| Citation precision (needs 0.95) | 0.955 | **0.928**, fails |
| Unanswerable withheld (needs 0.95) | 0.958, too few to settle | 24 of 24, too few to settle |

**Graded gate, hosted evaluation generator** (two-stage, 200 balanced yes/no questions and 48 unanswerable, 28 December 2026): this run used a hosted model as an evaluation backend. It is not the local 7B.

| Measure | Result |
| --- | --- |
| Yes/no accuracy when answered | 0.955 on 133 answers (20% abstained) |
| Citation precision, adjudicated | 0.971 |
| Unanswerable withheld | 1.00 on 48, inconclusive on the interval |

Consistency across repeats and counterfactual fairness were not measured in that run.

**Graded gate with repeats and counterfactuals, hosted evaluation generator** (29 to 30 December 2026, code `8316766`): every measured value met its limit. Four checks stay inconclusive because their samples cannot settle them, so the checker exits 1. The citation precision figure is adjudicated and has not yet been confirmed by a clinician. The product owner accepted this run as a documented exception on 30 December 2026 ([`docs/EVALUATION.md`](docs/EVALUATION.md)).

The recorded generator qualification for the local 7B is **fail** for the decision model used on 12 December 2026. No qualification record exists yet for the current decision model. On its own the 7B leans towards "yes" and should not be relied on for yes/no decisions. Release gates report *inconclusive* when a sample is too small ([ADR 0004](docs/adr/0004-release-gates-with-intervals.md)). Every run and its method are in [`docs/EVALUATION.md`](docs/EVALUATION.md).

A system benchmark covers TREC CDS 2016 and BioASQ 13b:

```bash
./scripts/start-local.sh system-eval --smoke
```

`--smoke` is marked as non-benchmark output.

## Known limits

- **The local 7B is weak at yes/no questions on its own.** Patient-specific yes/no verdicts come from it only when no fact list can be read or the question names the patient, and are labelled as not independently checked.
- **Medication checks match words, not meaning.** Drugs are recognised from a list of generic names and common brands, and allergies from common phrasings. A name, abbreviation or phrasing outside those raises no alert, so the chart must still be read. Both web pages say this on every answer.
- **Computed scores must be checked against the chart.** They are read from free text, so unrecognised wording can be misread.
- **Yes/no results vary between runs.** The hosted decision model is pinned to one model name, but that name can change version, so verdicts may shift between releases.
- **Risk scores cover six scores only.** CHA2DS2-VASc, HAS-BLED, CURB-65, qSOFA, Wells PE and HEART are computed from chart facts. Other scores such as GRACE, TIMI and PESI are not, and a model-made score for them is blocked.
- **The differential red-flag checklist has not been clinically reviewed.** Every response carries `red_flags_reviewed: false`.
- **Gaps are not absence.** A gap says the search did not find it. It does not show the thing is missing.
- **Unlabelled names can reach a hosted model.** Patient text is redacted first, but a name with no label or title that is not on the given-name list is not removed. The product owner accepted this on 30 December 2026, and no warning is shown ([ADR 0007](docs/adr/0007-hosted-generation-after-redaction.md)).

## Repository layout

| Path | Contents |
| --- | --- |
| `app/` | FastAPI service: API routes, orchestrators, evidence gate, retrieval, safety checks, audit |
| `web/` | Clinician web app (React, Vite, TypeScript), served at `/app/` |
| `scripts/` | Local launcher, local model server, backups, audit verification, evaluation tools |
| `benchmarks/` | TREC CDS 2016 and BioASQ 13b system evaluation |
| `tests/` | Python tests (`.venv/bin/python -m pytest`) |
| `docs/` | Setup, API, operator and admin guides, evaluation record, [ADRs](docs/adr/) |
| `docs/images/` | Screenshots for this README |

## Development

```bash
.venv/bin/python -m pytest
cd web && npm test && npm run build
```

Changes that affect answers (prompts, gates, retrieval, scoring, safety rules and model settings) must pass the change gate before they are pushed. The repository's pre-push hook runs it. It is set in this clone, and a new clone needs `git config core.hooksPath .githooks`. The hook runs the gate only when the pushed commits touch those files.

## More

- [Setup](docs/SETUP.md), [CLI](docs/CLI.md), [pipelines](docs/PIPELINES.md), [API](docs/API.md)
- [Operator guide](docs/OPERATOR.md), [admin guide](docs/ADMIN.md)
- [Design decisions](docs/adr/) and the [hazard register](docs/safety/hazard-register.md)
- [Runbook](docs/operations/slis-and-runbook.md)
