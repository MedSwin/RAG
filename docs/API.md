# API v2

| Method | Route | Purpose |
| --- | --- | --- |
| POST | `/api/v1/pipelines/{naive|two-stage|full}/chat` | Typed pipeline execution |
| POST | `/api/v1/pipelines/compare` | Generic comparison |
| GET | `/api/v1/pipelines/ready` | v2 profile readiness |
| GET | `/api/v1/pipelines/traces/{trace_id}` | Redacted trace |
| GET | `/api/v1/pipelines/sessions/{session_id}` | Session summary |

Responses include `pipeline`, `generator_profile`, `answer_artifact`, `ranked_evidence`, evidence, policy, degradations, timing, and trace ID. Benchmark metadata is accepted only with `SYSTEM_EVAL_MODE=true`. Ingestion uses `/api/v1/storage/chunks`.

## CDS Hooks

| Method | Route | Hook | Purpose |
| --- | --- | --- | --- |
| GET | `/cds-services` | | Discovery |
| POST | `/cds-services/medswin-evidence` | `patient-view` | Evidence-gated answer card |
| POST | `/cds-services/medswin-medication-safety` | `order-sign` | Fixed medication rules |
| POST | `/cds-services/medswin-medication-safety-select` | `order-select` | Fixed medication rules |

The medication services read `context.draftOrders` and the `medications` and `allergies` prefetch bundles. They call no model. The rule table in `app/safety/drug_rules.py` holds the ONC high-priority pairs as published: 14 of the 15 "never co-prescribe" pairs (Phansalkar 2012; the QT pair needs the licensed CredibleMeds list), the 16 pairs the 2013 panel kept interruptive, and the 33 pairs it made non-interruptive (Phansalkar 2013). They map to `critical`, `warning`, and one shared `info` card. A drug in the same class as an active allergy is `critical`. A cross-class reaction, such as a penicillin allergy and a cephalosporin, is not asserted, because the table does not hold side chains.

Two-stage and full chat run the same rules after synthesis. The drugs the answer names are checked against drugs in the question, up to 20 recent chart rows, and chart allergy lines. A critical or warning alert leads the answer, is stored as `medication_safety` on the response and the trace, and adds its own card to the `patient-view` result.
