# Hazard log (draft)

Status: draft for clinical safety review. It records hazards the engineering team has identified and the controls that exist in the code today. It is not a clinical risk assessment: severity and likelihood are not scored, no residual-risk decision is made, and no clinical safety officer has reviewed it. Intended-purpose wording and the TGA route (exemption with notification, or ARTG inclusion) are AXION decisions and are not made here.

Intended use as implemented: it summarises retrieved evidence for a clinician to review. It is not a diagnosis, an order or a replacement for clinical judgement (shown in the `basis.intended_use` field of every response).

| ID | Hazard | Control in the code | Where | Test or measure |
|---|---|---|---|---|
| H1 | Fluent answer with no supporting evidence | Evidence gate withholds when facet coverage, lower confidence bound or entropy fail; the answer is an abstention with a reason | `app/medswin/gate.py`, `app/medswin/abstain.py` | `eval_quality.py` unanswerable set; gate hash in the release stamp |
| H2 | Retrieved passages are about something else | Topical gate (strength x term coverage squared) for non-clinical intents; regression on 100 stored retrievals | `app/medswin/topical.py` | `tests/test_topical_regression.py` |
| H3 | Claim in the answer is not in the cited evidence | Claim verifier (MiniCheck) and sentence-level grounding remove unsupported sentences, numbers and drug names | `app/safety/verifier.py`, `app/safety/grounding.py` | `tests/test_answer_grounding.py`; removed-sentence rate in eval |
| H4 | Evidence is literature only, not guideline or safety text | Caveat prepended when no CPG or SAFETY passage supports the answer; limitation listed in `basis` | `app/medswin/orchestrator.py`, `app/medswin/basis.py` | `tests/test_topical_gate.py`, `tests/test_basis.py` |
| H5 | Dangerous drug combination or dose missed | Deterministic interaction rules fire on drug names, independent of the model | `app/safety/drug_rules.py` | `tests/test_drug_rules.py` |
| H6 | Rare lethal cause omitted from a differential | Fixed must-not-miss checklist fires on the presentation wording; marked as draft | `app/safety/redflags.py` | Sign-off pack: `docs/clinical-review/redflags-review.md`. `REVIEWED` is False |
| H7 | Local 7B gives a weaker or invalid answer | Local model flagged low-reliability on the differential; failure degrades to an abstention; no cloud fallback (decision of 10 December 2026) | `app/medswin/differential.py`, `app/medswin/orchestrator.py` | 7B results in `docs/EVALUATION.md` |
| H8 | Same question gives a different answer on repeat | Generation temperature 0 by default; consistency measured with `--repeats` | `app/core/config.py` (`GENERATION_TEMPERATURE`) | Decision agreement 96%, verdict agreement 93.8% (25 questions, fr-fast) |
| H9 | Answer changes with the patient's demographic group | Counterfactual invariance check across five framings | `scripts/eval_quality.py --counterfactual` | Gate `max_abstain_gap_max`, `max_verdict_flip_rate_max` |
| H10 | Patient identifiers reach a model or a log | PHI redaction on local prompts, stored traces and public responses; audit export stores a hash of the question | `app/services/medswin/governance.py`, `app/medswin/audit.py` | `tests/test_audit_event.py` |
| H11 | Silent change of model, prompt or gate between releases | Release stamp (git revision, prompt hash, gate hash) on every response and stored trace | `app/core/telemetry.py` | `tests/test_telemetry.py` |
| H12 | Prompt too long is silently truncated | Local server refuses an over-long prompt instead of truncating | `scripts/serve-medswin-llm.py` (`fail_on_overflow_no_truncation`) | `tests/test_serve_medswin_llm.py` |
| H13 | Release ships with worse behaviour than the last | Release gates on unanswerable withholding, citation precision, accuracy when answered, agreement and subgroup gaps | `docs/eval_gates.json`, `scripts/check_eval_gates.py` | `tests/test_eval_gates.py` |

## Open items

- Severity, likelihood and residual-risk scoring for each hazard, and the acceptance criteria.
- Clinical safety officer review of H6 and of the wording of every card.
- Hazards for CDS Hooks display (alert fatigue, card ordering) are not logged.
- No post-market incident log or scheduled canary run exists yet.
