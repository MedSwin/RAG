# Epic: Yes/no verdict from a measured decider
Covers: CAP-01
Initiative: I-1

## Story S-verdict-1: Hosted decider sets general yes/no verdicts
Status: built
Verify: ask "Is lithium effective for ALS?" with the decision model configured (`DECISION_MODEL`, pinned to `jev/jev-latest` since 30 December 2026); the trace has a decision.yes_no tool call with that model's choice and probability, and the answer begins with the decided Yes or No.

## Story S-verdict-2: Measure the decision step end to end on the balanced 200
Status: built
Verify: run eval_quality.py on bioasq_yesno_balanced with the local 7B (label m7b-yn200d) and check_eval_gates.py; yes/no accuracy when answered, decision accuracy, text agreement and verdicts withheld are recorded in EVALUATION.md.
Depends on: S-verdict-1
Recorded 12 December 2026: yes/no accuracy when answered 0.966 on 88 (was 0.588), decision right 94 of 97, first-word agreement 104 of 130, no verdict shown on 112 of 200. Citation precision 0.928 fails its gate.

## Story S-verdict-3: Repair answers whose text contradicts the decision
Status: ready
Verify: on the m7b-yn200d rows where decision_text_agreement is false, the repaired answer text leads with the decided verdict and still passes the claim checks.
Depends on: S-verdict-2
The repair and its tests are written (12 December 2026). On the 14 decided rows whose text contradicted the verdict, no contradiction was shown on the new code, but none was repaired (7 withheld as unrepairable). The repair now records why it failed; the 26 rows whose first word disagreed (14 decided, 12 not settled) are to be re-asked to find out, before the story can move to built.

## Story S-verdict-4: Decide patient-specific yes/no questions without sending the chart
Status: built
Verify: a patient-scoped yes/no question carrying a chart is decided by the hosted decision model from a locally extracted fact list (age band, sex, current medicines, allergies); the request body shows no chart text or identifier, and the trace shows decision.yes_no with basis patient_facts. When nothing can be extracted, or the question names the patient, the verdict stays the local model's and says so.
Measured on synthetic charts (EVALUATION.md, 13 December 2026): right on 103 of 110 decided (0.936), no identifiers in 362 payloads. The local MiniCheck alternative failed (0.41 on gold-no) and is not used. ADR 0006 amended; DECISION_PATIENT_FACTS_ENABLED turns it off. It does not decide "no interaction found": medication alerts stay deterministic.
