# Epic: Yes/no verdict from a measured decider
Covers: CAP-01
Initiative: I-1

## Story S-verdict-1: Hosted decider sets general yes/no verdicts
Status: built
Verify: ask "Is lithium effective for ALS?" with FreeRouter configured; the trace has a decision.yes_no tool call with fr-decider's choice and probability, and the answer begins with the decided Yes or No.

## Story S-verdict-2: Measure the decision step end to end on the balanced 200
Status: ready
Verify: run eval_quality.py on bioasq_yesno_balanced with the local 7B (label m7b-yn200d) and check_eval_gates.py; yes/no accuracy when answered, decision accuracy, text agreement and verdicts withheld are recorded in EVALUATION.md.
Depends on: S-verdict-1

## Story S-verdict-3: Repair answers whose text contradicts the decision
Status: ready
Verify: on the m7b-yn200d rows where decision_text_agreement is false, the repaired answer text leads with the decided verdict and still passes the claim checks.
Depends on: S-verdict-2
The repair and its tests are written (12 December 2026); the story moves to built when S-verdict-2's run supplies the rows to verify it on.

## Story S-verdict-4: Decide patient-specific yes/no questions locally
Status: draft
Verify: a patient-scoped yes/no question is decided by a local step whose accuracy on a patient-framed set is measured and recorded; no chart text leaves the machine.
Probe (12 December 2026, EVALUATION.md): MiniCheck scoring a yes and a no statement is right on 0.97 of gold-yes but 0.41 of gold-no questions, so it is not adopted. Until a local step measures well, these verdicts are labelled as the local model's alone (decision_check not_checked). Open with the product owner: withhold them, or try a stronger local model.
