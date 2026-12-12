# Epic: Complete record per answer
Covers: CAP-05, CAP-11
Initiative: I-2

## Story S-record-1: Record every model step and stamp every input
Status: built
Verify: ask a yes/no question and read the stored trace: decision.yes_no, agent.premise (when on), safety.agent_claim_check and safety.medication_rules tool calls are present, and the release stamp has prompt, gate, index and decision fields.

## Story S-record-2: Record whether output was schema-constrained and why generation stopped
Status: built
Verify: with lm-format-enforcer missing, an answer's trace shows schema_constrained false and the true finish_reason (length or time), and the retry after a 400 is logged.

## Story S-record-3: Export a trace for a reviewer
Status: draft
Verify: export one trace as a file and reconstruct its inputs, passages, checks, model and versions without the database.
