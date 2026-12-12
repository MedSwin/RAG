# Epic: Fast gate on every change
Covers: CAP-08
Initiative: I-3

## Story S-gate-1: Run a fixed fast question set on each change
Status: draft
Verify: change a prompt in a branch; the fast set runs, check_eval_gates.py reports the result, and a failing gate blocks the merge.
