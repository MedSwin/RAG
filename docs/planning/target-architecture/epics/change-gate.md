# Epic: Fast gate on every change
Covers: CAP-08
Initiative: I-3

## Story S-gate-1: Run a fixed fast question set on each change
Status: ready
Verify: change a prompt in a branch; the fast set runs, check_eval_gates.py reports the absolute gates, scripts/compare_runs.py compares each question with main's baseline, and a failing comparison blocks the merge.
The fast set, scripts/change_gate.sh and scripts/compare_runs.py are written (12 December 2026). Where the gate runs (a pre-push hook on this machine, or a CI runner with the models and a FreeRouter key) is the product owner's choice; until then nothing blocks a merge.
