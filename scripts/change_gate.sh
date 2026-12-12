#!/usr/bin/env bash
# Story S-gate-1: run the fixed fast question set on this working tree and compare it, question by
# question, with the baseline recorded on main (scripts/compare_runs.py).
#
#   scripts/change_gate.sh --record   on main: run the fast set three times and keep it as the baseline
#   scripts/change_gate.sh            on a change: run it again and compare; exit 2 fails the change
#
# The fast set is the first 40 balanced BioASQ yes/no questions (25 yes, 15 no) and 8 unanswerable
# ones, through the two-stage pipeline. CHANGE_GATE_BACKEND and CHANGE_GATE_MODEL choose the
# generator (default FreeRouter fr-fast, about 15 minutes; medswin_local takes about 50). Its API
# uses its own port and database, but it needs the GPU, so do not run it beside another evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
BACKEND=${CHANGE_GATE_BACKEND:-openai_compat}
MODEL=${CHANGE_GATE_MODEL:-fr-fast}
LABEL="change-gate-$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- || echo -dirty)"
BASELINE="artifacts/quality-eval/change-gate-baseline-${BACKEND}.json"
# The baseline is three runs, so the comparison can tell the generator's run-to-run variation from a
# change (scripts/compare_runs.py); a candidate is one run.
REPEATS=1
if [ "${1:-}" = "--record" ]; then
  REPEATS=${CHANGE_GATE_BASELINE_RUNS:-3}
  LABEL="$LABEL-baseline"
fi
EVAL_API_PORT=${EVAL_API_PORT:-18210} .venv/bin/python scripts/eval_quality.py \
  --backend "$BACKEND" --model "$MODEL" --pipelines two-stage --dataset bioasq_yesno_balanced \
  --n-yesno 40 --n-factoid 0 --n-unanswerable 8 --repeats "$REPEATS" --workers 2 \
  --db medswin_change_gate --label "$LABEL"
if [ "${1:-}" = "--record" ]; then
  cp "artifacts/quality-eval/$LABEL.json" "$BASELINE"
  echo "baseline recorded: $BASELINE"
  exit 0
fi
if [ ! -f "$BASELINE" ]; then
  echo "no baseline at $BASELINE: run scripts/change_gate.sh --record on main first" >&2
  exit 1
fi
echo "== absolute release gates (for information; most are inconclusive at this sample size)"
.venv/bin/python scripts/check_eval_gates.py "artifacts/quality-eval/$LABEL.json" || true
echo "== against the baseline (this decides)"
.venv/bin/python scripts/compare_runs.py "$BASELINE" "artifacts/quality-eval/$LABEL.json"
