#!/usr/bin/env python3
"""Pre-push hook body (.githooks/pre-push): run the change gate when a push changes what answers are made of.

Git passes one line per pushed ref on standard input: <local ref> <local sha> <remote ref> <remote sha>.
When any pushed commit touches prompts, the evidence and answer gates, retrieval, scoring or model
settings (GATED below), this runs scripts/change_gate.sh on the working tree and blocks the push if the
comparison with the recorded baseline fails (exit 2). Pushes that touch only other files pass at once.

- The tree must be the commit being pushed, with no uncommitted changes, because the gate measures the
  working tree.
- A tree that passed is remembered (.git/change-gate/), so re-pushing it, or a commit that only rewords
  the message, does not run the gate again.
- When the first run fails, the gate runs once more and blocks only if that fails too: a hosted
  generator varies from run to run, and a real regression shows in both runs.
- CHANGE_GATE=off skips it with a warning (git push --no-verify does the same); use it only for a push
  that cannot change answers, such as a revert of a gated commit.

Exit 0 lets the push go ahead; any other exit blocks it.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZERO = "0" * 40
# What an answer is made of. Audit, export and card formatting modules in app/medswin do not change answers.
GATED = (
    "app/prompts/",
    "app/services/prompts/",
    "app/agents/",
    "app/medswin/",
    "app/retrieval/",
    "app/indexes/",
    "app/scoring/",
    "app/safety/",
    "app/models/",
    "app/services/medswin/",
    "app/services/reranker.py",
    "app/services/strategy.py",
    "app/core/config.py",
    "scripts/serve-medswin-llm.py",
    "scripts/compare_runs.py",
    "scripts/check_eval_gates.py",
    "docs/eval_gates.json",
    # The eval harness, the qualification record and the gate tooling itself (EVAL-08).
    "scripts/eval_quality.py",
    "scripts/qualify_generator.py",
    "app/core/qualification.py",
    "docs/generator_qualification.json",
    "docs/canary/bands.json",
    "scripts/change_gate.sh",
    "scripts/pre_push_gate.py",
    ".githooks/pre-push",
)
NOT_GATED = ("app/medswin/audit.py", "app/medswin/cds.py", "app/medswin/trace_chain.py", "app/medswin/trace_export.py")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def gated(paths: list[str]) -> list[str]:
    return [p for p in paths if p.startswith(GATED) and p not in NOT_GATED]


def changed_files(local_sha: str, remote_sha: str) -> list[str]:
    """Files the pushed commits change. A new branch is compared with where it left origin/main."""
    if remote_sha == ZERO:
        try:
            base = git("merge-base", local_sha, "origin/main")
        except subprocess.CalledProcessError:
            return git("ls-tree", "-r", "--name-only", local_sha).splitlines()
    else:
        base = remote_sha
    try:
        # Without rename detection a file moved out of a gated folder still lists its old path.
        return git("diff", "--name-only", "--no-renames", base, local_sha).splitlines()
    except subprocess.CalledProcessError:
        # The remote commit is not here (fetch first): treat every file as changed.
        return git("ls-tree", "-r", "--name-only", local_sha).splitlines()


def run_gate() -> int:
    return subprocess.run(["bash", str(ROOT / "scripts" / "change_gate.sh")], cwd=ROOT).returncode


def main(lines: list[str]) -> int:
    pushed = []
    for line in lines:
        parts = line.split()
        if len(parts) == 4 and parts[1] != ZERO:  # a deleted ref pushes nothing
            pushed.append((parts[1], parts[3]))
    touched = sorted({f for local, remote in pushed for f in gated(changed_files(local, remote))})
    if not touched:
        print("change gate: not needed (no prompt, gate, retrieval, scoring or model change)", file=sys.stderr)
        return 0
    print(f"change gate: this push changes {len(touched)} file(s) that shape answers, for example {', '.join(touched[:3])}", file=sys.stderr)
    if os.environ.get("CHANGE_GATE", "").lower() == "off":
        print("change gate: SKIPPED because CHANGE_GATE=off", file=sys.stderr)
        return 0
    head = git("rev-parse", "HEAD")
    if any(local != head for local, _ in pushed) or git("status", "--porcelain", "--untracked-files=no"):
        print("change gate: the gate measures the working tree, so check out the commit being pushed with no "
              "uncommitted changes, then push again", file=sys.stderr)
        return 1
    backend = os.environ.get("CHANGE_GATE_BACKEND", "openai_compat")
    if not (ROOT / "artifacts" / "quality-eval" / f"change-gate-baseline-{backend}.json").exists():
        print(f"change gate: no baseline for {backend}; run scripts/change_gate.sh --record on main first", file=sys.stderr)
        return 1
    marker = Path(git("rev-parse", "--git-common-dir"))
    marker = (marker if marker.is_absolute() else ROOT / marker) / "change-gate" / f"passed-{backend}-{git('rev-parse', 'HEAD^{tree}')}"
    if marker.exists():
        print("change gate: this tree already passed", file=sys.stderr)
        return 0
    print("change gate: running the fast question set (about 15 minutes with fr-fast) ...", file=sys.stderr)
    code = run_gate()
    if code == 2:
        print("change gate: the comparison failed; running it once more to rule out run-to-run variation ...", file=sys.stderr)
        code = run_gate()
        if code == 2:
            print("change gate: FAILED twice, push blocked. The new wrong verdicts are listed above.", file=sys.stderr)
            return 2
        if code == 0:
            print("change gate: passed on the second run (the first failure was within run-to-run variation)", file=sys.stderr)
    if code != 0:
        print(f"change gate: could not complete (exit {code}), push blocked", file=sys.stderr)
        return code
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(head + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.stdin.read().splitlines()))
