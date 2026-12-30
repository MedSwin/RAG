#!/usr/bin/env python3
"""Compare two eval_quality.py runs on the same questions, question by question (story S-gate-1).

Usage: .venv/bin/python scripts/compare_runs.py BASELINE.json CANDIDATE.json [--pipeline two-stage] [--bands docs/canary/bands.json] [--json]

Absolute release gates are inconclusive on a small fast set; a paired comparison is not, because
each question is its own control. Each answerable question both runs asked is right (R), wrong (W)
or without a verdict (A: withheld, or no yes/no) in each run. The comparison lists:

- new_wrong: a wrong verdict the baseline did not show (R or A to W);
- removed_wrong: a wrong verdict the candidate no longer shows (W to R or A);
- new_right and lost_right: A to R, and R to A;
- abstention_change and verdict_agreement, checked against docs/canary/bands.json for review.

Unanswerable questions are compared on whether each run withheld them.

A baseline recorded with --repeats N holds N runs. A hosted generator varies between runs even at
temperature 0 (4 to 12 percent of questions changed between answered and withheld in earlier repeats),
so with several baseline runs a candidate's wrong verdict is new only when no baseline run showed it,
and a wrong verdict is removed only when every baseline run showed it. With one baseline run this is
the plain comparison.

Exit 2 (the change fails) when the candidate shows more wrong verdicts than the baseline on the
same questions, withholds fewer unanswerable ones, or gives fewer right verdicts than the baseline's
mean by more than the baseline runs differ among themselves (zero for a one-run baseline): those
reach clinicians, or withhold answers that were right. It also fails when
more than 2% of the candidate's requests or yes/no decisions errored, because what did not run was not
checked (ADR 0006: with the decider down, the written verdict stands). Movement in
abstention or verdicts alone is printed for review, because a deliberate change is expected to move
them. Exit 1 when the runs share no questions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _rows(artefact: dict[str, Any], pipeline: str, group: str) -> dict[str, dict[str, Any]]:
    rows = ((artefact.get("pipelines") or {}).get(pipeline) or {}).get("rows", {}).get(group) or []
    return {r["query"]: r for r in rows if r.get("query") and not r.get("error")}


def verdict(row: dict[str, Any]) -> str | None:
    if row.get("abstained") or row.get("verdict_withheld"):
        return None
    pred = str(row.get("pred") or "").strip().lower()
    return pred if pred in ("yes", "no") else None


def state(row: dict[str, Any]) -> str:
    """R right, W wrong, A no verdict shown (withheld, or no yes/no), U gold unknown."""
    shown = verdict(row)
    if shown is None:
        return "A"
    if row.get("truth") not in ("yes", "no"):
        return "U"
    return "R" if shown == row["truth"] else "W"


# The release gate's own limit (docs/eval_gates.json error_rate).
MAX_ERROR_RATE = 0.02


def errored(artefact: dict[str, Any], pipeline: str) -> tuple[int, int]:
    """(errored, asked) over the candidate's first pass, answerable and unanswerable."""
    rows = ((artefact.get("pipelines") or {}).get(pipeline) or {}).get("rows", {})
    asked = [*(rows.get("answerable") or []), *(rows.get("unanswerable") or [])]
    return sum(bool(r.get("error")) for r in asked), len(asked)


def errored_decisions(artefact: dict[str, Any], pipeline: str) -> tuple[int, int]:
    """(errored, attempted) hosted yes/no decisions over the candidate's first pass."""
    rows = ((artefact.get("pipelines") or {}).get(pipeline) or {}).get("rows", {}).get("answerable") or []
    statuses = [(r.get("decision") or {}).get("status") for r in rows]
    attempted = [s for s in statuses if s and s != "not_checked"]
    return attempted.count("error"), len(attempted)


def baseline_runs(baseline: dict[str, Any], pipeline: str) -> list[dict[str, dict[str, Any]]]:
    """The baseline's answerable runs: the first, then each repeat with the gold answer joined from the first."""
    first = _rows(baseline, pipeline, "answerable")
    runs = [first]
    for repeat in ((baseline.get("pipelines") or {}).get(pipeline) or {}).get("rows", {}).get("repeats") or []:
        runs.append({r["query"]: {**r, "truth": first[r["query"]].get("truth")} for r in repeat if r.get("query") in first and not r.get("error")})
    return runs


def compare(baseline: dict[str, Any], candidate: dict[str, Any], pipeline: str, bands: dict[str, float]) -> dict[str, Any]:
    runs = baseline_runs(baseline, pipeline)
    before, after = runs[0], _rows(candidate, pipeline, "answerable")
    both = [q for q in before if q in after]
    moves = {q: (state(before[q]), state(after[q])) for q in both}
    seen = {q: [state(run[q]) for run in runs if q in run] for q in both}
    moved = [q for q in both if bool(before[q].get("abstained")) != bool(after[q].get("abstained"))]
    answered = [q for q in both if verdict(before[q]) and verdict(after[q])]
    agree = [q for q in answered if verdict(before[q]) == verdict(after[q])]
    un_before, un_after = _rows(baseline, pipeline, "unanswerable"), _rows(candidate, pipeline, "unanswerable")
    un_both = [q for q in un_before if q in un_after]
    withheld_before = sum(bool(un_before[q].get("abstained")) for q in un_both)
    withheld_after = sum(bool(un_after[q].get("abstained")) for q in un_both)
    wrong_after = sum(m[1] == "W" for m in moves.values())
    wrong_runs = "/".join(str(sum(state(run[q]) == "W" for q in both if q in run)) for run in runs)
    right_runs = [sum(state(run[q]) == "R" for q in both if q in run) for run in runs]
    right_after = sum(m[1] == "R" for m in moves.values())
    # Right answers the candidate may lose: the spread the baseline runs show among themselves (zero for one run).
    right_spread = max(right_runs) - min(right_runs)
    new_wrong = [q for q in both if moves[q][1] == "W" and "W" not in seen[q]]
    removed_wrong = [q for q in both if moves[q][1] != "W" and all(s == "W" for s in seen[q])]
    measures = {
        "questions": len(both),
        "baseline_runs": len(runs),
        "wrong_verdicts": f"{wrong_runs} -> {wrong_after}",
        "new_wrong_beyond_baseline": f"{len(new_wrong)} new, {len(removed_wrong)} removed",
        "right_verdicts": f"{'/'.join(map(str, right_runs))} -> {right_after}",
        "right_loss_allowed": right_spread,
        "abstention_change": round(len(moved) / len(both), 4) if both else None,
        "verdict_agreement": round(len(agree) / len(answered), 4) if answered else None,
        "unanswerable_withheld": f"{withheld_before} -> {withheld_after} of {len(un_both)}",
    }
    broken, asked = errored(candidate, pipeline)
    measures["errored_requests"] = f"{broken} of {asked}"
    undecided, attempted = errored_decisions(candidate, pipeline)
    measures["errored_decisions"] = f"{undecided} of {attempted}"
    failures = []
    if asked and broken / asked > MAX_ERROR_RATE:
        failures.append("errored_requests")
    if attempted and undecided / attempted > MAX_ERROR_RATE:
        failures.append("errored_decisions")
    if len(new_wrong) > len(removed_wrong):
        failures.append("wrong_verdicts")
    if withheld_after < withheld_before:
        failures.append("unanswerable_withheld")
    # Withholding right answers is a failure too, not only a wrong verdict: the mean baseline count may
    # fall below the candidate's by no more than the baseline runs differ among themselves (EVAL-01).
    if sum(right_runs) / len(right_runs) - right_after > right_spread:
        failures.append("right_verdicts")
    review = []
    if measures["abstention_change"] is not None and measures["abstention_change"] > bands["abstention_change_max"]:
        review.append("abstention_change")
    if measures["verdict_agreement"] is not None and measures["verdict_agreement"] < bands["verdict_agreement_min"]:
        review.append("verdict_agreement")
    return {
        "measures": measures,
        "failures": failures,
        "review": review,
        "new_wrong": new_wrong,
        "removed_wrong": removed_wrong,
        "new_right": [q for q in both if moves[q][1] == "R" and all(s == "A" for s in seen[q])],
        "lost_right": [q for q in both if moves[q][1] == "A" and all(s == "R" for s in seen[q])],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    ap.add_argument("--pipeline", default="two-stage")
    ap.add_argument("--bands", default=str(ROOT / "docs" / "canary" / "bands.json"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    bands = json.loads(Path(args.bands).read_text(encoding="utf-8"))
    result = compare(json.loads(Path(args.baseline).read_text()), json.loads(Path(args.candidate).read_text()), args.pipeline, bands)
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        for name, value in result["measures"].items():
            flag = "  FAIL" if name in result["failures"] or (name == "new_wrong_beyond_baseline" and "wrong_verdicts" in result["failures"]) else "  REVIEW" if name in result["review"] else ""
            print(f"  {name:22} {value}{flag}")
        for label in ("new_wrong", "removed_wrong", "new_right", "lost_right"):
            for query in result[label][:10]:
                print(f"  {label:13} {query[:110]}")
    if not result["measures"]["questions"]:
        print("the runs share no answerable questions", file=sys.stderr)
        return 1
    return 2 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
