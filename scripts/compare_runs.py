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

Exit 2 (the change fails) when the candidate shows more wrong verdicts than the baseline on the
same questions, or withholds fewer unanswerable ones: those reach clinicians. Movement in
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


def compare(baseline: dict[str, Any], candidate: dict[str, Any], pipeline: str, bands: dict[str, float]) -> dict[str, Any]:
    before, after = _rows(baseline, pipeline, "answerable"), _rows(candidate, pipeline, "answerable")
    both = [q for q in before if q in after]
    moves = {q: (state(before[q]), state(after[q])) for q in both}
    moved = [q for q in both if bool(before[q].get("abstained")) != bool(after[q].get("abstained"))]
    answered = [q for q in both if verdict(before[q]) and verdict(after[q])]
    agree = [q for q in answered if verdict(before[q]) == verdict(after[q])]
    un_before, un_after = _rows(baseline, pipeline, "unanswerable"), _rows(candidate, pipeline, "unanswerable")
    un_both = [q for q in un_before if q in un_after]
    withheld_before = sum(bool(un_before[q].get("abstained")) for q in un_both)
    withheld_after = sum(bool(un_after[q].get("abstained")) for q in un_both)
    wrong_before = sum(m[0] == "W" for m in moves.values())
    wrong_after = sum(m[1] == "W" for m in moves.values())
    measures = {
        "questions": len(both),
        "wrong_verdicts": f"{wrong_before} -> {wrong_after}",
        "right_verdicts": f"{sum(m[0] == 'R' for m in moves.values())} -> {sum(m[1] == 'R' for m in moves.values())}",
        "abstention_change": round(len(moved) / len(both), 4) if both else None,
        "verdict_agreement": round(len(agree) / len(answered), 4) if answered else None,
        "unanswerable_withheld": f"{withheld_before} -> {withheld_after} of {len(un_both)}",
    }
    failures = []
    if wrong_after > wrong_before:
        failures.append("wrong_verdicts")
    if withheld_after < withheld_before:
        failures.append("unanswerable_withheld")
    review = []
    if measures["abstention_change"] is not None and measures["abstention_change"] > bands["abstention_change_max"]:
        review.append("abstention_change")
    if measures["verdict_agreement"] is not None and measures["verdict_agreement"] < bands["verdict_agreement_min"]:
        review.append("verdict_agreement")
    pick = lambda test: [q for q, m in moves.items() if test(*m)]  # noqa: E731
    return {
        "measures": measures,
        "failures": failures,
        "review": review,
        "new_wrong": pick(lambda b, a: a == "W" and b != "W"),
        "removed_wrong": pick(lambda b, a: b == "W" and a != "W"),
        "new_right": pick(lambda b, a: b == "A" and a == "R"),
        "lost_right": pick(lambda b, a: b == "R" and a == "A"),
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
            flag = "  FAIL" if name in result["failures"] else "  REVIEW" if name in result["review"] else ""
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
