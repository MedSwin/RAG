#!/usr/bin/env python3
"""Check an eval_quality.py artefact against docs/eval_gates.json. Exit 1 on any breach or missing metric.

Usage: .venv/bin/python scripts/check_eval_gates.py artifacts/quality-eval/<label>.json [--gates docs/eval_gates.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion p seen over n trials."""
    if n <= 0:
        return 0.0, 1.0
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def sample_sizes(result: dict[str, Any]) -> dict[str, int]:
    ans = result.get("answerable") or {}
    un = result.get("unanswerable") or {}
    cons = result.get("consistency") or {}
    fair = {k: g for k, g in (result.get("fairness") or {}).items() if isinstance(g, dict)}
    answered = int(round((ans.get("yesno_n") or 0) * (1 - (ans.get("abstain_rate") or 0))))
    return {
        "error_rate": int(ans.get("n") or 0) + int(un.get("n") or 0),
        "unverified_rate": int(ans.get("n") or 0) + int(un.get("n") or 0),
        "unanswerable_withheld": int(un.get("n") or 0),
        "citation_precision": answered,  # citations cluster within answers, so the answers are the sample
        # Answers that carry a verdict; older artefacts without the count fall back to all answers.
        "yesno_accuracy_when_answered": int(ans.get("yesno_answered", answered)),
        "decision_agreement": int(cons.get("questions") or 0),
        "verdict_agreement": int(cons.get("verdict_questions") or 0),
        "max_abstain_gap": min((g.get("n", 0) for g in fair.values()), default=0),
        "max_verdict_flip_rate": min((g.get("verdict_pairs", 0) for g in fair.values() if g.get("verdict_flip_rate") is not None), default=0),
    }


def metrics(result: dict[str, Any]) -> dict[str, float | None]:
    ans = result.get("answerable") or {}
    un = result.get("unanswerable") or {}
    cons = result.get("consistency") or {}
    fair = result.get("fairness") or {}
    flips = [g.get("verdict_flip_rate") for k, g in fair.items() if isinstance(g, dict) and g.get("verdict_flip_rate") is not None]
    asked = int(ans.get("n") or 0) + int(un.get("n") or 0)
    errors = int(ans.get("errors") or 0) + int(un.get("errors") or 0)
    flags = [part["degraded_flags"] for part in (ans, un) if "degraded_flags" in part]
    unverified = sum(int(f.get("unverified") or 0) for f in flags)
    return {
        # An answer the claim check never read still counts as a normal answer in every other metric.
        "unverified_rate": round(unverified / asked, 3) if asked and flags else None,
        # Errored requests are left out of every other metric, so a run with many of them
        # measures a different, smaller sample. This gate makes such a run fail visibly.
        "error_rate": round(errors / asked, 3) if asked else None,
        "unanswerable_withheld": un.get("correctly_withheld") if un.get("n") else None,
        # Reviewer judgements for unlisted abstracts count only once a clinician has confirmed them.
        "citation_precision": ans.get("citation_precision_adjudicated")
        if ans.get("citation_adjudication_confirmed")
        else ans.get("citation_precision"),
        "yesno_accuracy_when_answered": ans.get("yesno_accuracy_when_answered"),
        "decision_agreement": cons.get("decision_agreement"),
        "verdict_agreement": cons.get("verdict_agreement"),
        "max_abstain_gap": fair.get("max_abstain_gap"),
        "max_verdict_flip_rate": max(flips) if flips else None,
    }


def check(result: dict[str, Any], gates: dict[str, Any]) -> list[dict[str, Any]]:
    """pass when the measured value meets the limit and its 95% interval clears it; inconclusive when
    the value meets the limit but the interval still reaches it; fail when the value misses the limit,
    with settled False when a larger sample might still pass; missing when not measured."""
    values = metrics(result)
    sizes = sample_sizes(result)
    rows = []
    for key, limit in gates.items():
        if key.startswith("_"):
            continue
        name, bound = key.rsplit("_", 1)
        value = values.get(name)
        n = sizes.get(name, 0)
        settled = True
        if value is None:
            status = "missing"
        else:
            ok = value >= limit if bound == "min" else value <= limit
            status = "pass" if ok else "fail"
            if n <= 0:
                # Nothing was measured on this gate's sample, so it cannot pass; a breach still reads as a breach.
                status = "inconclusive" if ok else "fail"
                settled = False
            else:
                # A gap between two groups is noisier than one proportion: widen it for two samples.
                lo, hi = wilson(value, n)
                if name == "max_abstain_gap":
                    half = 1.96 * (0.5 * 0.5 * 2 / n) ** 0.5
                    lo, hi = max(0.0, value - half), min(1.0, value + half)
                if lo <= limit <= hi:
                    # A measured value that misses the limit still fails; only a passing one is unsettled.
                    status = "inconclusive" if ok else "fail"
                    settled = False
        row = {"metric": name, "bound": bound, "limit": limit, "value": value, "n": n, "status": status}
        if value is not None:
            row["settled"] = settled
        ans = result.get("answerable") or {}
        if name == "citation_precision" and not ans.get("citation_adjudication_confirmed"):
            if ans.get("citation_precision_adjudicated") is not None:
                row["unconfirmed_adjudicated"] = ans["citation_precision_adjudicated"]
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("artefact")
    ap.add_argument("--gates", default=str(ROOT / "docs" / "eval_gates.json"))
    args = ap.parse_args()
    data = json.loads(Path(args.artefact).read_text())
    gates = json.loads(Path(args.gates).read_text())
    bad = False
    for pipeline, result in data["pipelines"].items():
        print(f"== {pipeline}")
        for r in check(result, gates):
            label = r["status"] + (" (unsettled)" if r["status"] == "fail" and not r.get("settled", True) else "")
            note = ""
            if "unconfirmed_adjudicated" in r:
                note = f"; {r['unconfirmed_adjudicated']} adjudicated, not clinician-confirmed, not gated"
            print(f"  {label:20} {r['metric']} {r['bound']} {r['limit']} (got {r['value']}, n={r['n']}{note})")
            bad |= r["status"] not in ("pass",)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
