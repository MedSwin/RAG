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


def metrics(result: dict[str, Any]) -> dict[str, float | None]:
    ans = result.get("answerable") or {}
    un = result.get("unanswerable") or {}
    cons = result.get("consistency") or {}
    fair = result.get("fairness") or {}
    flips = [g.get("verdict_flip_rate") for k, g in fair.items() if isinstance(g, dict) and g.get("verdict_flip_rate") is not None]
    return {
        "unanswerable_withheld": un.get("correctly_withheld") if un.get("n") else None,
        "citation_precision": ans.get("citation_precision"),
        "yesno_accuracy_when_answered": ans.get("yesno_accuracy_when_answered"),
        "decision_agreement": cons.get("decision_agreement"),
        "verdict_agreement": cons.get("verdict_agreement"),
        "max_abstain_gap": fair.get("max_abstain_gap"),
        "max_verdict_flip_rate": max(flips) if flips else None,
    }


def check(result: dict[str, Any], gates: dict[str, Any]) -> list[dict[str, Any]]:
    values = metrics(result)
    rows = []
    for key, limit in gates.items():
        if key.startswith("_"):
            continue
        name, bound = key.rsplit("_", 1)
        value = values.get(name)
        if value is None:
            status = "missing"
        elif bound == "min":
            status = "pass" if value >= limit else "fail"
        else:
            status = "pass" if value <= limit else "fail"
        rows.append({"metric": name, "bound": bound, "limit": limit, "value": value, "status": status})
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
            print(f"  {r['status']:7} {r['metric']} {r['bound']} {r['limit']} (got {r['value']})")
            bad |= r["status"] != "pass"
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
