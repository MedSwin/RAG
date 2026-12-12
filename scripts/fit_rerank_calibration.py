#!/usr/bin/env python3
"""Fit Platt scaling for the reranker from stored audit traces and BioASQ relevance labels.

Every chat stores the reranker's score for each passage it ranked (rerank_traces). For a
benchmark question, a passage is relevant when its PubMed ID is one of the question's gold
documents. This fits p = sigmoid((logit - b) / T), the form CalibrationStore applies, on one
question set and reports how well it holds on a disjoint one.

BioASQ labels are incomplete: a relevant abstract the curators did not list counts as
irrelevant here. The fitted probabilities are therefore conservative, not exact.

Usage:
  .venv/bin/python scripts/fit_rerank_calibration.py \
      --fit-db medswin_quality_eval --fit-dataset bioasq_real \
      --test-db medswin_quality_eval_b --test-dataset bioasq_yesno_balanced [--write]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "calibration" / "rerank.json"


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def pairs(db: Any, dataset: str) -> list[tuple[float, int, str]]:
    """(raw logit, relevant, question) for each question-passage pair, first rerank pass only."""
    questions = json.loads((ROOT / "data/benchmarks" / dataset / "questions.json").read_text())
    gold = {q["query"]: {str(x).replace("PMID", "") for x in q["pmids"]} for q in questions}
    seen: dict[tuple[str, str], tuple[float, int, str]] = {}
    for trace in db.traces.find({"query": {"$in": list(gold)}}, {"query": 1, "rerank_traces": 1}):
        for rerank in (trace.get("rerank_traces") or [])[:1]:
            version = str(rerank.get("calibration_version") or "")
            if version and "identity" not in version and "default" not in version:
                continue  # scores already transformed by an earlier fit
            for item in rerank.get("scores") or []:
                chunk = str(item.get("chunk_id") or "")
                p = item.get("p_hat")
                if not chunk or p is None:
                    continue
                raw = item.get("logit")
                value = float(raw) if raw is not None else logit(float(p))
                doc = chunk.split("#")[0].replace("bioasq-", "")
                key = (trace["query"], chunk)
                seen.setdefault(key, (value, int(doc in gold[trace["query"]]), trace["query"]))
    return list(seen.values())


def fit(data: list[tuple[float, int, str]]) -> tuple[float, float]:
    """Return (b, T) for p = sigmoid((x - b) / T) by logistic regression on the raw logit."""
    from sklearn.linear_model import LogisticRegression

    x = [[v] for v, _, _ in data]
    y = [label for _, label, _ in data]
    model = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
    a = float(model.coef_[0][0])
    c = float(model.intercept_[0])
    if a <= 0:
        raise SystemExit(f"fitted slope {a:.3f} is not positive: higher reranker scores would mean less relevant")
    return -c / a, 1.0 / a


def report(data: list[tuple[float, int, str]], b: float, temp: float, bins: int = 10) -> dict[str, Any]:
    """Brier score and expected calibration error, raw against calibrated."""
    def scores(transform):
        probs = [transform(v) for v, _, _ in data]
        labels = [label for _, label, _ in data]
        brier = sum((p - y) ** 2 for p, y in zip(probs, labels)) / len(data)
        ece = 0.0
        table = []
        for i in range(bins):
            lo, hi = i / bins, (i + 1) / bins
            idx = [k for k, p in enumerate(probs) if lo <= p < hi or (i == bins - 1 and p == 1.0)]
            if not idx:
                continue
            conf = sum(probs[k] for k in idx) / len(idx)
            acc = sum(labels[k] for k in idx) / len(idx)
            ece += len(idx) / len(data) * abs(conf - acc)
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx), "mean_p": round(conf, 3), "relevant": round(acc, 3)})
        return {"brier": round(brier, 4), "ece": round(ece, 4), "bins": table}

    raw = scores(lambda v: 1 / (1 + math.exp(-v)))
    cal = scores(lambda v: 1 / (1 + math.exp(-(v - b) / temp)))
    return {
        "pairs": len(data),
        "questions": len({q for _, _, q in data}),
        "relevant": sum(label for _, label, _ in data),
        "raw": raw,
        "calibrated": cal,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mongo", default=os.getenv("MONGODB_URI", "mongodb://localhost:27017"))
    ap.add_argument("--fit-db", default="medswin_quality_eval")
    ap.add_argument("--fit-dataset", default="bioasq_real")
    ap.add_argument("--test-db", default="medswin_quality_eval_b")
    ap.add_argument("--test-dataset", default="bioasq_yesno_balanced")
    ap.add_argument("--write", action="store_true", help=f"write the fit to {OUT.relative_to(ROOT)}")
    ap.add_argument(
        "--keep-identity",
        action="store_true",
        help="with --write, keep raw scores and record the test-set measurement instead of the fit",
    )
    args = ap.parse_args()

    from pymongo import MongoClient

    client = MongoClient(args.mongo, serverSelectionTimeoutMS=5000)
    fit_data = pairs(client[args.fit_db], args.fit_dataset)
    test_data = pairs(client[args.test_db], args.test_dataset)
    fit_q = {q for _, _, q in fit_data}
    if fit_q & {q for _, _, q in test_data}:
        raise SystemExit("fit and test sets share questions")
    if sum(label for _, label, _ in fit_data) < 30:
        raise SystemExit("fewer than 30 relevant pairs to fit on")
    b, temp = fit(fit_data)
    result = {
        "b": round(b, 4),
        "T": round(temp, 4),
        "fit": report(fit_data, b, temp),
        "test": report(test_data, b, temp),
    }
    print(json.dumps(result, indent=1))
    if args.write and args.keep_identity:
        measured = result["test"]["raw"]
        OUT.write_text(json.dumps({
            "b": 0.0,
            "T": 1.0,
            "version": f"identity:measured:{args.test_dataset}:{time.strftime('%Y-%m-%d')}",
            "measured": {
                "dataset": args.test_dataset,
                "pairs": result["test"]["pairs"],
                "questions": result["test"]["questions"],
                "ece": measured["ece"],
                "brier": measured["brier"],
            },
            "rejected_fit": {
                "dataset": args.fit_dataset,
                "b": result["b"],
                "T": result["T"],
                "test_ece": result["test"]["calibrated"]["ece"],
            },
        }, indent=2) + "\n")
        print(f"wrote {OUT}")
    elif args.write:
        OUT.write_text(json.dumps({
            "b": result["b"],
            "T": result["T"],
            "version": f"platt:{args.fit_dataset}:{time.strftime('%Y-%m-%d')}:n={len(fit_data)}",
            "fit_pairs": len(fit_data),
            "test_dataset": args.test_dataset,
            "test_ece": result["test"]["calibrated"]["ece"],
            "test_ece_raw": result["test"]["raw"]["ece"],
        }, indent=2) + "\n")
        print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
