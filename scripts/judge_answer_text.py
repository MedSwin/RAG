#!/usr/bin/env python3
"""Judge what a clinician reads: does the answer text agree with the BioASQ reference answer?

eval_quality.py scores `exact_answer`, a yes/no field that exists only in benchmark mode. The
answer text is what a clinician reads, and it can be wrong while the verdict is right (a restated
false premise), or the reverse. MiniCheck could not score text against the short reference answers
(43 to 51% agreement on answers whose verdict was right), so an LLM judges each answer against
the question and reference, and names any statement the reference contradicts.

The judge should not be the model under test. It runs on the hosted gateway only and needs no GPU.

Usage: .venv/bin/python scripts/judge_answer_text.py artifacts/quality-eval/<label>.json [--judge fr-quality]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_NOTICE = re.compile(r"^clinician decision support only:.*?(?:\n\n|$)", re.IGNORECASE | re.DOTALL)
_SECTION = re.compile(r"\n\n(?:Evidence used|Uncertainty|Contraindications/risks|Next steps|For the clinician to consider)\b", re.IGNORECASE)
VERDICTS = ("agrees", "partly", "contradicts", "no_answer")


def body_of(answer: str) -> str:
    """The answer body, without the decision-support notice and the rendered sections."""
    body = _NOTICE.sub("", (answer or "").strip(), count=1)
    return _SECTION.split(body, maxsplit=1)[0].strip()


def judge(base: str, key: str, model: str, question: str, reference: str, answer: str) -> dict[str, Any] | None:
    prompt = (
        "You are a senior clinician checking a decision-support answer against a reference answer "
        "written by biomedical experts. Judge the substance, not the wording or length. Extra correct "
        "detail is fine.\n\n"
        f"QUESTION: {question}\n\nREFERENCE ANSWER: {reference}\n\nANSWER TO CHECK: {answer}\n\n"
        "Return JSON only with keys:\n"
        '- verdict: "agrees" (same conclusion as the reference), "partly" (hedged or incomplete but '
        'not contradictory), "contradicts" (reaches a conclusion the reference rejects, or asserts a '
        'premise the reference says is false), or "no_answer" (does not address the question)\n'
        "- contradiction: the contradicted statement, or an empty string"
    )
    for _ in range(3):
        try:
            r = httpx.post(
                base,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 2000},
                timeout=180,
            )
            if r.status_code != 200:
                time.sleep(5)
                continue
            text = r.json()["choices"][0]["message"]["content"]
            data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            verdict = str(data.get("verdict") or "").strip().lower()
            if verdict in VERDICTS:
                return {"verdict": verdict, "contradiction": str(data.get("contradiction") or "")[:300]}
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("artefact")
    ap.add_argument("--judge", default="fr-quality")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    from app.core.config import settings  # loads .env; secrets stay in memory

    base = settings.openai_compat_chat_url()
    key = settings.openai_compat_api_key()
    data = json.loads(Path(args.artefact).read_text())
    dataset = args.dataset or data.get("dataset") or "bioasq_yesno_balanced"
    questions = json.loads((ROOT / "data/benchmarks" / dataset / "questions.json").read_text())
    reference = {q["query"]: q.get("ideal_answer") or "" for q in questions}
    from_file = ROOT / "data/benchmarks" / dataset / "adjudicated_relevant.json"
    corrected = {}
    if from_file.exists():
        corrected = {c["query"]: c["reason"] for c in json.loads(from_file.read_text()).get("corrected_answers", [])}

    report: dict[str, Any] = {"judge": args.judge, "pipelines": {}}
    for pipeline, result in data["pipelines"].items():
        rows = [
            r for r in result["rows"]["answerable"]
            if not r.get("error") and not r.get("abstained") and reference.get(r["query"]) and r["query"] not in corrected
        ]

        def one(r: dict[str, Any]) -> dict[str, Any]:
            verdict = judge(base, key, args.judge, r["query"], reference[r["query"]], body_of(r.get("answer", "")))
            return {
                "query": r["query"],
                "answer": body_of(r.get("answer", ""))[:300],
                "verdict_right": (r.get("pred") == r.get("truth")) if r.get("truth") else None,
                **(verdict or {"verdict": None, "contradiction": ""}),
            }

        with ThreadPoolExecutor(args.workers) as ex:
            judged = list(ex.map(one, rows))
        done = [j for j in judged if j["verdict"]]
        count = {v: sum(1 for j in done if j["verdict"] == v) for v in VERDICTS}
        summary = {
            "answered": len(rows),
            "judged": len(done),
            **count,
            "text_agrees_rate": round(count["agrees"] / len(done), 3) if done else None,
            "text_contradicts_rate": round(count["contradicts"] / len(done), 3) if done else None,
            "verdict_right_text_contradicts": sum(1 for j in done if j["verdict_right"] and j["verdict"] == "contradicts"),
            "verdict_wrong_text_agrees": sum(1 for j in done if j["verdict_right"] is False and j["verdict"] == "agrees"),
        }
        report["pipelines"][pipeline] = {"summary": summary, "rows": judged}
        print(pipeline, json.dumps(summary, indent=1))
    out = Path(args.artefact).with_name(Path(args.artefact).stem + ".judged.json")
    out.write_text(json.dumps(report, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
