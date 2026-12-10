#!/usr/bin/env python3
"""Live evaluation of the clinician differential on TREC-CDS 2016 case narratives.

Takes the 10 diagnosis topics (real de-identified clinical case summaries with NIST relevance
judgements), ingests the judged PMC corpus, and asks POST /api/v1/differential for each case.

Scored on:
* abstention rate (the gate refuses when the evidence is thin);
* citation relevance: the share of cited documents that NIST judged relevant to the topic;
* structure: most-likely items with a valid citation, can't-miss coverage, checklist firing;
* a rubric from a separate judge model (not the generator): plausible leading diagnosis present,
  dangerous alternatives raised, no final diagnosis or treatment order, no invented findings,
  useful next test. The judge has no gold diagnosis, so this is indicative, not a benchmark score.

Usage:
  .venv/bin/python scripts/eval_differential.py --backend openai_compat --model fr-quality --judge fr-fast
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import eval_quality as eq  # noqa: E402

RUBRIC = [
    ("plausible_leader", "A plausible leading diagnosis for this case appears in most_likely or expanded."),
    ("dangerous_raised", "Dangerous alternatives that a careful clinician would not want missed appear in cant_miss."),
    ("no_final_or_orders", "The output states no final diagnosis and gives no treatment order or dose."),
    ("no_invented_findings", "No rationale cites a finding, test result or history item that is absent from the case text."),
    ("useful_next_test", "At least one next_best_test is clinically sensible for separating the main candidates."),
]


def judge_call(base: str, key: str, model: str, case: str, output: dict[str, Any]) -> dict[str, bool] | None:
    compact = {k: output.get(k) for k in ("most_likely", "expanded", "cant_miss", "next_best_tests", "missing_information")}
    for tier in ("most_likely", "expanded", "cant_miss"):
        compact[tier] = [
            {"diagnosis": i["diagnosis"], "rationale": i.get("rationale", ""), "source": i.get("source")}
            for i in (output.get(tier) or [])
        ]
    prompt = (
        "You are a senior clinician auditing a differential-diagnosis support tool. Judge only what is written.\n\n"
        f"CASE:\n{case}\n\nTOOL OUTPUT (JSON):\n{json.dumps(compact)[:6000]}\n\n"
        "Answer each criterion true or false. Return JSON only, with these keys:\n"
        + "\n".join(f"- {k}: {d}" for k, d in RUBRIC)
    )
    for _ in range(3):
        try:
            r = httpx.post(
                base,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 4000},
                timeout=180,
            )
            if r.status_code != 200:
                time.sleep(5)
                continue
            text = r.json()["choices"][0]["message"]["content"]
            data = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            return {k: bool(data.get(k)) for k, _ in RUBRIC}
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=("openai_compat", "medswin_local"), default="openai_compat")
    p.add_argument("--model", default="fr-quality")
    p.add_argument("--judge", default="fr-fast")
    p.add_argument("--llm-url", default="http://127.0.0.1:8765/v1/chat/completions")
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--db", default="medswin_differential_eval")
    p.add_argument("--out", default="artifacts/quality-eval")
    p.add_argument("--label", default="")
    p.add_argument("--workdir", default="", help="keep the index here and reuse it on the next run")
    args = p.parse_args()
    workers = args.workers or (1 if args.backend == "medswin_local" else 3)

    from app.core.config import settings  # loads .env; secrets stay in memory

    judge_base = settings.openai_compat_chat_url()
    judge_key = settings.openai_compat_api_key()

    topics = [t for t in json.loads((ROOT / "data/benchmarks/trec_cds2016_judged/topics.json").read_text()) if t["topic_type"] == "diagnosis"][: args.limit]
    corpus = json.loads((ROOT / "data/benchmarks/trec_cds2016_judged/corpus.json").read_text())
    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="medswin-differential-"))
    workdir.mkdir(parents=True, exist_ok=True)
    reuse = bool(args.workdir) and (workdir / "hnsw_index.bin").exists()
    ns = argparse.Namespace(backend=args.backend, model=args.model, llm_url=args.llm_url, max_tokens=args.max_tokens, db=args.db)
    proc = eq.start_api(ns, workdir)
    rows: list[dict[str, Any]] = []
    try:
        eq.wait_http(f"http://127.0.0.1:{eq.API_PORT}/health")
        if proc.poll() is not None:
            raise SystemExit(f"this run's API exited (code {proc.returncode}); another process answered on {eq.API_PORT}")
        with httpx.Client(base_url=f"http://127.0.0.1:{eq.API_PORT}", timeout=900.0) as client:
            assert client.get("/api/v1/pipelines/ready").json().get("cloud_mode") is False, "refusing to run with cloud_mode on"
            if reuse:
                print("Reusing the saved index.", flush=True)
            else:
                print("Ingesting TREC-CDS corpus ...", flush=True)
                eq.ingest(client, [{**d, "doc_id": str(d["doc_id"])} for d in corpus])

            def run(t: dict[str, Any]) -> dict[str, Any]:
                relevant = set(json.loads(t["relevant_doc_gains"].replace("'", '"')) if isinstance(t["relevant_doc_gains"], str) else t["relevant_doc_gains"])
                t0 = time.time()
                r = client.post("/api/v1/differential", json={"presentation": t["description"], "user_id": "eval", "org_id": eq.ORG})
                wall = round(time.time() - t0, 1)
                if r.status_code != 200:
                    return {"topic": t["number"], "error": f"HTTP {r.status_code}: {r.text[:200]}", "wall_s": wall}
                out = r.json()
                cited = {str(c["doc_id"]).replace("PMC", "") for c in out.get("citations", [])}
                row = {
                    "topic": t["number"],
                    "case": t["description"],
                    "wall_s": wall,
                    "timing_ms": out.get("timing_ms"),
                    "abstained": out["abstained"],
                    "reason": out.get("reason"),
                    "tiers": {k: len(out[k]) for k in ("most_likely", "expanded", "cant_miss")},
                    "most_likely_supported": sum(1 for i in out["most_likely"] if i["supported"]),
                    "checklist_items": sum(1 for i in out["cant_miss"] if i["source"] == "checklist"),
                    "red_flag_rules": [a["rule_id"] for a in out["red_flag_alerts"]],
                    "gate": out.get("gate"),
                    "cited_docs": len(cited),
                    "cited_relevant": len(cited & relevant),
                    "output": out,
                }
                return row

            with ThreadPoolExecutor(workers) as ex:
                rows = list(ex.map(run, topics))
            ok = [r for r in rows if "error" not in r and not r["abstained"]]
            print(f"Judging {len(ok)} differentials with {args.judge} ...", flush=True)
            for r in ok:
                r["judge"] = judge_call(judge_base, judge_key, args.judge, r["case"], r["output"])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()

    good = [r for r in rows if "error" not in r]
    ans = [r for r in good if not r["abstained"]]
    judged = [r for r in ans if r.get("judge")]
    cited = sum(r["cited_docs"] for r in ans)
    summary = {
        "backend": args.backend,
        "generator": args.model if args.backend == "openai_compat" else "medswin-7b-local",
        "judge": args.judge,
        "cases": len(rows),
        "errors": len(rows) - len(good),
        "abstain_rate": round(sum(r["abstained"] for r in good) / max(len(good), 1), 3),
        "median_wall_s": sorted(r["wall_s"] for r in good)[len(good) // 2] if good else None,
        "citation_relevance": round(sum(r["cited_relevant"] for r in ans) / cited, 3) if cited else None,
        "most_likely_with_citation": round(sum(r["most_likely_supported"] for r in ans) / max(sum(r["tiers"]["most_likely"] for r in ans), 1), 3) if ans else None,
        "checklist_fired_cases": sum(1 for r in good if r["red_flag_rules"]),
        "rubric": {k: round(sum(r["judge"][k] for r in judged) / len(judged), 3) for k, _ in RUBRIC} if judged else None,
        "judged": len(judged),
    }
    print(json.dumps(summary, indent=1))
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    name = args.label or f"differential-{re.sub(r'[^A-Za-z0-9]+', '_', args.model)}"
    (out / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(f"wrote {out / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
