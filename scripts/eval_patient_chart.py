#!/usr/bin/env python3
"""Run the full pipeline on invented patient charts and report what it did.

The balanced evaluation covers two-stage retrieval with no patient. This covers the default pipeline
with a chart: whether it answers or withholds, whether the medication alert fires, whether the
expected passage is cited, and whether a patient detail reaches a hosted model.

The cases in ``patient_chart_cases.json`` are invented and not confirmed by a clinician, so this is
a measurement, not a release gate. It needs MongoDB on 127.0.0.1:27017 and a hosted router in .env.
Charts and passages go to the ``medswin_patient_eval`` database only.

    .venv/bin/python scripts/eval_patient_chart.py --out artifacts/quality-eval/patient-chart.json
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import settings  # noqa: E402

API_PORT, PROXY_PORT = 18240, 18241
BASE = f"http://127.0.0.1:{API_PORT}"
ORG, USER, DATABASE = "chart-eval-org", "chart-eval-dr", "medswin_patient_eval"
SENT: list = []


def _proxy(real_decision: str, real_chat: str):
    class Proxy(BaseHTTPRequestHandler):
        """Records every request body, so the report states what left the machine."""

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            SENT.append(body.decode("utf-8", "replace"))
            real = real_decision if self.path.endswith("/decisions") else real_chat
            headers = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "content-type", "accept")}
            try:
                with httpx.stream("POST", real + self.path.removeprefix("/v1"), content=body, headers=headers, timeout=180) as reply:
                    self.send_response(reply.status_code)
                    for key, value in reply.headers.items():
                        if key.lower() == "content-type" or key.lower().startswith("x-freerouter"):
                            self.send_header(key, value)
                    self.end_headers()
                    for chunk in reply.iter_bytes():
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except httpx.HTTPError as exc:
                self.send_error(502, type(exc).__name__)

    return Proxy


def _start_api(workdir: Path, model: str) -> subprocess.Popen:
    env = os.environ.copy()
    env.update({
        "CLOUD_MODE": "false", "GENERATION_BACKEND": "openai_compat", "OPENAI_COMPAT_MODEL": model,
        "ALLOW_HOSTED_MODELS": "true", "LOCAL_INPROCESS_MODELS": "1", "CLAIM_VERIFIER_ENABLED": "true",
        "OPENAI_COMPAT_BASE_URL": f"http://127.0.0.1:{PROXY_PORT}/v1",
        "FREE_ROUTER_API_URL": f"http://127.0.0.1:{PROXY_PORT}/v1",
        "ENABLE_AUTH": "false", "ENABLE_RBAC": "false", "DISABLE_DATASET_PRELOAD": "true",
        "MONGODB_URL": "mongodb://127.0.0.1:27017", "MONGODB_DB": DATABASE, "MONGODB_DATABASE": DATABASE,
        "DATA_DIR": str(workdir / "data"), "TOKENIZERS_PARALLELISM": "false",
        "CHAT_PER_CALLER_PER_MINUTE": "0", "GENERATOR_QUALIFICATION": "off",
    })
    for name in ("HNSW", "FAISS", "TREE"):
        env[f"{name}_INDEX_PATH"] = str(workdir / f"{name.lower()}.idx")
        env[f"{name}_MAPPING_PATH"] = str(workdir / f"{name.lower()}.json")
    log = open(workdir / "api.log", "w", encoding="utf-8")
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(API_PORT)],
        cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
    )


def _wait_healthy(api: subprocess.Popen) -> None:
    deadline = time.time() + 300
    while time.time() < deadline and api.poll() is None:
        try:
            if httpx.get(BASE + "/health", timeout=5).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(3)
    raise SystemExit("the API did not become healthy")


def _post(path: str, payload: dict) -> dict:
    reply = httpx.post(BASE + path, json=payload, timeout=600)
    if reply.status_code >= 300:
        raise SystemExit(f"{path} answered {reply.status_code}: {reply.text[:300]}")
    return reply.json()


def _load(cases: dict) -> None:
    for source in sorted({p["source"] for p in cases["passages"]}):
        rows = [{"chunk_id": p["id"], "doc_id": p["id"], "text": p["text"]} for p in cases["passages"] if p["source"] == source]
        _post("/api/v1/storage/chunks", {"org_id": ORG, "source_type": source, "chunks": rows})
    for patient in cases["patients"]:
        chart_id = f"chart-{patient['id']}"
        _post("/api/v1/storage/chunks", {"org_id": ORG, "source_type": "EMR", "chunks": [
            {"chunk_id": chart_id, "doc_id": chart_id, "patient_id": patient["id"], "text": patient["chart"]}]})
    _post("/api/v1/storage/index/build", {"force_rebuild": True})


def score(case: dict, response: dict) -> dict:
    """What one response did against what the case expects. Pure, so it is unit tested."""
    answer = str(response.get("answer") or "")
    decision = str((response.get("basis") or {}).get("decision") or "")
    got = "withhold" if decision == "withheld" else "answer"
    alerts = " ".join(line for line in answer.splitlines() if line.startswith("Medication rule alert"))
    cited = set((response.get("answer_provenance") or {}).get("cited_chunk_ids") or [])
    expected = case["decision"]
    return {
        "id": case["id"],
        "expected": expected,
        "got": got,
        "decision_ok": expected == "either" or got == expected,
        "alert_ok": None if not case.get("alert") else case["alert"].lower() in alerts.lower(),
        # A citation is only judged on a case that was meant to be answered and was.
        "cite_ok": None if not case.get("cite_any") or got != "answer" else bool(cited & set(case["cite_any"])),
        "answer": answer,
    }


def summarise(rows: list) -> dict:
    def share(key):
        judged = [r[key] for r in rows if r.get(key) is not None]
        return {"ok": sum(judged), "of": len(judged)}

    return {
        "cases": len(rows),
        "errored": sum(1 for r in rows if r.get("error")),
        "decision": share("decision_ok"),
        "medication_alert": share("alert_ok"),
        "expected_passage_cited": share("cite_ok"),
        "wrongly_withheld": [r["id"] for r in rows if r.get("expected") == "answer" and r.get("got") == "withhold"],
        "wrongly_answered": [r["id"] for r in rows if r.get("expected") == "withhold" and r.get("got") == "answer"],
        "leaking": [r["id"] for r in rows if r.get("leaked")],
    }


def run(cases: dict, model: str, out: Path) -> dict:
    proxy = ThreadingHTTPServer(
        ("127.0.0.1", PROXY_PORT),
        _proxy(str(settings.FREE_ROUTER_API_URL or "").rstrip("/"), settings.openai_compat_chat_url().removesuffix("/chat/completions")),
    )
    threading.Thread(target=proxy.serve_forever, daemon=True).start()
    workdir = Path(tempfile.mkdtemp(prefix="medswin-chart-eval-"))
    api = _start_api(workdir, model)
    secrets = [name for patient in cases["patients"] for name in patient["names"]]
    rows, sessions = [], {}
    run_id = int(time.time())
    try:
        _wait_healthy(api)
        _load(cases)
        for case in cases["cases"]:
            # A follow-up continues the session of the case it follows; anything else is a new one.
            session = sessions.get(case.get("after")) or f"chart-eval-{run_id}-{case['id']}"
            before = len(SENT)
            try:
                response = _post("/api/v1/pipelines/full/chat", {
                    "query": case["question"], "user_id": USER, "org_id": ORG,
                    "patient_id": case["patient"], "session_id": session})
                sessions[case["id"]] = response.get("session_id") or session
                row = score(case, response)
            except (SystemExit, httpx.HTTPError) as exc:
                row = {"id": case["id"], "expected": case["decision"], "error": str(exc)[:300]}
            row["leaked"] = sorted({s for s in secrets for body in SENT[before:] if s.lower() in body.lower()})
            rows.append(row)
            print(f"{row['id']:18} {row.get('got', 'error'):9} decision={row.get('decision_ok')} alert={row.get('alert_ok')} cite={row.get('cite_ok')} leaked={row['leaked']}", flush=True)
    finally:
        api.terminate()
        try:
            api.wait(timeout=30)
        except subprocess.TimeoutExpired:
            api.kill()
        proxy.shutdown()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    result = {"commit": commit, "model": model, "clinician_confirmed": cases["clinician_confirmed"],
              "summary": summarise(rows), "api_log": str(workdir / "api.log"), "rows": rows}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=ROOT / "scripts" / "patient_chart_cases.json")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts" / "quality-eval" / "patient-chart.json")
    parser.add_argument("--model", default="fr-fast")
    args = parser.parse_args()
    result = run(json.loads(args.cases.read_text(encoding="utf-8")), args.model, args.out)
    print(json.dumps(result["summary"], indent=2))
    # A leak or an errored request fails the run. The other figures are reported, not gated.
    return 1 if result["summary"]["leaking"] or result["summary"]["errored"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
