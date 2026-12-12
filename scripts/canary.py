#!/usr/bin/env python3
"""Drift canary (story S-canary-1): ask a fixed question set and compare it with a recorded baseline.

Record a baseline once per deployment, then check on a schedule:

  .venv/bin/python scripts/canary.py --questions docs/canary/clinical.json --org ORG --record artifacts/canary/baseline.json [--answers]
  .venv/bin/python scripts/canary.py --questions docs/canary/clinical.json --org ORG --baseline artifacts/canary/baseline.json [--answers]

Every question goes through retrieval (the top 10 passages and the best reranker probability; no
generation). With --answers it is also asked through the two-stage pipeline (withheld or not, and
the yes/no verdict). The check compares each question with its own baseline, so a question that was
always hard does not hide a change:

- evidence_change: mean absolute change in the best reranker probability per question;
- retrieval_overlap: share of questions whose top 10 keeps at least half of its baseline passages;
- abstention_change: share of questions withheld in one run and answered in the other (--answers);
- verdict_agreement: share of questions answered both times with the same verdict (--answers).

Bands are in docs/canary/bands.json. The report is written to CANARY_REPORT_FILE, where /metrics
reads it (medswin_canary_in_band, medswin_canary_age_seconds). Exit 0 in band, 2 out of band (the
alert), 1 when the canary could not run (more than a fifth of its requests failed).
Each measure counts changes per question, so four questions newly withheld and four newly answered
show as movement rather than cancelling out.

A token for an API with auth on is read from the environment variable named by --token-env. The
chat requests are sent as the token's user (the API refuses any other), or as --user.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

ROOT = Path(__file__).resolve().parents[1]
FORMAT = "medswin-canary/1"


def _post(client: httpx.Client, path: str, body: dict[str, Any], tries: int = 4) -> dict[str, Any]:
    """POST, waiting out a full admission pool (429 with Retry-After) a few times."""
    for attempt in range(tries):
        resp = client.post(path, json=body)
        if resp.status_code == 429 and attempt < tries - 1:
            time.sleep(min(float(resp.headers.get("retry-after") or 30), 120))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("unreachable")


def verdict_of(artifact: dict[str, Any]) -> Optional[str]:
    decided = (artifact.get("decision_check") or {}).get("verdict") or artifact.get("exact_answer")
    text = str(decided or "").strip().lower()
    return "yes" if text.startswith("yes") else "no" if text.startswith("no") else None


def token_subject(token: str) -> Optional[str]:
    """The `sub` of a JWT, read without checking the signature (the API checks it)."""
    import base64

    try:
        body = token.split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
        return str(claims.get("sub") or "").strip() or None
    except (IndexError, ValueError):
        return None


def observe(client: httpx.Client, question: dict[str, Any], org: str, answers: bool, user: str = "canary") -> dict[str, Any]:
    row: dict[str, Any] = {"id": question["id"], "query": question["query"]}
    try:
        found = _post(client, "/api/v1/retrieval/search", {"query": question["query"], "org_id": org, "top_k": 10, "final_top_k": 10, "use_reranking": True})
        docs = found.get("documents") or []
        row["top10"] = [d.get("chunk_id") for d in docs[:10]]
        row["best"] = max([float(d.get("rerank_score") or 0.0) for d in docs] or [0.0])
        if answers:
            reply = _post(
                client,
                "/api/v1/pipelines/two-stage/chat",
                {"query": question["query"], "org_id": org, "user_id": user, "session_id": f"canary-{question['id']}"},
            )
            artifact = reply.get("answer_artifact") or {}
            row["abstained"] = bool(artifact.get("abstained")) or (reply.get("policy_decision") or {}).get("action") == "insufficient_evidence"
            row["verdict"] = None if row["abstained"] else verdict_of(artifact)
            row["release"] = reply.get("release")
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return row


def compare(rows: list[dict[str, Any]], baseline: dict[str, Any], bands: dict[str, float]) -> dict[str, Any]:
    before = {r["id"]: r for r in baseline.get("rows") or [] if "error" not in r}
    pairs = [(before[r["id"]], r) for r in rows if "error" not in r and r["id"] in before]
    measures: dict[str, Optional[float]] = {"evidence_change": None, "retrieval_overlap": None, "abstention_change": None, "verdict_agreement": None}
    if pairs:
        measures["evidence_change"] = round(sum(abs(b["best"] - a["best"]) for b, a in pairs) / len(pairs), 4)
        kept = [len(set(b["top10"]) & set(a["top10"])) >= max(1, len(b["top10"])) / 2 for b, a in pairs if b["top10"]]
        measures["retrieval_overlap"] = round(sum(kept) / len(kept), 4) if kept else None
        asked = [(b, a) for b, a in pairs if "abstained" in b and "abstained" in a]
        if asked:
            measures["abstention_change"] = round(sum(bool(b["abstained"]) != bool(a["abstained"]) for b, a in asked) / len(asked), 4)
            both = [(b, a) for b, a in asked if b.get("verdict") and a.get("verdict")]
            measures["verdict_agreement"] = round(sum(b["verdict"] == a["verdict"] for b, a in both) / len(both), 4) if both else None
    limits = {
        "evidence_change": ("max", bands.get("evidence_change_max", bands.get("evidence_drop_max"))),
        "retrieval_overlap": ("min", bands["retrieval_overlap_min"]),
        "abstention_change": ("max", bands["abstention_change_max"]),
        "verdict_agreement": ("min", bands["verdict_agreement_min"]),
    }
    out_of_band = [
        name for name, (bound, limit) in limits.items()
        if measures[name] is not None and (measures[name] > limit if bound == "max" else measures[name] < limit)
    ]
    return {"compared": len(pairs), "measures": measures, "out_of_band": out_of_band}


def main(argv: Optional[list[str]] = None, transport: Optional[httpx.BaseTransport] = None, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "docs" / "canary" / "clinical.json"))
    ap.add_argument("--org", required=True)
    ap.add_argument("--api", default=os.environ.get("MEDSWIN_API_URL", "http://127.0.0.1:8100"))
    ap.add_argument("--answers", action="store_true", help="also ask through the two-stage pipeline")
    ap.add_argument("--bands", default=str(ROOT / "docs" / "canary" / "bands.json"))
    ap.add_argument("--token-env", default=None, help="name of the environment variable holding a bearer token")
    ap.add_argument("--user", default=None, help="user for chat requests; default the token's sub, else 'canary'")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--report", default=None, help="default: CANARY_REPORT_FILE")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", help="write a baseline here")
    mode.add_argument("--baseline", help="compare with this baseline")
    args = ap.parse_args(argv)

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))["questions"]
    token = os.environ[args.token_env] if args.token_env else None
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    user = args.user or (token_subject(token) if token else None) or "canary"
    with httpx.Client(base_url=args.api, headers=headers, timeout=args.timeout, transport=transport) as client:
        rows = [observe(client, q, args.org, args.answers, user) for q in questions]
    errors = sum("error" in r for r in rows)
    run = {"format": FORMAT, "at": now().isoformat(timespec="seconds"), "questions": args.questions, "org": args.org, "answers": args.answers, "errors": errors, "rows": rows}

    if args.record:
        if errors:
            print(f"{errors} of {len(rows)} requests failed; a baseline must be complete", file=sys.stderr)
            return 1
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        Path(args.record).write_text(json.dumps(run, indent=1), encoding="utf-8")
        print(f"baseline of {len(rows)} questions written to {args.record}")
        return 0

    bands = json.loads(Path(args.bands).read_text(encoding="utf-8"))
    result = compare(rows, json.loads(Path(args.baseline).read_text(encoding="utf-8")), bands)
    could_not_run = errors > len(rows) / 5 or result["compared"] == 0
    report = {**run, **result, "baseline": args.baseline, "bands": {k: v for k, v in bands.items() if not k.startswith("_")},
              "in_band": not result["out_of_band"] and not could_not_run, "could_not_run": could_not_run}
    if args.report:
        target = Path(args.report)
    else:
        sys.path.insert(0, str(ROOT))
        from app.core.config import settings

        target = Path(settings.CANARY_REPORT_FILE)
        target = target if target.is_absolute() else ROOT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1), encoding="utf-8")

    for name, value in result["measures"].items():
        print(f"  {name:18} {value}{'  OUT OF BAND' if name in result['out_of_band'] else ''}")
    if could_not_run:
        print(f"CANARY COULD NOT RUN: {errors} of {len(rows)} requests failed", file=sys.stderr)
        return 1
    if result["out_of_band"]:
        print(f"CANARY ALERT: {', '.join(result['out_of_band'])} out of band (report {target})", file=sys.stderr)
        return 2
    print(f"canary in band on {result['compared']} questions (report {target})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
