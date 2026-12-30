#!/usr/bin/env python3
"""Record whether a generator met the release gates (story S-qualify-1).

Usage: .venv/bin/python scripts/qualify_generator.py ARTEFACT [ARTEFACT ...] [--pipelines two-stage] [--stamp-from-env]

Each gate is judged from the first artefact, in the order given, that measured it, so an accuracy
run, a repeat run and a counterfactual run of one configuration can qualify it together. All
artefacts must carry the same generator and decision model in their release stamps. Each artefact must
come from one commit: more than one git_sha is refused. An artefact from before stamps were recorded needs --stamp-from-env, which takes the stamp from this
environment's settings (the .env the run used); the record says where its stamp came from.

The record is added to docs/generator_qualification.json whatever the verdict: a failing run is
evidence too, and the newest record for a configuration decides. It qualifies when every gate
passed or was inconclusive (the measured value meets the limit; the interval still reaches it) on
at least `_qualify_min_n` questions (default 30). Exit 0 when it qualifies, 1 when it does not.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from check_eval_gates import check  # noqa: E402

RANK = {"pass": 0, "inconclusive": 1, "fail": 2, "missing": 2, "too_few": 2}
MIN_N_DEFAULT = 30


def stamp_of(data: dict[str, Any], label: str, from_env: bool) -> tuple[dict[str, str], str]:
    releases = data.get("releases") or []
    configurations = {(r.get("generator"), r.get("decision")) for r in releases}
    if len(configurations) > 1:
        raise SystemExit(f"{label} mixes configurations {sorted(configurations)}; it cannot qualify one")
    shas = sorted({str(r["git_sha"]) for r in releases if r.get("git_sha")})
    if len(shas) > 1:
        # Answers from two code revisions are not one configuration's evidence (EVAL-04).
        raise SystemExit(f"{label} holds more than one git_sha {shas}; re-run from one commit or qualify each run alone")
    if releases:
        return releases[0], "artefact"
    if not from_env:
        raise SystemExit(f"{label} carries no release stamp; pass --stamp-from-env if this environment matches the run")
    from app.core.telemetry import release_stamp

    return dict(release_stamp()), "recording environment"


def judge(results: list[tuple[str, dict[str, Any]]], gates: dict[str, Any]) -> dict[str, Any]:
    """Each gate's worst measured status across the results; a gate none measured stays missing.

    Order-independent: the worst status wins whatever the command-line order (EVAL-03). Among equal
    statuses the larger sample is taken, and the artefact label breaks any remaining tie.
    """
    min_n = int(gates.get("_qualify_min_n", MIN_N_DEFAULT))
    seen: dict[str, list[dict[str, Any]]] = {}
    for label, result in sorted(results, key=lambda item: item[0]):
        for row in check(result, gates):
            seen.setdefault(row["metric"], []).append({**row, "artefact": label})
    chosen: dict[str, dict[str, Any]] = {}
    for metric, rows in seen.items():
        measured = [r for r in rows if r["status"] != "missing"]
        chosen[metric] = max(measured, key=lambda r: (RANK[r["status"]], r["n"] or 0)) if measured else rows[0]
    for row in chosen.values():
        if row["status"] in ("pass", "inconclusive") and row["n"] < min_n:
            row["status"] = "too_few"  # a gate measured on a handful of questions is not evidence
    worst = max((RANK[r["status"]] for r in chosen.values()), default=2)
    verdict = {0: "pass", 1: "inconclusive", 2: "fail"}[worst]
    return {"verdict": verdict, "gates": list(chosen.values())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("artefacts", nargs="+")
    ap.add_argument("--gates", default=str(ROOT / "docs" / "eval_gates.json"))
    ap.add_argument("--pipelines", help="comma-separated; default every pipeline in the artefacts")
    ap.add_argument("--stamp-from-env", action="store_true")
    ap.add_argument("--record-file", default=None, help="default: GENERATOR_QUALIFICATION_FILE")
    args = ap.parse_args(argv)

    from app.core.qualification import QUALIFYING, record_path

    gates_path = Path(args.gates)
    gates = json.loads(gates_path.read_text(encoding="utf-8"))
    loaded = []
    for name in args.artefacts:
        path = Path(name)
        raw = path.read_bytes()
        loaded.append((path, json.loads(raw), hashlib.sha256(raw).hexdigest()))
    stamps = [stamp_of(data, str(path), args.stamp_from_env) for path, data, _ in loaded]
    if len({(s.get("generator"), s.get("decision")) for s, _ in stamps}) > 1:
        raise SystemExit(f"the artefacts are of different configurations: {sorted({(s.get('generator'), s.get('decision')) for s, _ in stamps})}")
    shas = sorted({str(r["git_sha"]) for _, data, _ in loaded for r in data.get("releases") or [] if r.get("git_sha")})
    if len(shas) > 1:
        raise SystemExit(f"the artefacts hold more than one git_sha {shas}; qualify runs from one commit together")
    stamp, source = stamps[0]

    names = args.pipelines.split(",") if args.pipelines else sorted({p for _, data, _ in loaded for p in data.get("pipelines", {})})
    pipelines = {
        name: judge([(path.name, data["pipelines"][name]) for path, data, _ in loaded if name in data.get("pipelines", {})], gates)
        for name in names
    }
    verdict = {0: "pass", 1: "inconclusive", 2: "fail"}[max((RANK[p["verdict"]] for p in pipelines.values()), default=2)]
    record = {
        "generator": stamp.get("generator"),
        "decision": stamp.get("decision"),
        "verdict": verdict,
        "recorded": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stamp": stamp,
        "stamp_source": source,
        "pipelines": pipelines,
        "artefacts": [{"path": str(path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path), "sha256": digest} for path, _, digest in loaded],
        "gates_sha256": hashlib.sha256(gates_path.read_bytes()).hexdigest(),
    }
    out = Path(args.record_file) if args.record_file else record_path()
    book = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"records": []}
    book.setdefault("records", []).append(record)
    staging = out.with_name(out.name + ".tmp")
    staging.write_text(json.dumps(book, indent=1) + "\n", encoding="utf-8")
    staging.replace(out)  # atomic: the API never reads a half-written file

    print(f"{record['generator']} (decision {record['decision']}, stamp from {source}): {verdict}")
    for name, result in pipelines.items():
        print(f"== {name}: {result['verdict']}")
        for r in result["gates"]:
            print(f"  {r['status']:12} {r['metric']} {r['bound']} {r['limit']} (got {r['value']}, n={r['n']}, from {r['artefact']})")
    print(f"recorded in {out}")
    return 0 if verdict in QUALIFYING else 1


if __name__ == "__main__":
    raise SystemExit(main())
