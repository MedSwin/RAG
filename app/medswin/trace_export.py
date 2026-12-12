"""Export one answer's stored trace as a self-contained file for a reviewer (story S-record-3).

The file holds what a reviewer needs to reconstruct the answer without the database: the question,
the passages with their text, every model step and check (tool calls and agent messages), the
decisions, the answer and its provenance, the model and the release stamp. Strings pass through the
same PHI redaction as the API. A SHA-256 over the canonical JSON of `trace` lets the reviewer show
the file was not edited after export.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Dict, List

from app.medswin.audit import audit_event
from app.services.medswin.governance import redact_phi_payload

FORMAT = "medswin-trace-export/1"
_DROP = {"_id"}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False).encode("utf-8")


def export_trace(trace: Dict[str, Any], *, exported_by: str) -> Dict[str, Any]:
    body = redact_phi_payload({k: v for k, v in trace.items() if k not in _DROP})
    body = json.loads(_canonical(body))  # datetimes and enums as the strings a reader will see
    return {
        "format": FORMAT,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "exported_by": exported_by,
        "sha256": hashlib.sha256(_canonical(body)).hexdigest(),
        "audit_event": json.loads(_canonical(audit_event(trace))),
        "trace": body,
    }


def verify_export(bundle: Dict[str, Any]) -> bool:
    return bundle.get("format") == FORMAT and hashlib.sha256(_canonical(bundle.get("trace"))).hexdigest() == bundle.get("sha256")


def summarise_export(bundle: Dict[str, Any]) -> str:
    """A plain-text reading of an export: what was asked, what was shown, what was checked, what came back."""
    trace = bundle.get("trace") or {}
    release = trace.get("release") or {}
    passages = (trace.get("evidence_bundle") or {}).get("passages") or []
    provenance = trace.get("answer_provenance") or {}
    cited = set(provenance.get("cited_chunk_ids") or [])
    decisions = trace.get("policy_decisions") or []
    last = decisions[-1] if decisions else {}
    lines: List[str] = [
        f"Trace {trace.get('trace_id')} ({trace.get('pipeline')}), created {trace.get('created_at')}",
        f"Integrity: {'digest matches' if verify_export(bundle) else 'DIGEST DOES NOT MATCH: the file was changed after export'}",
        f"Question: {trace.get('query')}",
        f"Patient: {trace.get('patient_id') or 'none'}",
        f"Model: {trace.get('generator_model') or '-'} (profile {trace.get('generator_profile') or '-'})",
        "Release: " + (", ".join(f"{k}={v}" for k, v in sorted(release.items())) or "-"),
        f"Decision: {last.get('action', '-')} (passed {last.get('passed', '-')}): {last.get('reason') or ''}".rstrip(": "),
        "",
        f"Passages shown ({len(passages)}; cited marked *):",
    ]
    for passage in passages:
        mark = "*" if passage.get("chunk_id") in cited else " "
        text = " ".join(str(passage.get("text") or "").split())
        lines.append(f" {mark} [{passage.get('source_type')}] {passage.get('chunk_id')}: {text[:300]}")
    lines += ["", "Model steps and checks:"]
    for call in trace.get("tool_calls") or []:
        result = call.get("result")
        lines.append(f"  - {call.get('tool_name')}: {json.dumps(result, default=str)[:300]}")
    removed = provenance.get("unsupported_claims") or []
    if removed:
        lines += ["", f"Sentences withheld ({len(removed)}):"]
        lines += [f"  - {r.get('reason')}: {r.get('sentence')}" for r in removed]
    lines += ["", "Answer:", str(trace.get("final_answer") or "(none)")]
    return "\n".join(lines)


__all__ = ["FORMAT", "export_trace", "summarise_export", "verify_export"]
