"""Export one answer's stored trace as a self-contained file for a reviewer (story S-record-3).

The file holds what a reviewer needs to reconstruct the answer without the database: the question,
the passages with their text, every model step and check (tool calls and agent messages), the
decisions, the answer and its provenance, the model and the release stamp. Free text passes
through the same PHI redaction as stored traces; identifiers and timestamps are kept.

Integrity, and its limits:
- `sha256` covers the whole file except itself and `signature`. It shows the file is internally
  consistent, but anyone who edits the file can recompute it.
- `signature` (HMAC-SHA256 with TRACE_EXPORT_SIGNING_KEY, when the server has one) can be checked
  only with that key, so it shows the server sealed the file as it stands.
- `chain` is the trace's entry in the audit hash chain (app/medswin/trace_chain.py) and whether the
  stored trace still matched it at export. An operator can compare `entry_sha256` with the server.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.medswin.audit import audit_event
from app.medswin.trace_chain import record_digest
from app.services.medswin.governance import redact_stored_trace

FORMAT = "medswin-trace-export/2"
_V1 = "medswin-trace-export/1"
_DROP = {"_id"}
_UNSEALED = ("sha256", "signature")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False).encode("utf-8")


def _sealed(bundle: Dict[str, Any]) -> bytes:
    return _canonical({k: v for k, v in bundle.items() if k not in _UNSEALED})


def _mac(key: str, bundle: Dict[str, Any]) -> str:
    return hmac.new(key.encode("utf-8"), _sealed(bundle), hashlib.sha256).hexdigest()


def export_trace(
    trace: Dict[str, Any],
    *,
    exported_by: str,
    chain_entry: Optional[Dict[str, Any]] = None,
    signing_key: Optional[str] = None,
) -> Dict[str, Any]:
    body = redact_stored_trace({k: v for k, v in trace.items() if k not in _DROP})
    body = json.loads(_canonical(body))  # datetimes and enums as the strings a reader will see
    bundle: Dict[str, Any] = {
        "format": FORMAT,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "exported_by": exported_by,
        "audit_event": json.loads(_canonical(audit_event(trace))),
        "trace": body,
        "chain": None,
    }
    if chain_entry:
        bundle["chain"] = {
            "seq": chain_entry.get("seq"),
            "record_sha256": chain_entry.get("record_sha256"),
            "entry_sha256": chain_entry.get("entry_sha256"),
            "matches_stored_trace": record_digest(trace) == chain_entry.get("record_sha256"),
        }
    bundle["sha256"] = hashlib.sha256(_sealed(bundle)).hexdigest()
    if signing_key:
        bundle["signature"] = {"alg": "HMAC-SHA256", "value": _mac(signing_key, bundle)}
    return bundle


def verify_digest(bundle: Dict[str, Any]) -> bool:
    if bundle.get("format") == _V1:  # files exported before 12 December 2026 hashed the trace alone
        return hashlib.sha256(_canonical(bundle.get("trace"))).hexdigest() == bundle.get("sha256")
    return bundle.get("format") == FORMAT and hashlib.sha256(_sealed(bundle)).hexdigest() == bundle.get("sha256")


def verify_signature(bundle: Dict[str, Any], key: str) -> bool:
    value = str((bundle.get("signature") or {}).get("value") or "")
    return bool(value) and bundle.get("format") == FORMAT and hmac.compare_digest(value, _mac(key, bundle))


def verify_export(bundle: Dict[str, Any], key: Optional[str] = None) -> bool:
    """The digest matches, and, when a key is given, so does the signature."""
    return verify_digest(bundle) and (key is None or verify_signature(bundle, key))


def _signature_line(bundle: Dict[str, Any], key: Optional[str]) -> str:
    if not bundle.get("signature"):
        return "Signature: none (the server had no export signing key)"
    if key is None:
        return "Signature: present; give the export signing key to check it"
    return "Signature: valid, sealed with the server's export key" if verify_signature(bundle, key) else "Signature: DOES NOT MATCH"


def _chain_line(bundle: Dict[str, Any]) -> str:
    chain = bundle.get("chain")
    if not chain:
        return "Audit chain: no entry (stored before chaining, or exported without one)"
    state = "matched" if chain.get("matches_stored_trace") else "DID NOT MATCH"
    return (
        f"Audit chain: entry {chain.get('seq')} ({str(chain.get('entry_sha256'))[:16]}...); "
        f"the stored trace {state} the record chained when it was written"
    )


def summarise_export(bundle: Dict[str, Any], key: Optional[str] = None) -> str:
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
        f"Integrity: {'digest matches' if verify_digest(bundle) else 'DIGEST DOES NOT MATCH: the file was changed after export'}"
        " (anyone can recompute a digest; the signature and the audit chain are the stronger checks)",
        _signature_line(bundle, key),
        _chain_line(bundle),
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


__all__ = ["FORMAT", "export_trace", "summarise_export", "verify_digest", "verify_export", "verify_signature"]
