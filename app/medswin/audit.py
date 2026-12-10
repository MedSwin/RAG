"""Export a stored trace as a FHIR R4 AuditEvent.

The event carries who asked, when, which pipeline and model answered, what was decided, and the
release stamp (code revision, prompt hash, gate hash). It holds a hash of the question, not the
question, so the audit trail can leave the system without leaving PHI behind.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List


def _detail(kind: str, value: Any) -> Dict[str, Any]:
    return {"type": kind, "valueString": "" if value is None else str(value)}


def audit_event(trace: Dict[str, Any]) -> Dict[str, Any]:
    decisions = trace.get("policy_decisions") or []
    last = decisions[-1] if decisions else {}
    abstained = bool(last) and not last.get("passed", True)
    release = trace.get("release") or {}
    provenance = trace.get("answer_provenance") or {}
    details: List[Dict[str, Any]] = [
        _detail("pipeline", getattr(trace.get("pipeline"), "value", trace.get("pipeline"))),
        _detail("generator_model", trace.get("generator_model") or trace.get("generator_profile")),
        _detail("decision", "withheld" if abstained else "answered"),
        _detail("policy_action", getattr(last.get("action"), "value", last.get("action"))),
        _detail("input_sha256", hashlib.sha256(str(trace.get("query") or "").encode()).hexdigest()),
        _detail("cited_chunks", ",".join(provenance.get("cited_chunk_ids") or [])),
        _detail("git_sha", release.get("git_sha")),
        _detail("prompt_hash", release.get("prompt_hash")),
        _detail("gate_hash", release.get("gate_hash")),
        _detail("degraded", ",".join(k for k, v in (trace.get("degraded_mode") or {}).items() if v)),
    ]
    return {
        "resourceType": "AuditEvent",
        "id": str(trace.get("trace_id")),
        "type": {"system": "http://terminology.hl7.org/CodeSystem/audit-event-type", "code": "rest", "display": "RESTful Operation"},
        "action": "E",
        "recorded": str(trace.get("completed_at") or trace.get("created_at")),
        "outcome": "4" if trace.get("error_type") else "0",
        "agent": [{"who": {"identifier": {"value": str(trace.get("user_id"))}}, "requestor": True}],
        "source": {"observer": {"display": "MedSwin CDSS"}},
        "entity": [
            {
                "what": {"identifier": {"value": str(trace.get("trace_id"))}},
                "type": {"system": "http://terminology.hl7.org/CodeSystem/audit-entity-type", "code": "4", "display": "Other"},
                "detail": details,
            }
        ],
    }
