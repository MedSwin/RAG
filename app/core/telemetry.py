"""In-process request metrics in Prometheus text format, and a release stamp.

Counters live in the process. Behind several workers each exposes its own /metrics and the
scraper sums them, which is how Prometheus counters are meant to work. No new dependency.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

from app.core.config import settings

_LOCK = threading.Lock()
_REQUESTS: Dict[Tuple[str, str, str], int] = {}
_LATENCY_SUM: Dict[str, float] = {}
_LATENCY_COUNT: Dict[str, int] = {}
_BUCKETS = (1000.0, 5000.0, 15000.0, 30000.0, 60000.0, 120000.0, 300000.0, 600000.0)
_LATENCY_BUCKETS: Dict[Tuple[str, float], int] = {}
_DEGRADED: Dict[Tuple[str, str], int] = {}
_FEEDBACK: Dict[Tuple[str, str], int] = {}
# Drift signals. A shift in the corpus, the question mix or the model shows here before it shows
# in clinician feedback: weaker top evidence, or more answer sentences removed by the checks.
_SCORE_BUCKETS = (0.1, 0.3, 0.5, 0.7, 0.9)
_SCORE_HIST: Dict[Tuple[str, float], int] = {}
_SCORE_COUNT: Dict[str, int] = {}
_SCORE_SUM: Dict[str, float] = {}
_REMOVAL_REASONS = ("claim_verifier", "question_not_claim", "patient_risk_number", "unsupported_number_or_drug")
_REMOVED: Dict[Tuple[str, str], int] = {}
# Label values come only from these sets. A client sends the outcome and override code, so any
# other value is counted as "other" rather than becoming a new series.
_FEEDBACK_OUTCOMES = ("accepted", "overridden")
_OVERRIDE_CODES = ("benefit-outweighs-risk", "monitored")

_REASON_CLASSES = (
    ("conflict", "contradiction"),
    ("not sufficient", "insufficient_evidence"),
    ("remains insufficient", "insufficient_evidence"),
    ("judged the retrieved evidence insufficient", "model_insufficient"),
    ("every sentence", "ungrounded"),
    ("structured clinical answer", "no_structured_answer"),
    ("failed", "error"),
    ("no evidence has been loaded", "no_evidence_loaded"),
    ("did not finish within the time allowed", "deadline"),
)


def reason_class(reason: str | None) -> str:
    """Collapse a free-text abstention reason into a small, stable label set."""
    text = (reason or "").lower()
    for needle, label in _REASON_CLASSES:
        if needle in text:
            return label
    return "other" if text else "none"


def record(pipeline: str, outcome: str, reason: str | None, latency_ms: float, degraded: Dict[str, bool] | None = None) -> None:
    """Count one request. outcome is answered, abstained or error.

    degraded counts each degraded-mode flag that was on (retrieval, synthesis, grounding, error and
    so on). The flag names are fixed in code, so the label set stays small.
    """
    label = reason_class(reason) if outcome != "answered" else "none"
    with _LOCK:
        for flag, on in (degraded or {}).items():
            if on:
                _DEGRADED[(pipeline, str(flag))] = _DEGRADED.get((pipeline, str(flag)), 0) + 1
        key = (pipeline, outcome, label)
        _REQUESTS[key] = _REQUESTS.get(key, 0) + 1
        _LATENCY_SUM[pipeline] = _LATENCY_SUM.get(pipeline, 0.0) + latency_ms
        _LATENCY_COUNT[pipeline] = _LATENCY_COUNT.get(pipeline, 0) + 1
        for bound in _BUCKETS:
            if latency_ms <= bound:
                _LATENCY_BUCKETS[(pipeline, bound)] = _LATENCY_BUCKETS.get((pipeline, bound), 0) + 1


def record_quality(pipeline: str, top_score: float | None, removed: list | None) -> None:
    """Count the drift signals for one answered or withheld request."""
    with _LOCK:
        if top_score is not None:
            score = max(0.0, min(1.0, float(top_score)))
            _SCORE_COUNT[pipeline] = _SCORE_COUNT.get(pipeline, 0) + 1
            _SCORE_SUM[pipeline] = _SCORE_SUM.get(pipeline, 0.0) + score
            for bound in _SCORE_BUCKETS:
                if score <= bound:
                    _SCORE_HIST[(pipeline, bound)] = _SCORE_HIST.get((pipeline, bound), 0) + 1
        for item in removed or []:
            reason = str((item or {}).get("reason") or "unsupported_number_or_drug")
            reason = reason if reason in _REMOVAL_REASONS else "unsupported_number_or_drug"
            _REMOVED[(pipeline, reason)] = _REMOVED.get((pipeline, reason), 0) + 1


def record_feedback(outcome: str | None, override_code: str | None) -> None:
    """Count one clinician response to a card: the override rate is the post-market signal."""
    outcome_label = outcome if outcome in _FEEDBACK_OUTCOMES else "other"
    if override_code is None:
        reason = "none"
    else:
        reason = override_code if override_code in _OVERRIDE_CODES else "other"
    with _LOCK:
        _FEEDBACK[(outcome_label, reason)] = _FEEDBACK.get((outcome_label, reason), 0) + 1


def reset() -> None:
    with _LOCK:
        _REQUESTS.clear()
        _LATENCY_SUM.clear()
        _LATENCY_COUNT.clear()
        _LATENCY_BUCKETS.clear()
        _DEGRADED.clear()
        _FEEDBACK.clear()
        _SCORE_HIST.clear()
        _SCORE_COUNT.clear()
        _SCORE_SUM.clear()
        _REMOVED.clear()


def render() -> str:
    """Prometheus exposition text."""
    lines = [
        "# HELP medswin_requests_total Pipeline requests by outcome and abstention reason.",
        "# TYPE medswin_requests_total counter",
    ]
    with _LOCK:
        for (pipeline, outcome, label), count in sorted(_REQUESTS.items()):
            lines.append(f'medswin_requests_total{{pipeline="{pipeline}",outcome="{outcome}",reason="{label}"}} {count}')
        lines += [
            "# HELP medswin_request_latency_ms Request latency in milliseconds.",
            "# TYPE medswin_request_latency_ms histogram",
        ]
        for pipeline in sorted(_LATENCY_COUNT):
            for bound in _BUCKETS:
                lines.append(
                    f'medswin_request_latency_ms_bucket{{pipeline="{pipeline}",le="{bound:g}"}} '
                    f"{_LATENCY_BUCKETS.get((pipeline, bound), 0)}"
                )
            lines.append(f'medswin_request_latency_ms_bucket{{pipeline="{pipeline}",le="+Inf"}} {_LATENCY_COUNT[pipeline]}')
            lines.append(f'medswin_request_latency_ms_sum{{pipeline="{pipeline}"}} {_LATENCY_SUM[pipeline]:.1f}')
            lines.append(f'medswin_request_latency_ms_count{{pipeline="{pipeline}"}} {_LATENCY_COUNT[pipeline]}')
        lines += [
            "# HELP medswin_degraded_total Requests that ran with a degraded-mode flag on, by flag.",
            "# TYPE medswin_degraded_total counter",
        ]
        for (pipeline, flag), count in sorted(_DEGRADED.items()):
            lines.append(f'medswin_degraded_total{{pipeline="{pipeline}",flag="{flag}"}} {count}')
        lines += [
            "# HELP medswin_cds_feedback_total Clinician responses to CDS cards, by outcome and override reason.",
            "# TYPE medswin_cds_feedback_total counter",
        ]
        for (outcome, reason), count in sorted(_FEEDBACK.items()):
            lines.append(f'medswin_cds_feedback_total{{outcome="{outcome}",reason="{reason}"}} {count}')
        lines += [
            "# HELP medswin_top_evidence_score Best calibrated reranker score among the passages of each request.",
            "# TYPE medswin_top_evidence_score histogram",
        ]
        for pipeline in sorted(_SCORE_COUNT):
            for bound in _SCORE_BUCKETS:
                lines.append(
                    f'medswin_top_evidence_score_bucket{{pipeline="{pipeline}",le="{bound:g}"}} '
                    f"{_SCORE_HIST.get((pipeline, bound), 0)}"
                )
            lines.append(f'medswin_top_evidence_score_bucket{{pipeline="{pipeline}",le="+Inf"}} {_SCORE_COUNT[pipeline]}')
            lines.append(f'medswin_top_evidence_score_sum{{pipeline="{pipeline}"}} {_SCORE_SUM[pipeline]:.3f}')
            lines.append(f'medswin_top_evidence_score_count{{pipeline="{pipeline}"}} {_SCORE_COUNT[pipeline]}')
        lines += [
            "# HELP medswin_removed_sentences_total Answer sentences removed before the clinician saw them, by check.",
            "# TYPE medswin_removed_sentences_total counter",
        ]
        for (pipeline, reason), count in sorted(_REMOVED.items()):
            lines.append(f'medswin_removed_sentences_total{{pipeline="{pipeline}",reason="{reason}"}} {count}')
    lines += _qualification_lines()
    lines += _canary_lines()
    lines += _backup_lines()
    return "\n".join(lines) + "\n"


def _canary_lines() -> List[str]:
    """Story S-canary-1: the latest canary report. Alert when in_band is 0 or the report is stale."""
    path = Path(settings.CANARY_REPORT_FILE)
    path = path if path.is_absolute() else Path(__file__).resolve().parents[2] / path
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        checked = datetime.fromisoformat(report["at"])
        if checked.tzinfo is None:
            checked = checked.replace(tzinfo=timezone.utc)  # a report written without a zone is read as UTC
        age = max(0.0, (datetime.now(timezone.utc) - checked).total_seconds())
    except Exception:  # noqa: BLE001 - no canary has run, or the file is unreadable: no series
        return []
    return [
        "# HELP medswin_canary_in_band 1 when the latest drift canary was within its bands, 0 when out of band or it could not run.",
        "# TYPE medswin_canary_in_band gauge",
        f"medswin_canary_in_band {1 if report.get('in_band') else 0}",
        "# HELP medswin_canary_age_seconds Seconds since the latest drift canary ran.",
        "# TYPE medswin_canary_age_seconds gauge",
        f"medswin_canary_age_seconds {age:.0f}",
    ]


def _backup_lines() -> List[str]:
    """The last nightly backup that was proven to restore (scripts/nightly_backup.sh). Alert when stale."""
    path = Path(settings.BACKUP_STATUS_FILE)
    path = path if path.is_absolute() else Path(__file__).resolve().parents[2] / path
    try:
        at = datetime.fromisoformat(json.loads(path.read_text(encoding="utf-8"))["at"].replace("Z", "+00:00"))
        if at.tzinfo is None:
            at = at.replace(tzinfo=timezone.utc)
    except Exception:  # noqa: BLE001 - no backup has succeeded yet, or the file is unreadable: no series
        return []
    return [
        "# HELP medswin_backup_last_success_timestamp_seconds When the last backup proven to restore with its audit chain intact finished.",
        "# TYPE medswin_backup_last_success_timestamp_seconds gauge",
        f"medswin_backup_last_success_timestamp_seconds {at.timestamp():.0f}",
    ]


def _qualification_lines() -> List[str]:
    """Story S-qualify-1: 1 when the serving generator has a qualifying gate record, else 0. Alert on 0."""
    try:
        from app.core.qualification import qualification_status

        status = qualification_status()
    except Exception:  # noqa: BLE001
        return []
    verdict = status.get("verdict") or "none"
    return [
        "# HELP medswin_generator_qualified 1 when the serving generator and decision model have a qualifying gate record.",
        "# TYPE medswin_generator_qualified gauge",
        f'medswin_generator_qualified{{verdict="{verdict}",mode="{status.get("mode")}"}} {1 if status.get("qualified") else 0}',
    ]


def _git_sha() -> str:
    explicit = os.getenv("GIT_SHA", "").strip()
    if explicit:
        return explicit[:12]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=Path(__file__).resolve().parents[2],
        )
        sha = out.stdout.strip() or "unknown"
        # Uncommitted changes to tracked files would otherwise be stamped as the clean commit
        # (agentic audit M3).
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=Path(__file__).resolve().parents[2],
        )
        return f"{sha}-dirty" if sha != "unknown" and dirty.stdout.strip() else sha
    except Exception:  # noqa: BLE001
        return "unknown"


@lru_cache(maxsize=1)
def release_stamp() -> Dict[str, str]:
    """Identify what produced a response: code revision, prompt text, gate thresholds, the models
    and the reranker calibration.

    Two responses with the same stamp came from the same logic and models, so a change in
    behaviour can be traced to a change in one of these fields.
    """
    # Both prompt folders: app/prompts holds the specialist and critic prompts (agentic audit M3).
    app_dir = Path(__file__).resolve().parents[1]
    prompts = sorted([*(app_dir / "services" / "prompts").glob("*.py"), *(app_dir / "prompts").glob("*.py")])
    digest = hashlib.sha256()
    for path in prompts:
        digest.update(str(path.relative_to(app_dir)).encode())
        digest.update(path.read_bytes())
    gate = "|".join(
        f"{name}={getattr(settings, name, None)}"
        for name in (
            "SUFF_TOPICAL_THRESHOLD",
            "SUFF_CRITICAL_FACET_THRESHOLD",
            "SUFF_T_INCLUSION",
            "SUFF_MAX_CONTRADICTIONS",
            "TOPICAL_GATE_ENABLED",
            "CLAIM_VERIFIER_ENABLED",
            "CLAIM_VERIFIER_MIN_SUPPORT",
            "PREMISE_CHECK_ENABLED",
            "SEARCH_REWRITE_ENABLED",
            "DECISION_MODEL_ENABLED",
            "DECISION_MODEL",
            "DECISION_MIN_PROBABILITY",
        )
    )
    from app.agents.decision import decision_available
    from app.scoring.calibrate import get_calibration_store

    backend = settings.resolved_generation_backend()
    generator = settings.MEDSWIN_MODEL_PATH if backend == "medswin_local" else settings.openai_compat_model() if backend == "openai_compat" else backend
    return {
        "git_sha": _git_sha(),
        "prompt_hash": digest.hexdigest()[:12],
        "gate_hash": hashlib.sha256(gate.encode()).hexdigest()[:12],
        "generator": f"{backend}:{_model_fingerprint(generator)}",
        "models_hash": hashlib.sha256(
            "|".join(
                _model_fingerprint(path)
                for path in (settings.EMBEDDING_MODEL_PATH, settings.RERANKER_MODEL_PATH, settings.CLAIM_VERIFIER_PATH)
            ).encode()
        ).hexdigest()[:12],
        "calibration": get_calibration_store().version,
        "index": _index_fingerprint((settings.HNSW_INDEX_PATH, settings.HNSW_MAPPING_PATH)),
        # The hosted yes/no decision model (ADR 0006), or "off".
        "decision": settings.DECISION_MODEL if decision_available() else "off",
    }


def _index_fingerprint(paths) -> str:
    """Name the search index by its files' sizes and modification times. Re-ingesting or
    re-embedding changes it, so two traces show whether they searched the same index. "none" when
    no index file exists (a fresh install, or a cloud vector store)."""
    digest = hashlib.sha256()
    found = False
    for raw in paths:
        path = Path(raw or "")
        if path.is_file():
            found = True
            stat = path.stat()
            digest.update(f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode())
    return digest.hexdigest()[:12] if found else "none"


def _model_fingerprint(path_or_name: str) -> str:
    """Name a model by its folder's config and weight files (names and sizes), without reading
    gigabytes of weights. A hosted model is named as given. A swapped or re-downloaded model with
    different weights changes the fingerprint, so two traces show whether they used the same model."""
    folder = Path(path_or_name or "")
    if not folder.is_dir():
        return str(path_or_name)
    digest = hashlib.sha256()
    for item in sorted(folder.iterdir()):
        if item.suffix in {".json", ".safetensors", ".bin", ".model", ".txt"} and item.is_file():
            digest.update(item.name.encode())
            digest.update(str(item.stat().st_size).encode())
            if item.suffix == ".json" and item.stat().st_size < 1_000_000:
                digest.update(item.read_bytes())
    return f"{folder.name}@{digest.hexdigest()[:10]}"
