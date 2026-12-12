"""Generator qualification (story S-qualify-1).

A generator should serve clinicians only after an evaluation run of it met the release gates in
docs/eval_gates.json. scripts/qualify_generator.py checks one or more eval_quality.py artefacts
against those gates and writes the result to docs/generator_qualification.json, keyed by the
`generator` and `decision` fields of the release stamp. At startup the API looks up its own stamp:

- GENERATOR_QUALIFICATION=enforce refuses to start without a qualifying record, naming the model;
- warn (the default) logs the same message and reports it on /health;
- off skips the check (the evaluation harness, which is what produces the evidence).

Any other value is refused at startup, so a typo such as "enforced" cannot quietly mean warn.

A record qualifies when every gate passed or was inconclusive. Inconclusive means the measured
value meets the limit but the 95% interval at this sample size still reaches it. A measured value
that misses its limit fails however small the sample, a gate measured on too few questions
(`_qualify_min_n` in the gates file) does not count, and a missing gate disqualifies.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.core.config import settings

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
QUALIFYING = {"pass", "inconclusive"}
MODES = ("enforce", "warn", "off")


def record_path() -> Path:
    path = Path(settings.GENERATOR_QUALIFICATION_FILE)
    return path if path.is_absolute() else ROOT / path


def load_records(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    path = path or record_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    return list(data.get("records") or [])


def lookup(stamp: Dict[str, str], records: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The newest record for this generator and decision model: the latest evidence decides. Of two
    records with the same time, the one written later in the file wins."""
    matches = [
        (str(r.get("recorded") or ""), index, r)
        for index, r in enumerate(records)
        if r.get("generator") == stamp.get("generator") and r.get("decision") == stamp.get("decision")
    ]
    return max(matches, key=lambda m: m[:2])[2] if matches else None


def mode() -> str:
    value = (settings.GENERATOR_QUALIFICATION or "warn").strip().lower()
    if value not in MODES:
        raise RuntimeError(f"GENERATOR_QUALIFICATION must be enforce, warn or off; got {value!r}")
    return value


def qualification_status(stamp: Optional[Dict[str, str]] = None, path: Optional[Path] = None) -> Dict[str, Any]:
    if stamp is None:
        from app.core.telemetry import release_stamp

        stamp = release_stamp()
    record = lookup(stamp, load_records(path))
    return {
        "mode": mode(),
        "generator": stamp.get("generator"),
        "decision": stamp.get("decision"),
        "qualified": bool(record) and record.get("verdict") in QUALIFYING,
        "verdict": (record or {}).get("verdict"),
        "recorded": (record or {}).get("recorded"),
        "artefacts": (record or {}).get("artefacts"),
    }


def refusal_message(status: Dict[str, Any], path: Optional[Path] = None) -> str:
    where = path or record_path()
    found = f" (latest recorded verdict: {status['verdict']}, {status['recorded']})" if status.get("verdict") else ""
    return (
        f"Generator {status['generator']} with decision model {status['decision']} has no qualifying gate record "
        f"in {where.name}{found}. Evaluate it with scripts/eval_quality.py, then record the result with "
        "scripts/qualify_generator.py <artefact>."
    )


def enforce_generator_qualification(stamp: Optional[Dict[str, str]] = None, path: Optional[Path] = None) -> Dict[str, Any]:
    current = mode()  # an unknown value stops startup here
    if current == "off":
        return {"mode": "off", "qualified": None}
    try:
        status = qualification_status(stamp, path)
    except (OSError, ValueError) as exc:  # an unreadable or truncated record file
        message = f"The generator qualification records in {(path or record_path()).name} could not be read: {type(exc).__name__}: {exc}"
        if current == "enforce":
            raise RuntimeError(message) from exc
        logger.warning(message)
        return {"mode": current, "qualified": False, "verdict": "unreadable"}
    if status["qualified"]:
        return status
    message = refusal_message(status, path)
    if status["mode"] == "enforce":
        raise RuntimeError(message)
    logger.warning(message)
    return status


__all__ = ["MODES", "QUALIFYING", "mode", "enforce_generator_qualification", "load_records", "lookup", "qualification_status", "record_path"]
