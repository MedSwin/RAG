"""CDS Hooks cards for deterministic medication checks.

These cards come from the rule table in ``drug_rules``. No model writes them,
and the evidence gate does not vote on them.
"""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from app.safety.drug_rules import (
    MedicationAlert,
    MedicationCheck,
    check_medications,
    fhir_allergies,
    fhir_medications,
)

MEDICATION_SERVICE_ID = "medswin-medication-safety"
# CDS Hooks gives each service one hook and a unique id.
MEDICATION_SERVICES = {
    MEDICATION_SERVICE_ID: "order-sign",
    f"{MEDICATION_SERVICE_ID}-select": "order-select",
}
SOURCE_LABEL = "MedSwin medication rules"
_BOUNDARY = "Clinician decision support only. The prescriber decides whether to continue the order."

PREFETCH = {
    "medications": "MedicationRequest?patient={{context.patientId}}&status=active",
    "allergies": "AllergyIntolerance?patient={{context.patientId}}",
}


def medication_service_descriptors() -> List[Dict[str, Any]]:
    return [
        {
            "hook": hook,
            "id": service_id,
            "title": "MedSwin medication safety rules",
            "description": (
                "Checks draft MedicationRequest orders against active medications and recorded allergies "
                "with a fixed rule table (ONC high-priority interaction pairs and same-class allergies). "
                "No model is called."
            ),
            "prefetch": dict(PREFETCH),
        }
        for service_id, hook in MEDICATION_SERVICES.items()
    ]


def _summary(alert: MedicationAlert) -> str:
    first, second = alert.drugs
    if alert.kind == "allergy":
        text = f"Allergy: {second} with recorded {first} allergy"
    elif alert.tier == "contraindicated":
        text = f"Do not co-prescribe: {first} with {second}"
    elif alert.tier == "interruptive":
        text = f"Interaction: {first} with {second}"
    else:
        text = f"Minor interaction: {first} with {second}"
    return text[:140]


def _detail(alert: MedicationAlert) -> str:
    return f"{alert.label}. Tier: {alert.tier}. Rule {alert.rule_id}. Source: {alert.source}. {_BOUNDARY}"


def cards_from_check(check: MedicationCheck, *, patient_id: Optional[str] = None, hook_instance: Optional[str] = None) -> List[Dict[str, Any]]:
    """One card per critical or warning alert. Passive alerts share one info card."""
    cards: List[Dict[str, Any]] = []
    extension = {key: value for key, value in {"patientId": patient_id, "hookInstance": hook_instance}.items() if value}
    passive: List[MedicationAlert] = []
    for alert in check.alerts:
        if alert.indicator == "info":
            passive.append(alert)
            continue
        card: Dict[str, Any] = {
            "uuid": str(uuid.uuid4()),
            "summary": _summary(alert),
            "indicator": alert.indicator,
            "source": {"label": SOURCE_LABEL},
            "detail": _detail(alert),
            "extension": dict(extension, rule_id=alert.rule_id, tier=alert.tier, drugs=list(alert.drugs)),
        }
        if alert.indicator == "critical":
            card["overrideReasons"] = [
                {"code": "benefit-outweighs-risk", "display": "Benefit outweighs risk", "system": "https://medswin.local/override"},
                {"code": "monitored", "display": "Will monitor the patient", "system": "https://medswin.local/override"},
            ]
        cards.append(card)
    if passive:
        lines = "; ".join(f"{a.drugs[0]} with {a.drugs[1]} ({a.rule_id})" for a in passive)
        cards.append(
            {
                "uuid": str(uuid.uuid4()),
                "summary": f"{len(passive)} minor interaction{'s' if len(passive) != 1 else ''} to note"[:140],
                "indicator": "info",
                "source": {"label": SOURCE_LABEL},
                "detail": f"Non-interruptive pairs: {lines}. Source: {passive[0].source}. {_BOUNDARY}",
                "extension": dict(extension, rule_ids=[a.rule_id for a in passive]),
            }
        )
    return cards


def check_order_hook(context: Dict[str, Any], prefetch: Optional[Dict[str, Any]]) -> MedicationCheck:
    """Read draft orders, active medications, and allergies from an order hook."""
    prefetch = prefetch or {}
    draft = context.get("draftOrders")
    proposed = fhir_medications(draft)
    selections = set(str(item) for item in (context.get("selections") or []))
    if selections and isinstance(draft, dict):
        chosen = [
            entry.get("resource")
            for entry in draft.get("entry") or []
            if isinstance(entry, dict)
            and isinstance(entry.get("resource"), dict)
            and f"{entry['resource'].get('resourceType')}/{entry['resource'].get('id')}" in selections
        ]
        if chosen:
            proposed = fhir_medications(chosen)
    current = [name for name in fhir_medications(prefetch.get("medications")) if name not in proposed]
    allergies = fhir_allergies(prefetch.get("allergies"))
    return check_medications(current, proposed, allergies)
