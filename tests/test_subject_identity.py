"""API-14: two subjects with different FHIR resource types and the same id do not share an identity."""

import types

import pytest
from fastapi import HTTPException

from app.api.tenant import bind_tenant, subject_identity


def _request(sub, org="org-a"):
    return types.SimpleNamespace(state=types.SimpleNamespace(user_id=sub, org_id=org))


def test_a_patient_and_a_practitioner_with_the_same_id_are_different_identities():
    patient = bind_tenant(_request("Patient/123"), "Patient/123", "org-a")[0]
    practitioner = bind_tenant(_request("Practitioner/123"), "Practitioner/123", "org-a")[0]
    assert patient != practitioner
    assert subject_identity("Patient/123") != subject_identity("Practitioner/123")


def test_stored_clinician_identities_do_not_change():
    assert subject_identity("Practitioner/dr-1") == "dr-1"
    assert subject_identity("dr-1") == "dr-1"


def test_a_body_user_of_another_resource_type_is_refused():
    with pytest.raises(HTTPException) as refused:
        bind_tenant(_request("Patient/dr-1"), "Practitioner/dr-1", "org-a")
    assert refused.value.status_code == 403


def test_a_bare_body_user_still_matches_a_typed_clinician_token():
    assert bind_tenant(_request("Practitioner/dr-1"), "dr-1", "org-a")[0] == "dr-1"
