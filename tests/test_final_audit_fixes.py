"""Defects from the final audit: a lost second allergen, patient-linked text reaching hosted models,
chunk routes that skipped the care team, and a database client with no timeout."""

from types import SimpleNamespace

import pytest

from app.agents import decision
from app.agents.premise import lead_in_may_name_someone
from app.core.config import settings
from app.core.database import CLIENT_TIMEOUT_OPTIONS
from app.safety.deidentify import deidentify_patient_text
from app.safety.drug_rules import _tolerance_cut, allergy_classes, chart_allergies, check_allergies
from app.safety.patient_text import document_texts_for_embedding
from app.services import storage as storage_service
from tests.test_access_rules import REASON, _auth_on, _client, _headers, members, records  # noqa: F401


def _allergens(text, drug):
    return [alert for alert in check_allergies([text], [drug]) if alert.kind == "allergy"]


@pytest.mark.parametrize(
    "text",
    [
        "penicillin but also sulfonamides (anaphylaxis)",
        "penicillin, however also sulfa",
        "penicillin but had anaphylaxis to sulfamethoxazole",
        "penicillin but did not tolerate sulfa",
        "penicillin, tolerated cefazolin but also allergic to sulfa",
        "penicillin but never tolerated sulfa",
        "penicillin but unable to tolerate sulfa",
        "penicillin but sulfa was poorly tolerated",
        "penicillin but sulfa has not been tolerated",
        "penicillin but can't take sulfa",
    ],
)
def test_a_second_allergen_after_a_contrast_still_alerts(text):
    assert _allergens(text, "sulfamethoxazole")
    assert any("sulf" in found.lower() for found in chart_allergies("Allergies: " + text))


@pytest.mark.parametrize(
    "text",
    [
        "penicillin but tolerated cefazolin",
        "penicillin, tolerated cefazolin",
        "penicillin but has had cefazolin without any problem",
        "penicillin but cefazolin was given uneventfully",
        "penicillin but takes cefazolin",
        "penicillin but not allergic to cefazolin",
    ],
)
def test_a_tolerated_drug_is_still_not_an_allergen(text):
    assert "cefazolin" not in {allergen for allergen, _ in allergy_classes([_tolerance_cut(text)])}
    assert not any("cefazolin" in found.lower() for found in chart_allergies("Allergies: " + text))


@pytest.mark.parametrize(
    "text",
    [
        "tolerated cefazolin (no reaction), penicillin anaphylaxis",
        "tolerates cefazolin, penicillin - vomiting",
        "tolerates cefazolin, penicillin causes headaches",
        "penicillin - rash, takes cefazolin",
        "reaction when given penicillin",
        "given penicillin, developed rash",
        "takes penicillin - vomiting",
        "tolerated cefazolin and penicillin anaphylaxis",
    ],
)
def test_an_allergen_next_to_a_tolerated_drug_still_alerts(text):
    assert _allergens(text, "amoxicillin")


@pytest.mark.parametrize(
    "text",
    [
        "cefazolin - tolerated well",
        "cefazolin: tolerated, no reaction",
        "penicillin anaphylaxis, cefazolin tolerated well",
        "penicillin but cephalosporins are fine",
        "penicillin, safe to take cefazolin",
        "Allergic to penicillin but tolerates cefazolin.",
    ],
)
def test_a_drug_recorded_as_tolerated_is_not_an_allergen(text):
    assert "cefazolin" not in {allergen for allergen, _ in allergy_classes([_tolerance_cut(text)])}
    assert "cephalosporins" not in _tolerance_cut(text)


def _passage(source_type, patient_id=None):
    return SimpleNamespace(source_type=source_type, patient_id=patient_id, text="Text.", calibrated_score=0.9)


def test_the_hosted_decider_never_sees_patient_linked_passages(monkeypatch):
    monkeypatch.setattr(decision, "decision_available", lambda: True)
    question = "Is apixaban safer than warfarin?"
    assert decision.applies(question, [_passage("LIT")])
    assert not decision.applies(question, [_passage("LIT"), _passage("CPG", "pt-1")])


@pytest.mark.parametrize("query", ["for margaret, is warfarin safe with aspirin?", "about jack's kidneys, is metformin safe?"])
def test_a_lower_case_name_before_a_question_stays_local_and_is_redacted(query):
    assert lead_in_may_name_someone(query)
    cleaned = deidentify_patient_text(query)
    assert "margaret" not in cleaned and "jack" not in cleaned


def test_a_lower_case_first_name_and_surname_in_a_framing_clause_are_removed():
    cleaned = deidentify_patient_text("query for margaret smith, is she fit for surgery?")
    assert "margaret" not in cleaned and "smith" not in cleaned
    assert lead_in_may_name_someone("for margaret smith, is apixaban safe?")


@pytest.mark.parametrize("query", ["for adults, is warfarin safe with aspirin?", "in pregnancy, is metformin safe?"])
def test_an_ordinary_lead_in_is_unchanged(query):
    assert not lead_in_may_name_someone(query)
    assert deidentify_patient_text(query) == query


def test_patient_linked_guidance_is_de_identified_before_hosted_embedding(monkeypatch):
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    rows = [
        {"source_type": "CPG", "patient_id": "pt-1", "text": "Plan for Mrs Margaret Wexford: review warfarin."},
        {"source_type": "CPG", "text": "Review warfarin every year."},
    ]
    linked, public = document_texts_for_embedding(rows)
    assert "Wexford" not in linked
    assert public == rows[1]["text"]


@pytest.mark.parametrize("text", ["Mrs Wexford: review warfarin.", "Plan for Mrs Margaret Wexford: review warfarin.", "Mrs Ward: review warfarin."])
def test_a_titled_name_before_a_colon_is_removed(text):
    cleaned = deidentify_patient_text(text)
    assert "Wexford" not in cleaned and "Ward" not in cleaned and "review warfarin" in cleaned


def test_a_surname_that_is_an_everyday_word_is_removed_without_touching_the_word_elsewhere():
    cleaned = deidentify_patient_text("Mr Young, 72, was moved to the ward. Mr Ward needs review. Young adults differ.")
    assert "Mr Young" not in cleaned and "Mr Ward" not in cleaned
    assert "to the ward" in cleaned and "adults differ" in cleaned


@pytest.mark.parametrize("label", ["Age: 70", "Medications: warfarin", "DOB: unknown", "INR: 3.4", "Imaging: CT clear", "Obs: stable", "Sats: 95%"])
def test_a_label_after_a_titled_name_is_kept(label):
    assert label.split(":")[0] + ":" in deidentify_patient_text("Mr Citizen " + label)


def test_the_ingestion_client_has_timeouts(monkeypatch):
    seen = {}

    def client(url, **options):
        seen.update(options)
        raise RuntimeError("stop here")

    monkeypatch.setattr(storage_service, "MongoClient", client)
    with pytest.raises(RuntimeError):
        storage_service.StorageService._store_chunks_sync(None, [], "chunks", 10)
    assert seen == CLIENT_TIMEOUT_OPTIONS


class _Chunks:
    rows = [
        {"chunk_id": "c-lit", "text": "Guidance.", "source_type": "LIT", "org_id": "org-a"},
        {"chunk_id": "c-linked", "text": "Plan.", "source_type": "CPG", "org_id": "org-a", "patient_id": "pt-1"},
        {"chunk_id": "c-emr", "text": "Creatinine 120.", "source_type": "EMR", "org_id": "org-a", "patient_id": "pt-1"},
        {"chunk_id": "c-other", "text": "Sodium 130.", "source_type": "EMR", "org_id": "org-a", "patient_id": "pt-2"},
    ]

    async def get_chunk(self, chunk_id, org_id=None):
        return next((dict(r) for r in self.rows if r["chunk_id"] == chunk_id), None)

    async def list_chunks(self, skip=0, limit=100, filters=None):
        def value(row, key):
            for part in key.split("."):
                row = (row or {}).get(part)
            return row

        def matches(row, clause):
            for key, want in clause.items():
                if key == "$or":
                    if not any(matches(row, part) for part in want):
                        return False
                elif isinstance(want, dict):
                    if "$ne" in want and value(row, key) == want["$ne"]:
                        return False
                    if "$in" in want and value(row, key) not in want["$in"]:
                        return False
                elif value(row, key) != want:
                    return False
            return True

        return [dict(r) for r in self.rows if matches(r, filters or {})]


@pytest.fixture
def chunks():
    from app.api.v1.endpoints import storage

    return _client(storage.router, "/api/v1/storage", {storage.get_storage_service: lambda: _Chunks()})


def _ids(response):
    return [c["chunk_id"] for c in response.json()["chunks"]]


def test_patient_linked_guidance_is_hidden_from_a_clinician(chunks, members, records):
    params = {"org_id": "org-a"}
    assert chunks.get("/api/v1/storage/chunks/c-linked", params=params, headers=_headers("clinician")).status_code == 404
    assert _ids(chunks.get("/api/v1/storage/chunks", params=params, headers=_headers("clinician"))) == ["c-lit"]


def test_one_reason_does_not_list_every_chart(chunks, members, records):
    listing = chunks.get("/api/v1/storage/chunks", params={"org_id": "org-a"}, headers=_headers("operator", REASON))
    assert _ids(listing) == ["c-lit"]
    assert records == []


def test_a_passage_tagged_only_in_metadata_is_not_listed(chunks, members, records, monkeypatch):
    tagged = {"chunk_id": "c-meta", "text": "Plan.", "source_type": "LIT", "org_id": "org-a", "metadata": {"patient_id": "pt-3"}}
    monkeypatch.setattr(_Chunks, "rows", [*_Chunks.rows, tagged])
    assert _ids(chunks.get("/api/v1/storage/chunks", params={"org_id": "org-a"}, headers=_headers("clinician"))) == ["c-lit"]


def test_an_operator_lists_one_named_chart_with_a_reason(chunks, members, records):
    params = {"org_id": "org-a", "patient_id": "pt-1"}
    refused = chunks.get("/api/v1/storage/chunks", params=params, headers=_headers("operator"))
    assert refused.status_code == 403
    listing = chunks.get("/api/v1/storage/chunks", params=params, headers=_headers("operator", REASON))
    assert _ids(listing) == ["c-linked", "c-emr"]
    assert [r["patient_id"] for r in records] == ["pt-1"]
