"""Defects found by the second independent review of the held commits."""

import asyncio
import importlib.util
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import app.api.v1.endpoints.embedding as embedding
from app.agents.premise import lead_in_may_name_someone
from app.api import tenant
from app.core.config import settings
from app.repositories.care_team import CareTeamRepository
from app.safety.deidentify import deidentify_patient_text

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "question,name",
    [
        ("can mr smith take ibuprofen?", "smith"),
        ("is warfarin safe for mrs nguyen", "nguyen"),
        ("dr patel asks about metformin", "patel"),
        ("CAN MR SMITH TAKE IBUPROFEN?", "SMITH"),
        ("Is metformin safe for mr jane doe?", "doe"),
    ],
)
def test_a_titled_name_typed_without_capitals_is_redacted(question, name):
    out = deidentify_patient_text(question)
    assert name not in out and "[REDACTED_NAME]" in out


@pytest.mark.parametrize(
    "text",
    [
        "is gliclazide mr safe in the elderly?",
        "metoprolol mr 50 mg daily",
        "is severe mr an indication for surgery?",
        "does mr imaging detect ms lesions?",
        "what is the dose of mr tablets?",
        "for mr severe enough to repair, is surgery advised?",
        "can dr progression be slowed?",
    ],
)
def test_clinical_abbreviations_that_look_like_titles_are_kept(text):
    assert deidentify_patient_text(text) == text


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ask mr smith inr result", "ask mr [REDACTED_NAME] inr result"),
        ("DR Nguyen INR was high", "DR [REDACTED_NAME] INR was high"),
    ],
)
def test_the_word_after_a_name_is_kept(text, expected):
    assert deidentify_patient_text(text) == expected


@pytest.mark.parametrize(
    "group",
    [
        "Aboriginal", "Torres Strait Islander", "Chinese", "Indian", "Vietnamese", "Sudanese", "Pasifika",
        "South Asian", "Middle Eastern", "African-American", "Indigenous Australians", "Pregnant", "Elderly",
        "Female", "Older",
    ],
)
def test_every_patient_group_gets_the_same_yes_no_check(group):
    for query in (f"For {group} patients, is metformin safe?", f"for {group.lower()} patients, is metformin safe?"):
        assert lead_in_may_name_someone(query) is False, query


@pytest.mark.parametrize(
    "lead", ["For John Citizen", "For Smith", "For Jane Doe", "For Ángel", "Regarding Mrs Nguyen", "For Chinese Wei Zhang"]
)
def test_a_lead_in_that_may_name_someone_stays_local(lead):
    assert lead_in_may_name_someone(f"{lead}, is metformin safe?") is True


def test_waiting_embeddings_do_not_occupy_the_shared_thread_pool(monkeypatch):
    seen = []

    def fake_local(texts, normalize):
        seen.append(threading.current_thread().name)
        return [[0.0]], 1

    monkeypatch.setattr(embedding, "_local_embed", fake_local)
    monkeypatch.setattr(embedding.caller_quota, "check", lambda *a, **k: None)
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    request = SimpleNamespace(state=SimpleNamespace(user_id="dr-1"), client=None)

    async def run():
        await embedding.embed_text(embedding.EmbeddingRequest(text="cough"), request)

    asyncio.run(run())
    assert seen and seen[0].startswith("local-embed")


def _request(subject, roles=("clinician",)):
    return SimpleNamespace(state=SimpleNamespace(user_id=subject, org_id="org-a", roles=list(roles)), headers={})


@pytest.mark.parametrize("subject", ["Practitioner/", "/"])
def test_a_token_subject_with_no_id_is_refused_not_waved_through(monkeypatch, subject):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    with pytest.raises(HTTPException) as chart:
        asyncio.run(tenant.require_care_team(_request(subject), "pt-1", "org-a"))
    assert chart.value.status_code == 403
    with pytest.raises(HTTPException) as bound:
        tenant.bind_tenant(_request(subject), "dr-other", "org-a")
    assert bound.value.status_code == 403


def test_a_care_team_row_stored_as_a_practitioner_reference_still_matches(monkeypatch):
    rows = [{"org_id": "org-a", "user_id": "Practitioner/dr-1", "patient_id": "pt-1"}]

    class Collection:
        async def find_one(self, query):
            def ok(row, key, want):
                return row[key] in want["$in"] if isinstance(want, dict) else row[key] == want

            return next((r for r in rows if all(ok(r, k, v) for k, v in query.items())), None)

    monkeypatch.setattr(CareTeamRepository, "collection", property(lambda self: Collection()))
    repo = CareTeamRepository()
    assert asyncio.run(repo.is_member("org-a", "dr-1", "pt-1")) is True
    assert asyncio.run(repo.is_member("org-a", "Patient/dr-1", "pt-1")) is False


def _script(name):
    spec = importlib.util.spec_from_file_location(f"review_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_artefacts_from_two_commits_cannot_qualify_one_record(tmp_path):
    qg = _script("qualify_generator")
    stamp = {"generator": "g", "decision": "d", "git_sha": "a"}
    paths = []
    for sha in ("a", "b"):
        path = tmp_path / f"{sha}.json"
        path.write_text(json.dumps({"releases": [{**stamp, "git_sha": sha}], "pipelines": {}}), encoding="utf-8")
        paths.append(str(path))
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"citation_precision_min": 0.9}), encoding="utf-8")
    book = tmp_path / "book.json"
    with pytest.raises(SystemExit, match="more than one git_sha"):
        qg.main([*paths, "--gates", str(gates), "--record-file", str(book)])
    assert not book.exists()


def test_the_change_gate_sees_a_file_renamed_out_of_a_gated_folder(monkeypatch):
    gate = _script("pre_push_gate")
    asked = []
    monkeypatch.setattr(gate, "git", lambda *args: asked.append(args) or "")
    gate.changed_files("abc", "def")
    assert "--no-renames" in asked[-1]
