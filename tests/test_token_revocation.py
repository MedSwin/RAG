"""API audit F-16: an operator can end a bearer token before it expires."""

import asyncio
import base64
import hashlib
import hmac
import json
import time

import pytest
from fastapi.testclient import TestClient

from app.api import revocation
from app.core.config import settings

SECRET = "clinical-secret-value-long-enough-for-tests"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _token(claims: dict) -> str:
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = _b64(json.dumps(claims).encode())
    signature = hmac.new(SECRET.encode(), f"{header}.{body}".encode(), hashlib.sha256).digest()
    return f"{header}.{body}.{_b64(signature)}"


class Collection:
    def __init__(self):
        self.rows = []

    async def insert_one(self, row):
        self.rows.append(row)

    def find(self, *args):
        rows = list(self.rows)

        async def gen():
            for row in rows:
                yield row

        return gen()


class DB(dict):
    def __missing__(self, key):
        self[key] = Collection()
        return self[key]


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "ENABLE_RBAC", False)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SECRET)
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "AUTH_JWT_AUDIENCE", "")
    monkeypatch.setattr(settings, "AUTH_JWT_ISSUER", "")
    revocation.clear()
    db = DB()
    from app.api.v1.endpoints import revocations as endpoint

    monkeypatch.setattr(endpoint, "get_database", lambda: db)
    yield db
    revocation.clear()


def test_revoking_a_user_ends_their_current_tokens_but_not_later_ones(auth_on):
    from app.main import app

    now = int(time.time())
    clinician = _token({"sub": "clin-1", "org_id": "o", "role": "clinician", "iat": now - 10, "exp": now + 600})
    operator = _token({"sub": "ops-1", "org_id": "o", "role": "operator", "iat": now, "exp": now + 600})
    client = TestClient(app)
    probe = "/api/v1/no-such-route"  # auth runs before routing: 404 when let in, 401 when refused
    assert client.get(probe, headers={"Authorization": f"Bearer {clinician}"}).status_code != 401

    # A clinician may not revoke anyone.
    assert client.post("/api/v1/auth/revocations", json={"sub": "ops-1", "reason": "test"}, headers={"Authorization": f"Bearer {clinician}"}).status_code == 403
    made = client.post("/api/v1/auth/revocations", json={"sub": "clin-1", "reason": "left the clinic"}, headers={"Authorization": f"Bearer {operator}"})
    assert made.status_code == 201 and made.json()["revoked_by"] == "ops-1"

    refused = client.get(probe, headers={"Authorization": f"Bearer {clinician}"})
    assert refused.status_code == 401 and refused.json()["detail"] == "Bearer token revoked"
    later = _token({"sub": "clin-1", "org_id": "o", "role": "clinician", "iat": now + 5, "exp": now + 600})
    assert client.get(probe, headers={"Authorization": f"Bearer {later}"}).status_code != 401

    # Revocations survive a restart: a fresh process reads them back.
    revocation.clear()
    assert asyncio.run(revocation.load(auth_on)) == 1
    assert client.get(probe, headers={"Authorization": f"Bearer {clinician}"}).status_code == 401


def test_one_token_by_jti_and_the_request_shape(auth_on):
    from app.main import app

    now = int(time.time())
    operator = _token({"sub": "ops-1", "org_id": "o", "role": "operator", "iat": now, "exp": now + 600})
    stolen = _token({"sub": "clin-2", "org_id": "o", "role": "clinician", "iat": now, "exp": now + 600, "jti": "t-9"})
    other = _token({"sub": "clin-2", "org_id": "o", "role": "clinician", "iat": now, "exp": now + 600, "jti": "t-10"})
    client = TestClient(app)
    head = {"Authorization": f"Bearer {operator}"}
    assert client.post("/api/v1/auth/revocations", json={"sub": "a", "jti": "b", "reason": "both"}, headers=head).status_code == 422
    assert client.post("/api/v1/auth/revocations", json={"jti": "t-9", "expires": now + 600, "reason": "phone stolen"}, headers=head).status_code == 201
    probe = "/api/v1/no-such-route"  # auth runs before routing: 404 when let in, 401 when refused
    assert client.get(probe, headers={"Authorization": f"Bearer {stolen}"}).status_code == 401
    assert client.get(probe, headers={"Authorization": f"Bearer {other}"}).status_code != 401


def test_expired_token_entries_are_dropped_on_load():
    revocation.clear()
    db = DB()
    asyncio.run(db[revocation.COLLECTION].insert_one({"kind": "token", "jti": "old", "expires": time.time() - 5}))
    assert asyncio.run(revocation.load(db)) == 0
    assert not revocation.is_revoked({"jti": "old", "sub": "x"})
    revocation.clear()


def test_a_revocation_applies_only_in_the_operators_organisation(auth_on):
    from app.main import app

    now = int(time.time())
    operator = _token({"sub": "ops-1", "org_id": "org-a", "role": "operator", "iat": now, "exp": now + 600})
    in_a = _token({"sub": "dr-smith", "org_id": "org-a", "role": "clinician", "iat": now - 5, "exp": now + 600})
    in_b = _token({"sub": "dr-smith", "org_id": "org-b", "role": "clinician", "iat": now - 5, "exp": now + 600})
    client = TestClient(app)
    made = client.post("/api/v1/auth/revocations", json={"sub": "dr-smith ", "reason": "left org-a"}, headers={"Authorization": f"Bearer {operator}"})
    assert made.status_code == 201 and made.json()["sub"] == "dr-smith" and made.json()["org_id"] == "org-a"
    probe = "/api/v1/no-such-route"
    assert client.get(probe, headers={"Authorization": f"Bearer {in_a}"}).status_code == 401
    assert client.get(probe, headers={"Authorization": f"Bearer {in_b}"}).status_code != 401
    no_org = _token({"sub": "ops-2", "role": "operator", "iat": now, "exp": now + 600})
    assert client.post("/api/v1/auth/revocations", json={"sub": "x", "reason": "test"}, headers={"Authorization": f"Bearer {no_org}"}).status_code == 403


def test_an_entry_from_before_organisations_applies_everywhere():
    revocation.clear()
    db = DB()
    asyncio.run(db[revocation.COLLECTION].insert_one({"kind": "subject", "sub": "dr-old", "before": time.time()}))
    asyncio.run(revocation.load(db))
    assert revocation.is_revoked({"sub": "dr-old", "org_id": "any", "iat": time.time() - 10})


def test_an_unreadable_list_refuses_tokens_until_it_is_read(auth_on, monkeypatch):
    from app.core import database
    from app.main import app

    now = int(time.time())
    clinician = _token({"sub": "clin-1", "org_id": "o", "role": "clinician", "iat": now, "exp": now + 600})
    revocation.clear(loaded=False)

    def down():
        raise RuntimeError("database down")

    monkeypatch.setattr(database, "get_database", down)
    client = TestClient(app)
    refused = client.get("/api/v1/no-such-route", headers={"Authorization": f"Bearer {clinician}"})
    assert refused.status_code == 503 and refused.headers["Retry-After"] == "10"
    assert refused.headers["content-type"].startswith("application/problem+json")
    # Within the interval it does not hammer the database.
    assert client.get("/api/v1/no-such-route", headers={"Authorization": f"Bearer {clinician}"}).status_code == 503
    monkeypatch.setattr(database, "get_database", lambda: auth_on)
    revocation._state["last_try"] = 0.0  # the interval has passed
    assert client.get("/api/v1/no-such-route", headers={"Authorization": f"Bearer {clinician}"}).status_code == 404
