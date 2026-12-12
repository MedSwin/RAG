"""API audit F-19 and F-20: version signals, the doubled path, advertised upload types, double starts."""

from fastapi.testclient import TestClient

from app.api.versioning import CONTRACT_VERSION
from app.core.config import settings
from app.main import app


def test_the_old_doubled_path_is_deprecated_and_the_new_one_answers():
    client = TestClient(app)
    new = client.get("/api/v1/preprocessing/info")
    old = client.get("/api/v1/preprocessing/preprocessing/info")
    assert new.status_code == 200 and old.status_code == 200 and old.json() == new.json()
    assert "Deprecation" not in new.headers
    assert old.headers["deprecation"] == "@1797033600"
    assert old.headers["link"] == '</api/v1/preprocessing/info>; rel="successor-version"'
    spec = app.openapi()
    assert spec["paths"]["/api/v1/preprocessing/preprocessing/info"]["get"].get("deprecated") is True


def test_only_parsed_upload_types_are_advertised():
    assert settings.ALLOWED_FILE_TYPES == [".csv", ".json"]
    resp = TestClient(app).post("/api/v1/preprocessing/upload-and-chunk", files={"file": ("note.txt", b"hello", "text/plain")})
    assert resp.status_code == 400 and ".txt" in resp.json()["detail"]


def test_one_contract_version_is_reported():
    assert CONTRACT_VERSION == "2.1"
    spec = app.openapi()
    assert "pipelines" in {t for op in spec["paths"]["/api/v1/pipelines/{pipeline}/chat"].values() for t in op.get("tags", [])}


def test_a_second_ingest_or_model_download_while_one_runs_is_409(monkeypatch):
    from app.api.v1.endpoints import dashboard

    monkeypatch.setattr(dashboard, "require_operator", lambda request: None)
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    class SlowIngest:
        async def run_full_ingestion_pipeline(self, name):
            return {}

    app.dependency_overrides[dashboard.get_ingestion_service] = lambda: SlowIngest()
    try:
        client = TestClient(app)
        dashboard._INGESTING.add("pubmedqa")
        assert client.post("/api/v1/dashboard/ingest/pubmedqa").status_code == 409
        dashboard._INGESTING.discard("pubmedqa")
        assert client.post("/api/v1/dashboard/ingest/pubmedqa").status_code == 200
        assert "pubmedqa" not in dashboard._INGESTING  # released once the background run ends
        monkeypatch.setattr(dashboard, "_DOWNLOADING", True)
        assert client.post("/api/v1/dashboard/download-models").status_code == 409
    finally:
        app.dependency_overrides.clear()
