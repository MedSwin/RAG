from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))



import pytest


@pytest.fixture(autouse=True)
def _no_claim_verifier_by_default(monkeypatch):
    """Unit tests must not load the 3 GB verifier. A test that needs it turns it on itself."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", False)


@pytest.fixture(autouse=True)
def _no_hosted_decision_by_default(monkeypatch):
    """Unit tests must not call FreeRouter. A test that needs the decision step fakes the transport."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "DECISION_MODEL_ENABLED", False)


@pytest.fixture(autouse=True)
def _no_search_rewrite_by_default(monkeypatch):
    """Unit tests must not call a model to reword a search. A test of the step turns it on."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "SEARCH_REWRITE_ENABLED", False)


@pytest.fixture(autouse=True)
def _care_team_allows_by_default(monkeypatch, request):
    """Most unit tests have no care-team store. Tests of the check itself replace this."""
    if request.path.name == "test_care_team.py":
        return

    async def allow(org_id, user_id, patient_id):
        return True

    monkeypatch.setattr("app.api.tenant.care_team_allows", allow)


@pytest.fixture(autouse=True)
def _revocation_list_read(monkeypatch):
    """The revocation list fails closed until read; unit tests start with an empty, read list."""
    from app.api import revocation

    revocation.clear()
    yield
    revocation.clear()
