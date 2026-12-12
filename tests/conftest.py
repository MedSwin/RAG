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
def _revocation_list_read(monkeypatch):
    """The revocation list fails closed until read; unit tests start with an empty, read list."""
    from app.api import revocation

    revocation.clear()
    yield
    revocation.clear()
