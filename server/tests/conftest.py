import pytest

from server.data_layer.mock_ehr_provider import MockEHRProvider


@pytest.fixture(scope="session")
def ehr() -> MockEHRProvider:
    """Shared MockEHRProvider instance for all tool tests."""
    return MockEHRProvider()
