"""EHR data layer abstraction for pluggable provider implementations."""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from server.data_layer.base_ehr_provider import BaseEHRProvider

_lock = threading.Lock()
_instance: "BaseEHRProvider | None" = None


def get_ehr_provider() -> "BaseEHRProvider":
    """Return a singleton EHR provider based on the configured setting.

    Reads ``settings.ehr_provider`` (or the ``EHR_PROVIDER`` env var) to decide
    which concrete implementation to instantiate:
      - ``"mock"``    → :class:`MockEHRProvider` (in-memory test data)
      - ``"openemr"`` → :class:`OpenEMRProvider` (live OpenEMR FHIR API)
    """
    global _instance
    if _instance is not None:
        return _instance

    with _lock:
        # Double-checked locking
        if _instance is not None:
            return _instance

        from server.config import settings

        if settings.ehr_provider == "mock":
            from server.data_layer.mock_ehr_provider import MockEHRProvider
            _instance = MockEHRProvider()
        else:
            from server.data_layer.openemr_provider import OpenEMRProvider
            _instance = OpenEMRProvider()

    return _instance


def reset_ehr_provider() -> None:
    """Reset the cached provider (useful for tests)."""
    global _instance
    with _lock:
        _instance = None
