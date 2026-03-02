"""In-memory store for OpenEMR service credentials.

The admin logs in with OpenEMR username/password. On successful validation
against the OpenEMR OAuth endpoint, the credentials are held in memory so
the server can make FHIR/Standard API calls on behalf of all providers.

Credentials are never written to disk. If the server restarts, the admin
must log in again.
"""
from __future__ import annotations

import threading

_lock = threading.Lock()
_username: str | None = None
_password: str | None = None


def store(username: str, password: str) -> None:
    global _username, _password
    with _lock:
        _username = username
        _password = password


def get() -> tuple[str | None, str | None]:
    with _lock:
        return _username, _password


def is_available() -> bool:
    with _lock:
        return _username is not None and _password is not None
