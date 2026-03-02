"""SQLite persistence layer — thread-safe singleton connection."""
from __future__ import annotations

import logging
import sqlite3
import threading

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_conn: sqlite3.Connection | None = None
_initialized = False

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id   TEXT PRIMARY KEY,
    state_json   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    content     TEXT NOT NULL,
    category    TEXT NOT NULL DEFAULT 'general',
    patient_id  TEXT,
    tags        TEXT NOT NULL DEFAULT '[]',
    session_id  TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_patient ON memories(patient_id);
CREATE INDEX IF NOT EXISTS idx_memories_category ON memories(category);

CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT,
    rating      INTEGER,
    comment     TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    email           TEXT UNIQUE NOT NULL,
    password_hash   TEXT NOT NULL,
    role            TEXT NOT NULL CHECK(role IN ('admin', 'provider')),
    display_name    TEXT NOT NULL DEFAULT '',
    must_reset_pw   INTEGER NOT NULL DEFAULT 1,
    is_active       INTEGER NOT NULL DEFAULT 1,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS refresh_tokens (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id),
    token       TEXT UNIQUE NOT NULL,
    expires_at  TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def get_connection() -> sqlite3.Connection:
    """Return a singleton SQLite connection, creating the schema on first call.

    SQLite is used with check_same_thread=False because FastAPI is single-process
    and we serialise writes through a threading lock where needed.
    """
    global _conn, _initialized

    if _initialized and _conn is not None:
        return _conn

    with _lock:
        if _initialized and _conn is not None:
            return _conn

        from server.config import settings

        db_path = settings.db_path
        logger.info("Opening SQLite database at %s", db_path)

        _conn = sqlite3.connect(db_path, check_same_thread=False)
        _conn.row_factory = sqlite3.Row
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.executescript(_SCHEMA)
        _initialized = True

    return _conn


def reset_connection() -> None:
    """Close and reset the cached connection (useful for tests)."""
    global _conn, _initialized
    with _lock:
        if _conn is not None:
            _conn.close()
        _conn = None
        _initialized = False
