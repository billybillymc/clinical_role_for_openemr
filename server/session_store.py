"""Session persistence layer — SQLite-backed."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

logger = logging.getLogger(__name__)


# ── Message serialization ────────────────────────────────────────────────────


def _serialize_message(msg: BaseMessage) -> dict:
    """Convert a LangChain BaseMessage to a JSON-safe dict."""
    data: dict[str, Any] = {
        "role": getattr(msg, "type", "unknown"),
        "content": str(msg.content) if not isinstance(msg.content, str) else msg.content,
    }
    if isinstance(msg, AIMessage) and hasattr(msg, "tool_calls") and msg.tool_calls:
        data["tool_calls"] = [
            {
                "name": tc.get("name", ""),
                "args": tc.get("args", {}),
                "id": tc.get("id", ""),
            }
            for tc in msg.tool_calls
        ]
    if isinstance(msg, ToolMessage):
        data["tool_call_id"] = msg.tool_call_id
    return data


def _deserialize_message(data: dict) -> BaseMessage:
    """Reconstruct a LangChain BaseMessage from a dict."""
    role = data.get("role", "human")
    content = data.get("content", "")
    if role == "human":
        return HumanMessage(content=content)
    elif role == "ai":
        return AIMessage(
            content=content,
            tool_calls=data.get("tool_calls", []),
        )
    elif role == "system":
        return SystemMessage(content=content)
    elif role == "tool":
        return ToolMessage(content=content, tool_call_id=data.get("tool_call_id", ""))
    return HumanMessage(content=content)


def _serialize_state(state: dict) -> str:
    """Serialize full AgentState dict to a JSON string for SQLite storage."""
    out = dict(state)
    out["messages"] = [_serialize_message(m) for m in state.get("messages", [])]

    # Ensure tool_calls_metadata entries are plain dicts
    meta = out.get("tool_calls_metadata", [])
    out["tool_calls_metadata"] = [
        m.model_dump() if hasattr(m, "model_dump") else dict(m) if hasattr(m, "__dict__") else m
        for m in meta
    ]
    return json.dumps(out, default=str)


def _deserialize_state(raw: str) -> dict:
    """Deserialize a JSON string back into an AgentState-compatible dict."""
    data = json.loads(raw)
    data["messages"] = [_deserialize_message(m) for m in data.get("messages", [])]
    return data


# ── Default state ────────────────────────────────────────────────────────────


def _default_session_state(session_id: str) -> dict:
    """Return the canonical default session state."""
    return {
        "messages": [],
        "patient_context": {},
        "turn_count": 0,
        "draft_notes": {},
        "session_id": session_id,
        "tool_calls_metadata": [],
        "verification_passed": True,
        "confidence_score": 1.0,
        "phi_map": {},
        "token_usage": {},
        "output_warnings": [],
    }


# ── SessionStore ─────────────────────────────────────────────────────────────


class SessionStore:
    """SQLite-backed session store."""

    def __init__(self) -> None:
        from server.db import get_connection

        self._conn = get_connection()
        logger.info("SessionStore using SQLite backend")

    # ── CRUD ─────────────────────────────────────────────────────────────

    def get_or_create(self, session_id: str) -> dict:
        """Return existing session state or initialize a fresh one."""
        row = self._conn.execute(
            "SELECT state_json FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()

        if row:
            return _deserialize_state(row["state_json"])

        return _default_session_state(session_id)

    def save(self, session_id: str, state: dict) -> None:
        """Persist full session state."""
        now = datetime.now(timezone.utc).isoformat()
        state_json = _serialize_state(state)

        self._conn.execute(
            """INSERT INTO sessions (session_id, state_json, updated_at)
               VALUES (?, ?, ?)
               ON CONFLICT(session_id) DO UPDATE SET state_json = excluded.state_json,
                                                      updated_at = excluded.updated_at""",
            (session_id, state_json, now),
        )
        self._conn.commit()

    def get_history(self, session_id: str) -> dict | None:
        """Return session state for the history endpoint, or None if not found."""
        row = self._conn.execute(
            "SELECT state_json FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()

        if not row:
            return None
        return _deserialize_state(row["state_json"])

    # ── Feedback ─────────────────────────────────────────────────────────

    def save_feedback(self, feedback: dict) -> None:
        """Store feedback in SQLite."""
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "INSERT INTO feedback (session_id, rating, comment, created_at) VALUES (?, ?, ?, ?)",
            (feedback.get("session_id"), feedback.get("rating"), feedback.get("comment"), now),
        )
        self._conn.commit()
