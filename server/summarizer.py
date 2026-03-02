"""Automatic conversation summary generation after each clinical turn."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

logger = logging.getLogger(__name__)

_SUMMARY_PROMPT = """Summarize this clinical conversation focusing on CLINICAL CONCLUSIONS and SAFETY FINDINGS.

Include:
1. Patient discussed (use ID only, e.g., PAT-001)
2. What was checked/looked up
3. **KEY CLINICAL FINDINGS**: Drug interactions, contraindications, allergies, warnings
4. **RECOMMENDATIONS**: What should/shouldn't be prescribed and WHY
5. Actions taken (notes drafted, etc.)

CRITICAL: If any drug was found unsafe for the patient (pregnancy, allergy, interaction),
this MUST be included with the specific reason.

Write in 3-5 concise sentences from a clinical perspective."""


def _messages_to_text(messages: list[BaseMessage], max_messages: int = 100) -> str:
    """Convert recent messages to a simple text transcript for summarization."""
    from langchain_core.messages import ToolMessage

    lines = []
    for msg in messages[-max_messages:]:
        role = getattr(msg, "type", "unknown")
        content = msg.content if isinstance(msg.content, str) else str(msg.content)

        if role in ("human", "ai") and content.strip():
            label = "Provider" if role == "human" else "Assistant"
            lines.append(f"{label}: {content[:1500]}")
        elif isinstance(msg, ToolMessage) and content.strip():
            # Include tool results - they contain actual clinical data
            label = "Tool Result"
            lines.append(f"{label}: {content[:1000]}")
    return "\n".join(lines)


async def generate_and_store_summary(
    session_id: str,
    state: dict,
) -> None:
    """Generate a conversation summary and store it in the memories table.

    Called after each chat turn that involves patient context.
    Upserts one summary per session so it stays current as the conversation grows.
    """
    patient_context = state.get("patient_context", {})
    patient_id = patient_context.get("patient_id")

    if not patient_id:
        return

    messages = state.get("messages", [])
    if len(messages) < 2:
        return

    transcript = _messages_to_text(messages)
    if not transcript.strip():
        return

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from server.config import settings

        llm = ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            temperature=0.0,
            google_api_key=settings.google_api_key,
        )

        result = await llm.ainvoke([
            SystemMessage(content=_SUMMARY_PROMPT),
            HumanMessage(content=transcript),
        ])

        summary_text = result.content if isinstance(result.content, str) else str(result.content)

        if not summary_text.strip():
            return

        _upsert_summary(session_id, patient_id, summary_text)

    except Exception:
        logger.exception("Failed to generate conversation summary for session %s", session_id)


def _upsert_summary(session_id: str, patient_id: str, summary: str) -> None:
    """Insert or update the conversation summary for this session in the memories table."""
    from server.db import get_connection

    conn = get_connection()
    now = datetime.now(timezone.utc).isoformat()

    existing = conn.execute(
        "SELECT id FROM memories WHERE session_id = ? AND category = 'conversation_summary'",
        (session_id,),
    ).fetchone()

    if existing:
        conn.execute(
            "UPDATE memories SET content = ?, patient_id = ?, updated_at = ? WHERE id = ?",
            (summary, patient_id, now, existing["id"]),
        )
    else:
        conn.execute(
            """INSERT INTO memories (content, category, patient_id, tags, session_id, created_at, updated_at)
               VALUES (?, 'conversation_summary', ?, '[]', ?, ?, ?)""",
            (summary, patient_id, session_id, now, now),
        )

    conn.commit()
