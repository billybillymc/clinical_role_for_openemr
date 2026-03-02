"""Agent tool for saving cross-session memories to SQLite."""
from __future__ import annotations

from datetime import datetime, timezone

from langchain_core.tools import tool


_VALID_CATEGORIES = {
    "patient_preference",
    "provider_preference",
    "clinical_pattern",
    "clinical_conclusion",  # NEW: For safety-critical findings
    "general",
}


@tool
def save_memory(
    content: str,
    category: str = "general",
    patient_id: str = "",
    tags: str = "",
) -> dict:
    """Save an important observation to long-term memory for future sessions.

    Use this to remember:
    - Patient preferences (e.g., "Patient prefers morning appointments")
    - Provider preferences (e.g., "Dr. Smith prefers detailed SOAP assessments")
    - Clinical patterns (e.g., "Patient PAT-001 has recurring elevated BP readings")
    - **Clinical conclusions** (e.g., "PAT-001: Ibuprofen contraindicated due to pregnancy")
    - General notes useful across sessions

    IMPORTANT: For safety-critical findings (drug contraindications, allergies),
    use category="clinical_conclusion" so they are never lost across sessions.

    IMPORTANT: Never save PHI (full names, SSNs, addresses). Use patient_id only.

    Args:
        content: The information to remember (plain text, 1-2 sentences recommended).
        category: One of "patient_preference", "provider_preference", "clinical_pattern", "clinical_conclusion", "general".
        patient_id: Associated patient ID if applicable (e.g., "PAT-001"). Leave empty for general memories.
        tags: Comma-separated tags for easier recall (e.g., "blood_pressure,hypertension").

    Returns:
        Dict with status and memory_id if saved successfully.
    """
    import json

    from server.db import get_connection

    if category not in _VALID_CATEGORIES:
        category = "general"

    tag_list = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    now = datetime.now(timezone.utc).isoformat()

    try:
        conn = get_connection()
        cursor = conn.execute(
            """INSERT INTO memories (content, category, patient_id, tags, session_id, created_at, updated_at)
               VALUES (?, ?, ?, ?, '', ?, ?)""",
            (content, category, patient_id or None, json.dumps(tag_list), now, now),
        )
        conn.commit()

        return {
            "status": "saved",
            "memory_id": str(cursor.lastrowid),
            "message": f"Memory saved successfully (category: {category}).",
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e),
            "message": "Failed to save memory.",
        }
