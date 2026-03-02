"""Agent tool for recalling cross-session memories from SQLite."""
from __future__ import annotations

import json

from langchain_core.tools import tool


@tool
def recall_memory(
    patient_id: str = "",
    category: str = "",
    tag: str = "",
    limit: int = 10,
) -> dict:
    """Recall previously saved memories from long-term storage.

    Use this to retrieve:
    - Patient-specific preferences or patterns before making recommendations
    - Provider preferences before drafting notes
    - Previously noted clinical patterns

    At least one filter (patient_id, category, or tag) should be provided.

    Args:
        patient_id: Filter by patient ID (e.g., "PAT-001").
        category: Filter by category ("patient_preference", "provider_preference", "clinical_pattern", "general").
        tag: Filter by a single tag (e.g., "hypertension").
        limit: Maximum number of memories to return (default 10, max 25).

    Returns:
        Dict with list of matching memories.
    """
    from server.db import get_connection

    limit = min(max(limit, 1), 25)

    try:
        conn = get_connection()

        clauses: list[str] = []
        params: list = []

        if patient_id:
            clauses.append("patient_id = ?")
            params.append(patient_id)
        if category:
            clauses.append("category = ?")
            params.append(category)
        if tag:
            # tags stored as JSON array, use LIKE for simple containment
            clauses.append("tags LIKE ?")
            params.append(f'%"{tag}"%')

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)

        rows = conn.execute(
            f"SELECT id, content, category, tags, patient_id, created_at "
            f"FROM memories {where} ORDER BY created_at DESC LIMIT ?",
            params,
        ).fetchall()

        memories = []
        for row in rows:
            tags_parsed = json.loads(row["tags"]) if row["tags"] else []
            memories.append({
                "memory_id": str(row["id"]),
                "content": row["content"],
                "category": row["category"],
                "tags": tags_parsed,
                "patient_id": row["patient_id"],
                "created_at": row["created_at"],
            })

        if not memories:
            return {
                "status": "none_found",
                "memories": [],
                "count": 0,
                "message": "No matching memories found.",
            }

        return {
            "status": "found",
            "memories": memories,
            "count": len(memories),
        }
    except Exception as e:
        return {
            "status": "error",
            "memories": [],
            "count": 0,
            "error": str(e),
            "message": "Failed to recall memories.",
        }
