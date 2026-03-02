"""LangGraph state definition for the clinical agent."""
from __future__ import annotations

from typing import Annotated

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # Core message thread — add_messages reducer appends rather than overwrites
    messages: Annotated[list[BaseMessage], add_messages]

    # Populated after search_patient succeeds; used by verification node
    patient_context: dict

    # Turn tracking for state compaction trigger (every 3 turns)
    turn_count: int

    # In-flight draft notes keyed by note_id (HITL workflow)
    draft_notes: dict

    # Session identifier injected by FastAPI route handler
    session_id: str

    # Tool call metadata for frontend status indicators
    tool_calls_metadata: list[dict]

    # Results from the shadow verification node
    verification_passed: bool
    confidence_score: float  # 0.0 – 1.0

    # PHI pseudonym map: {"Lisa Martinez": "Patient_Alpha", ...}
    # Populated from patient_context and passed to phi_scrubber_node
    phi_map: dict

    # Token usage from the LLM response
    token_usage: dict

    # Output warnings from verification (hallucination, domain constraint violations)
    output_warnings: list[str]

    # Set by parallel_tools_node when OpenEMR tools return connection errors
    ehr_unavailable: bool
