from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel


class ChatRequest(BaseModel):
    message: str
    session_id: str


class ToolCallMeta(BaseModel):
    tool_name: str
    status: str  # "running", "success", "error"
    result_summary: str
    raw_data: Optional[Any] = None


class ChatResponse(BaseModel):
    session_id: str
    message: str
    tool_calls: list[ToolCallMeta] = []
    draft_note: Optional[dict] = None
    confidence_level: str = "high"  # "high", "low", "insufficient"
    warning: Optional[str] = None
    sources: list[str] = []
    latency_ms: Optional[int] = None
    token_usage: Optional[dict] = None


class NoteApprovalRequest(BaseModel):
    note_id: str
    approved_text: str


class NoteApprovalResponse(BaseModel):
    note_id: str
    status: str
    message: str


class FeedbackRequest(BaseModel):
    session_id: str
    rating: int  # 1-5 or thumbs up/down (-1/1)
    comment: Optional[str] = None


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[dict]
    turn_count: int
