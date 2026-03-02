"""Tests for message normalization functions that prevent Pydantic serialization warnings.

The langchain-google-genai library can leak Gemini SDK Content objects into the message
history during serialization. These tests verify that our normalization functions handle
various content formats correctly.
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from server.agent.nodes import (
    _extract_text_from_content,
    _normalize_ai_message,
    _normalize_message,
)


class MockGeminiPart:
    """Mock Gemini Part object with text attribute."""
    def __init__(self, text: str):
        self.text = text


class MockGeminiContent:
    """Mock Gemini Content object that can leak through langchain-google-genai."""
    def __init__(self, parts: list, role: str = "model"):
        self.parts = parts
        self.role = role


class TestExtractTextFromContent:
    """Tests for _extract_text_from_content helper."""

    def test_string_content_returns_unchanged(self):
        result = _extract_text_from_content("Hello, world!")
        assert result == "Hello, world!"

    def test_empty_string_returns_empty(self):
        result = _extract_text_from_content("")
        assert result == ""

    def test_list_of_strings_joins_with_newline(self):
        result = _extract_text_from_content(["Line 1", "Line 2", "Line 3"])
        assert result == "Line 1\nLine 2\nLine 3"

    def test_list_with_dict_extracts_text_key(self):
        result = _extract_text_from_content([{"text": "Part 1"}, {"text": "Part 2"}])
        assert result == "Part 1\nPart 2"

    def test_list_with_objects_having_text_attr(self):
        parts = [MockGeminiPart("Part A"), MockGeminiPart("Part B")]
        result = _extract_text_from_content(parts)
        assert result == "Part A\nPart B"

    def test_gemini_content_object_extracts_text(self):
        content = MockGeminiContent(
            parts=[MockGeminiPart("Hello"), MockGeminiPart("World")],
            role="model"
        )
        result = _extract_text_from_content(content)
        assert result == "Hello\nWorld"

    def test_empty_list_returns_empty_string(self):
        result = _extract_text_from_content([])
        assert result == ""

    def test_unknown_type_converts_to_string(self):
        result = _extract_text_from_content(12345)
        assert result == "12345"

    def test_mixed_list_content(self):
        """Test list with mixed content types (string and dict)."""
        result = _extract_text_from_content(["Plain text", {"text": "Dict text"}])
        assert result == "Plain text\nDict text"


class TestNormalizeAIMessage:
    """Tests for _normalize_ai_message function."""

    def test_string_content_returns_same_message(self):
        msg = AIMessage(content="Test response")
        result = _normalize_ai_message(msg)
        assert result is msg  # Same object returned

    def test_list_content_normalizes_to_string(self):
        """AIMessage can have list content (multimodal) - verify normalization."""
        msg = AIMessage(content=["Part 1", {"text": "Part 2"}])
        result = _normalize_ai_message(msg)
        assert result.content == "Part 1\nPart 2"
        assert isinstance(result.content, str)

    def test_preserves_tool_calls_with_string_content(self):
        tool_calls = [{"name": "search_patient", "args": {"name": "John"}, "id": "123"}]
        msg = AIMessage(content="I'll search for the patient", tool_calls=tool_calls)
        result = _normalize_ai_message(msg)
        # String content unchanged, so same message returned
        assert result is msg
        # LangChain adds 'type' field, so check essential fields
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "search_patient"
        assert result.tool_calls[0]["args"] == {"name": "John"}
        assert result.tool_calls[0]["id"] == "123"

    def test_preserves_tool_calls_with_list_content(self):
        """Verify tool_calls are preserved when normalizing list content."""
        tool_calls = [{"name": "search_patient", "args": {"name": "John"}, "id": "123"}]
        msg = AIMessage(content=["Searching", {"text": "for patient"}], tool_calls=tool_calls)
        result = _normalize_ai_message(msg)
        assert result.content == "Searching\nfor patient"
        # LangChain adds 'type' field, so check essential fields
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0]["name"] == "search_patient"
        assert result.tool_calls[0]["args"] == {"name": "John"}
        assert result.tool_calls[0]["id"] == "123"


class TestNormalizeMessage:
    """Tests for _normalize_message function handling all message types."""

    def test_human_message_string_unchanged(self):
        msg = HumanMessage(content="User query")
        result = _normalize_message(msg)
        assert result is msg

    def test_human_message_list_content_normalizes(self):
        """HumanMessage with list content (multimodal) normalizes to string."""
        msg = HumanMessage(content=["Question part 1", {"text": "Question part 2"}])
        result = _normalize_message(msg)
        assert result.content == "Question part 1\nQuestion part 2"
        assert isinstance(result, HumanMessage)

    def test_system_message_string_unchanged(self):
        msg = SystemMessage(content="System instructions")
        result = _normalize_message(msg)
        assert result is msg

    def test_tool_message_string_unchanged(self):
        msg = ToolMessage(content='{"status": "ok"}', tool_call_id="call_123")
        result = _normalize_message(msg)
        assert result is msg

    def test_tool_message_list_content_normalizes(self):
        """ToolMessage with list content normalizes and preserves tool_call_id."""
        msg = ToolMessage(content=["Result", {"text": "data"}], tool_call_id="call_123")
        result = _normalize_message(msg)
        assert result.content == "Result\ndata"
        assert result.tool_call_id == "call_123"
        assert isinstance(result, ToolMessage)

    def test_ai_message_string_unchanged(self):
        msg = AIMessage(content="AI response")
        result = _normalize_message(msg)
        assert result is msg

    def test_ai_message_list_normalizes(self):
        msg = AIMessage(content=["Part 1", "Part 2"])
        result = _normalize_message(msg)
        assert result.content == "Part 1\nPart 2"
        assert isinstance(result, AIMessage)
