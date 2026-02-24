"""Tests for the intent router agent — src/mada/agents/router.py"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.mada.agents.router import (
    RouterOutput,
    _extract_json,
    _format_chat_history,
    classify_intent,
)

# ── Unit: _extract_json ───────────────────────────────────────────────────────

class TestExtractJson:
    def test_plain_json(self):
        raw = '{"intent": "sql_only", "reasoning": "ok", "sql_needed": true, "doc_needed": false}'
        result = _extract_json(raw)
        assert result["intent"] == "sql_only"

    def test_fenced_json(self):
        raw = (
            '```json\n{"intent": "doc_only", "reasoning": "policy",'
            ' "sql_needed": false, "doc_needed": true}\n```'
        )
        result = _extract_json(raw)
        assert result["intent"] == "doc_only"

    def test_embedded_json(self):
        raw = (
            'Here is the classification: {"intent": "hybrid",'
            ' "reasoning": "both", "sql_needed": true, "doc_needed": true} done.'
        )
        result = _extract_json(raw)
        assert result["intent"] == "hybrid"

    def test_raises_on_no_json(self):
        with pytest.raises(json.JSONDecodeError):
            _extract_json("no json here at all")


# ── Unit: _format_chat_history ────────────────────────────────────────────────

class TestFormatChatHistory:
    def test_none_returns_placeholder(self):
        assert _format_chat_history(None) == "(no prior history)"

    def test_empty_list_returns_placeholder(self):
        assert _format_chat_history([]) == "(no prior history)"

    def test_dict_messages(self):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        result = _format_chat_history(msgs)
        assert "User: Hello" in result
        assert "Assistant: Hi there" in result

    def test_truncates_to_last_six(self):
        msgs = [{"role": "user", "content": f"msg{i}"} for i in range(10)]
        result = _format_chat_history(msgs)
        # Only last 6 are included
        assert "msg9" in result
        assert "msg0" not in result


# ── Unit: classify_intent (mocked LLM) ───────────────────────────────────────

def _make_router_mock(intent: str) -> MagicMock:
    payload = json.dumps({
        "intent": intent,
        "reasoning": f"test reasoning for {intent}",
        "sql_needed": intent in ("sql_only", "hybrid"),
        "doc_needed": intent in ("doc_only", "hybrid"),
    })
    mock_cls = MagicMock()
    instance = MagicMock()
    resp = MagicMock()
    resp.content = payload
    instance.invoke.return_value = resp
    mock_cls.return_value = instance
    return mock_cls


class TestClassifyIntent:
    def test_sql_only_classification(self):
        with patch("src.mada.agents.router.ChatOpenAI", _make_router_mock("sql_only")):
            result = classify_intent("What is total revenue?")
        assert result.intent == "sql_only"
        assert result.sql_needed is True
        assert result.doc_needed is False

    def test_doc_only_classification(self):
        with patch("src.mada.agents.router.ChatOpenAI", _make_router_mock("doc_only")):
            result = classify_intent("What is the return policy for electronics?")
        assert result.intent == "doc_only"
        assert result.sql_needed is False
        assert result.doc_needed is True

    def test_hybrid_classification(self):
        with patch("src.mada.agents.router.ChatOpenAI", _make_router_mock("hybrid")):
            result = classify_intent("Top products by revenue and what do reviews say?")
        assert result.intent == "hybrid"
        assert result.sql_needed is True
        assert result.doc_needed is True

    def test_fallback_on_llm_error(self):
        """When LLM raises, router defaults to hybrid (safest option)."""
        with patch("src.mada.agents.router.ChatOpenAI") as mock_cls:
            mock_cls.return_value.invoke.side_effect = RuntimeError("API down")
            result = classify_intent("Any question")
        assert result.intent == "hybrid"  # fallback
        assert result.sql_needed is True
        assert result.doc_needed is True

    def test_fallback_on_bad_json(self):
        """When LLM returns garbage JSON, router defaults to hybrid."""
        with patch("src.mada.agents.router.ChatOpenAI") as mock_cls:
            instance = MagicMock()
            resp = MagicMock()
            resp.content = "This is not JSON at all!!"
            instance.invoke.return_value = resp
            mock_cls.return_value = instance
            result = classify_intent("Some query")
        assert result.intent == "hybrid"

    def test_with_chat_history(self):
        """Chat history is passed without crashing."""
        history = [{"role": "user", "content": "Previous question"}]
        with patch("src.mada.agents.router.ChatOpenAI", _make_router_mock("sql_only")):
            result = classify_intent("Follow-up question", chat_history=history)
        assert isinstance(result, RouterOutput)
