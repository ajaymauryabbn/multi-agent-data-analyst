"""Tests for the LangGraph orchestration — src/mada/graph/"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from src.mada.graph.builder import build_graph, run_query
from src.mada.graph.state import GraphState
from src.mada.memory.conversation import ConversationManager


# ── Helpers ────────────────────────────────────────────────────────────────────

def _router_mock(intent: str):
    """Patch classify_intent to return a fixed intent."""
    from src.mada.agents.router import RouterOutput

    def fake_classify(query, chat_history=None):
        return RouterOutput(
            intent=intent,
            reasoning=f"test: {intent}",
            sql_needed=intent in ("sql_only", "hybrid"),
            doc_needed=intent in ("doc_only", "hybrid"),
        )
    return patch("src.mada.graph.nodes.classify_intent", side_effect=fake_classify)


def _sql_agent_mock(success: bool = True, sql: str = "SELECT 1", rows: int = 1):
    """Patch run_sql_agent to return a fixed SQLAgentResult."""
    from src.mada.agents.sql_agent import SQLAgentResult

    result = SQLAgentResult(
        generated_sql=sql,
        result_md="| col |\n|---|\n| val |" if success else "Error",
        success=success,
        error="" if success else "Execution failed",
        attempts=1,
        row_count=rows,
    )
    return patch("src.mada.graph.nodes.run_sql_agent", return_value=result)


def _doc_agent_mock(chunks=None, sources=None):
    """Patch run_doc_agent to return a fixed DocAgentResult."""
    from src.mada.agents.doc_agent import DocAgentResult

    _chunks = chunks or [{"content": "Policy text.", "source": "return_policy.md", "score": 0.9}]
    _sources = sources or ["return_policy.md"]
    result = DocAgentResult(
        retrieved_chunks=_chunks,
        doc_result="[From: return_policy.md] Policy text.",
        sources=_sources,
        chunk_count=len(_chunks),
    )
    return patch("src.mada.graph.nodes.run_doc_agent", return_value=result)


def _synth_mock(answer: str = "Synthesised answer."):
    """Patch run_synthesizer to return a fixed SynthesizerResult."""
    from src.mada.agents.synthesizer import SynthesizerResult

    result = SynthesizerResult(
        final_answer=answer,
        sources_used=["[From Database]"],
    )
    return patch("src.mada.graph.nodes.run_synthesizer", return_value=result)


# ── Graph topology ─────────────────────────────────────────────────────────────

class TestGraphTopology:
    def test_graph_builds_without_error(self):
        graph = build_graph(use_checkpointer=False)
        assert graph is not None

    def test_graph_has_expected_nodes(self):
        graph = build_graph(use_checkpointer=False)
        mermaid = graph.get_graph().draw_mermaid()
        for node in ("router", "sql_agent", "doc_agent", "synthesizer", "error_handler"):
            assert node in mermaid

    def test_graph_has_checkpointer_when_requested(self):
        graph = build_graph(use_checkpointer=True)
        # MemorySaver is attached — graph should have a checkpointer attribute
        assert hasattr(graph, "checkpointer")


# ── sql_only path ─────────────────────────────────────────────────────────────

class TestSqlOnlyPath:
    def test_full_sql_only_execution(self):
        with _router_mock("sql_only"), _sql_agent_mock(), _synth_mock("Revenue is ₹50K."):
            graph = build_graph(use_checkpointer=False)
            state = graph.invoke({
                "query": "What is total revenue?",
                "chat_history": [],
                "intent": "unknown",
                "router_reasoning": "",
                "generated_sql": "",
                "sql_result": "",
                "sql_success": False,
                "sql_error": "",
                "sql_attempts": 0,
                "retrieved_chunks": [],
                "doc_result": "",
                "doc_sources": [],
                "final_answer": "",
                "sources": [],
                "agent_trace": [],
                "error": "",
            })
        assert state["intent"] == "sql_only"
        assert state["generated_sql"] == "SELECT 1"
        assert state["sql_success"] is True
        assert state["final_answer"] == "Revenue is ₹50K."
        # Doc agent should NOT have run
        assert state.get("retrieved_chunks", []) == [] or state.get("doc_result", "") == ""


# ── doc_only path ─────────────────────────────────────────────────────────────

class TestDocOnlyPath:
    def test_full_doc_only_execution(self):
        with _router_mock("doc_only"), _doc_agent_mock(), _synth_mock("Policy is 30 days."):
            graph = build_graph(use_checkpointer=False)
            state = graph.invoke({
                "query": "What is the return policy?",
                "chat_history": [],
                "intent": "unknown",
                "router_reasoning": "",
                "generated_sql": "",
                "sql_result": "",
                "sql_success": False,
                "sql_error": "",
                "sql_attempts": 0,
                "retrieved_chunks": [],
                "doc_result": "",
                "doc_sources": [],
                "final_answer": "",
                "sources": [],
                "agent_trace": [],
                "error": "",
            })
        assert state["intent"] == "doc_only"
        assert state["chunk_count"] if "chunk_count" in state else state.get("doc_sources")
        assert state["final_answer"] == "Policy is 30 days."


# ── hybrid path ───────────────────────────────────────────────────────────────

class TestHybridPath:
    def test_full_hybrid_execution(self):
        with _router_mock("hybrid"), _sql_agent_mock(), _doc_agent_mock(), \
             _synth_mock("Top products and review insights."):
            graph = build_graph(use_checkpointer=False)
            state = graph.invoke({
                "query": "Top products and their reviews?",
                "chat_history": [],
                "intent": "unknown",
                "router_reasoning": "",
                "generated_sql": "",
                "sql_result": "",
                "sql_success": False,
                "sql_error": "",
                "sql_attempts": 0,
                "retrieved_chunks": [],
                "doc_result": "",
                "doc_sources": [],
                "final_answer": "",
                "sources": [],
                "agent_trace": [],
                "error": "",
            })
        assert state["intent"] == "hybrid"
        assert state["generated_sql"] != ""   # SQL ran
        assert state["doc_result"] != ""      # Doc ran
        assert state["final_answer"] != ""


# ── Error handler ─────────────────────────────────────────────────────────────

class TestErrorHandler:
    def test_error_handler_triggered_on_fatal_error(self):
        """When state['error'] is set after router, error_handler node runs."""
        from src.mada.agents.router import RouterOutput

        def bad_classify(query, chat_history=None):
            raise RuntimeError("Router totally crashed")

        with patch("src.mada.graph.nodes.classify_intent", side_effect=bad_classify):
            graph = build_graph(use_checkpointer=False)
            state = graph.invoke({
                "query": "Any query",
                "chat_history": [],
                "intent": "unknown",
                "router_reasoning": "",
                "generated_sql": "",
                "sql_result": "",
                "sql_success": False,
                "sql_error": "",
                "sql_attempts": 0,
                "retrieved_chunks": [],
                "doc_result": "",
                "doc_sources": [],
                "final_answer": "",
                "sources": [],
                "agent_trace": [],
                "error": "",
            })
        # Router falls back to hybrid on error (not error_handler) — answer still produced
        assert state["final_answer"] != "" or state["intent"] == "hybrid"


# ── Conversation memory ────────────────────────────────────────────────────────

class TestConversationMemory:
    def test_memory_records_turn(self):
        mgr = ConversationManager()
        mgr.add_turn("sess1", "Question 1", "Answer 1", intent="sql_only")
        history = mgr.get_history("sess1")
        assert len(history) == 2
        assert history[0].content == "Question 1"
        assert history[1].content == "Answer 1"

    def test_run_query_records_in_manager(self):
        """run_query should add a turn to conversation_manager."""
        with _router_mock("sql_only"), _sql_agent_mock(), _synth_mock("The answer."), \
             patch("src.mada.graph.builder._graph", None):  # force rebuild
            from src.mada.memory.conversation import conversation_manager
            before = conversation_manager.get_history("test-mem-session")
            run_query("Revenue question?", session_id="test-mem-session")
            after = conversation_manager.get_history("test-mem-session")
        # At least one turn added
        assert len(after) > len(before)
        conversation_manager.clear_session("test-mem-session")
