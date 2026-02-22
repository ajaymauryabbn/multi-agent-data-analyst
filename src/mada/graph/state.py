"""LangGraph state schema for the MADA multi-agent system."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class GraphState(TypedDict, total=False):
    """State passed between all nodes in the graph.

    Fields marked with ``total=False`` are optional — nodes only need to
    populate the keys they are responsible for.
    """

    # ── Input ─────────────────────────────────────────────────────────────────
    query: str
    # add_messages merges lists rather than replacing them, so conversation
    # history grows incrementally across turns.
    chat_history: Annotated[list[BaseMessage], add_messages]

    # ── Router output ──────────────────────────────────────────────────────────
    intent: Literal["sql_only", "doc_only", "hybrid", "unknown"]
    router_reasoning: str

    # ── SQL Agent output ───────────────────────────────────────────────────────
    generated_sql: str
    sql_result: str      # Markdown table or error description
    sql_success: bool
    sql_error: str
    sql_attempts: int

    # ── Doc Agent output ───────────────────────────────────────────────────────
    retrieved_chunks: list[dict]   # [{content, source, score, …}]
    doc_result: str                # Formatted text with source citations
    doc_sources: list[str]         # Unique source filenames from doc agent

    # ── Synthesizer output ─────────────────────────────────────────────────────
    final_answer: str
    sources: list[str]             # Combined sources from all agents

    # ── Observability ──────────────────────────────────────────────────────────
    agent_trace: list[str]         # Chronological log of decisions
    error: str                     # Non-empty when a fatal error occurred
