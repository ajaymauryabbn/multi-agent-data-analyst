"""LangGraph node functions — one per logical step in the pipeline.

Each function receives the full ``GraphState`` and returns a *partial* dict
containing only the keys it writes.  LangGraph merges these updates into the
running state automatically.
"""

from __future__ import annotations

import logging
import time

from src.mada.agents.doc_agent import run_doc_agent
from src.mada.agents.router import classify_intent
from src.mada.agents.sql_agent import run_sql_agent
from src.mada.agents.synthesizer import run_synthesizer
from src.mada.graph.state import GraphState

logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _append_trace(state: GraphState, message: str) -> list[str]:
    """Return an updated agent_trace list with *message* appended."""
    existing: list[str] = list(state.get("agent_trace") or [])
    existing.append(message)
    return existing


# ── Node: router ───────────────────────────────────────────────────────────────

def route_query(state: GraphState) -> dict:
    """Classify the user query intent and decide which agents to invoke."""
    query = state["query"]
    chat_history = state.get("chat_history") or []

    logger.info("Node [router]: classifying query '%s...'", query[:60])
    t0 = time.perf_counter()

    try:
        router_output = classify_intent(query, chat_history)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        trace_msg = (
            f"[router] intent={router_output.intent} "
            f"({elapsed_ms:.0f}ms) — {router_output.reasoning}"
        )
        logger.info(trace_msg)

        return {
            "intent": router_output.intent,
            "router_reasoning": router_output.reasoning,
            "agent_trace": _append_trace(state, trace_msg),
            "error": "",
        }

    except Exception as exc:
        logger.exception("Node [router] failed: %s", exc)
        trace_msg = f"[router] ERROR: {exc} — defaulting to hybrid"
        return {
            "intent": "hybrid",
            "router_reasoning": f"Router error, fallback to hybrid: {exc}",
            "agent_trace": _append_trace(state, trace_msg),
            "error": "",  # Non-fatal — we still attempt hybrid
        }


# ── Node: sql_agent ────────────────────────────────────────────────────────────

def execute_sql_agent(state: GraphState) -> dict:
    """Generate SQL for the query, execute it, and store the result."""
    query = state["query"]
    chat_history = state.get("chat_history") or []

    logger.info("Node [sql_agent]: running text-to-SQL for '%s...'", query[:60])
    t0 = time.perf_counter()

    try:
        sql_result = run_sql_agent(query, chat_history=chat_history)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if sql_result.success:
            trace_msg = (
                f"[sql_agent] SUCCESS — {sql_result.row_count} rows "
                f"in {elapsed_ms:.0f}ms (attempt {sql_result.attempts})"
            )
        else:
            trace_msg = (
                f"[sql_agent] FAILED after {sql_result.attempts} attempt(s) "
                f"({elapsed_ms:.0f}ms): {sql_result.error}"
            )
        logger.info(trace_msg)

        return {
            "generated_sql": sql_result.generated_sql,
            "sql_result": sql_result.result_md,
            "sql_success": sql_result.success,
            "sql_error": sql_result.error,
            "sql_attempts": sql_result.attempts,
            "agent_trace": _append_trace(state, trace_msg),
        }

    except Exception as exc:
        logger.exception("Node [sql_agent] raised unexpectedly: %s", exc)
        trace_msg = f"[sql_agent] EXCEPTION: {exc}"
        return {
            "generated_sql": "",
            "sql_result": f"SQL agent failed with an unexpected error: {exc}",
            "sql_success": False,
            "sql_error": str(exc),
            "sql_attempts": 0,
            "agent_trace": _append_trace(state, trace_msg),
        }


# ── Node: doc_agent ────────────────────────────────────────────────────────────

def execute_doc_agent(state: GraphState) -> dict:
    """Retrieve relevant document chunks and format them with citations."""
    query = state["query"]

    logger.info("Node [doc_agent]: retrieving docs for '%s...'", query[:60])
    t0 = time.perf_counter()

    try:
        doc_result = run_doc_agent(query)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        trace_msg = (
            f"[doc_agent] retrieved {doc_result.chunk_count} chunks "
            f"from {len(doc_result.sources)} source(s) in {elapsed_ms:.0f}ms"
        )
        if doc_result.error:
            trace_msg += f" [error: {doc_result.error}]"
        logger.info(trace_msg)

        return {
            "retrieved_chunks": doc_result.retrieved_chunks,
            "doc_result": doc_result.doc_result,
            "doc_sources": doc_result.sources,
            "agent_trace": _append_trace(state, trace_msg),
        }

    except Exception as exc:
        logger.exception("Node [doc_agent] raised unexpectedly: %s", exc)
        trace_msg = f"[doc_agent] EXCEPTION: {exc}"
        return {
            "retrieved_chunks": [],
            "doc_result": f"Document agent failed with an unexpected error: {exc}",
            "doc_sources": [],
            "agent_trace": _append_trace(state, trace_msg),
        }


# ── Node: synthesizer ──────────────────────────────────────────────────────────

def synthesize_answer(state: GraphState) -> dict:
    """Merge SQL and document results into a coherent final answer."""
    query = state["query"]
    sql_result = state.get("sql_result") or ""
    doc_result = state.get("doc_result") or ""

    logger.info("Node [synthesizer]: merging results for '%s...'", query[:60])
    t0 = time.perf_counter()

    try:
        doc_sources = state.get("doc_sources") or []
        synth_result = run_synthesizer(
            query=query,
            sql_result=sql_result,
            doc_result=doc_result,
            doc_sources=doc_sources,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        trace_msg = f"[synthesizer] answer generated in {elapsed_ms:.0f}ms"
        logger.info(trace_msg)

        all_sources: list[str] = list(synth_result.sources_used)

        return {
            "final_answer": synth_result.final_answer,
            "sources": all_sources,
            "agent_trace": _append_trace(state, trace_msg),
        }

    except Exception as exc:
        logger.exception("Node [synthesizer] raised unexpectedly: %s", exc)
        trace_msg = f"[synthesizer] EXCEPTION: {exc}"

        # Graceful degradation: concatenate raw results
        fallback_parts: list[str] = []
        if sql_result and sql_result != "_No SQL results available._":
            fallback_parts.append(f"**Data from database:**\n{sql_result}")
        if doc_result and doc_result != "_No relevant document sections found._":
            fallback_parts.append(f"**From documents:**\n{doc_result}")
        fallback = "\n\n".join(fallback_parts) or "No results available."

        return {
            "final_answer": fallback,
            "sources": [],
            "agent_trace": _append_trace(state, trace_msg),
        }


# ── Node: error_handler ────────────────────────────────────────────────────────

def handle_error(state: GraphState) -> dict:
    """Produce a user-friendly error message when a fatal error occurred."""
    error = state.get("error") or "An unknown error occurred."
    intent = state.get("intent") or "unknown"

    logger.error("Node [error_handler]: intent=%s error=%s", intent, error)
    trace_msg = f"[error_handler] handled error for intent={intent}: {error}"

    answer = (
        "I'm sorry, I encountered an error processing your request.\n\n"
        f"**Error details:** {error}\n\n"
        "Please try rephrasing your question or contact support if the issue persists."
    )

    return {
        "final_answer": answer,
        "sources": [],
        "agent_trace": _append_trace(state, trace_msg),
    }
