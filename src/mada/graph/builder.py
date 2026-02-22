"""Build and compile the MADA LangGraph state machine.

Graph topology
--------------

    [START]
       │
    [router]  ─────────────────────────────────────┐
       │                                           │ (error / unknown)
       ├─ sql_only ──► [sql_agent] ──────────────► [synthesizer] ──► [END]
       │                                 ▲
       ├─ doc_only ──► [doc_agent] ───────┤
       │                   ▲
       └─ hybrid  ──► [sql_agent] ──► [doc_agent] ──► [synthesizer] ──► [END]

    [error_handler] ─────────────────────────────────────────────────► [END]

Checkpointing
-------------
The graph is compiled with a ``MemorySaver`` checkpointer so that every node's
output is persisted between invocations under a ``thread_id``.  This enables:
  - True multi-turn memory (LangGraph replays the state for the same thread)
  - Resuming interrupted runs
  - Time-travel / debugging via ``graph.get_state_history(config)``

The ``thread_id`` maps 1-to-1 with a ``session_id`` from ConversationManager,
so both layers stay in sync.
"""

from __future__ import annotations

import logging
import uuid

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.mada.graph.nodes import (
    execute_doc_agent,
    execute_sql_agent,
    handle_error,
    route_query,
    synthesize_answer,
)
from src.mada.graph.state import GraphState

logger = logging.getLogger(__name__)


# ── Edge routing functions ─────────────────────────────────────────────────────

def _route_after_router(state: GraphState) -> str:
    """Decide which node to visit after the router."""
    if state.get("error"):
        return "error_handler"

    intent = state.get("intent", "unknown")
    if intent == "sql_only":
        return "sql_agent"
    if intent == "doc_only":
        return "doc_agent"
    if intent == "hybrid":
        return "sql_agent"   # SQL first; doc agent follows
    return "error_handler"   # unknown intent


def _route_after_sql(state: GraphState) -> str:
    """For hybrid queries chain into doc_agent; otherwise go straight to synthesizer."""
    if state.get("intent") == "hybrid":
        return "doc_agent"
    return "synthesizer"


# ── Graph construction ─────────────────────────────────────────────────────────

def build_graph(use_checkpointer: bool = True):
    """Build, wire, and compile the MADA state graph.

    Parameters
    ----------
    use_checkpointer : When True (default), attach an in-memory ``MemorySaver``
                       so that state is preserved across invocations on the
                       same ``thread_id``.  Set to False for unit tests that
                       do not need persistence.

    Returns
    -------
    A compiled LangGraph ``CompiledStateGraph``.
    """
    workflow: StateGraph = StateGraph(GraphState)

    # ── Nodes ─────────────────────────────────────────────────────────────────
    workflow.add_node("router", route_query)
    workflow.add_node("sql_agent", execute_sql_agent)
    workflow.add_node("doc_agent", execute_doc_agent)
    workflow.add_node("synthesizer", synthesize_answer)
    workflow.add_node("error_handler", handle_error)

    # ── Entry point ───────────────────────────────────────────────────────────
    workflow.set_entry_point("router")

    # ── Edges: router → next node ─────────────────────────────────────────────
    workflow.add_conditional_edges(
        "router",
        _route_after_router,
        {
            "sql_agent": "sql_agent",
            "doc_agent": "doc_agent",
            "error_handler": "error_handler",
        },
    )

    # ── Edges: sql_agent → doc_agent or synthesizer ───────────────────────────
    workflow.add_conditional_edges(
        "sql_agent",
        _route_after_sql,
        {
            "doc_agent": "doc_agent",
            "synthesizer": "synthesizer",
        },
    )

    # ── Linear edges ──────────────────────────────────────────────────────────
    workflow.add_edge("doc_agent", "synthesizer")
    workflow.add_edge("synthesizer", END)
    workflow.add_edge("error_handler", END)

    # ── Compile with optional checkpointer ────────────────────────────────────
    checkpointer = MemorySaver() if use_checkpointer else None
    compiled = workflow.compile(checkpointer=checkpointer)

    logger.info(
        "MADA graph compiled (checkpointer=%s).",
        "MemorySaver" if use_checkpointer else "none",
    )
    return compiled


# ── Module-level singleton ─────────────────────────────────────────────────────

_graph = None


def get_graph(use_checkpointer: bool = True):
    """Return the singleton compiled graph, building it on first call."""
    global _graph
    if _graph is None:
        _graph = build_graph(use_checkpointer=use_checkpointer)
    return _graph


# ── Public query runner ────────────────────────────────────────────────────────

def run_query(
    query: str,
    session_id: str | None = None,
    chat_history: list | None = None,
) -> GraphState:
    """Run a user query through the full MADA pipeline.

    Integrates with both the LangGraph checkpointer (for automatic state
    persistence keyed by ``thread_id = session_id``) and the
    ``ConversationManager`` (for lightweight history inspection).

    Parameters
    ----------
    query        : Natural-language question from the user.
    session_id   : Stable identifier for this conversation thread.
                   A new UUID is generated when omitted.
    chat_history : Explicit ``BaseMessage`` list override.  When None the
                   history is pulled automatically from ``ConversationManager``
                   for the given session.

    Returns
    -------
    The final ``GraphState`` with ``final_answer``, ``sources``,
    ``agent_trace``, and all agent outputs populated.
    """
    # Lazy import avoids a circular dependency at module load time.
    from src.mada.memory.conversation import conversation_manager  # noqa: PLC0415

    if session_id is None:
        session_id = str(uuid.uuid4())

    # Resolve chat history: prefer explicit override, else fetch from manager.
    if chat_history is None:
        chat_history = conversation_manager.get_history(session_id)

    graph = get_graph()

    # LangGraph uses a config dict with "configurable.thread_id" to scope
    # the MemorySaver checkpoint to this session.
    config = {"configurable": {"thread_id": session_id}}

    # Build the initial state for this turn.  The MemorySaver will merge it
    # with any previously persisted state for the same thread_id.
    initial_state: GraphState = {
        "query": query,
        # Wrap the latest user message so add_messages appends it to history.
        "chat_history": [HumanMessage(content=query)] + list(chat_history),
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
    }

    logger.info(
        "Invoking MADA graph — session=%s query='%s...'",
        session_id,
        query[:80],
    )

    result: GraphState = graph.invoke(initial_state, config=config)

    # Record the completed turn in ConversationManager so non-graph code
    # (Streamlit, API endpoints) can inspect history without hitting the
    # LangGraph checkpoint store.
    conversation_manager.add_turn(
        session_id=session_id,
        user_query=query,
        assistant_answer=result.get("final_answer", ""),
        intent=result.get("intent"),
    )

    logger.info(
        "Graph finished — session=%s intent=%s sources=%s",
        session_id,
        result.get("intent"),
        result.get("sources"),
    )
    return result
