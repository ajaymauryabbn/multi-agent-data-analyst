"""MADA graph package — LangGraph orchestration layer.

Public API
----------
    from src.mada.graph import build_graph, get_graph, run_query
    from src.mada.graph.state import GraphState

    # One-shot query (new session auto-created)
    result = run_query("What is total revenue for Q3 2024?")

    # Multi-turn session (pass a stable session_id across calls)
    result1 = run_query("Top 5 products by revenue?", session_id="abc")
    result2 = run_query("What about Q2?", session_id="abc")  # history reused
"""

from src.mada.graph.builder import build_graph, get_graph, run_query
from src.mada.graph.state import GraphState

__all__ = [
    "build_graph",
    "get_graph",
    "run_query",
    "GraphState",
]
