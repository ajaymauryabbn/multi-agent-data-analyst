"""FastAPI route handlers for the MADA API.

Endpoints
---------
POST /api/query          — Run a query through the full pipeline
GET  /api/health         — Health check (DB + ChromaDB + graph)
GET  /api/trace/{sid}    — Inspect conversation session metadata
GET  /api/schema         — Database schema as human-readable text
DELETE /api/session/{sid} — Clear a conversation session
"""

from __future__ import annotations

import logging
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SchemaResponse,
    TraceResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ── POST /api/query ────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse, summary="Run a business query")
async def query_endpoint(body: QueryRequest, request: Request) -> QueryResponse:
    """
    Run *query* through the full MADA multi-agent pipeline.

    Sends the query to the intent router, which dispatches to the SQL agent,
    document agent, or both, and synthesises a final answer.

    Multi-turn conversations are maintained automatically via *session_id*.
    """
    from src.mada.graph import run_query  # local import — graph already warmed up in lifespan

    t0 = time.perf_counter()
    try:
        result = run_query(
            query=body.query,
            session_id=body.session_id,
        )
    except Exception as exc:
        logger.exception("Query endpoint error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}") from exc

    latency_ms = (time.perf_counter() - t0) * 1000

    # Pull generated SQL only when the SQL agent ran.
    gen_sql = result.get("generated_sql") or None
    if gen_sql == "":
        gen_sql = None

    sql_result = result.get("sql_result") or None
    if sql_result in ("", "_No results returned._"):
        sql_result = None

    return QueryResponse(
        answer=result.get("final_answer", ""),
        intent=result.get("intent", "unknown"),
        sources=result.get("sources", []),
        generated_sql=gen_sql,
        sql_result=sql_result,
        router_reasoning=result.get("router_reasoning", ""),
        agent_trace=result.get("agent_trace", []),
        latency_ms=round(latency_ms, 1),
        session_id=body.session_id,
    )


# ── GET /api/health ────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, summary="Health check")
async def health_endpoint(request: Request) -> HealthResponse:
    """Return the health status of all backend components."""
    state: dict[str, Any] = request.app.state

    db_connected = bool(getattr(state, "db_connected", False))
    chroma_ready = bool(getattr(state, "chroma_ready", False))
    graph_ready = bool(getattr(state, "graph_ready", False))

    overall = (
        "ok" if (db_connected and chroma_ready and graph_ready) else "degraded"
    )

    return HealthResponse(
        status=overall,
        version="0.1.0",
        db_connected=db_connected,
        chroma_ready=chroma_ready,
        graph_ready=graph_ready,
    )


# ── GET /api/trace/{session_id} ───────────────────────────────────────────────

@router.get(
    "/trace/{session_id}",
    response_model=TraceResponse,
    summary="Get session metadata",
)
async def trace_endpoint(session_id: str) -> TraceResponse:
    """Return metadata about a conversation session (turn count, intents, etc.)."""
    from src.mada.memory import conversation_manager

    if not conversation_manager.session_exists(session_id):
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found or has no recorded turns.",
        )

    info = conversation_manager.get_session_info(session_id)
    msg_count = len(conversation_manager.get_history(session_id))

    return TraceResponse(
        session_id=session_id,
        turn_count=info.turn_count,
        last_active=info.last_active.isoformat(),
        recent_intents=info.intent_history[-5:],
        message_count=msg_count,
    )


# ── GET /api/schema ────────────────────────────────────────────────────────────

@router.get("/schema", response_model=SchemaResponse, summary="Database schema")
async def schema_endpoint() -> SchemaResponse:
    """Return the e-commerce database schema as a human-readable string."""
    from sqlalchemy import inspect as sa_inspect

    from src.mada.tools.sql_tool import get_engine, get_schema_string

    try:
        engine = get_engine()
        schema_text = get_schema_string(engine)
        table_names = sa_inspect(engine).get_table_names()
    except Exception as exc:
        logger.exception("Schema endpoint error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Could not read schema: {exc}") from exc

    return SchemaResponse(schema_text=schema_text, table_names=table_names)


# ── DELETE /api/session/{session_id} ─────────────────────────────────────────

@router.delete(
    "/session/{session_id}",
    summary="Clear a conversation session",
    status_code=200,
)
async def clear_session_endpoint(session_id: str) -> dict[str, str]:
    """Delete all stored history for *session_id*."""
    from src.mada.memory import conversation_manager

    conversation_manager.clear_session(session_id)
    return {"message": f"Session '{session_id}' cleared."}
