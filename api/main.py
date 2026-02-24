"""MADA FastAPI application entry-point.

Start the server
----------------
From the project root:

    uvicorn api.main:app --reload --port 8000

Or via Makefile:

    make run-api

Interactive docs
----------------
- Swagger UI : http://localhost:8000/docs
- ReDoc      : http://localhost:8000/redoc
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from src.mada.utils.logging_config import setup_logging

# ── Logging ────────────────────────────────────────────────────────────────────

setup_logging()
logger = logging.getLogger(__name__)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Warm up all heavy components once at startup."""
    logger.info("MADA API starting up…")

    # 1. Pre-build the LangGraph (loads embeddings, SQL engine, etc.)
    try:
        from src.mada.graph import get_graph
        get_graph()
        app.state.graph_ready = True
        logger.info("LangGraph compiled and ready.")
    except Exception as exc:
        logger.error("Failed to build graph: %s", exc)
        app.state.graph_ready = False

    # 2. Verify database connection.
    try:
        from sqlalchemy import text

        from src.mada.tools.sql_tool import get_engine
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        app.state.db_connected = True
        logger.info("Database connection verified.")
    except Exception as exc:
        logger.error("Database connection failed: %s", exc)
        app.state.db_connected = False

    # 3. Verify ChromaDB / ensure documents are ingested.
    try:
        from src.mada.agents.doc_agent import ensure_ingested
        ensure_ingested()
        app.state.chroma_ready = True
        logger.info("ChromaDB ready.")
    except Exception as exc:
        logger.error("ChromaDB check failed: %s", exc)
        app.state.chroma_ready = False

    logger.info("MADA API startup complete.")
    yield

    # Shutdown — nothing to clean up for now.
    logger.info("MADA API shutting down.")


# ── App factory ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MADA — Multi-Agent Data Analyst",
    description=(
        "LangGraph-powered multi-agent system for hybrid SQL + document Q&A "
        "over an Indian e-commerce dataset."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow Streamlit (and any local dev client) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount all routes under /api
app.include_router(router, prefix="/api")


# ── Root redirect ──────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    return {
        "message": "MADA Multi-Agent Data Analyst API",
        "docs": "/docs",
        "health": "/api/health",
    }
