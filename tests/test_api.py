"""Tests for the FastAPI layer — api/main.py + api/routes.py"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# ── Helpers ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def _noop_lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Skip all real startup (DB, ChromaDB, graph) and set state flags."""
    app.state.graph_ready = True
    app.state.db_connected = True
    app.state.chroma_ready = True
    yield


# ── App fixture ───────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def client():
    """TestClient with all heavy startup tasks bypassed via a no-op lifespan.

    Route handlers use local imports inside the function body, so patching
    ``api.main.*`` does not work.  Instead:
    - We replace the lifespan entirely so startup never runs.
    - Individual route patches target the *source* module of each symbol.
    """
    # Suppress the module-level setup_logging() that fires on import.
    with patch("src.mada.utils.logging_config.setup_logging"):
        from api.main import app

    # Swap to a no-op lifespan before the TestClient enters.
    app.router.lifespan_context = _noop_lifespan

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ── Root ──────────────────────────────────────────────────────────────────────

class TestRoot:
    def test_root_returns_200(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "MADA" in response.json()["message"]


# ── Health ────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        assert client.get("/api/health").status_code == 200

    def test_health_response_schema(self, client):
        data = client.get("/api/health").json()
        for field in ("status", "version", "db_connected", "chroma_ready", "graph_ready"):
            assert field in data

    def test_health_status_ok_when_all_ready(self, client):
        from api.main import app
        app.state.graph_ready = True
        app.state.db_connected = True
        app.state.chroma_ready = True
        assert client.get("/api/health").json()["status"] == "ok"

    def test_health_status_degraded_when_db_down(self, client):
        from api.main import app
        app.state.db_connected = False
        assert client.get("/api/health").json()["status"] == "degraded"
        app.state.db_connected = True  # restore


# ── Query endpoint ────────────────────────────────────────────────────────────

_MOCK_STATE = {
    "final_answer": "Revenue is ₹50K.",
    "intent": "sql_only",
    "sources": ["[From Database]"],
    "generated_sql": "SELECT 1",
    "sql_result": "| cnt |\n|---|\n| 5 |",
    "router_reasoning": "Needs SQL",
    "agent_trace": ["[router] sql_only", "[sql_agent] SUCCESS"],
    "doc_result": "",
    "doc_sources": [],
}

# The route does: ``from src.mada.graph import run_query``
# which resolves to the name ``run_query`` in the src.mada.graph package __init__.
_RUN_QUERY_PATH = "src.mada.graph.run_query"


class TestQueryEndpoint:
    def test_valid_query_returns_200(self, client):
        with patch(_RUN_QUERY_PATH, return_value=_MOCK_STATE):
            resp = client.post("/api/query", json={"query": "Total revenue?"})
        assert resp.status_code == 200

    def test_response_contains_required_fields(self, client):
        with patch(_RUN_QUERY_PATH, return_value=_MOCK_STATE):
            data = client.post("/api/query", json={"query": "Revenue?"}).json()
        for field in ("answer", "intent", "sources", "latency_ms", "agent_trace"):
            assert field in data

    def test_empty_query_returns_422(self, client):
        assert client.post("/api/query", json={"query": ""}).status_code == 422

    def test_missing_query_field_returns_422(self, client):
        assert client.post("/api/query", json={"session_id": "abc"}).status_code == 422

    def test_session_id_echoed_in_response(self, client):
        with patch(_RUN_QUERY_PATH, return_value=_MOCK_STATE):
            data = client.post(
                "/api/query",
                json={"query": "Any question?", "session_id": "my-session-42"},
            ).json()
        assert data["session_id"] == "my-session-42"

    def test_generated_sql_in_response(self, client):
        with patch(_RUN_QUERY_PATH, return_value=_MOCK_STATE):
            data = client.post("/api/query", json={"query": "Revenue?"}).json()
        assert data.get("generated_sql") == "SELECT 1"


# ── Schema endpoint ───────────────────────────────────────────────────────────
# routes.py does local imports inside schema_endpoint():
#   from src.mada.tools.sql_tool import get_engine, get_schema_string
#   from sqlalchemy import inspect as sa_inspect
# We patch at the source modules so each call picks up the mock.

class TestSchemaEndpoint:
    def test_schema_returns_200(self, client):
        mock_insp = MagicMock()
        mock_insp.get_table_names.return_value = ["customers", "orders", "products"]
        with patch("src.mada.tools.sql_tool.get_engine", return_value=MagicMock()), \
             patch("src.mada.tools.sql_tool.get_schema_string",
                   return_value="Table: customers\n..."), \
             patch("sqlalchemy.inspect", return_value=mock_insp):
            assert client.get("/api/schema").status_code == 200

    def test_schema_response_has_table_names(self, client):
        mock_insp = MagicMock()
        mock_insp.get_table_names.return_value = ["customers", "orders"]
        with patch("src.mada.tools.sql_tool.get_engine", return_value=MagicMock()), \
             patch("src.mada.tools.sql_tool.get_schema_string", return_value="Table: customers"), \
             patch("sqlalchemy.inspect", return_value=mock_insp):
            data = client.get("/api/schema").json()
        assert "customers" in data["table_names"]


# ── Trace endpoint ────────────────────────────────────────────────────────────

class TestTraceEndpoint:
    def test_trace_unknown_session_returns_404(self, client):
        assert client.get("/api/trace/nonexistent-session-xyz").status_code == 404

    def test_trace_known_session_returns_200(self, client):
        from src.mada.memory.conversation import conversation_manager
        conversation_manager.add_turn("trace-test-sess", "Q", "A", intent="doc_only")
        resp = client.get("/api/trace/trace-test-sess")
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == "trace-test-sess"
        assert data["turn_count"] == 1
        conversation_manager.clear_session("trace-test-sess")
