"""Shared pytest fixtures for the MADA test suite.

Fixtures
--------
test_db         : In-memory SQLite engine with minimal seeded data
tmp_chroma_dir  : Temporary ChromaDB persist directory (auto-cleaned)
mock_llm_sql    : Patched ChatOpenAI that returns a canned SQL string
mock_llm_router : Patched ChatOpenAI that returns a canned JSON intent
mock_llm_synth  : Patched ChatOpenAI that returns a canned answer string

Design principles
-----------------
- Tests NEVER require a real OpenAI API key.
- All LLM calls are mocked via monkeypatch or unittest.mock.
- The real DB engine and real ChromaDB are replaced by in-memory/temp fixtures.
- Integration tests (needing real APIs) are decorated @pytest.mark.integration.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

# ── In-memory SQLite database ─────────────────────────────────────────────────

_CREATE_DDL = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT,
    city TEXT,
    state TEXT,
    signup_date TEXT,
    customer_segment TEXT
);
CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT,
    subcategory TEXT,
    price REAL,
    cost REAL,
    brand TEXT,
    stock_quantity INTEGER,
    rating REAL,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER,
    order_date TEXT,
    status TEXT,
    total_amount REAL,
    discount_amount REAL,
    shipping_city TEXT,
    shipping_state TEXT,
    payment_method TEXT,
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
);
CREATE TABLE IF NOT EXISTS order_items (
    item_id INTEGER PRIMARY KEY,
    order_id INTEGER,
    product_id INTEGER,
    quantity INTEGER,
    unit_price REAL,
    discount_percent REAL,
    FOREIGN KEY (order_id)   REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);
CREATE TABLE IF NOT EXISTS customer_reviews (
    review_id INTEGER PRIMARY KEY,
    product_id INTEGER,
    customer_id INTEGER,
    rating INTEGER,
    review_text TEXT,
    review_date TEXT,
    sentiment TEXT
);
"""

_SEED_SQL = """
INSERT INTO customers VALUES (1,'Rahul Sharma','rahul@test.com','Mumbai','MH','2024-01-10','premium');
INSERT INTO customers VALUES (2,'Priya Patel','priya@test.com','Delhi','DL','2024-02-15','regular');

INSERT INTO products VALUES (1,'Wireless Headphones Pro','Electronics','Audio',4999.0,2000.0,'SoundMax',50,4.2,'2024-01-01');
INSERT INTO products VALUES (2,'Cotton T-Shirt','Clothing','Tops',499.0,150.0,'FashionHub',200,3.8,'2024-01-01');
INSERT INTO products VALUES (3,'Yoga Mat','Sports','Fitness',999.0,400.0,'FitLife',100,4.5,'2024-01-01');

INSERT INTO orders VALUES (1,1,'2024-08-15','completed',5998.0,0,'Mumbai','MH','UPI');
INSERT INTO orders VALUES (2,2,'2024-08-20','completed',499.0,0,'Delhi','DL','credit_card');
INSERT INTO orders VALUES (3,1,'2024-09-05','returned',999.0,0,'Mumbai','MH','UPI');
INSERT INTO orders VALUES (4,2,'2024-07-10','completed',4999.0,50,'Delhi','DL','wallet');

INSERT INTO order_items VALUES (1,1,1,1,4999.0,0);
INSERT INTO order_items VALUES (2,1,2,2,499.0,0);
INSERT INTO order_items VALUES (3,2,2,1,499.0,0);
INSERT INTO order_items VALUES (4,3,3,1,999.0,0);
INSERT INTO order_items VALUES (5,4,1,1,4999.0,1);

INSERT INTO customer_reviews VALUES (1,1,1,5,'Great sound quality','2024-08-20','positive');
INSERT INTO customer_reviews VALUES (2,2,2,3,'Decent quality','2024-08-25','neutral');
"""


@pytest.fixture(scope="session")
def test_db() -> Generator[Engine, None, None]:
    """In-memory SQLite engine, seeded with 2 customers, 3 products, 4 orders."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    with engine.begin() as conn:
        for stmt in _CREATE_DDL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.execute(text(stmt))
        for stmt in _SEED_SQL.strip().split(";"):
            stmt = stmt.strip()
            if stmt:
                conn.execute(text(stmt))
    yield engine
    engine.dispose()


# ── Temporary ChromaDB directory ──────────────────────────────────────────────

@pytest.fixture
def tmp_chroma_dir() -> Generator[str, None, None]:
    """A temporary directory that is deleted after the test."""
    with tempfile.TemporaryDirectory() as d:
        yield d


# ── Mock LLM responses ────────────────────────────────────────────────────────

def _make_llm_mock(content: str) -> MagicMock:
    """Return a mock ChatOpenAI whose .invoke() returns *content*."""
    mock = MagicMock()
    response = MagicMock()
    response.content = content
    mock.return_value.invoke.return_value = response
    mock.invoke = MagicMock(return_value=response)
    return mock


@pytest.fixture
def mock_llm_sql_select():
    """LLM that returns a simple valid SELECT statement."""
    sql = "SELECT COUNT(*) AS total FROM orders WHERE status = 'completed'"
    with patch("src.mada.agents.sql_agent.ChatOpenAI") as mock_cls:
        instance = MagicMock()
        resp = MagicMock()
        resp.content = sql
        instance.invoke.return_value = resp
        mock_cls.return_value = instance
        yield sql


@pytest.fixture
def mock_llm_router_sql():
    """LLM that classifies intent as sql_only."""
    payload = json.dumps({
        "intent": "sql_only",
        "reasoning": "Needs database query",
        "sql_needed": True,
        "doc_needed": False,
    })
    with patch("src.mada.agents.router.ChatOpenAI") as mock_cls:
        instance = MagicMock()
        resp = MagicMock()
        resp.content = payload
        instance.invoke.return_value = resp
        mock_cls.return_value = instance
        yield "sql_only"


@pytest.fixture
def mock_llm_router_doc():
    """LLM that classifies intent as doc_only."""
    payload = json.dumps({
        "intent": "doc_only",
        "reasoning": "Policy question",
        "sql_needed": False,
        "doc_needed": True,
    })
    with patch("src.mada.agents.router.ChatOpenAI") as mock_cls:
        instance = MagicMock()
        resp = MagicMock()
        resp.content = payload
        instance.invoke.return_value = resp
        mock_cls.return_value = instance
        yield "doc_only"


@pytest.fixture
def mock_llm_router_hybrid():
    """LLM that classifies intent as hybrid."""
    payload = json.dumps({
        "intent": "hybrid",
        "reasoning": "Needs both data and docs",
        "sql_needed": True,
        "doc_needed": True,
    })
    with patch("src.mada.agents.router.ChatOpenAI") as mock_cls:
        instance = MagicMock()
        resp = MagicMock()
        resp.content = payload
        instance.invoke.return_value = resp
        mock_cls.return_value = instance
        yield "hybrid"


@pytest.fixture
def mock_llm_synth():
    """LLM that returns a canned synthesizer answer."""
    answer = "Based on the data, total revenue is ₹10,000 [From Database]."
    with patch("src.mada.agents.synthesizer.ChatOpenAI") as mock_cls:
        instance = MagicMock()
        resp = MagicMock()
        resp.content = answer
        instance.invoke.return_value = resp
        mock_cls.return_value = instance
        yield answer


# ── Environment guard ─────────────────────────────────────────────────────────

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: marks tests that require real API keys (skipped in CI by default)",
    )
