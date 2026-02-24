"""Tests for the SQL agent — src/mada/agents/sql_agent.py"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

import src.mada.agents.sql_agent as _sql_agent_module
from src.mada.agents.sql_agent import run_sql_agent
from src.mada.tools.validators import strip_sql, validate_sql

# Minimal schema string injected into every SQL agent test so we never
# actually call get_schema_string() (which requires a real populated DB).
_FAKE_SCHEMA = """\
Table: customers
Columns: customer_id (INTEGER, PK) | name (TEXT) | city (TEXT)
Sample rows (3):
customer_id | name | city
| 1 | Rahul Sharma | Mumbai |

Table: orders
Columns: order_id (INTEGER, PK) | customer_id (INTEGER) | status (TEXT) | total_amount (REAL)
Sample rows (3):
order_id | customer_id | status | total_amount
| 1 | 1 | completed | 4999.0 |

Table: order_items
Columns: item_id (INTEGER, PK) | order_id (INTEGER) | product_id (INTEGER)
  | quantity (INTEGER) | unit_price (REAL) | discount_percent (REAL)
Sample rows (3):
item_id | order_id | product_id | quantity | unit_price | discount_percent
| 1 | 1 | 1 | 1 | 4999.0 | 0 |

Table: products
Columns: product_id (INTEGER, PK) | name (TEXT) | category (TEXT) | price (REAL)
Sample rows (3):
product_id | name | category | price
| 1 | Wireless Headphones | Electronics | 4999.0 |
"""


@pytest.fixture(autouse=True)
def clear_schema_cache():
    """Reset the module-level schema cache before every test."""
    _sql_agent_module._cached_schema = None
    yield
    _sql_agent_module._cached_schema = None


def _make_sql_llm_mock(sql_content: str) -> MagicMock:
    mock_cls = MagicMock()
    instance = MagicMock()
    resp = MagicMock()
    resp.content = sql_content
    instance.invoke.return_value = resp
    mock_cls.return_value = instance
    return mock_cls


# ── Validator unit tests ──────────────────────────────────────────────────────

class TestValidateSql:
    def test_valid_select(self):
        ok, err = validate_sql("SELECT * FROM orders WHERE status = 'completed'")
        assert ok is True
        assert err == ""

    def test_rejects_drop(self):
        ok, err = validate_sql("DROP TABLE customers")
        assert ok is False
        assert "Forbidden" in err or "DROP" in err.upper()

    def test_rejects_delete(self):
        ok, err = validate_sql("DELETE FROM orders WHERE order_id = 1")
        assert ok is False

    def test_rejects_update(self):
        ok, err = validate_sql("UPDATE customers SET name='x' WHERE customer_id=1")
        assert ok is False

    def test_rejects_insert(self):
        ok, err = validate_sql(
            "INSERT INTO customers VALUES (999,'Test','t@t.com','X','Y','2024-01-01','new')"
        )
        assert ok is False

    def test_rejects_multiple_statements(self):
        ok, err = validate_sql("SELECT 1; DROP TABLE customers")
        assert ok is False

    def test_rejects_empty(self):
        ok, err = validate_sql("")
        assert ok is False

    def test_strip_markdown_fences(self):
        assert strip_sql("```sql\nSELECT 1\n```") == "SELECT 1"

    def test_strip_plain_fences(self):
        assert strip_sql("```\nSELECT 1\n```") == "SELECT 1"


# ── SQL Agent integration tests (mocked LLM + real in-memory DB) ──────────────

class TestRunSqlAgent:
    def test_successful_simple_query(self, test_db):
        sql = "SELECT COUNT(*) AS cnt FROM orders WHERE status = 'completed'"
        with patch("src.mada.agents.sql_agent.ChatOpenAI", _make_sql_llm_mock(sql)), \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db), \
             patch("src.mada.tools.sql_tool.get_engine", return_value=test_db):
            result = run_sql_agent("How many completed orders?")
        assert result.success is True
        assert result.row_count >= 1
        assert "cnt" in result.result_md.lower()

    def test_successful_join_query(self, test_db):
        sql = (
            "SELECT c.name, COUNT(o.order_id) AS cnt "
            "FROM customers c JOIN orders o ON c.customer_id = o.customer_id "
            "WHERE o.status = 'completed' GROUP BY c.name"
        )
        with patch("src.mada.agents.sql_agent.ChatOpenAI", _make_sql_llm_mock(sql)), \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db), \
             patch("src.mada.tools.sql_tool.get_engine", return_value=test_db):
            result = run_sql_agent("Orders per customer?")
        assert result.success is True
        assert result.row_count >= 1

    def test_dangerous_sql_rejected(self, test_db):
        with patch("src.mada.agents.sql_agent.ChatOpenAI",
                   _make_sql_llm_mock("DROP TABLE orders")), \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db):
            result = run_sql_agent("Delete all orders")
        assert result.success is False
        assert result.error != ""

    def test_returns_markdown_table(self, test_db):
        sql = "SELECT product_id, name FROM products LIMIT 3"
        with patch("src.mada.agents.sql_agent.ChatOpenAI", _make_sql_llm_mock(sql)), \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db), \
             patch("src.mada.tools.sql_tool.get_engine", return_value=test_db):
            result = run_sql_agent("List products")
        assert result.success is True
        assert "|" in result.result_md

    def test_empty_result_set(self, test_db):
        sql = "SELECT * FROM orders WHERE status = 'nonexistent_status_xyz'"
        with patch("src.mada.agents.sql_agent.ChatOpenAI", _make_sql_llm_mock(sql)), \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db), \
             patch("src.mada.tools.sql_tool.get_engine", return_value=test_db):
            result = run_sql_agent("Orders with impossible status")
        assert result.success is True
        assert result.row_count == 0

    def test_retry_on_invalid_sql(self, test_db):
        bad_sql  = "DROP TABLE orders"
        good_sql = "SELECT COUNT(*) FROM orders"
        call_count = 0

        def side_effect_invoke(prompt):
            nonlocal call_count
            call_count += 1
            resp = MagicMock()
            resp.content = good_sql if call_count > 1 else bad_sql
            return resp

        with patch("src.mada.agents.sql_agent.ChatOpenAI") as mock_cls, \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db), \
             patch("src.mada.tools.sql_tool.get_engine", return_value=test_db):
            instance = MagicMock()
            instance.invoke.side_effect = side_effect_invoke
            mock_cls.return_value = instance
            result = run_sql_agent("Count orders", max_retries=2)

        assert result.attempts >= 1

    def test_respects_row_limit(self, test_db):
        sql = "SELECT * FROM customers"
        with patch("src.mada.agents.sql_agent.ChatOpenAI", _make_sql_llm_mock(sql)), \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db), \
             patch("src.mada.tools.sql_tool.get_engine", return_value=test_db):
            result = run_sql_agent("All customers")
        assert result.success is True
        assert result.row_count <= 20

    def test_llm_generation_error_returns_failure(self, test_db):
        with patch("src.mada.agents.sql_agent.ChatOpenAI") as mock_cls, \
             patch("src.mada.agents.sql_agent._get_schema", return_value=_FAKE_SCHEMA), \
             patch("src.mada.agents.sql_agent.get_engine", return_value=test_db):
            instance = MagicMock()
            instance.invoke.side_effect = RuntimeError("API timeout")
            mock_cls.return_value = instance
            result = run_sql_agent("What is revenue?")
        assert result.success is False
        assert result.error != ""
