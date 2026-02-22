"""
SQL agent — converts a natural-language query to SQL, executes it, and retries on error.

Pipeline
--------
1. Serialize DB schema → prompt
2. LLM generates SQL
3. Validate SQL (safety + syntax)
4. Execute against SQLite
5. On failure: pass error back to LLM for retry (up to max_retries)
6. Return SQLAgentResult with generated SQL, markdown table, and status
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI

from src.mada.config import settings
from src.mada.tools.sql_tool import get_engine, get_schema_string, run_sql
from src.mada.tools.validators import strip_sql, validate_sql
from src.mada.utils.prompts import SQL_GENERATION_PROMPT, SQL_RETRY_PROMPT

logger = logging.getLogger(__name__)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class SQLAgentResult:
    """Everything the SQL agent knows about a query execution."""

    generated_sql: str = ""
    result_md: str = ""          # Markdown table or error message
    success: bool = False
    error: str = ""
    attempts: int = 0
    columns: list[str] = field(default_factory=list)
    row_count: int = 0


# ── LLM factory ───────────────────────────────────────────────────────────────

def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.default_model,
        temperature=0.0,
        api_key=settings.openai_api_key or None,
    )


# ── Schema (lazily cached per process) ───────────────────────────────────────

_cached_schema: str | None = None


def _get_schema() -> str:
    global _cached_schema
    if _cached_schema is None:
        engine = get_engine()
        _cached_schema = get_schema_string(engine)
    return _cached_schema


# ── SQL generation ────────────────────────────────────────────────────────────

def _generate_sql(query: str, schema: str) -> str:
    """Ask the LLM to generate SQL for *query*. Returns cleaned SQL string."""
    prompt = SQL_GENERATION_PROMPT.format(schema=schema, query=query)
    llm = _get_llm()
    response = llm.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)
    return strip_sql(raw)


def _retry_sql(
    query: str,
    schema: str,
    failed_sql: str,
    error_message: str,
) -> str:
    """Ask the LLM for a corrected SQL given the previous failure."""
    prompt = SQL_RETRY_PROMPT.format(
        schema=schema,
        original_query=query,
        failed_sql=failed_sql,
        error_message=error_message,
    )
    llm = _get_llm()
    response = llm.invoke(prompt)
    raw = response.content if hasattr(response, "content") else str(response)
    return strip_sql(raw)


# ── Public API ────────────────────────────────────────────────────────────────

def run_sql_agent(
    query: str,
    chat_history: list[BaseMessage] | list[dict] | None = None,  # reserved for future use
    max_retries: int | None = None,
) -> SQLAgentResult:
    """
    Run the full text-to-SQL pipeline for *query*.

    Parameters
    ----------
    query       : natural language question from the user
    chat_history: (unused in this version; reserved for follow-up context)
    max_retries : override for settings.max_retries

    Returns
    -------
    SQLAgentResult with all execution details.
    """
    if max_retries is None:
        max_retries = settings.max_retries

    result = SQLAgentResult()
    schema = _get_schema()
    engine = get_engine()

    # ── Attempt 1: generate + execute ────────────────────────────────────────
    try:
        sql = _generate_sql(query, schema)
        result.generated_sql = sql
        result.attempts = 1
        logger.info("Generated SQL (attempt 1):\n%s", sql)
    except Exception as exc:
        result.error = f"SQL generation failed: {exc}"
        result.result_md = f"Could not generate SQL: {exc}"
        logger.exception("SQL generation error on attempt 1")
        return result

    # Validate before executing.
    is_valid, validation_err = validate_sql(sql)
    if not is_valid:
        result.error = validation_err
        result.result_md = f"SQL validation failed: {validation_err}"
        return result

    exec_result = run_sql(sql, engine)
    if exec_result["success"]:
        result.success = True
        result.result_md = exec_result["result_md"]
        result.columns = exec_result["columns"]
        result.row_count = exec_result["row_count"]
        return result

    last_error = exec_result["error"]
    logger.warning("SQL execution failed (attempt 1): %s", last_error)

    # ── Retry loop ────────────────────────────────────────────────────────────
    for attempt in range(2, max_retries + 2):
        try:
            sql = _retry_sql(query, schema, result.generated_sql, last_error)
            result.generated_sql = sql
            result.attempts = attempt
            logger.info("Retry SQL (attempt %d):\n%s", attempt, sql)
        except Exception as exc:
            result.error = f"SQL retry generation failed: {exc}"
            result.result_md = f"Could not generate corrected SQL: {exc}"
            return result

        is_valid, validation_err = validate_sql(sql)
        if not is_valid:
            last_error = f"Validation: {validation_err}"
            logger.warning("Retry SQL failed validation: %s", validation_err)
            continue

        exec_result = run_sql(sql, engine)
        if exec_result["success"]:
            result.success = True
            result.result_md = exec_result["result_md"]
            result.columns = exec_result["columns"]
            result.row_count = exec_result["row_count"]
            logger.info("SQL succeeded on attempt %d.", attempt)
            return result

        last_error = exec_result["error"]
        logger.warning("SQL execution failed (attempt %d): %s", attempt, last_error)

    # All attempts exhausted.
    result.error = last_error
    result.result_md = (
        f"SQL query failed after {result.attempts} attempt(s).\n\n"
        f"Last SQL tried:\n```sql\n{result.generated_sql}\n```\n\n"
        f"Error: {last_error}"
    )
    return result
