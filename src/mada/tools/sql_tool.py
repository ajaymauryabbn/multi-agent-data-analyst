"""
LangChain tool — execute a validated SQL query against the e-commerce SQLite DB.

Also exports get_schema_string() which serialises the DB schema into a compact
text block suitable for inclusion in LLM prompts.
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd
from langchain_core.tools import tool
from sqlalchemy import Inspector, create_engine, inspect, text
from sqlalchemy.engine import Engine

from src.mada.config import settings
from src.mada.tools.validators import parse_sql_result, strip_sql, validate_sql

logger = logging.getLogger(__name__)

# ── Module-level engine (lazy singleton) ──────────────────────────────────────
_engine: Engine | None = None


def get_engine() -> Engine:
    """Return (and cache) a SQLAlchemy engine for the configured database."""
    global _engine
    if _engine is None:
        _engine = create_engine(
            settings.database_url,
            connect_args={"check_same_thread": False, "timeout": settings.sql_execution_timeout},
        )
    return _engine


# ── Schema serialisation ──────────────────────────────────────────────────────

def get_schema_string(engine: Engine | None = None) -> str:
    """
    Serialise the full database schema into a prompt-friendly string.

    For each table this emits:
    - Column names, types and constraints
    - Up to 3 sample rows (so the LLM understands real data shapes)

    Example output::

        Table: customers
        Columns: customer_id (INTEGER, PK) | name (TEXT) | city (TEXT) | ...
        Sample rows (3):
        | 1 | Rahul Sharma | Mumbai | ...
    """
    if engine is None:
        engine = get_engine()

    insp: Inspector = inspect(engine)
    table_names: list[str] = insp.get_table_names()
    sections: list[str] = []

    with engine.connect() as conn:
        for table in table_names:
            cols = insp.get_columns(table)
            pk_cols = set(insp.get_pk_constraint(table).get("constrained_columns", []))

            col_parts: list[str] = []
            for col in cols:
                type_str = str(col["type"])
                flags = []
                if col["name"] in pk_cols:
                    flags.append("PK")
                if not col.get("nullable", True):
                    flags.append("NOT NULL")
                suffix = f", {', '.join(flags)}" if flags else ""
                col_parts.append(f"{col['name']} ({type_str}{suffix})")

            # Sample rows — suppress errors for empty tables.
            try:
                result = conn.execute(text(f"SELECT * FROM {table} LIMIT 3"))  # noqa: S608
                sample_rows = result.fetchall()
                col_names = list(result.keys())
                if sample_rows:
                    header = " | ".join(col_names)
                    rows_str = "\n".join(
                        "| " + " | ".join(str(v) if v is not None else "NULL" for v in row) + " |"
                        for row in sample_rows
                    )
                    sample_section = f"Sample rows (3):\n{header}\n{rows_str}"
                else:
                    sample_section = "Sample rows: (empty table)"
            except Exception as exc:
                logger.warning("Could not fetch sample rows for %s: %s", table, exc)
                sample_section = "Sample rows: (unavailable)"

            sections.append(
                f"Table: {table}\n"
                f"Columns: {' | '.join(col_parts)}\n"
                f"{sample_section}"
            )

    return "\n\n".join(sections)


# ── LangChain tool ────────────────────────────────────────────────────────────

@tool
def execute_sql_query(sql: str) -> str:
    """
    Execute a SELECT SQL query against the e-commerce database.

    Returns results as a markdown table, or an error description.
    Only SELECT statements are permitted — any DDL/DML raises a validation error.
    """
    # Strip markdown fences the LLM may have added.
    clean_sql = strip_sql(sql)

    # Validate before touching the DB.
    is_valid, error_msg = validate_sql(clean_sql)
    if not is_valid:
        return f"SQL validation failed: {error_msg}"

    engine = get_engine()
    try:
        with engine.connect() as conn:
            result = conn.execute(text(clean_sql))
            rows = result.fetchmany(21)  # Fetch one extra to detect truncation.
            columns = list(result.keys())

        truncated = len(rows) > 20
        display_rows = rows[:20]
        table_md = parse_sql_result(list(display_rows), columns, max_rows=20)
        if truncated:
            table_md += "\n\n_Results truncated to 20 rows._"

        logger.info("SQL executed successfully, %d rows returned.", len(display_rows))
        return table_md

    except Exception as exc:
        logger.warning("SQL execution error: %s", exc)
        return f"SQL execution error: {exc}"


# ── Standalone helper (used by sql_agent, not exposed as a tool) ──────────────

def run_sql(sql: str, engine: Engine | None = None) -> dict[str, Any]:
    """
    Execute *sql* and return a structured result dict.

    Returns
    -------
    {
        "success": bool,
        "rows": list[tuple],
        "columns": list[str],
        "result_md": str,   # markdown table or error
        "error": str,       # empty string on success
        "row_count": int,
    }
    """
    if engine is None:
        engine = get_engine()

    clean_sql = strip_sql(sql)
    is_valid, err = validate_sql(clean_sql)
    if not is_valid:
        return {
            "success": False,
            "rows": [],
            "columns": [],
            "result_md": f"Validation error: {err}",
            "error": err,
            "row_count": 0,
        }

    try:
        with engine.connect() as conn:
            result = conn.execute(text(clean_sql))
            rows = result.fetchmany(21)
            columns = list(result.keys())

        truncated = len(rows) > 20
        display_rows = list(rows[:20])
        result_md = parse_sql_result(display_rows, columns, max_rows=20)
        if truncated:
            result_md += "\n\n_Results truncated to 20 rows._"

        # Also make a pandas DataFrame available for notebooks / evaluation.
        df = pd.DataFrame(display_rows, columns=columns)
        logger.info("run_sql: %d rows returned.", len(display_rows))

        return {
            "success": True,
            "rows": display_rows,
            "columns": columns,
            "result_md": result_md,
            "dataframe": df,
            "error": "",
            "row_count": len(display_rows),
        }

    except Exception as exc:
        logger.warning("run_sql error: %s", exc)
        return {
            "success": False,
            "rows": [],
            "columns": [],
            "result_md": f"Execution error: {exc}",
            "error": str(exc),
            "row_count": 0,
        }
