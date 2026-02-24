"""SQL validation utilities — safety checks and syntax parsing."""

import re

import sqlparse
from sqlparse.sql import Statement
from sqlparse.tokens import DDL, DML, Keyword

# Keywords that must never appear in user-supplied SQL.
DANGEROUS_KEYWORDS: frozenset[str] = frozenset({
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE",
    "TRUNCATE", "GRANT", "REVOKE", "ATTACH", "DETACH", "PRAGMA",
    "VACUUM", "REINDEX",
})


def _extract_keywords(parsed: Statement) -> list[str]:
    """Return all keyword token values (upper-cased) from a parsed statement."""
    keywords: list[str] = []
    for token in parsed.flatten():
        if token.ttype in (Keyword, DDL, DML):
            keywords.append(token.normalized.upper())
    return keywords


def validate_sql(sql: str) -> tuple[bool, str]:
    """
    Validate that *sql* is safe and syntactically well-formed.

    Returns
    -------
    (True, "")           — query is safe to execute
    (False, "<reason>")  — query must be rejected
    """
    if not sql or not sql.strip():
        return False, "SQL query is empty."

    # Strip markdown fences the LLM may accidentally include.
    sql = _strip_markdown_fences(sql)

    # ── 1. Dangerous keyword scan (word-boundary regex, case-insensitive) ───
    for kw in DANGEROUS_KEYWORDS:
        pattern = rf"\b{re.escape(kw)}\b"
        if re.search(pattern, sql, re.IGNORECASE):
            return False, f"Forbidden keyword detected: {kw}"

    # ── 2. Parse with sqlparse ───────────────────────────────────────────────
    statements = sqlparse.parse(sql.strip())
    if not statements or not statements[0].tokens:
        return False, "Could not parse SQL — empty statement."

    # Only the first statement is evaluated; multi-statement batches are rejected.
    if len(statements) > 1 and any(str(s).strip() for s in statements[1:]):
        return False, "Multiple SQL statements are not permitted."

    stmt = statements[0]
    keywords = _extract_keywords(stmt)

    if not keywords:
        return False, "No recognisable SQL keywords found."

    # ── 3. Must be a SELECT statement ────────────────────────────────────────
    first_kw = keywords[0]
    if first_kw != "SELECT":
        return False, f"Only SELECT statements are allowed. Got: {first_kw}"

    # ── 4. Double-check dangerous keywords via parsed tokens ─────────────────
    for kw in keywords:
        if kw in DANGEROUS_KEYWORDS:
            return False, f"Forbidden keyword in parsed tokens: {kw}"

    return True, ""


def strip_sql(sql: str) -> str:
    """
    Remove markdown code fences and leading/trailing whitespace from LLM output.

    The LLM sometimes wraps the SQL in ```sql ... ``` even when instructed not to.
    """
    return _strip_markdown_fences(sql).strip()


def _strip_markdown_fences(text: str) -> str:
    """Remove ```sql / ``` wrappers if present."""
    text = text.strip()
    # Handle ```sql\n...\n``` or ```\n...\n```
    text = re.sub(r"^```(?:sql)?\s*\n?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def parse_sql_result(rows: list[tuple], columns: list[str], max_rows: int = 20) -> str:
    """
    Convert raw SQLAlchemy result rows into a markdown table string.

    Parameters
    ----------
    rows    : list of row tuples returned by the query
    columns : list of column name strings
    max_rows: hard cap on displayed rows (default 20)

    Returns
    -------
    A markdown-formatted table string, or a plain-text message if no rows.
    """
    if not rows:
        return "_No results returned._"

    truncated = len(rows) > max_rows
    display_rows = rows[:max_rows]

    # Build markdown table.
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    data_lines = [
        "| " + " | ".join(_fmt_cell(cell) for cell in row) + " |"
        for row in display_rows
    ]

    parts = [header, separator] + data_lines
    if truncated:
        parts.append(f"\n_Results truncated to {max_rows} rows._")

    return "\n".join(parts)


def _fmt_cell(value: object) -> str:
    """Format a single table cell for markdown display."""
    if value is None:
        return "NULL"
    if isinstance(value, float):
        # Format large floats as locale-friendly numbers.
        return f"{value:,.2f}"
    return str(value)
