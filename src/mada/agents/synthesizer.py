"""
Synthesizer agent — merges SQL and document results into a single coherent answer.

Receives:
  - The user's original query
  - Optional SQL result (markdown table string)
  - Optional document context (citation-formatted string)

Produces:
  - A final natural-language answer with source attribution
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from langchain_openai import ChatOpenAI

from src.mada.config import settings
from src.mada.utils.prompts import SYNTHESIZER_PROMPT

logger = logging.getLogger(__name__)

_NO_SQL = "_No SQL results available._"
_NO_DOC = "_No document context available._"


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class SynthesizerResult:
    """Structured output from the synthesizer."""

    final_answer: str = ""
    sources_used: list[str] = field(default_factory=list)
    error: str = ""


# ── LLM factory ───────────────────────────────────────────────────────────────

def _get_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.default_model,
        temperature=0.0,
        api_key=settings.openai_api_key or None,
    )


# ── Source attribution helper ─────────────────────────────────────────────────

def _collect_sources(
    sql_result: str | None,
    doc_result: str | None,
    doc_sources: list[str] | None,
) -> list[str]:
    """Build the list of source labels to display alongside the answer."""
    sources: list[str] = []
    if sql_result and sql_result.strip() not in ("", _NO_SQL):
        sources.append("[From Database]")
    for src in (doc_sources or []):
        label = f"[From: {src}]"
        if label not in sources:
            sources.append(label)
    return sources


# ── Public API ────────────────────────────────────────────────────────────────

def run_synthesizer(
    query: str,
    sql_result: str | None = None,
    doc_result: str | None = None,
    doc_sources: list[str] | None = None,
) -> SynthesizerResult:
    """
    Synthesise SQL + document results into a final answer.

    Parameters
    ----------
    query       : the original user question
    sql_result  : markdown table string from the SQL agent (or None / empty)
    doc_result  : citation-formatted text from the doc agent (or None / empty)
    doc_sources : list of source filenames referenced in doc_result

    Returns
    -------
    SynthesizerResult
    """
    result = SynthesizerResult()

    # Normalise inputs so the prompt always has something meaningful.
    sql_block = sql_result.strip() if sql_result and sql_result.strip() else _NO_SQL
    doc_block = doc_result.strip() if doc_result and doc_result.strip() else _NO_DOC

    prompt = SYNTHESIZER_PROMPT.format(
        query=query,
        sql_results=sql_block,
        doc_results=doc_block,
    )

    try:
        llm = _get_llm()
        response = llm.invoke(prompt)
        answer = response.content if hasattr(response, "content") else str(response)
        result.final_answer = answer.strip()
        result.sources_used = _collect_sources(sql_result, doc_result, doc_sources)
        logger.info(
            "Synthesizer produced %d-char answer with %d source(s).",
            len(result.final_answer),
            len(result.sources_used),
        )
    except Exception as exc:
        logger.exception("Synthesizer LLM call failed: %s", exc)
        # Graceful degradation: concatenate raw results if synthesis fails.
        parts: list[str] = []
        if sql_block != _NO_SQL:
            parts.append(f"**Data results:**\n{sql_block}")
        if doc_block != _NO_DOC:
            parts.append(f"**Document context:**\n{doc_block}")

        result.final_answer = (
            "\n\n".join(parts)
            or "I was unable to generate a response. Please try again."
        )
        result.error = str(exc)
        result.sources_used = _collect_sources(sql_result, doc_result, doc_sources)

    return result
