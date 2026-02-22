"""
Document retrieval agent — semantic search over the knowledge-base documents.

Pipeline
--------
1. Receive user query
2. Query ChromaDB for top-k relevant chunks
3. Re-rank with cross-encoder (optional, graceful fallback)
4. Format results with source citations
5. Return DocAgentResult with chunks, formatted text, and source list
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.mada.config import settings
from src.mada.tools.retriever_tool import (
    format_with_citations,
    ingest_documents,
    rerank_results,
    retrieve_documents,
)

logger = logging.getLogger(__name__)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class DocAgentResult:
    """Everything the doc agent found for a query."""

    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    doc_result: str = ""          # Formatted text with source citations
    sources: list[str] = field(default_factory=list)  # Unique source filenames
    chunk_count: int = 0
    error: str = ""


# ── Ingestion guard ───────────────────────────────────────────────────────────

def ensure_ingested(docs_dir: str | None = None, chroma_dir: str | None = None) -> None:
    """
    Ensure that the ChromaDB collection has been populated.

    Runs ingestion if the collection is empty.  Safe to call multiple times
    (the vectorstore factory already handles deduplication).
    """
    # Importing here avoids a circular dependency at module load time.
    from src.mada.tools.retriever_tool import _get_vectorstore  # noqa: PLC0415

    persist_dir = chroma_dir or settings.chroma_persist_dir
    try:
        vs = _get_vectorstore(persist_dir)
        count = vs._collection.count()
        if count == 0:
            _docs_dir = docs_dir or str(
                Path(__file__).parents[4] / "data" / "documents"
            )
            logger.info("Collection empty — ingesting documents from %s", _docs_dir)
            n = ingest_documents(_docs_dir, persist_dir)
            logger.info("Ingested %d chunks.", n)
        else:
            logger.debug("ChromaDB already has %d chunks — skipping ingestion.", count)
    except Exception as exc:
        logger.warning("ensure_ingested failed: %s", exc)


# ── Public API ────────────────────────────────────────────────────────────────

def run_doc_agent(
    query: str,
    top_k: int | None = None,
    rerank: bool = True,
    rerank_top_k: int | None = None,
    docs_dir: str | None = None,
    chroma_dir: str | None = None,
) -> DocAgentResult:
    """
    Run the document retrieval pipeline for *query*.

    Parameters
    ----------
    query       : natural language question from the user
    top_k       : number of chunks to retrieve from ChromaDB (default from settings)
    rerank      : whether to apply cross-encoder re-ranking (default True)
    rerank_top_k: chunks to keep after re-ranking (default from settings)
    docs_dir    : override path to .md document files
    chroma_dir  : override path to ChromaDB persistence directory

    Returns
    -------
    DocAgentResult with all retrieval details.
    """
    result = DocAgentResult()

    # Ensure ChromaDB is populated.
    ensure_ingested(docs_dir, chroma_dir)

    # ── Retrieve ──────────────────────────────────────────────────────────────
    try:
        chunks = retrieve_documents(
            query=query,
            top_k=top_k or settings.retrieval_top_k,
            chroma_dir=chroma_dir,
        )
        logger.info(
            "Retrieved %d chunks for query: '%s...'",
            len(chunks),
            query[:60],
        )
    except Exception as exc:
        logger.exception("Document retrieval failed: %s", exc)
        result.error = str(exc)
        result.doc_result = f"Document retrieval failed: {exc}"
        return result

    if not chunks:
        result.doc_result = "No relevant document sections found for this query."
        return result

    # ── Re-rank ───────────────────────────────────────────────────────────────
    if rerank:
        try:
            chunks = rerank_results(
                query=query,
                results=chunks,
                top_k=rerank_top_k or settings.rerank_top_k,
            )
            logger.debug("After re-ranking: %d chunks.", len(chunks))
        except Exception as exc:
            logger.warning("Re-ranking failed (%s) — using original order.", exc)
            chunks = chunks[: (rerank_top_k or settings.rerank_top_k)]

    # ── Format ────────────────────────────────────────────────────────────────
    formatted = format_with_citations(chunks)
    unique_sources = _unique_sources(chunks)

    result.retrieved_chunks = chunks
    result.doc_result = formatted
    result.sources = unique_sources
    result.chunk_count = len(chunks)
    return result


# ── Helpers ───────────────────────────────────────────────────────────────────

def _unique_sources(chunks: list[dict[str, Any]]) -> list[str]:
    """Return deduplicated source filenames in retrieval order."""
    seen: set[str] = set()
    sources: list[str] = []
    for chunk in chunks:
        src = chunk.get("source", "unknown")
        if src not in seen:
            seen.add(src)
            sources.append(src)
    return sources
