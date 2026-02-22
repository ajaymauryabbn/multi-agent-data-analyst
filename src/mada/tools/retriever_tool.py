"""
LangChain tool — semantic search over the company knowledge-base documents.

Also exports:
  ingest_documents()   — one-time ingestion of data/documents/*.md into ChromaDB
  retrieve_documents() — low-level retrieval (used by doc_agent directly)
  rerank_results()     — optional cross-encoder re-ranking
  format_with_citations() — pretty-print retrieved chunks with [Source] labels
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.mada.config import settings

logger = logging.getLogger(__name__)

# ── Module-level singletons ───────────────────────────────────────────────────
_vectorstore: Chroma | None = None
_embeddings: HuggingFaceEmbeddings | None = None

COLLECTION_NAME = "mada_documents"


# ── Embedding factory ─────────────────────────────────────────────────────────

def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        logger.info("Loading embedding model: %s", settings.embedding_model)
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


# ── Vectorstore factory ───────────────────────────────────────────────────────

def _get_vectorstore(chroma_dir: str | None = None) -> Chroma:
    """Return (and cache) the ChromaDB vectorstore, ingesting if empty."""
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    persist_dir = chroma_dir or settings.chroma_persist_dir
    embeddings = _get_embeddings()

    _vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    # If the collection is empty, auto-ingest.
    count = _vectorstore._collection.count()
    if count == 0:
        logger.info("ChromaDB collection is empty — running initial ingestion.")
        docs_dir = str(Path(__file__).parents[4] / "data" / "documents")
        ingest_documents(docs_dir, persist_dir)
        # Re-open after ingestion.
        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )

    return _vectorstore


# ── Document ingestion ────────────────────────────────────────────────────────

def ingest_documents(
    docs_dir: str,
    chroma_dir: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> int:
    """
    Load all *.md files from *docs_dir*, chunk them, and store in ChromaDB.

    Parameters
    ----------
    docs_dir     : directory containing .md files
    chroma_dir   : ChromaDB persistence directory
    chunk_size   : characters per chunk
    chunk_overlap: character overlap between consecutive chunks

    Returns
    -------
    Total number of chunks ingested.
    """
    docs_path = Path(docs_dir)
    md_files = sorted(docs_path.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {docs_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
        length_function=len,
    )

    all_chunks: list[Document] = []
    for md_file in md_files:
        raw_text = md_file.read_text(encoding="utf-8")
        # Derive a human-friendly display name from the filename.
        display_name = md_file.stem.replace("_", " ").title()
        chunks = splitter.create_documents(
            texts=[raw_text],
            metadatas=[{"source": md_file.name, "display_name": display_name}],
        )
        # Enrich each chunk with its index and an extracted section header (if any).
        for idx, chunk in enumerate(chunks):
            header = _extract_section_header(chunk.page_content)
            chunk.metadata["chunk_index"] = idx
            chunk.metadata["section"] = header
        all_chunks.extend(chunks)
        logger.info("Loaded %s → %d chunks", md_file.name, len(chunks))

    embeddings = _get_embeddings()
    # Clear existing collection before re-ingesting.
    vs = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=chroma_dir,
    )
    vs._collection.delete(where={"source": {"$in": [f.name for f in md_files]}})

    Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=chroma_dir,
    )

    logger.info("Ingested %d total chunks into ChromaDB at %s", len(all_chunks), chroma_dir)
    return len(all_chunks)


def _extract_section_header(text: str) -> str:
    """Return the first markdown heading found in *text*, or empty string."""
    match = re.search(r"^(#{1,3})\s+(.+)", text, re.MULTILINE)
    return match.group(2).strip() if match else ""


# ── Retrieval ─────────────────────────────────────────────────────────────────

def retrieve_documents(
    query: str,
    top_k: int | None = None,
    chroma_dir: str | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve the top-k most semantically similar chunks for *query*.

    Returns
    -------
    list of dicts with keys: content, source, display_name, section, score, metadata
    """
    if top_k is None:
        top_k = settings.retrieval_top_k

    vs = _get_vectorstore(chroma_dir)
    results = vs.similarity_search_with_relevance_scores(query, k=top_k)

    output: list[dict[str, Any]] = []
    for doc, score in results:
        output.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source", "unknown"),
            "display_name": doc.metadata.get("display_name", "Unknown"),
            "section": doc.metadata.get("section", ""),
            "score": round(float(score), 4),
            "metadata": doc.metadata,
        })
    return output


# ── Re-ranking ────────────────────────────────────────────────────────────────

def rerank_results(
    query: str,
    results: list[dict[str, Any]],
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Re-rank *results* using a cross-encoder for higher precision.

    Falls back to the original order if the cross-encoder model is unavailable.
    """
    if top_k is None:
        top_k = settings.rerank_top_k

    try:
        from sentence_transformers import CrossEncoder  # type: ignore[import]

        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
        pairs = [(query, r["content"]) for r in results]
        scores = model.predict(pairs)  # returns numpy array

        for result, score in zip(results, scores):
            result["rerank_score"] = float(score)

        reranked = sorted(results, key=lambda r: r.get("rerank_score", 0.0), reverse=True)
        return reranked[:top_k]

    except ImportError:
        logger.warning("sentence-transformers not available — skipping re-ranking.")
        return results[:top_k]
    except Exception as exc:
        logger.warning("Re-ranking failed (%s) — using original order.", exc)
        return results[:top_k]


# ── Citation formatting ───────────────────────────────────────────────────────

def format_with_citations(results: list[dict[str, Any]]) -> str:
    """
    Format retrieved chunks as a readable block with source citations.

    Example output::

        [From: return_policy.md — General Policy]
        We offer a 30-day return window for all products...

        [From: shipping_guidelines.md — Delivery Timelines]
        Metro cities (Mumbai, Delhi, Bangalore): 2-3 business days...
    """
    if not results:
        return "_No relevant document sections found._"

    parts: list[str] = []
    for r in results:
        source = r.get("source", "unknown")
        section = r.get("section", "")
        label = f"[From: {source}" + (f" — {section}" if section else "") + "]"
        score_note = f" (relevance: {r.get('score', 0):.2f})"
        parts.append(f"{label}{score_note}\n{r['content'].strip()}")

    return "\n\n".join(parts)


# ── LangChain tool ────────────────────────────────────────────────────────────

@tool
def search_documents(query: str) -> str:
    """
    Search company knowledge-base documents for information about policies,
    product reviews, shipping guidelines, business reports, and customer complaints.

    Returns relevant passages with source citations.
    """
    try:
        results = retrieve_documents(query, top_k=settings.retrieval_top_k)
        if not results:
            return "No relevant documents found for your query."

        # Attempt re-ranking for better precision.
        results = rerank_results(query, results, top_k=settings.rerank_top_k)
        return format_with_citations(results)

    except Exception as exc:
        logger.exception("search_documents tool error: %s", exc)
        return f"Document search failed: {exc}"
