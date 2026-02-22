"""Tests for the document retrieval agent — src/mada/agents/doc_agent.py"""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.mada.agents.doc_agent import DocAgentResult, _unique_sources, run_doc_agent
from src.mada.tools.retriever_tool import format_with_citations


# ── Unit: format_with_citations ───────────────────────────────────────────────

class TestFormatWithCitations:
    def test_empty_results(self):
        out = format_with_citations([])
        assert "No relevant" in out

    def test_single_chunk_with_section(self):
        chunk = {
            "content": "Electronics must be returned in original packaging.",
            "source": "return_policy.md",
            "section": "Electronics Returns",
            "score": 0.92,
        }
        out = format_with_citations([chunk])
        assert "return_policy.md" in out
        assert "Electronics Returns" in out
        assert "original packaging" in out

    def test_score_included(self):
        chunk = {"content": "Test content.", "source": "doc.md", "section": "", "score": 0.75}
        out = format_with_citations([chunk])
        assert "0.75" in out

    def test_multiple_chunks_separated(self):
        chunks = [
            {"content": "Chunk A", "source": "a.md", "section": "", "score": 0.9},
            {"content": "Chunk B", "source": "b.md", "section": "", "score": 0.8},
        ]
        out = format_with_citations(chunks)
        assert "a.md" in out
        assert "b.md" in out
        assert "Chunk A" in out
        assert "Chunk B" in out


# ── Unit: _unique_sources ─────────────────────────────────────────────────────

class TestUniqueSources:
    def test_deduplicates(self):
        chunks = [
            {"source": "a.md"},
            {"source": "b.md"},
            {"source": "a.md"},  # duplicate
        ]
        sources = _unique_sources(chunks)
        assert sources == ["a.md", "b.md"]

    def test_preserves_order(self):
        chunks = [{"source": "c.md"}, {"source": "a.md"}, {"source": "b.md"}]
        assert _unique_sources(chunks) == ["c.md", "a.md", "b.md"]

    def test_handles_missing_source(self):
        chunks = [{"content": "no source key"}]
        sources = _unique_sources(chunks)
        assert sources == ["unknown"]


# ── Integration: run_doc_agent (mocked ChromaDB) ──────────────────────────────

def _make_chunk(content: str, source: str, score: float = 0.85) -> dict:
    return {
        "content": content,
        "source": source,
        "display_name": source.replace(".md", "").replace("_", " ").title(),
        "section": "Test Section",
        "score": score,
        "metadata": {"source": source},
    }


def _mock_retriever(chunks):
    """Return a patch context that makes retrieve_documents return *chunks*."""
    return patch("src.mada.agents.doc_agent.retrieve_documents", return_value=chunks)


def _mock_reranker(chunks):
    """Return a patch context that makes rerank_results return *chunks* unchanged."""
    return patch("src.mada.agents.doc_agent.rerank_results", return_value=chunks)


def _mock_ingested():
    """Suppress the ingestion guard."""
    return patch("src.mada.agents.doc_agent.ensure_ingested", return_value=None)


class TestRunDocAgent:
    def test_retrieves_relevant_chunks(self):
        chunks = [_make_chunk("30-day return window for all products.", "return_policy.md")]
        with _mock_ingested(), _mock_retriever(chunks), _mock_reranker(chunks):
            result = run_doc_agent("What is the return policy?")
        assert result.chunk_count == 1
        assert "return_policy.md" in result.sources

    def test_correct_source_attribution(self):
        chunks = [
            _make_chunk("Metro cities: 2-3 business days.", "shipping_guidelines.md"),
        ]
        with _mock_ingested(), _mock_retriever(chunks), _mock_reranker(chunks):
            result = run_doc_agent("How long does shipping take?")
        assert "shipping_guidelines.md" in result.sources

    def test_no_matching_documents(self):
        with _mock_ingested(), _mock_retriever([]), _mock_reranker([]):
            result = run_doc_agent("This query matches nothing at all XYZ123")
        assert result.chunk_count == 0
        assert "No relevant" in result.doc_result

    def test_citation_format_in_output(self):
        chunks = [_make_chunk("Electronics complaint rate is 25%.", "customer_complaints_summary.md")]
        with _mock_ingested(), _mock_retriever(chunks), _mock_reranker(chunks):
            result = run_doc_agent("What are the top complaints?")
        assert "[From: customer_complaints_summary.md" in result.doc_result

    def test_reranking_applied(self):
        """When rerank=True, rerank_results is called."""
        chunks = [
            _make_chunk("Chunk A", "a.md", score=0.7),
            _make_chunk("Chunk B", "b.md", score=0.9),
        ]
        reranked = [chunks[1], chunks[0]]  # reversed order after rerank

        with _mock_ingested(), _mock_retriever(chunks), \
             patch("src.mada.agents.doc_agent.rerank_results", return_value=reranked) as mock_rerank:
            result = run_doc_agent("Any query", rerank=True)
        mock_rerank.assert_called_once()
        assert result.retrieved_chunks[0]["source"] == "b.md"  # reranked first

    def test_retrieval_error_handled_gracefully(self):
        """When retrieval raises, result has error set and does not crash."""
        with _mock_ingested(), \
             patch("src.mada.agents.doc_agent.retrieve_documents", side_effect=RuntimeError("DB down")):
            result = run_doc_agent("Any query")
        assert result.error != ""
        assert result.chunk_count == 0
