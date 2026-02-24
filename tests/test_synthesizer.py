"""Tests for the synthesizer agent — src/mada/agents/synthesizer.py"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from src.mada.agents.synthesizer import SynthesizerResult, _collect_sources, run_synthesizer

# ── Unit: _collect_sources ────────────────────────────────────────────────────

class TestCollectSources:
    def test_sql_result_adds_database_source(self):
        sources = _collect_sources("| col |\n|---|\n| val |", None, None)
        assert "[From Database]" in sources

    def test_empty_sql_skips_database_source(self):
        sources = _collect_sources("", None, None)
        assert "[From Database]" not in sources

    def test_doc_sources_added(self):
        sources = _collect_sources(
            None, "some doc text", ["return_policy.md", "shipping_guidelines.md"]
        )
        assert "[From: return_policy.md]" in sources
        assert "[From: shipping_guidelines.md]" in sources

    def test_no_duplicate_sources(self):
        sources = _collect_sources(None, "text", ["a.md", "a.md"])
        assert sources.count("[From: a.md]") == 1

    def test_combined_sources(self):
        sources = _collect_sources("| x |", "doc text", ["policy.md"])
        assert "[From Database]" in sources
        assert "[From: policy.md]" in sources


# ── Integration: run_synthesizer (mocked LLM) ────────────────────────────────

def _make_synth_mock(answer: str) -> MagicMock:
    mock_cls = MagicMock()
    instance = MagicMock()
    resp = MagicMock()
    resp.content = answer
    instance.invoke.return_value = resp
    mock_cls.return_value = instance
    return mock_cls


class TestRunSynthesizer:
    def test_merges_sql_and_doc_results(self):
        answer = (
            "Revenue is ₹50,000 [From Database]."
            " Return policy is 30 days [From: return_policy.md]."
        )
        with patch("src.mada.agents.synthesizer.ChatOpenAI", _make_synth_mock(answer)):
            result = run_synthesizer(
                query="Revenue and return policy?",
                sql_result="| revenue |\n|---|\n| 50000 |",
                doc_result="Return policy: 30-day window.",
                doc_sources=["return_policy.md"],
            )
        assert result.final_answer == answer
        assert "[From Database]" in result.sources_used
        assert "[From: return_policy.md]" in result.sources_used

    def test_sql_only_result(self):
        answer = "Total completed orders: 42 [From Database]."
        with patch("src.mada.agents.synthesizer.ChatOpenAI", _make_synth_mock(answer)):
            result = run_synthesizer(
                query="How many completed orders?",
                sql_result="| cnt |\n|---|\n| 42 |",
                doc_result=None,
            )
        assert result.final_answer == answer
        assert "[From Database]" in result.sources_used

    def test_doc_only_result(self):
        answer = "Electronics must be in original packaging [From: return_policy.md]."
        with patch("src.mada.agents.synthesizer.ChatOpenAI", _make_synth_mock(answer)):
            result = run_synthesizer(
                query="Return policy for electronics?",
                sql_result=None,
                doc_result="Electronics: original packaging required.",
                doc_sources=["return_policy.md"],
            )
        assert result.final_answer == answer
        assert "[From: return_policy.md]" in result.sources_used

    def test_graceful_degradation_on_llm_error(self):
        """When LLM fails, fallback concatenates raw results without crashing."""
        with patch("src.mada.agents.synthesizer.ChatOpenAI") as mock_cls:
            instance = MagicMock()
            instance.invoke.side_effect = RuntimeError("API down")
            mock_cls.return_value = instance
            result = run_synthesizer(
                query="Any question",
                sql_result="| data |\n|---|\n| val |",
                doc_result="Some doc text.",
            )
        assert result.final_answer != ""
        assert result.error != ""

    def test_source_attribution_present(self):
        answer = "Answer with source attribution."
        with patch("src.mada.agents.synthesizer.ChatOpenAI", _make_synth_mock(answer)):
            result = run_synthesizer(
                query="Question",
                sql_result="| x |\n|---|\n| 1 |",
                doc_result="Doc content",
                doc_sources=["quarterly_report_q3.md"],
            )
        assert len(result.sources_used) > 0
        assert any("Database" in s or ".md" in s for s in result.sources_used)

    def test_empty_inputs_handled(self):
        """Both sql_result and doc_result empty → still returns a result."""
        answer = "No data available for this query."
        with patch("src.mada.agents.synthesizer.ChatOpenAI", _make_synth_mock(answer)):
            result = run_synthesizer(
                query="Unknown query",
                sql_result=None,
                doc_result=None,
            )
        assert isinstance(result, SynthesizerResult)
        assert result.final_answer != ""
