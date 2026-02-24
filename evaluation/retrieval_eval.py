"""Document retrieval evaluation — Precision@k, Recall@k, MRR, Source Hit Rate.

Metrics
-------
- source_hit_rate  : fraction of queries where expected source is in top-k results
- precision_at_k   : fraction of top-k results that are from expected source
- mrr              : Mean Reciprocal Rank of the first hit from expected source
- keyword_hit_rate : fraction of queries where expected keywords appear in retrieved text
- avg_chunk_score  : average similarity score of top-1 result

Usage
-----
    python -m evaluation.retrieval_eval
    # or
    from evaluation.retrieval_eval import run_retrieval_evaluation
    results = run_retrieval_evaluation()
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

EVAL_FILE = Path(__file__).parents[1] / "data" / "eval" / "retrieval_test.json"


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class RetrievalTestResult:
    id: str
    question: str
    expected_source: str
    expected_keywords: list[str]
    retrieved_sources: list[str] = field(default_factory=list)
    source_hit: bool = False
    hit_rank: int = -1          # 1-indexed rank of first expected source hit
    precision_at_k: float = 0.0
    keywords_found: list[str] = field(default_factory=list)
    keyword_hit_rate: float = 0.0
    top_score: float = 0.0
    chunk_count: int = 0
    latency_ms: float = 0.0
    error: str = ""


@dataclass
class RetrievalEvalReport:
    total: int = 0
    source_hits: int = 0
    total_reciprocal_rank: float = 0.0
    total_precision: float = 0.0
    total_keyword_hit_rate: float = 0.0
    total_latency_ms: float = 0.0
    results: list[RetrievalTestResult] = field(default_factory=list)

    @property
    def source_hit_rate(self) -> float:
        return self.source_hits / self.total if self.total else 0.0

    @property
    def mrr(self) -> float:
        return self.total_reciprocal_rank / self.total if self.total else 0.0

    @property
    def avg_precision_at_k(self) -> float:
        return self.total_precision / self.total if self.total else 0.0

    @property
    def avg_keyword_hit_rate(self) -> float:
        return self.total_keyword_hit_rate / self.total if self.total else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "RETRIEVAL AGENT EVALUATION REPORT",
            "=" * 60,
            f"Total questions   : {self.total}",
            f"Source Hit Rate   : {self.source_hit_rate:.1%}  ({self.source_hits}/{self.total})",
            f"MRR               : {self.mrr:.3f}",
            f"Avg Precision@k   : {self.avg_precision_at_k:.3f}",
            f"Keyword Hit Rate  : {self.avg_keyword_hit_rate:.1%}",
            f"Avg latency       : {self.avg_latency_ms:.0f} ms",
            "=" * 60,
        ]
        return "\n".join(lines)


# ── Core evaluation ───────────────────────────────────────────────────────────

def run_retrieval_evaluation(
    eval_file: str | Path | None = None,
    max_questions: int | None = None,
    top_k: int = 5,
) -> RetrievalEvalReport:
    """Evaluate the document agent against every question in the retrieval eval file.

    Parameters
    ----------
    eval_file     : Path to retrieval_test.json.
    max_questions : Limit to this many questions for quick runs.
    top_k         : Number of chunks to retrieve per query.

    Returns
    -------
    RetrievalEvalReport with all metrics.
    """
    from src.mada.agents.doc_agent import run_doc_agent

    path = Path(eval_file) if eval_file else EVAL_FILE
    questions: list[dict] = json.loads(path.read_text())
    if max_questions:
        questions = questions[:max_questions]

    report = RetrievalEvalReport(total=len(questions))

    for q in questions:
        qid = q["id"]
        question = q["question"]
        expected_source = q.get("expected_source", "")
        expected_keywords: list[str] = q.get("expected_keywords", [])

        logger.info("Evaluating %s: %s", qid, question[:60])
        t0 = time.perf_counter()
        try:
            agent_result = run_doc_agent(question, top_k=top_k, rerank=True)
        except Exception as exc:
            logger.warning("Doc agent failed for %s: %s", qid, exc)
            report.results.append(RetrievalTestResult(
                id=qid, question=question,
                expected_source=expected_source,
                expected_keywords=expected_keywords,
                error=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000,
            ))
            continue
        latency_ms = (time.perf_counter() - t0) * 1000

        retrieved_sources = [c.get("source", "") for c in agent_result.retrieved_chunks]
        full_text = " ".join(c.get("content", "") for c in agent_result.retrieved_chunks)

        # Source hit + MRR
        hit_rank = -1
        for rank, src in enumerate(retrieved_sources, start=1):
            if src == expected_source:
                hit_rank = rank
                break
        source_hit = hit_rank > 0
        reciprocal_rank = 1.0 / hit_rank if source_hit else 0.0

        # Precision@k: fraction of top-k from expected source
        precision = (
            sum(1 for s in retrieved_sources if s == expected_source) / len(retrieved_sources)
            if retrieved_sources else 0.0
        )

        # Keyword hit rate
        found_kw = [kw for kw in expected_keywords if kw.lower() in full_text.lower()]
        kw_hit_rate = len(found_kw) / len(expected_keywords) if expected_keywords else 1.0

        top_score = (
            agent_result.retrieved_chunks[0].get("score", 0.0)
            if agent_result.retrieved_chunks
            else 0.0
        )

        test_result = RetrievalTestResult(
            id=qid,
            question=question,
            expected_source=expected_source,
            expected_keywords=expected_keywords,
            retrieved_sources=retrieved_sources,
            source_hit=source_hit,
            hit_rank=hit_rank,
            precision_at_k=precision,
            keywords_found=found_kw,
            keyword_hit_rate=kw_hit_rate,
            top_score=top_score,
            chunk_count=agent_result.chunk_count,
            latency_ms=latency_ms,
        )
        report.results.append(test_result)

        if source_hit:
            report.source_hits += 1
        report.total_reciprocal_rank += reciprocal_rank
        report.total_precision += precision
        report.total_keyword_hit_rate += kw_hit_rate
        report.total_latency_ms += latency_ms

    logger.info("Retrieval eval complete: %s", report.summary())
    return report


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    max_q = int(sys.argv[1]) if len(sys.argv) > 1 else None
    report = run_retrieval_evaluation(max_questions=max_q)
    print(report.summary())

    out = Path("evaluation_results_retrieval.json")
    out.write_text(json.dumps(
        [vars(r) for r in report.results], indent=2, default=str
    ))
    print(f"\nDetailed results → {out}")
