"""End-to-end system evaluation — hybrid query pipeline correctness.

Metrics
-------
- routing_accuracy  : fraction of queries where intent was correctly classified
- agent_coverage    : fraction of queries where all expected agents ran
- answer_non_empty  : fraction of queries with a non-empty final answer
- source_coverage   : fraction of queries where expected doc source appears in sources
- avg_latency_ms    : average end-to-end wall-clock time

Usage
-----
    python -m evaluation.e2e_eval
    # or
    from evaluation.e2e_eval import run_e2e_evaluation
    results = run_e2e_evaluation()
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

EVAL_FILE = Path(__file__).parents[1] / "data" / "eval" / "hybrid_test.json"


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class E2ETestResult:
    id: str
    question: str
    expected_agents: list[str]
    expected_doc_source: str
    expected_sql_tables: list[str]
    intent: str = ""
    routing_correct: bool = False
    agents_ran: list[str] = field(default_factory=list)
    agent_coverage: bool = False
    answer: str = ""
    answer_non_empty: bool = False
    sources: list[str] = field(default_factory=list)
    source_coverage: bool = False
    latency_ms: float = 0.0
    error: str = ""


@dataclass
class E2EEvalReport:
    total: int = 0
    routing_correct: int = 0
    full_agent_coverage: int = 0
    non_empty_answers: int = 0
    source_hits: int = 0
    total_latency_ms: float = 0.0
    results: list[E2ETestResult] = field(default_factory=list)

    @property
    def routing_accuracy(self) -> float:
        return self.routing_correct / self.total if self.total else 0.0

    @property
    def agent_coverage_rate(self) -> float:
        return self.full_agent_coverage / self.total if self.total else 0.0

    @property
    def answer_non_empty_rate(self) -> float:
        return self.non_empty_answers / self.total if self.total else 0.0

    @property
    def source_coverage_rate(self) -> float:
        return self.source_hits / self.total if self.total else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "END-TO-END EVALUATION REPORT",
            "=" * 60,
            f"Total questions     : {self.total}",
            (
                f"Routing accuracy    : {self.routing_accuracy:.1%}"
                f"  ({self.routing_correct}/{self.total})"
            ),
            (
                f"Agent coverage      : {self.agent_coverage_rate:.1%}"
                f"  ({self.full_agent_coverage}/{self.total})"
            ),
            (
                f"Non-empty answers   : {self.answer_non_empty_rate:.1%}"
                f"  ({self.non_empty_answers}/{self.total})"
            ),
            (
                f"Source coverage     : {self.source_coverage_rate:.1%}"
                f"  ({self.source_hits}/{self.total})"
            ),
            f"Avg latency         : {self.avg_latency_ms:.0f} ms",
            "=" * 60,
        ]
        return "\n".join(lines)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _agents_ran(result_state: dict) -> list[str]:
    """Infer which agents actually ran from the graph state."""
    ran: list[str] = []
    if result_state.get("generated_sql"):
        ran.append("sql_agent")
    if result_state.get("retrieved_chunks"):
        ran.append("doc_agent")
    return ran


def _routing_correct(intent: str, expected_agents: list[str]) -> bool:
    """Check routing: hybrid→both, sql_only→sql, doc_only→doc."""
    if "sql_agent" in expected_agents and "doc_agent" in expected_agents:
        return intent == "hybrid"
    if "sql_agent" in expected_agents:
        return intent in ("sql_only", "hybrid")
    if "doc_agent" in expected_agents:
        return intent in ("doc_only", "hybrid")
    return False


# ── Core evaluation ────────────────────────────────────────────────────────────

def run_e2e_evaluation(
    eval_file: str | Path | None = None,
    max_questions: int | None = None,
) -> E2EEvalReport:
    """Run the full MADA pipeline against every hybrid test question.

    Parameters
    ----------
    eval_file     : Path to hybrid_test.json.
    max_questions : Limit to this many questions for quick runs.

    Returns
    -------
    E2EEvalReport with all metrics.
    """
    from src.mada.graph.builder import run_query

    path = Path(eval_file) if eval_file else EVAL_FILE
    questions: list[dict] = json.loads(path.read_text())
    if max_questions:
        questions = questions[:max_questions]

    report = E2EEvalReport(total=len(questions))

    for q in questions:
        qid = q["id"]
        question = q["question"]
        expected_agents: list[str] = q.get("expected_agents", [])
        expected_doc_source: str = q.get("expected_doc_source", "")
        expected_sql_tables: list[str] = q.get("expected_sql_tables", [])

        logger.info("Evaluating %s: %s", qid, question[:60])
        t0 = time.perf_counter()
        try:
            state = run_query(question)
            latency_ms = (time.perf_counter() - t0) * 1000
        except Exception as exc:
            logger.warning("E2E pipeline failed for %s: %s", qid, exc)
            report.results.append(E2ETestResult(
                id=qid, question=question,
                expected_agents=expected_agents,
                expected_doc_source=expected_doc_source,
                expected_sql_tables=expected_sql_tables,
                error=str(exc),
                latency_ms=(time.perf_counter() - t0) * 1000,
            ))
            continue

        intent = state.get("intent", "unknown")
        agents_ran = _agents_ran(state)
        answer = state.get("final_answer", "")
        sources: list[str] = state.get("sources", [])

        routing_ok = _routing_correct(intent, expected_agents)
        coverage_ok = all(a in agents_ran for a in expected_agents)
        answer_ok = bool(answer.strip())
        source_ok = (
            any(expected_doc_source in src for src in sources)
            if expected_doc_source
            else True
        )

        test_result = E2ETestResult(
            id=qid,
            question=question,
            expected_agents=expected_agents,
            expected_doc_source=expected_doc_source,
            expected_sql_tables=expected_sql_tables,
            intent=intent,
            routing_correct=routing_ok,
            agents_ran=agents_ran,
            agent_coverage=coverage_ok,
            answer=answer[:200],
            answer_non_empty=answer_ok,
            sources=sources,
            source_coverage=source_ok,
            latency_ms=latency_ms,
        )
        report.results.append(test_result)

        if routing_ok:
            report.routing_correct += 1
        if coverage_ok:
            report.full_agent_coverage += 1
        if answer_ok:
            report.non_empty_answers += 1
        if source_ok:
            report.source_hits += 1
        report.total_latency_ms += latency_ms

    logger.info("E2E eval complete: %s", report.summary())
    return report


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    max_q = int(sys.argv[1]) if len(sys.argv) > 1 else None
    report = run_e2e_evaluation(max_questions=max_q)
    print(report.summary())

    out = Path("evaluation_results_e2e.json")
    out.write_text(json.dumps(
        [vars(r) for r in report.results], indent=2, default=str
    ))
    print(f"\nDetailed results → {out}")
