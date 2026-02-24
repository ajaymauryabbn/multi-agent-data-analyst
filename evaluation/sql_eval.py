"""SQL Agent evaluation — measures text-to-SQL accuracy.

Metrics
-------
- execution_accuracy  : fraction of queries where SQL executes without error
- exact_match_rate    : fraction where generated SQL is a normalised exact match
- partial_match_rate  : fraction where generated SQL contains all expected tables/keywords
- avg_attempts        : average number of generation attempts per query
- difficulty_breakdown: per-difficulty-level accuracy

Usage
-----
    python -m evaluation.sql_eval
    # or
    from evaluation.sql_eval import run_sql_evaluation
    results = run_sql_evaluation()
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

EVAL_FILE = Path(__file__).parents[1] / "data" / "eval" / "sql_test_questions.json"


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class SQLTestResult:
    id: str
    question: str
    difficulty: str
    expected_sql: str
    generated_sql: str = ""
    executed: bool = False
    exact_match: bool = False
    partial_match: bool = False
    row_count: int = 0
    attempts: int = 0
    error: str = ""
    latency_ms: float = 0.0


@dataclass
class SQLEvalReport:
    total: int = 0
    executed: int = 0
    exact_matches: int = 0
    partial_matches: int = 0
    total_attempts: int = 0
    total_latency_ms: float = 0.0
    results: list[SQLTestResult] = field(default_factory=list)
    difficulty_stats: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def execution_accuracy(self) -> float:
        return self.executed / self.total if self.total else 0.0

    @property
    def exact_match_rate(self) -> float:
        return self.exact_matches / self.total if self.total else 0.0

    @property
    def partial_match_rate(self) -> float:
        return self.partial_matches / self.total if self.total else 0.0

    @property
    def avg_attempts(self) -> float:
        return self.total_attempts / self.total if self.total else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.total if self.total else 0.0

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "SQL AGENT EVALUATION REPORT",
            "=" * 60,
            f"Total questions  : {self.total}",
            f"Execution accuracy: {self.execution_accuracy:.1%}  ({self.executed}/{self.total})",
            f"Exact match rate : {self.exact_match_rate:.1%}  ({self.exact_matches}/{self.total})",
            (
                f"Partial match    : {self.partial_match_rate:.1%}"
                f"  ({self.partial_matches}/{self.total})"
            ),
            f"Avg attempts     : {self.avg_attempts:.2f}",
            f"Avg latency      : {self.avg_latency_ms:.0f} ms",
            "",
            "By difficulty:",
        ]
        for diff, stats in sorted(self.difficulty_stats.items()):
            n = stats["total"]
            ok = stats["executed"]
            lines.append(f"  {diff:8s}: {ok}/{n} = {ok/n:.0%}")
        lines.append("=" * 60)
        return "\n".join(lines)


# ── Normalisation helpers ─────────────────────────────────────────────────────

def _normalise_sql(sql: str) -> str:
    """Strip whitespace, lower-case, collapse spaces."""
    sql = re.sub(r"\s+", " ", sql.strip().lower())
    sql = re.sub(r"[\'\"]", "", sql)
    return sql


def _extract_tables(sql: str) -> set[str]:
    """Extract table names referenced in a SQL string (heuristic)."""
    # Matches FROM x, JOIN x
    return {m.lower() for m in re.findall(r"\b(?:from|join)\s+(\w+)", sql, re.IGNORECASE)}


def _partial_match(generated: str, expected: str) -> bool:
    """True if generated SQL references all tables that expected SQL references."""
    expected_tables = _extract_tables(expected)
    generated_tables = _extract_tables(generated)
    return expected_tables.issubset(generated_tables) if expected_tables else False


# ── Core evaluation ───────────────────────────────────────────────────────────

def run_sql_evaluation(
    eval_file: str | Path | None = None,
    max_questions: int | None = None,
) -> SQLEvalReport:
    """Run the SQL agent against every question in the eval file.

    Parameters
    ----------
    eval_file     : Path to sql_test_questions.json (defaults to data/eval/).
    max_questions : Limit evaluation to this many questions (for quick runs).

    Returns
    -------
    SQLEvalReport with all metrics.
    """
    from src.mada.agents.sql_agent import run_sql_agent

    path = Path(eval_file) if eval_file else EVAL_FILE
    questions: list[dict] = json.loads(path.read_text())
    if max_questions:
        questions = questions[:max_questions]

    report = SQLEvalReport(total=len(questions))

    for q in questions:
        qid = q["id"]
        question = q["question"]
        difficulty = q.get("difficulty", "unknown")
        expected_sql = q.get("expected_sql", "")

        logger.info("Evaluating %s: %s", qid, question[:60])
        t0 = time.perf_counter()
        agent_result = run_sql_agent(question)
        latency_ms = (time.perf_counter() - t0) * 1000

        test_result = SQLTestResult(
            id=qid,
            question=question,
            difficulty=difficulty,
            expected_sql=expected_sql,
            generated_sql=agent_result.generated_sql,
            executed=agent_result.success,
            exact_match=_normalise_sql(agent_result.generated_sql) == _normalise_sql(expected_sql),
            partial_match=_partial_match(agent_result.generated_sql, expected_sql),
            row_count=agent_result.row_count,
            attempts=agent_result.attempts,
            error=agent_result.error,
            latency_ms=latency_ms,
        )
        report.results.append(test_result)

        # Accumulate totals
        if test_result.executed:
            report.executed += 1
        if test_result.exact_match:
            report.exact_matches += 1
        if test_result.partial_match:
            report.partial_matches += 1
        report.total_attempts += test_result.attempts
        report.total_latency_ms += latency_ms

        # Per-difficulty stats
        if difficulty not in report.difficulty_stats:
            report.difficulty_stats[difficulty] = {"total": 0, "executed": 0}
        report.difficulty_stats[difficulty]["total"] += 1
        if test_result.executed:
            report.difficulty_stats[difficulty]["executed"] += 1

    logger.info("SQL eval complete: %s", report.summary())
    return report


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)
    max_q = int(sys.argv[1]) if len(sys.argv) > 1 else None
    report = run_sql_evaluation(max_questions=max_q)
    print(report.summary())

    # Write JSON results
    out = Path("evaluation_results_sql.json")
    out.write_text(json.dumps(
        [vars(r) for r in report.results], indent=2, default=str
    ))
    print(f"\nDetailed results → {out}")
