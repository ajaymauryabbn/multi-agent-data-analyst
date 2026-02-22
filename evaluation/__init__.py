"""MADA evaluation package.

Modules
-------
sql_eval        : Text-to-SQL accuracy (execution accuracy, exact match, partial match)
retrieval_eval  : Retrieval quality (Source Hit Rate, MRR, Precision@k, keyword hit)
e2e_eval        : End-to-end pipeline (routing accuracy, agent coverage, source coverage)

Quick start
-----------
    from evaluation.sql_eval import run_sql_evaluation
    from evaluation.retrieval_eval import run_retrieval_evaluation
    from evaluation.e2e_eval import run_e2e_evaluation

    sql_report  = run_sql_evaluation(max_questions=5)
    ret_report  = run_retrieval_evaluation(max_questions=5)
    e2e_report  = run_e2e_evaluation(max_questions=3)

    print(sql_report.summary())
    print(ret_report.summary())
    print(e2e_report.summary())
"""

from evaluation.e2e_eval import E2EEvalReport, run_e2e_evaluation
from evaluation.retrieval_eval import RetrievalEvalReport, run_retrieval_evaluation
from evaluation.sql_eval import SQLEvalReport, run_sql_evaluation

__all__ = [
    "run_sql_evaluation",
    "run_retrieval_evaluation",
    "run_e2e_evaluation",
    "SQLEvalReport",
    "RetrievalEvalReport",
    "E2EEvalReport",
]
