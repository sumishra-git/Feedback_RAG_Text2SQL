"""
SQL generation metrics (Section 3.14.B): Execution Accuracy (EX) and
Valid Efficiency Score (VES).

    EX  = (1/N) * sum_n  1[V_n^GT == V_n^P]
    VES = (1/N) * sum_n  1[V_n^GT == V_n^P] * R(Y_n^GT, Y_n^P)
    R(Y_n^GT, Y_n^P) = sqrt( E(Y_n^GT) / E(Y_n^P) )

Where V is the execution result set and E(.) is wall-clock execution time.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

from src.execution.execution_engine import ExecutionEngine


@dataclass
class QuestionOutcome:
    gold_result: list[tuple] | None
    predicted_result: list[tuple] | None
    gold_exec_time_seconds: float
    predicted_exec_time_seconds: float


def _results_match(gold: list[tuple] | None, predicted: list[tuple] | None) -> bool:
    if gold is None or predicted is None:
        return False
    # BIRD's convention: compare result sets as unordered multisets of rows.
    return sorted(map(str, gold)) == sorted(map(str, predicted))


def execution_accuracy(outcomes: list[QuestionOutcome]) -> float:
    if not outcomes:
        return 0.0
    matches = sum(1 for o in outcomes if _results_match(o.gold_result, o.predicted_result))
    return matches / len(outcomes)


def valid_efficiency_score(outcomes: list[QuestionOutcome]) -> float:
    if not outcomes:
        return 0.0
    total = 0.0
    for o in outcomes:
        indicator = 1.0 if _results_match(o.gold_result, o.predicted_result) else 0.0
        if indicator == 0.0 or o.predicted_exec_time_seconds <= 0:
            continue
        ratio = math.sqrt(
            o.gold_exec_time_seconds / o.predicted_exec_time_seconds
        )
        total += indicator * ratio
    return total / len(outcomes)


def timed_execute(engine: ExecutionEngine, db_path: Path, sql: str) -> tuple[list[tuple] | None, float]:
    """Helper: execute a query and return (rows_or_None, wall_clock_seconds)."""
    start = time.perf_counter()
    result = engine.execute(db_path, sql)
    elapsed = time.perf_counter() - start
    return (result.rows if result.success else None), elapsed
