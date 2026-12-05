"""
Iteration-efficiency metrics (Section 3.14.C): Convergence Rate and
Query Reformulation Effectiveness (QRE).

    Convergence Rate = |Q_fail,0 ∩ Q_success| / |Q_fail,0|
    QRE = (1/M) * sum_i (Recall@K_i - Recall@K_{i-1})
"""
from __future__ import annotations


def convergence_rate(
    question_ids_failed_first_attempt: set[int],
    question_ids_eventually_succeeded: set[int],
) -> float:
    if not question_ids_failed_first_attempt:
        return 0.0
    recovered = question_ids_failed_first_attempt & question_ids_eventually_succeeded
    return len(recovered) / len(question_ids_failed_first_attempt)


def query_reformulation_effectiveness(recall_at_k_per_iteration: list[float]) -> float:
    """
    recall_at_k_per_iteration is the sequence of Recall@K values across a
    single question's iterations, in order (iteration 0 = initial retrieval).
    Requires at least two iterations to produce a delta.
    """
    if len(recall_at_k_per_iteration) < 2:
        return 0.0
    deltas = [
        recall_at_k_per_iteration[i] - recall_at_k_per_iteration[i - 1]
        for i in range(1, len(recall_at_k_per_iteration))
    ]
    return sum(deltas) / len(deltas)
