"""
Retrieval metrics (Section 3.14.A): Recall@K and Precision@K.

    Recall@K    = |R ∩ T_K| / |R|
    Precision@K = |R ∩ T_K| / K
"""
from __future__ import annotations

import sqlglot
from sqlglot import exp


def gold_tables_from_sql(gold_sql: str, schema_table_names: list[str]) -> set[str]:
    """
    Ground-truth relevant tables R for a question: the base tables referenced
    by its gold SQL, mapped (case-insensitively) onto the database's table
    names. CTE names and unknown identifiers are ignored.
    """
    canonical = {name.lower(): name for name in schema_table_names}
    tree = sqlglot.parse_one(gold_sql, read="sqlite")
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    found: set[str] = set()
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name in canonical and name not in cte_names:
            found.add(canonical[name])
    return found


def recall_at_k(relevant: set[str], retrieved_top_k: set[str]) -> float:
    if not relevant:
        return 0.0
    return len(relevant & retrieved_top_k) / len(relevant)


def precision_at_k(relevant: set[str], retrieved_top_k: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    return len(relevant & retrieved_top_k) / k
