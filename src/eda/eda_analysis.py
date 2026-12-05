"""
EDA Analysis (Section 3.3).

Implements the nine EDA steps listed in the methodology, each as an
independent, pure-ish function operating on already-loaded BirdQuestion and
TableSchema objects. No new heavyweight dependencies are introduced: join
counting and SQL-operation detection use lightweight regex matching rather
than a full SQL parser, consistent with the rest of this codebase's
preference for simple, inspectable rules over external parsing libraries.

Each function returns a plain dict so results can be combined, printed, and
serialised to JSON/CSV without extra plumbing.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter
from pathlib import Path

from src.data.bird_loader import BirdQuestion
from src.data.schema_extractor import TableSchema
from src.execution.execution_engine import ExecutionEngine

# ---------------------------------------------------------------------------
# Shared tokenisation helpers
# ---------------------------------------------------------------------------

_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "for", "to", "with", "and", "or",
    "is", "are", "was", "were", "what", "which", "how", "many", "much",
    "list", "show", "give", "find", "that", "this", "please", "do", "does",
    "did", "all", "each", "by", "from", "as", "name", "names", "there",
    "their", "has", "have", "had", "be", "it", "its", "who", "whom", "we",
}

_WORD_RE = re.compile(r"[A-Za-z]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase word tokens, splitting snake_case / camelCase / punctuation."""
    # split camelCase boundaries before lowercasing (e.g. GasStationID -> Gas Station ID)
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", text)
    text = text.replace("_", " ")
    return [w.lower() for w in _WORD_RE.findall(text)]


def _informative_tokens(text: str) -> set[str]:
    return {t for t in _tokenize(text) if t not in _STOPWORDS and len(t) > 1}


def _schema_vocabulary(tables: list[TableSchema]) -> set[str]:
    vocab: set[str] = set()
    for t in tables:
        vocab.update(_tokenize(t.table_name))
        for c in t.columns:
            vocab.update(_tokenize(c.name))
    return vocab - _STOPWORDS


# ---------------------------------------------------------------------------
# 1. SQL validation
# ---------------------------------------------------------------------------

def sql_validation(
    questions: list[BirdQuestion], db_path: Path, engine: ExecutionEngine | None = None
) -> dict:
    """Executes every question's gold SQL and records which ones fail."""
    engine = engine or ExecutionEngine()
    failures = []
    for q in questions:
        if not q.gold_sql:
            failures.append({"question_id": q.question_id, "error": "empty gold_sql"})
            continue
        result = engine.execute(db_path, q.gold_sql)
        if not result.success:
            failures.append({"question_id": q.question_id, "error": result.error_message})

    return {
        "total_questions": len(questions),
        "num_failed": len(failures),
        "pass_rate": (len(questions) - len(failures)) / len(questions) if questions else 0.0,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# 2. Missing / duplicate analysis
# ---------------------------------------------------------------------------

def missing_and_duplicate_analysis(questions: list[BirdQuestion]) -> dict:
    missing_question_text = [q.question_id for q in questions if not q.question.strip()]
    missing_sql = [q.question_id for q in questions if not q.gold_sql.strip()]
    missing_difficulty = [
        q.question_id for q in questions if not q.difficulty or q.difficulty == "unknown"
    ]

    text_counts = Counter(q.question.strip().lower() for q in questions)
    duplicate_questions = {t: c for t, c in text_counts.items() if c > 1}

    return {
        "num_missing_question_text": len(missing_question_text),
        "missing_question_text_ids": missing_question_text,
        "num_missing_gold_sql": len(missing_sql),
        "missing_gold_sql_ids": missing_sql,
        "num_missing_difficulty": len(missing_difficulty),
        "num_duplicate_question_texts": len(duplicate_questions),
        "duplicate_examples": list(duplicate_questions.items())[:10],
    }


# ---------------------------------------------------------------------------
# 3. Text analysis
# ---------------------------------------------------------------------------

def text_quality_analysis(questions: list[BirdQuestion]) -> dict:
    double_space = []
    leading_trailing_ws = []
    non_ascii = []

    for q in questions:
        for field_name, text in (("question", q.question), ("evidence", q.evidence)):
            if not text:
                continue
            if "  " in text:
                double_space.append((q.question_id, field_name))
            if text != text.strip():
                leading_trailing_ws.append((q.question_id, field_name))
            if any(ord(ch) > 127 for ch in text):
                non_ascii.append((q.question_id, field_name))

    return {
        "num_double_space_issues": len(double_space),
        "num_leading_trailing_whitespace_issues": len(leading_trailing_ws),
        "num_non_ascii_issues": len(non_ascii),
        "non_ascii_examples": non_ascii[:10],
    }


# ---------------------------------------------------------------------------
# 4. Schema complexity analysis
# ---------------------------------------------------------------------------

def schema_complexity_analysis(tables: list[TableSchema]) -> dict:
    num_tables = len(tables)
    num_columns = sum(len(t.columns) for t in tables)
    num_foreign_keys = sum(len(t.foreign_keys) for t in tables)
    cols_per_table = [len(t.columns) for t in tables]

    return {
        "num_tables": num_tables,
        "num_columns": num_columns,
        "num_foreign_keys": num_foreign_keys,
        "avg_columns_per_table": statistics.mean(cols_per_table) if cols_per_table else 0,
        "max_columns_per_table": max(cols_per_table) if cols_per_table else 0,
        "min_columns_per_table": min(cols_per_table) if cols_per_table else 0,
        "columns_per_table": {t.table_name: len(t.columns) for t in tables},
    }


# ---------------------------------------------------------------------------
# 5. Question-to-schema analysis
# ---------------------------------------------------------------------------

def question_to_schema_overlap_analysis(
    questions: list[BirdQuestion], tables: list[TableSchema], low_overlap_threshold: float = 0.3
) -> dict:
    """
    For each question, computes the fraction of its informative word tokens
    that appear verbatim (after tokenisation) in the schema's table/column
    vocabulary. A low fraction indicates the question uses business
    terminology not present in the schema, i.e. the case that motivates
    semantic (not just lexical) schema linking in Section 3.9.
    """
    vocab = _schema_vocabulary(tables)
    ratios = []
    low_overlap_examples = []

    for q in questions:
        q_tokens = _informative_tokens(q.question)
        if not q_tokens:
            continue
        overlap = len(q_tokens & vocab) / len(q_tokens)
        ratios.append(overlap)
        if overlap < low_overlap_threshold:
            low_overlap_examples.append(
                {"question_id": q.question_id, "question": q.question, "overlap_ratio": round(overlap, 2)}
            )

    return {
        "avg_overlap_ratio": statistics.mean(ratios) if ratios else 0.0,
        "median_overlap_ratio": statistics.median(ratios) if ratios else 0.0,
        "num_low_overlap_questions": len(low_overlap_examples),
        "pct_low_overlap_questions": len(low_overlap_examples) / len(ratios) if ratios else 0.0,
        "low_overlap_threshold": low_overlap_threshold,
        "low_overlap_examples": low_overlap_examples[:10],
    }


# ---------------------------------------------------------------------------
# 6. Join complexity analysis
# ---------------------------------------------------------------------------

_JOIN_RE = re.compile(r"\bjoin\b", re.IGNORECASE)


def _count_joins(sql: str) -> int:
    return len(_JOIN_RE.findall(sql))


def join_complexity_analysis(questions: list[BirdQuestion]) -> dict:
    """
    Categorises each question's gold SQL by number of JOIN keywords:
    0 joins = low, 1 join = medium, 2+ joins = high.
    """
    buckets = {"low": 0, "medium": 0, "high": 0}
    join_counts = []

    for q in questions:
        n = _count_joins(q.gold_sql)
        join_counts.append(n)
        if n == 0:
            buckets["low"] += 1
        elif n == 1:
            buckets["medium"] += 1
        else:
            buckets["high"] += 1

    total = len(questions) or 1
    return {
        "bucket_counts": buckets,
        "bucket_percentages": {k: v / total for k, v in buckets.items()},
        "avg_joins_per_query": statistics.mean(join_counts) if join_counts else 0.0,
        "max_joins_in_a_query": max(join_counts) if join_counts else 0,
    }


# ---------------------------------------------------------------------------
# 7. SQL operation analysis
# ---------------------------------------------------------------------------

_AGG_RE = re.compile(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", re.IGNORECASE)
_GROUP_BY_RE = re.compile(r"\bGROUP\s+BY\b", re.IGNORECASE)
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_SELECT_RE = re.compile(r"\bSELECT\b", re.IGNORECASE)


def sql_operation_analysis(questions: list[BirdQuestion]) -> dict:
    counts = {
        "aggregation": 0,
        "group_by": 0,
        "order_by": 0,
        "nested_query": 0,   # more than one SELECT keyword -> a subquery is present
        "multi_table_join": 0,  # >=1 JOIN keyword
    }
    total = len(questions) or 1

    for q in questions:
        sql = q.gold_sql or ""
        if _AGG_RE.search(sql):
            counts["aggregation"] += 1
        if _GROUP_BY_RE.search(sql):
            counts["group_by"] += 1
        if _ORDER_BY_RE.search(sql):
            counts["order_by"] += 1
        if len(_SELECT_RE.findall(sql)) > 1:
            counts["nested_query"] += 1
        if _count_joins(sql) >= 1:
            counts["multi_table_join"] += 1

    return {
        "counts": counts,
        "percentages": {k: v / total for k, v in counts.items()},
    }


# ---------------------------------------------------------------------------
# 8. Relationship analysis
# ---------------------------------------------------------------------------

def relationship_analysis(tables: list[TableSchema]) -> dict:
    table_names = {t.table_name for t in tables}
    relationships = []
    referenced_count: Counter[str] = Counter()

    for t in tables:
        for fk in t.foreign_keys:
            relationships.append(
                {
                    "from_table": t.table_name,
                    "from_column": fk.from_column,
                    "to_table": fk.to_table,
                    "to_column": fk.to_column,
                    "to_table_exists_in_selection": fk.to_table in table_names,
                }
            )
            referenced_count[fk.to_table] += 1

    most_referenced = referenced_count.most_common(3)
    isolated_tables = [
        t.table_name for t in tables
        if not t.foreign_keys and referenced_count.get(t.table_name, 0) == 0
    ]

    return {
        "num_relationships": len(relationships),
        "relationships": relationships,
        "most_referenced_tables": most_referenced,
        "isolated_tables": isolated_tables,
    }


# ---------------------------------------------------------------------------
# 9. Difficulty distribution
# ---------------------------------------------------------------------------

def difficulty_distribution_analysis(questions: list[BirdQuestion]) -> dict:
    counts = Counter(q.difficulty for q in questions)
    total = len(questions) or 1
    return {
        "counts": dict(counts),
        "percentages": {k: v / total for k, v in counts.items()},
    }


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_eda_for_database(
    db_id: str,
    questions: list[BirdQuestion],
    tables: list[TableSchema],
    db_path: Path,
    engine: ExecutionEngine | None = None,
) -> dict:
    return {
        "db_id": db_id,
        "sql_validation": sql_validation(questions, db_path, engine),
        "missing_and_duplicates": missing_and_duplicate_analysis(questions),
        "text_quality": text_quality_analysis(questions),
        "schema_complexity": schema_complexity_analysis(tables),
        "question_to_schema_overlap": question_to_schema_overlap_analysis(questions, tables),
        "join_complexity": join_complexity_analysis(questions),
        "sql_operations": sql_operation_analysis(questions),
        "relationships": relationship_analysis(tables),
        "difficulty_distribution": difficulty_distribution_analysis(questions),
    }
