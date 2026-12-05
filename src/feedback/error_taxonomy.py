"""
Error Taxonomy (Table 3.2).

Deterministic, rule-based classification of SQL execution outcomes into the
five categories defined in the methodology. This is the core artefact that
distinguishes the proposed framework from LLM-judged or agentic error
handling — classification here is regex/rule-based, not a model call.
"""
from __future__ import annotations

import re
from enum import Enum

from src.execution.execution_engine import ExecutionResult


class ErrorCategory(str, Enum):
    NONE = "none"  # execution succeeded
    MISSING_REFERENCE = "missing_table_or_column_reference"
    INVALID_JOIN = "invalid_join_or_relationship"
    AMBIGUOUS_COLUMN = "ambiguous_column_reference"
    EMPTY_RESULT = "empty_result_set"
    TIMEOUT = "execution_timeout"
    UNKNOWN = "unknown_error"


_MISSING_REF_RE = re.compile(r"no such (table|column)", re.IGNORECASE)
_AMBIGUOUS_RE = re.compile(r"ambiguous column name", re.IGNORECASE)
_JOIN_RE = re.compile(
    r"(foreign key mismatch|incomplete input|no such column.*\.)", re.IGNORECASE
)


def classify(result: ExecutionResult) -> ErrorCategory:
    """
    Maps an ExecutionResult onto a single ErrorCategory following the
    priority order in Table 3.2 (most specific match wins).
    """
    if result.timed_out:
        return ErrorCategory.TIMEOUT

    if result.success:
        if result.rows is not None and len(result.rows) == 0:
            return ErrorCategory.EMPTY_RESULT
        return ErrorCategory.NONE

    message = result.error_message or ""

    if _AMBIGUOUS_RE.search(message):
        return ErrorCategory.AMBIGUOUS_COLUMN
    if _MISSING_REF_RE.search(message):
        return ErrorCategory.MISSING_REFERENCE
    if _JOIN_RE.search(message):
        return ErrorCategory.INVALID_JOIN

    return ErrorCategory.UNKNOWN
