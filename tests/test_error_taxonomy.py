from src.execution.execution_engine import ExecutionResult
from src.feedback.error_taxonomy import ErrorCategory, classify


def test_successful_nonempty_result_is_none_category():
    result = ExecutionResult(success=True, rows=[(1,), (2,)])
    assert classify(result) == ErrorCategory.NONE


def test_successful_empty_result_is_empty_result_set():
    result = ExecutionResult(success=True, rows=[])
    assert classify(result) == ErrorCategory.EMPTY_RESULT


def test_timeout_takes_priority():
    result = ExecutionResult(success=False, timed_out=True, error_message="no such table: foo")
    assert classify(result) == ErrorCategory.TIMEOUT


def test_missing_table_reference():
    result = ExecutionResult(success=False, error_message="sqlite3.OperationalError: no such table: patients")
    assert classify(result) == ErrorCategory.MISSING_REFERENCE


def test_missing_column_reference():
    result = ExecutionResult(success=False, error_message="no such column: patient.dob")
    assert classify(result) == ErrorCategory.MISSING_REFERENCE


def test_ambiguous_column():
    result = ExecutionResult(success=False, error_message="ambiguous column name: id")
    assert classify(result) == ErrorCategory.AMBIGUOUS_COLUMN


def test_unknown_error_falls_back():
    result = ExecutionResult(success=False, error_message="database is locked")
    assert classify(result) == ErrorCategory.UNKNOWN
