from src.execution.execution_engine import ExecutionResult
from src.feedback.feedback_controller import FeedbackController


def test_stops_on_success():
    controller = FeedbackController(max_iterations=3)
    result = ExecutionResult(success=True, rows=[(1,)])
    decision = controller.decide("q", result, current_iteration=1)
    assert decision.should_continue is False
    assert decision.reformulated_query is None


def test_continues_and_reformulates_on_missing_table():
    controller = FeedbackController(max_iterations=3)
    result = ExecutionResult(success=False, error_message="no such table: patients")
    decision = controller.decide("Which patients were admitted?", result, current_iteration=1)
    assert decision.should_continue is True
    assert "patients" in decision.reformulated_query or "missing" in decision.reformulated_query.lower()


def test_stops_at_max_iterations():
    controller = FeedbackController(max_iterations=3)
    result = ExecutionResult(success=False, error_message="no such table: patients")
    decision = controller.decide("q", result, current_iteration=3)
    assert decision.should_continue is False
    assert "maximum" in decision.explanation.lower()


def test_continues_without_recall_signal():
    controller = FeedbackController(max_iterations=3)
    result = ExecutionResult(success=False, error_message="no such column: x")
    decision = controller.decide("q", result, current_iteration=2)
    assert decision.should_continue is True


def test_stops_when_recall_does_not_improve():
    controller = FeedbackController(max_iterations=3)
    result = ExecutionResult(success=False, error_message="no such table: patients")
    decision = controller.decide(
        "q", result, current_iteration=2, previous_recall_at_k=0.8, current_recall_at_k=0.8
    )
    assert decision.should_continue is False
