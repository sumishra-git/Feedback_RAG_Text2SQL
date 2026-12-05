"""
Feedback Controller (Section 3.12).

Maps each detected error category (Table 3.2) to a retrieval-reformulation
instruction, and tracks iteration count against the max_iterations stopping
criterion (Section 3.13 / 6.1). This is the deterministic, rule-based
component that is the central contribution of the proposed framework.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.feedback.error_taxonomy import ErrorCategory, classify
from src.execution.execution_engine import ExecutionResult


@dataclass
class FeedbackDecision:
    should_continue: bool
    error_category: ErrorCategory
    reformulated_query: str | None  # text to re-embed via the Query Encoder
    explanation: str  # human-readable note, also passed to the SQL Generator as context


# Table 3.2: error category -> retrieval action template
_RETRIEVAL_ACTION_TEMPLATES: dict[ErrorCategory, str] = {
    ErrorCategory.MISSING_REFERENCE: (
        "{question} Additional tables or columns matching a missing schema "
        "reference are required (previous SQL error: {error_message})."
    ),
    ErrorCategory.INVALID_JOIN: (
        "{question} Focus retrieval on table relationships and valid join "
        "paths between the tables already identified."
    ),
    ErrorCategory.AMBIGUOUS_COLUMN: (
        "{question} Retrieve fully-qualified column and table context to "
        "disambiguate a column name that exists in more than one table."
    ),
    ErrorCategory.EMPTY_RESULT: (
        "{question} Review filter conditions and table selection; retrieve "
        "alternative candidate tables that might better match the question's intent."
    ),
    ErrorCategory.TIMEOUT: (
        "{question} Retrieve a narrower, more targeted schema subset to "
        "simplify the query and reduce execution time."
    ),
}


class FeedbackController:
    def __init__(self, max_iterations: int = 3):
        self.max_iterations = max_iterations

    def decide(
        self,
        question: str,
        execution_result: ExecutionResult,
        current_iteration: int,
        previous_recall_at_k: float | None = None,
        current_recall_at_k: float | None = None,
    ) -> FeedbackDecision:
        """
        current_iteration is 1-indexed (the first attempt is iteration 1).
        The two recall arguments are optional — when supplied, they let the
        controller stop early if a reformulated query retrieved no new
        relevant schema information (the second stopping condition in 3.13).
        """
        category = classify(execution_result)

        if category == ErrorCategory.NONE:
            return FeedbackDecision(
                should_continue=False,
                error_category=category,
                reformulated_query=None,
                explanation="Execution succeeded.",
            )

        if current_iteration >= self.max_iterations:
            return FeedbackDecision(
                should_continue=False,
                error_category=category,
                reformulated_query=None,
                explanation=(
                    f"Maximum of {self.max_iterations} iterations reached; "
                    f"retaining best available SQL query."
                ),
            )

        if (
            previous_recall_at_k is not None
            and current_recall_at_k is not None
            and current_recall_at_k <= previous_recall_at_k
        ):
            return FeedbackDecision(
                should_continue=False,
                error_category=category,
                reformulated_query=None,
                explanation="No new relevant schema information retrieved; stopping refinement.",
            )

        template = _RETRIEVAL_ACTION_TEMPLATES.get(
            category, "{question} Retrieve additional relevant schema context."
        )
        reformulated_query = template.format(
            question=question, error_message=execution_result.error_message or ""
        )

        return FeedbackDecision(
            should_continue=True,
            error_category=category,
            reformulated_query=reformulated_query,
            explanation=execution_result.error_message or category.value,
        )
