"""
Prompt Builder (feeds Section 3.10 "SQL Query Generator").

Assembles the final prompt: question, linked schema context, and a small
number of few-shot question-SQL example pairs drawn from BIRD's official
training set (kept separate here so data leakage stays impossible by
construction — this module never sees the evaluation questions' gold SQL).
"""
from __future__ import annotations

SYSTEM_PROMPT = (
    "You are an expert SQLite query writer for enterprise databases. "
    "Given a natural-language question, business evidence, and a linked "
    "schema context, write a single syntactically correct SQLite query "
    "that answers the question. Use only the tables and columns provided "
    "in the schema context, and write identifiers exactly as shown there, "
    "keeping backtick quotes (e.g. `order`, `First Date`). "
    "Respond with the SQL query only, no explanation, "
    "no markdown code fences."
)


def build_sql_prompt(
    question: str,
    evidence: str,
    schema_context_block: str,
    few_shot_examples: list[tuple[str, str]],
    prior_attempt_note: str | None = None,
    schema_expanded: bool = True,
) -> list[dict[str, str]]:
    """
    Returns a list of chat messages ready to send to the SQL Generator.

    `few_shot_examples` is a list of (question, gold_sql) pairs.
    `prior_attempt_note`, when set, is the Feedback Controller's summary of
    why the previous iteration's SQL failed — appended so the LLM can avoid
    repeating the same mistake once the retrieved schema has been expanded.
    """
    few_shot_block = "\n\n".join(
        f"Example question: {q}\nExample SQL: {sql}" for q, sql in few_shot_examples
    )

    user_content_parts = [
        f"Schema context:\n{schema_context_block}",
        f"Few-shot examples:\n{few_shot_block}" if few_shot_examples else "",
        f"Business evidence: {evidence}" if evidence else "",
        f"Question: {question}",
    ]

    if prior_attempt_note:
        follow_up = (
            "The schema context above has been expanded to address this — "
            "use the additional information to correct the query."
            if schema_expanded
            else "Correct the query using the schema context above."
        )
        user_content_parts.append(
            f"Note: a previous attempt failed for this reason: {prior_attempt_note}. {follow_up}"
        )

    user_content = "\n\n".join(p for p in user_content_parts if p)

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
