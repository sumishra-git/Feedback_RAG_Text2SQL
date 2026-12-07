"""
Feedback-Driven RAG Pipeline (ties together Figure 3.1 and Figure 3.3).

Query Encoder -> Schema Retriever -> Schema Linker -> SQL Generator
    -> Execution Engine -> Feedback Controller -> (loop, up to max_iterations)

This is the single entry point scripts/03_run_pipeline.py calls once per
BIRD question.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.config import settings
from src.data.schema_extractor import TableSchema
from src.embedding.query_encoder import QueryEncoder
from src.execution.execution_engine import ExecutionEngine, ExecutionResult
from src.feedback.feedback_controller import FeedbackController, FeedbackDecision
from src.generation.prompt_builder import build_sql_prompt
from src.generation.sql_generator import SqlGenerator
from src.linking.schema_linker import SchemaLinker
from src.retrieval.faiss_index import FaissSchemaIndex
from src.retrieval.schema_retriever import SchemaRetriever


@dataclass
class IterationLog:
    iteration: int
    retrieval_query: str
    retrieved_tables: list[str]
    generated_sql: str | None
    execution_result: ExecutionResult | None
    feedback_decision: FeedbackDecision | None


@dataclass
class PipelineResult:
    question_id: int
    final_sql: str | None
    final_execution: ExecutionResult | None
    iterations: list[IterationLog] = field(default_factory=list)

    @property
    def num_iterations(self) -> int:
        return len(self.iterations)

    @property
    def succeeded(self) -> bool:
        return self.final_execution is not None and self.final_execution.success


class FeedbackRagPipeline:
    def __init__(
        self,
        db_path: Path,
        faiss_index: FaissSchemaIndex,
        few_shot_examples: list[tuple[str, str]] | None = None,
        top_k: int | None = None,
        max_iterations: int | None = None,
        k_increment: int | None = None,
        retrieval_feedback: bool = True,
        temperature: float | None = None,
    ):
        self.db_path = db_path
        self.retrieval_feedback = retrieval_feedback
        self.query_encoder = QueryEncoder()
        self.schema_retriever = SchemaRetriever(
            faiss_index, top_k=top_k or settings.top_k
        )
        self.k_increment = k_increment if k_increment is not None else settings.k_increment
        self.schema_linker = SchemaLinker(alpha=settings.alpha, tau=settings.tau)
        self.sql_generator = SqlGenerator(temperature=temperature)
        self.execution_engine = ExecutionEngine()
        self.feedback_controller = FeedbackController(
            max_iterations=max_iterations or settings.max_iterations
        )
        self.few_shot_examples = few_shot_examples or []

    def run(self, question_id: int, question: str, evidence: str = "") -> PipelineResult:
        result = PipelineResult(question_id=question_id, final_sql=None, final_execution=None)

        retrieval_query = question
        prior_error_note: str | None = None
        seen_table_names: set[str] = set()

        for iteration in range(1, self.feedback_controller.max_iterations + 1):
            k = self.schema_retriever.top_k + (
                (iteration - 1) * self.k_increment if self.retrieval_feedback else 0
            )
            query_embedding = self.query_encoder.encode_question(retrieval_query)
            retrieved = self.schema_retriever.retrieve(query_embedding, top_k=k)
            retrieved_tables: list[TableSchema] = [t for t, _score in retrieved]

            previous_coverage = float(len(seen_table_names)) if iteration > 1 else None
            seen_table_names |= {t.table_name for t in retrieved_tables}
            current_coverage = float(len(seen_table_names))

            linked_elements = self.schema_linker.link(question, retrieved_tables)
            context_block = self.schema_linker.build_context_prompt_block(
                linked_elements, retrieved_tables
            )

            messages = build_sql_prompt(
                question=question,
                evidence=evidence,
                schema_context_block=context_block,
                few_shot_examples=self.few_shot_examples,
                prior_attempt_note=prior_error_note,
                schema_expanded=self.retrieval_feedback,
            )

            try:
                generated_sql = self.sql_generator.generate(messages)
            except Exception as exc:  # noqa: BLE001 — treat generation failure like an execution failure
                generated_sql = None
                exec_result = ExecutionResult(success=False, error_message=str(exc))
            else:
                exec_result = self.execution_engine.execute(self.db_path, generated_sql)

            decision = self.feedback_controller.decide(
                question=question,
                execution_result=exec_result,
                current_iteration=iteration,
                previous_recall_at_k=previous_coverage if self.retrieval_feedback else None,
                current_recall_at_k=current_coverage if self.retrieval_feedback else None,
            )

            result.iterations.append(
                IterationLog(
                    iteration=iteration,
                    retrieval_query=retrieval_query,
                    retrieved_tables=[t.table_name for t in retrieved_tables],
                    generated_sql=generated_sql,
                    execution_result=exec_result,
                    feedback_decision=decision,
                )
            )

            result.final_sql = generated_sql
            result.final_execution = exec_result

            if not decision.should_continue:
                break

            if self.retrieval_feedback:
                retrieval_query = decision.reformulated_query or retrieval_query
            prior_error_note = decision.explanation

        return result
