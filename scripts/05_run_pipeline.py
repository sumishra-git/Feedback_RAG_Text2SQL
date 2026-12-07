"""
Step 3: Run the full Feedback-Driven RAG pipeline over the selected BIRD
questions and save per-question results (final SQL, execution outcome,
full iteration log) to results/pipeline_runs.jsonl.

Requires scripts/02, 03 and (for few-shot) 03b to have run first, and
OPENAI_API_KEY set in .env.

Usage:
    python scripts/05_run_pipeline.py --limit 20   # smoke test on a subset first
    python scripts/05_run_pipeline.py              # full selected-database run
    python scripts/05_run_pipeline.py --num-few-shot 0 --out pipeline_runs_zeroshot.jsonl   # zero-shot ablation
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.bird_loader import BirdLoader
from src.embedding.query_encoder import QueryEncoder
from src.pipeline.feedback_rag_pipeline import FeedbackRagPipeline
from src.retrieval.faiss_index import FaissSchemaIndex
from src.retrieval.few_shot_retriever import FewShotRetriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Cap number of questions (for smoke tests).")
    parser.add_argument("--num-few-shot", type=int, default=settings.num_few_shot_examples,
                        help="Few-shot examples per question (0 = zero-shot ablation).")
    parser.add_argument("--out", default="pipeline_runs.jsonl", help="Output filename under results/.")
    parser.add_argument("--no-retrieval-feedback", action="store_true",
                        help="Generation-only refinement ablation: retry with error note, retrieval fixed.")
    parser.add_argument("--temperature", type=float, default=settings.temperature,
                        help="LLM sampling temperature (temperature experiment).")
    parser.add_argument("--max-iterations", type=int, default=settings.max_iterations,
                        help="Iteration budget (1 = single-pass RAG).")
    args = parser.parse_args()

    db_names = [d["name"] for d in settings.selected_databases]
    loader = BirdLoader(bird_root=settings.bird_root, selected_db_names=db_names)
    questions = loader.load_questions()
    if args.limit:
        questions = questions[: args.limit]

    indexes: dict[str, FaissSchemaIndex] = {
        db_id: FaissSchemaIndex.load(settings.faiss_index_dir, db_id) for db_id in db_names
    }

    few_shot_retriever = FewShotRetriever.load(settings.faiss_index_dir) if args.num_few_shot > 0 else None
    query_encoder = QueryEncoder()

    out_path = settings.results_dir / args.out
    with open(out_path, "w", encoding="utf-8") as out_file:
        for i, q in enumerate(questions, start=1):
            db_path = loader.database_path(q.db_id)
            few_shot = (
                few_shot_retriever.retrieve(query_encoder.encode_question(q.question), args.num_few_shot)
                if few_shot_retriever
                else []
            )
            pipeline = FeedbackRagPipeline(
                db_path=db_path,
                faiss_index=indexes[q.db_id],
                few_shot_examples=[e.as_prompt_pair() for e in few_shot],
                retrieval_feedback=not args.no_retrieval_feedback,
                max_iterations=args.max_iterations,
                temperature=args.temperature,
            )

            result = pipeline.run(
                question_id=q.question_id, question=q.question, evidence=q.evidence
            )

            record = {
                "question_id": result.question_id,
                "db_id": q.db_id,
                "difficulty": q.difficulty,
                "gold_sql": q.gold_sql,
                "final_sql": result.final_sql,
                "succeeded": result.succeeded,
                "num_iterations": result.num_iterations,
                "temperature": args.temperature,
                "few_shot_examples": [{"db_id": e.db_id, "question": e.question} for e in few_shot],
                "iterations": [
                    {
                        "iteration": it.iteration,
                        "retrieval_query": it.retrieval_query,
                        "retrieved_tables": it.retrieved_tables,
                        "generated_sql": it.generated_sql,
                        "execution_success": it.execution_result.success
                        if it.execution_result
                        else None,
                        "execution_error": it.execution_result.error_message
                        if it.execution_result
                        else None,
                        "error_category": it.feedback_decision.error_category.value
                        if it.feedback_decision
                        else None,
                    }
                    for it in result.iterations
                ],
            }
            out_file.write(json.dumps(record) + "\n")
            out_file.flush()

            print(f"[{i}/{len(questions)}] q{q.question_id} ({q.db_id}) "
                  f"succeeded={result.succeeded} iterations={result.num_iterations}")

    print(f"\nDone. Results written to {out_path}")


if __name__ == "__main__":
    main()
