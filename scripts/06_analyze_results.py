"""
Step 6: Full experimental analysis for Chapters 4-5.

Re-executes every iteration's SQL against the gold SQL and computes, per
configuration: EX / VES (overall, by difficulty, by database), Recall@K /
Precision@K against gold tables parsed from the gold SQL, Convergence Rate,
QRE, error-category distributions, iteration statistics, and exact McNemar
tests between configurations. Also runs an offline Recall@K-vs-K sweep of the
schema retriever (no LLM calls).

Configurations:
    proposed      final SQL of results/pipeline_runs.jsonl (few-shot + retrieval feedback)
    single_pass   iteration-1 SQL of the same run (= traditional single-pass RAG)
    zeroshot      final SQL of results/pipeline_runs_zeroshot.jsonl
    zeroshot_sp   iteration-1 SQL of the zero-shot run
    genonly       final SQL of results/pipeline_runs_genonly.jsonl
                  (execution feedback to the LLM, retrieval fixed)

Usage:
    python scripts/06_analyze_results.py
Outputs: results/analysis/{summary.json, tables.md, case_studies.json, figures/*.png}
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import settings
from src.data.bird_loader import BirdLoader
from src.embedding.query_encoder import QueryEncoder
from src.evaluation.iteration_metrics import convergence_rate, query_reformulation_effectiveness
from src.evaluation.retrieval_metrics import gold_tables_from_sql, precision_at_k, recall_at_k
from src.execution.execution_engine import ExecutionEngine, ExecutionResult
from src.feedback.error_taxonomy import ErrorCategory, classify
from src.retrieval.faiss_index import FaissSchemaIndex

DIFFICULTIES = ["simple", "moderate", "challenging"]
RUN_FILES = {
    "proposed": "pipeline_runs.jsonl",
    "zeroshot": "pipeline_runs_zeroshot.jsonl",
    "genonly": "pipeline_runs_genonly.jsonl",
}
CONFIGS = {
    # name: (run key, which iteration: "final" or "first", label)
    "single_pass": ("proposed", "first", "Single-pass RAG (few-shot, no feedback)"),
    "proposed": ("proposed", "final", "Proposed: retrieval feedback (few-shot)"),
    "genonly": ("genonly", "final", "Generation-only refinement (few-shot)"),
    "zeroshot_sp": ("zeroshot", "first", "Single-pass RAG (zero-shot)"),
    "zeroshot": ("zeroshot", "final", "Proposed: retrieval feedback (zero-shot)"),
}
TIMING_REPEATS = 3

OUT_DIR = settings.results_dir / "analysis"
FIG_DIR = OUT_DIR / "figures"


def results_match(gold: list[tuple] | None, pred: list[tuple] | None) -> bool:
    if gold is None or pred is None:
        return False
    return sorted(map(str, gold)) == sorted(map(str, pred))


class Executor:
    """Caches execution results and median timings per (db, sql)."""

    def __init__(self):
        self.engine = ExecutionEngine()
        self._results: dict[tuple[str, str], ExecutionResult] = {}
        self._timings: dict[tuple[str, str], float] = {}

    def run(self, db_path: Path, sql: str | None) -> ExecutionResult:
        if not sql:
            return ExecutionResult(success=False, error_message="no SQL generated")
        key = (str(db_path), sql)
        if key not in self._results:
            self._results[key] = self.engine.execute(db_path, sql)
        return self._results[key]

    def median_time(self, db_path: Path, sql: str) -> float:
        import time

        key = (str(db_path), sql)
        if key not in self._timings:
            samples = []
            for _ in range(TIMING_REPEATS):
                start = time.perf_counter()
                self.engine.execute(db_path, sql)
                samples.append(time.perf_counter() - start)
            self._timings[key] = statistics.median(samples)
        return self._timings[key]


def load_runs() -> dict[str, dict[int, dict]]:
    runs = {}
    for key, filename in RUN_FILES.items():
        path = settings.results_dir / filename
        if not path.exists():
            print(f"[warn] missing run file {path}; configurations using it are skipped")
            continue
        with open(path, encoding="utf-8") as f:
            runs[key] = {r["question_id"]: r for r in map(json.loads, f)}
    return runs


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Exact two-sided McNemar test on paired correctness vectors."""
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_first_correct": only_a, "only_second_correct": only_b, "p_value": p}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    db_names = [d["name"] for d in settings.selected_databases]
    loader = BirdLoader(bird_root=settings.bird_root, selected_db_names=db_names)
    questions = {q.question_id: q for q in loader.load_questions()}
    schema_tables = {
        db: [t["table_name"] for t in json.load(open(settings.processed_schema_dir / f"{db}.json"))]
        for db in db_names
    }
    runs = load_runs()
    ex = Executor()

    # ---- gold: results, timings, relevant tables ---------------------------
    gold = {}
    for qid, q in questions.items():
        db_path = loader.database_path(q.db_id)
        res = ex.run(db_path, q.gold_sql)
        try:
            relevant = gold_tables_from_sql(q.gold_sql, schema_tables[q.db_id])
        except Exception:  # noqa: BLE001
            relevant = set()
        gold[qid] = {
            "rows": res.rows if res.success else None,
            "time": ex.median_time(db_path, q.gold_sql) if res.success else None,
            "relevant": relevant,
        }
    gold_tables_per_q = Counter(len(g["relevant"]) for g in gold.values())

    # ---- per-run, per-question iteration evaluation ------------------------
    evaluated: dict[str, dict[int, list[dict]]] = {}
    for run_key, records in runs.items():
        evaluated[run_key] = {}
        for qid, rec in records.items():
            q = questions[qid]
            db_path = loader.database_path(q.db_id)
            its = []
            for it in rec["iterations"]:
                res = ex.run(db_path, it["generated_sql"])
                retrieved = set(it["retrieved_tables"])
                relevant = gold[qid]["relevant"]
                its.append({
                    "sql": it["generated_sql"],
                    "category": classify(res).value,
                    "error": res.error_message,
                    "correct": results_match(gold[qid]["rows"], res.rows if res.success else None),
                    "k": len(it["retrieved_tables"]),
                    "retrieved": sorted(retrieved),
                    "recall": recall_at_k(relevant, retrieved) if relevant else None,
                    "precision": precision_at_k(relevant, retrieved, len(retrieved)) if relevant else None,
                })
            evaluated[run_key][qid] = its

    common_qids = sorted(set.intersection(*(set(v) for v in evaluated.values()))) if evaluated else []
    print(f"[info] {len(questions)} questions; {len(common_qids)} present in all run files")

    # ---- configuration-level metrics ---------------------------------------
    def chosen(cfg: str, qid: int) -> dict:
        run_key, which, _ = CONFIGS[cfg]
        its = evaluated[run_key][qid]
        return its[0] if which == "first" else its[-1]

    available = [c for c in CONFIGS if CONFIGS[c][0] in evaluated]
    summary: dict = {"num_questions": len(common_qids), "configs": {}}
    correctness: dict[str, list[bool]] = {}

    for cfg in available:
        rows = []
        for qid in common_qids:
            q = questions[qid]
            it = chosen(cfg, qid)
            ves_ratio = 0.0
            if it["correct"] and gold[qid]["time"]:
                pred_t = ex.median_time(loader.database_path(q.db_id), it["sql"])
                ves_ratio = math.sqrt(gold[qid]["time"] / pred_t) if pred_t > 0 else 0.0
            rows.append({"qid": qid, "db": q.db_id, "difficulty": q.difficulty,
                         "correct": it["correct"], "ves": ves_ratio,
                         "executable": it["category"] in (ErrorCategory.NONE.value, ErrorCategory.EMPTY_RESULT.value),
                         "category": it["category"]})
        correctness[cfg] = [r["correct"] for r in rows]

        def agg(subset: list[dict]) -> dict:
            n = len(subset)
            return {
                "n": n,
                "EX": sum(r["correct"] for r in subset) / n if n else 0.0,
                "VES": sum(r["ves"] for r in subset) / n if n else 0.0,
                "executable_rate": sum(r["executable"] for r in subset) / n if n else 0.0,
            }

        summary["configs"][cfg] = {
            "label": CONFIGS[cfg][2],
            "overall": agg(rows),
            "by_difficulty": {d: agg([r for r in rows if r["difficulty"] == d]) for d in DIFFICULTIES},
            "by_database": {db: agg([r for r in rows if r["db"] == db]) for db in db_names},
            "category_counts": dict(Counter(r["category"] for r in rows)),
        }

    # ---- iteration / feedback-loop metrics per run -------------------------
    summary["feedback_loop"] = {}
    for run_key in evaluated:
        per_q = [evaluated[run_key][qid] for qid in common_qids]
        triggered = [its for its in per_q if its[0]["category"] != ErrorCategory.NONE.value]
        failed_first = {i for i, its in enumerate(per_q) if its[0]["category"] != ErrorCategory.NONE.value}
        exec_ok_final = {i for i, its in enumerate(per_q) if its[-1]["category"] == ErrorCategory.NONE.value}
        wrong_first = {i for i, its in enumerate(per_q) if not its[0]["correct"]}
        correct_final = {i for i, its in enumerate(per_q) if its[-1]["correct"]}
        multi = [its for its in per_q if len(its) > 1 and all(x["recall"] is not None for x in its)]
        qre_values = [query_reformulation_effectiveness([x["recall"] for x in its]) for its in multi]
        recovered_ex = sum(1 for its in triggered if not its[0]["correct"] and its[-1]["correct"])
        regressed_ex = sum(1 for its in per_q if its[0]["correct"] and not its[-1]["correct"])
        summary["feedback_loop"][run_key] = {
            "iteration_distribution": dict(sorted(Counter(len(its) for its in per_q).items())),
            "mean_iterations": statistics.mean(len(its) for its in per_q),
            "total_llm_calls": sum(len(its) for its in per_q),
            "loop_triggered": len(triggered),
            "first_attempt_syntax_errors": sum(1 for its in per_q if "syntax error" in (its[0]["error"] or "")),
            "first_attempt_category_counts": dict(Counter(its[0]["category"] for its in per_q)),
            "triggered_category_counts": dict(Counter(its[0]["category"] for its in triggered)),
            "convergence_rate_execution": convergence_rate(failed_first, exec_ok_final),
            "convergence_rate_ex_on_triggered": (recovered_ex / len(triggered)) if triggered else 0.0,
            "recovered_to_correct": recovered_ex,
            "regressed_from_correct": regressed_ex,
            "convergence_rate_ex_all_wrong_first": convergence_rate(wrong_first, correct_final),
            "qre_mean": statistics.mean(qre_values) if qre_values else 0.0,
            "qre_questions": len(qre_values),
            "qre_positive_share": (sum(v > 0 for v in qre_values) / len(qre_values)) if qre_values else 0.0,
            "wrong_final_breakdown": dict(Counter(
                its[-1]["category"] for its in per_q if not its[-1]["correct"]
            )),
        }

    # ---- retrieval metrics (proposed run) ----------------------------------
    retrieval = {}
    if "proposed" in evaluated:
        per_q = [(qid, evaluated["proposed"][qid]) for qid in common_qids if gold[qid]["relevant"]]
        def mean(vals):
            vals = [v for v in vals if v is not None]
            return statistics.mean(vals) if vals else 0.0
        first_full = [qid for qid, its in per_q if its[0]["recall"] == 1.0]
        first_partial = [qid for qid, its in per_q if its[0]["recall"] < 1.0]
        trig = [(qid, its) for qid, its in per_q if len(its) > 1]
        retrieval = {
            "questions_with_gold_tables": len(per_q),
            "recall_first": mean(its[0]["recall"] for _, its in per_q),
            "precision_first": mean(its[0]["precision"] for _, its in per_q),
            "recall_final": mean(its[-1]["recall"] for _, its in per_q),
            "precision_final": mean(its[-1]["precision"] for _, its in per_q),
            "full_recall_rate_first": len(first_full) / len(per_q) if per_q else 0.0,
            "full_recall_rate_final": sum(its[-1]["recall"] == 1.0 for _, its in per_q) / len(per_q) if per_q else 0.0,
            "ex_first_given_full_recall": mean(float(evaluated["proposed"][q][0]["correct"]) for q in first_full),
            "ex_first_given_partial_recall": mean(float(evaluated["proposed"][q][0]["correct"]) for q in first_partial),
            "triggered_recall_first": mean(its[0]["recall"] for _, its in trig),
            "triggered_recall_final": mean(its[-1]["recall"] for _, its in trig),
            "triggered_n": len(trig),
            "recall_first_by_database": {
                db: mean(its[0]["recall"] for qid, its in per_q if questions[qid].db_id == db) for db in db_names
            },
        }
    summary["retrieval"] = retrieval
    summary["gold_tables_per_question"] = dict(sorted(gold_tables_per_q.items()))

    # ---- offline Recall@K sweep (retriever only, original question) --------
    encoder = QueryEncoder()
    sweep: dict[str, dict[int, float]] = {}
    for db in db_names:
        index = FaissSchemaIndex.load(settings.faiss_index_dir, db)
        db_qs = [q for q in questions.values() if q.db_id == db and gold[q.question_id]["relevant"]]
        embeddings = {q.question_id: encoder.encode_question(q.question) for q in db_qs}
        sweep[db] = {}
        for k in range(1, len(schema_tables[db]) + 1):
            vals = []
            for q in db_qs:
                retrieved = {t.table_name for t, _ in index.search(embeddings[q.question_id], k)}
                vals.append(recall_at_k(gold[q.question_id]["relevant"], retrieved))
            sweep[db][k] = statistics.mean(vals)
    summary["recall_at_k_sweep"] = sweep

    # ---- significance -------------------------------------------------------
    pairs = [("proposed", "single_pass"), ("genonly", "single_pass"), ("proposed", "genonly"),
             ("single_pass", "zeroshot_sp"), ("proposed", "zeroshot"), ("zeroshot", "zeroshot_sp")]
    summary["mcnemar"] = {
        f"{a}_vs_{b}": mcnemar_exact(correctness[a], correctness[b])
        for a, b in pairs if a in correctness and b in correctness
    }

    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ---- case studies -------------------------------------------------------
    cases = {"recovered": [], "silent_wrong": [], "unrecovered_error": []}
    if "proposed" in evaluated:
        for qid in common_qids:
            its = evaluated["proposed"][qid]
            q = questions[qid]
            entry = {"question_id": qid, "db_id": q.db_id, "difficulty": q.difficulty,
                     "question": q.question, "evidence": q.evidence, "gold_sql": q.gold_sql,
                     "gold_tables": sorted(gold[qid]["relevant"]),
                     "iterations": [{k: it[k] for k in ("sql", "category", "error", "correct", "retrieved", "recall")}
                                    for it in its]}
            if len(its) > 1 and its[-1]["correct"] and not its[0]["correct"]:
                cases["recovered"].append(entry)
            elif len(its) == 1 and not its[0]["correct"] and its[0]["category"] == ErrorCategory.NONE.value:
                cases["silent_wrong"].append(entry)
            elif its[-1]["category"] not in (ErrorCategory.NONE.value,):
                cases["unrecovered_error"].append(entry)
    with open(OUT_DIR / "case_studies.json", "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2)

    write_tables(summary, available, db_names)
    make_figures(summary, available, db_names)
    print(json.dumps({c: summary["configs"][c]["overall"] for c in available}, indent=2))
    print(f"[ok] analysis written to {OUT_DIR}")


def write_tables(summary: dict, configs: list[str], db_names: list[str]) -> None:
    lines = ["# Analysis tables\n", "## EX / VES by configuration\n",
             "| Configuration | EX | VES | Executable | " + " | ".join(f"EX {d}" for d in DIFFICULTIES) + " |",
             "|---|---|---|---|" + "---|" * len(DIFFICULTIES)]
    for c in configs:
        s = summary["configs"][c]
        lines.append(f"| {s['label']} | {s['overall']['EX']:.4f} | {s['overall']['VES']:.4f} | "
                     f"{s['overall']['executable_rate']:.4f} | "
                     + " | ".join(f"{s['by_difficulty'][d]['EX']:.4f}" for d in DIFFICULTIES) + " |")
    lines += ["\n## EX by database\n", "| Configuration | " + " | ".join(db_names) + " |",
              "|---|" + "---|" * len(db_names)]
    for c in configs:
        s = summary["configs"][c]
        lines.append(f"| {s['label']} | " + " | ".join(f"{s['by_database'][db]['EX']:.4f}" for db in db_names) + " |")
    lines += ["\n## McNemar (exact)\n", "| Pair | only first correct | only second correct | p |", "|---|---|---|---|"]
    for pair, m in summary["mcnemar"].items():
        lines.append(f"| {pair} | {m['only_first_correct']} | {m['only_second_correct']} | {m['p_value']:.4f} |")
    lines += ["\n## Feedback loop\n", "```json", json.dumps(summary["feedback_loop"], indent=2), "```",
              "\n## Retrieval\n", "```json", json.dumps(summary["retrieval"], indent=2), "```",
              "\n## Recall@K sweep\n", "```json", json.dumps(summary["recall_at_k_sweep"], indent=2), "```"]
    (OUT_DIR / "tables.md").write_text("\n".join(lines), encoding="utf-8")


def make_figures(summary: dict, configs: list[str], db_names: list[str]) -> None:
    labels = {c: summary["configs"][c]["label"] for c in configs}

    # EX by difficulty per configuration
    fig, ax = plt.subplots(figsize=(10, 5))
    groups = ["overall"] + DIFFICULTIES
    width = 0.8 / max(len(configs), 1)
    for i, c in enumerate(configs):
        s = summary["configs"][c]
        vals = [s["overall"]["EX"]] + [s["by_difficulty"][d]["EX"] for d in DIFFICULTIES]
        ax.bar([g + i * width for g in range(len(groups))], vals, width, label=labels[c])
    ax.set_xticks([g + width * (len(configs) - 1) / 2 for g in range(len(groups))])
    ax.set_xticklabels([g.capitalize() for g in groups])
    ax.set_ylabel("Execution Accuracy (EX)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("EX by configuration and difficulty")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ex_by_difficulty.png", dpi=200)
    plt.close(fig)

    # EX by database
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, c in enumerate(configs):
        vals = [summary["configs"][c]["by_database"][db]["EX"] for db in db_names]
        ax.bar([g + i * width for g in range(len(db_names))], vals, width, label=labels[c])
    ax.set_xticks([g + width * (len(configs) - 1) / 2 for g in range(len(db_names))])
    ax.set_xticklabels(db_names)
    ax.set_ylabel("Execution Accuracy (EX)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("EX by configuration and database")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_ex_by_database.png", dpi=200)
    plt.close(fig)

    # First-attempt vs final outcome categories (proposed)
    if "proposed" in summary["feedback_loop"]:
        first = summary["feedback_loop"]["proposed"]["first_attempt_category_counts"]
        final = summary["configs"]["proposed"]["category_counts"]
        cats = sorted(set(first) | set(final))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar([i - 0.2 for i in range(len(cats))], [first.get(c, 0) for c in cats], 0.4, label="First attempt")
        ax.bar([i + 0.2 for i in range(len(cats))], [final.get(c, 0) for c in cats], 0.4, label="Final")
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels([c.replace("_", "\n") for c in cats], fontsize=8)
        ax.set_ylabel("Questions")
        ax.set_title("Execution outcome categories: first attempt vs final (proposed)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig_error_categories.png", dpi=200)
        plt.close(fig)

    # Recall@K sweep
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for db, curve in summary["recall_at_k_sweep"].items():
        ks = sorted(int(k) for k in curve)
        ax.plot(ks, [curve[k] for k in ks], marker="o", label=db)
    ax.axvline(settings.top_k, linestyle="--", color="grey", linewidth=1)
    ax.set_xlabel("K (tables retrieved)")
    ax.set_ylabel("Mean table Recall@K")
    ax.set_ylim(0, 1.05)
    ax.set_title("Schema retriever Recall@K vs K (original question)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_recall_at_k.png", dpi=200)
    plt.close(fig)

    # Iteration distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    runs = list(summary["feedback_loop"])
    for i, r in enumerate(runs):
        dist = summary["feedback_loop"][r]["iteration_distribution"]
        ks = [1, 2, 3]
        ax.bar([k + (i - (len(runs) - 1) / 2) * 0.25 for k in ks], [dist.get(k, dist.get(str(k), 0)) for k in ks],
               0.25, label=r)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Iterations used")
    ax.set_ylabel("Questions")
    ax.set_title("Distribution of iterations per question")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_iterations.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
