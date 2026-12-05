# Feedback-Driven Retrieval-Augmented Generation for Enterprise Text-to-SQL

Reference implementation scaffold for the research proposal. The module
layout mirrors Section 3 (Research Methodology) exactly:

| Proposal section | Module |
|---|---|
| 3.2 Dataset / 3.4 Data Preprocessing | `src/data/bird_loader.py`, `src/data/schema_extractor.py` |
| 3.5 Schema Embedding / 3.7 Query Encoder | `src/embedding/` |
| 3.6 FAISS Index / 3.8 Schema Retriever | `src/retrieval/` |
| 3.9 Schema Linker | `src/linking/schema_linker.py` |
| 3.10 SQL Query Generator | `src/generation/` |
| 3.11 Execution Engine | `src/execution/execution_engine.py` |
| 3.12 Feedback Controller / Table 3.2 error taxonomy | `src/feedback/` |
| 3.13 Iterative Refinement Loop | `src/pipeline/feedback_rag_pipeline.py` |
| 3.14 Metrics | `src/evaluation/` |

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then fill in OPENAI_API_KEY
```

Download BIRD-Bench (dev split) separately from https://bird-bench.github.io/
and place it as:

```
data/raw/bird/
    dev.json
    train.json              # few-shot demonstration pool (train_databases/ not needed)
    dev_databases/
        financial/financial.sqlite
        debit_card_specializing/debit_card_specializing.sqlite
        thrombosis_prediction/thrombosis_prediction.sqlite
```

Models: schema/query embeddings use `BAAI/bge-m3` (loaded via
`sentence-transformers`); SQL generation uses `gpt-4o-mini`. Note that
`GPT_MODEL` in `.env` overrides `generation.llm_model` in `config/config.yaml`.

## 2. Step-by-step run

```bash
python scripts/01_eda.py                   # EDA -> results/eda/*.json, eda_summary.csv
python scripts/02_prepare_dataset.py       # extract schema metadata -> data/processed/schema/*.json
python scripts/03_build_schema_index.py    # embed tables (BGE-M3) + build FAISS indexes -> data/embeddings/
python scripts/03b_build_fewshot_index.py  # embed train questions (BGE-M3) -> data/embeddings/few_shot_train.*
python scripts/05_run_pipeline.py --limit 20   # smoke test the full loop on 20 questions
python scripts/05_run_pipeline.py --num-few-shot 0 --out pipeline_runs_zeroshot.jsonl   # zero-shot ablation
python scripts/04_evaluate.py              # compute EX / VES over results/pipeline_runs.jsonl
```

Drop `--limit` once you're ready to run the full selected-database subset.

## 3. Tests

```bash
pytest tests/ -v
```

The test suite (`test_error_taxonomy.py`, `test_feedback_controller.py`,
`test_evaluation_metrics.py`) covers everything that doesn't require the
embedding model or the OpenAI API, so it can be run immediately, before any
credentials or large model downloads are in place. All three files have
already been hand-verified in this scaffold's development (see commit
history / dev notes) against Table 3.2 and the Section 3.14 formulas.

## 4. Known scaffolding gaps to fill in next

This is a starting skeleton, not the finished system. Before running real
experiments you still need to:

1. **Gold schema-element labels for Recall@K / Precision@K.** These metrics
   need a "ground-truth relevant schema elements" set per question. BIRD
   doesn't ship this directly — it must be derived by parsing each
   question's gold SQL (`src/evaluation/retrieval_metrics.py` currently
   takes `relevant`/`retrieved` sets as plain arguments; add a
   `gold_sql -> set[str]` extractor, e.g. via `sqlglot`, as the next module).
2. **Stopping signal is schema coverage, not true Recall@K.** The "no new
   relevant schema information" condition currently compares the number of
   distinct tables retrieved so far across iterations (retrieval K grows by
   `retrieval.k_increment` each iteration, starting from `retrieval.top_k`).
   Swap in true Recall@K once the gold-schema mapping from (1) exists.
3. **Few-shot label noise** (Section 3.10) — demonstrations are the top-3
   most similar BIRD training questions (`src/retrieval/few_shot_retriever.py`).
   BIRD's train and dev splits use disjoint databases, so examples are
   cross-domain. Only basic filters are applied (SELECT/WITH only, non-empty,
   de-duplicated, evaluated DBs excluded); semantically wrong gold SQL in
   train.json is not filtered.
4. **Baseline implementations** (RASL, AutoLink, Bozdemir & Bilgin 2026) for
   Section 3.14's baseline comparison — not yet scaffolded; these will each
   need their own pipeline variant under `src/pipeline/baselines/`.

## 5. Design notes worth knowing before extending this code

- `BgeEncoder` is a class-level singleton (`BgeEncoder._model`) so the model
  loads once per process regardless of how many `SchemaEmbedder` /
  `QueryEncoder` instances you create — don't fight this by instantiating
  separate encoders per database.
- `ExecutionEngine.execute` runs each query in a **separate process**
  (`multiprocessing`), not a thread, so the 30-second timeout can actually
  hard-kill a runaway SQLite query — Python threads cannot be forcibly
  terminated, which is why this wasn't done with `threading` + a flag.
- `SchemaLinker.link` scores **both whole tables and individual columns**
  as candidate elements `e`, exactly as Section 3.9 specifies ("For each
  candidate schema element e..."), not just columns.
