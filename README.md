# LLM Evaluation Lab

A small, reproducible workspace for comparing retrieval results and generated answers. I started this because model demos are easy to build; it is harder to tell whether a change actually made a system better.

The project treats evaluation as an experiment: keep a question set fixed, record the system output, score it with explicit metrics, and save the configuration alongside the results.

## What it measures

### Retrieval

- Precision@K and Recall@K
- Mean Reciprocal Rank (MRR)
- Normalized Discounted Cumulative Gain (nDCG@K)

### Answer-level checks

- Token-level F1 against a reference answer
- Citation recall against the chunks marked as relevant
- Optional Claude judge scores for faithfulness and answer relevance

The deterministic metrics run locally and do not need an LLM API key. Model-judge scoring is optional and should be reviewed against a human-labeled sample before being used to make decisions.

## Dataset format

The input is JSON Lines: one evaluation case per line.

~~~json
{"id":"access-control-01","question":"Which control limits access to a resource?","relevant_chunk_ids":["policy-12"],"retrieved_chunk_ids":["policy-12","policy-18","policy-03"],"reference_answer":"Role-based access control limits access by assigning permissions to roles.","generated_answer":"Role-based access control assigns permissions to roles. [S1]","cited_chunk_ids":["policy-12"]}
~~~

Keep relevance labels independent of the system being evaluated. Ideally, have a person review the relevant chunk IDs rather than treating one model's retrieval as ground truth.

The starter records in `datasets/sample.jsonl` are small fixtures for exercising the metric code. They are not a benchmark result and should not be used to claim model performance.

## Run an evaluation

~~~powershell
git clone https://github.com/RayyanNahavandi/llm-evaluation-lab.git
cd llm-evaluation-lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
python -m llm_eval.cli --dataset datasets/sample.jsonl --k 5 --output reports/latest.json
~~~

The command prints aggregate scores and writes a machine-readable report. Add `--mlflow` to track a run locally in MLflow. Add `--judge` to request optional Claude judge scores; install the extra with `pip install -e ".[judge]"` and add your key to the local `.env` file.

## Interpreting the metrics

- **Precision@K:** fraction of the first K retrieved chunks that are relevant.
- **Recall@K:** fraction of all labeled relevant chunks found in the first K results.
- **MRR:** reciprocal rank of the first relevant result, averaged across questions.
- **nDCG@K:** ranking quality that gives more credit to relevant results appearing near the top.
- **Token F1:** overlap between generated and reference answer tokens. It is a lexical comparison, not a complete measure of correctness.
- **Citation recall:** fraction of relevant source IDs represented in the answer's cited source IDs.

No single metric tells the whole story. Token overlap can penalize valid paraphrases, and citation recall does not prove that a cited passage supports a claim. Treat judge scores as review signals, not ground truth.

## Experiment hygiene

1. Version the evaluation dataset and document how relevance labels were created.
2. Keep the same cases when comparing retrievers or prompts.
3. Record model name, prompt version, chunking settings, retrieval settings, and dataset revision.
4. Report latency and cost separately from quality.
5. Inspect failures manually; aggregate scores can hide important regressions.

## Companion project

The RAG service being evaluated is [RAG Intelligence Engine](https://github.com/RayyanNahavandi/rag-intelligence-engine). The two repositories are separate on purpose: the RAG app owns retrieval and generation, while this lab owns datasets, scoring, and experiment records.
