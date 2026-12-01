# Evaluation

Ground-truth questions and scoring scripts for the pipeline. No LLM calls, no cost.

## Retrieval eval

```bash
python -m eval.run_retrieval_eval                  # score and compare with the baseline
python -m eval.run_retrieval_eval --save-baseline  # record a new baseline
```

It scores the SEC RAG layer on `datasets/aapl_10k_fy2026.json`: 20 questions about Apple's FY2026 10-K, each with the answer and a verbatim evidence quote from the filing.

| Metric | Question it answers |
| --- | --- |
| `survives_cleaning` | Is the evidence still in the text the pipeline indexes? |
| `hit@1` / `hit@3` / `hit@5` | Searching with the question itself, is the evidence in the top 1 / 3 / 5 chunks? |
| `in_pipeline_context` | Does the evidence reach the thesis agent (top 5 chunks of the fixed queries, 400 characters each)? |

The eval builds its own ChromaDB collection (`sec_eval_aapl_...`), so it never touches the pipeline's index. Results go to `results/latest_<dataset>.json`; `results/baseline_<dataset>.json` is committed so changes can be compared.

## Adding questions

Each item needs an `evidence` quote copied from the filing. The script stops with an error if a quote is not in the filing, so typos are caught. Mix types: `numeric_table`, `numeric_prose`, `qualitative`.
