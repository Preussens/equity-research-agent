# Evaluation

Ground-truth questions and scoring scripts for the pipeline. No LLM calls, no cost.

## Retrieval eval

```bash
python -m eval.run_retrieval_eval                  # score and compare with the baseline
python -m eval.run_retrieval_eval --save-baseline  # record a new baseline
```

It scores the SEC RAG layer against 20-question ground-truth sets, each question with the answer and a verbatim evidence quote from the filing:

| Dataset | Role |
| --- | --- |
| `datasets/aapl_10k_fy2026.json` | Tuning set: chunk size, context size and queries were chosen on it (default) |
| `datasets/msft_10k_fy2026.json` | Held-out set: checks the settings generalise. Run it with `--dataset eval/datasets/msft_10k_fy2026.json` |

Score every change on both. A gain on Apple alone may just fit Apple's wording.
The held-out set has now been looked at once (see DEVLOG #12), so the next round of tuning needs a fresh held-out filing.

| Metric | Question it answers |
| --- | --- |
| `survives_cleaning` | Is the evidence still in the text the pipeline indexes? |
| `hit@1` / `hit@3` / `hit@5` | Searching with the question itself, is the evidence in the top 1 / 3 / 5 chunks? |
| `in_pipeline_context` | Does the evidence reach the thesis agent (the `CONTEXT_CHUNKS` whole chunks `retriever.select_context_chunks` picks from the pipeline's fixed queries)? |

The eval builds its own ChromaDB collection (`sec_eval_aapl_...`), so it never touches the pipeline's index. Results go to `results/latest_<dataset>.json`; `results/baseline_<dataset>.json` is committed so changes can be compared.

## Adding questions

Each item needs an `evidence` quote copied from the filing. The script stops with an error if a quote is not in the filing, so typos are caught. Mix types: `numeric_table`, `numeric_prose`, `qualitative`.
