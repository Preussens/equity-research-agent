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
| `datasets/msft_10k_fy2026.json` | Former held-out set. Its misses were studied to choose the current queries (DEVLOG #12), so it now counts as tuning data |
| `datasets/cost_10k_fy2026.json` | Former held-out set (a retailer). It settled three decisions by score (DEVLOG #14-16), so it now counts as tuning data, though its misses are still unexamined |
| `datasets/gs_10k_fy2025.json` | Tuning set for bank layouts (cross-reference 10-K): study its misses freely (DEVLOG #20) |
| `datasets/ms_10k_fy2025.json` | Tuning set for bank layouts (no Item headings found; MD&A located by running headers): study its misses freely (DEVLOG #21) |
| `datasets/jpm_10k_fy2025.json` | **Held-out set** (a bank, cross-reference 10-K, ~4x longer): don't look at its chunks or misses when choosing a change, only at its score (DEVLOG #18) |

Run the others with `--dataset eval/datasets/<file>.json`. Score every change on every set.

Current scores (facts reaching the LLM, `in_pipeline_context`; hit@5 in brackets): Apple 95% (95%), Microsoft 70% (75%), Costco 45% (90%), Goldman Sachs 65% (70%), Morgan Stanley 75% (70%), **JPMorgan, held-out, 30% (45%)**. Only the held-out score tells you whether a change generalises; once you tune using its misses, retire it to tuning data and add a fresh filing.

| Metric | Question it answers |
| --- | --- |
| `survives_cleaning` | Is the evidence still in the text the pipeline indexes? |
| `hit@1` / `hit@3` / `hit@5` | Searching with the question itself, is the evidence in the top 1 / 3 / 5 chunks? |
| `in_pipeline_context` | Does the evidence reach the thesis agent (the `CONTEXT_CHUNKS` whole chunks `retriever.select_context_chunks` picks from the pipeline's fixed queries)? |

The eval builds its own ChromaDB collection per filing (`EVAL_<TICKER>_<accession>_<fingerprint>`, the fingerprint covering the cleaned text, chunk size, overlap and index version), so it never touches the pipeline's index. Results go to `results/latest_<dataset>.json`; `results/baseline_<dataset>.json` is committed so changes can be compared.

## Adding questions

Each item needs an `evidence` quote copied from the filing. The script stops with an error if a quote is not in the filing, so typos are caught. Mix types: `numeric_table`, `numeric_prose`, `qualitative`.
