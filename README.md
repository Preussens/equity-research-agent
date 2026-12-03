# Multilingual Equity Research Pipeline

A LangGraph pipeline that turns a stock ticker and an analysis date into a one-page equity research brief, using prices and financial statements, news in English, Chinese and Thai, and the company's latest SEC 10-K. A QA agent reviews the brief against the same sources the thesis was written from and can send it back for revision.

Most of the work went into measuring what the language model actually receives. A retrieval eval of 120 hand-verified questions over six 10-K filings scores each stage of the pipeline at no API cost.

**Write-up:** [weijiewong.vercel.app/projects/equity-research](https://weijiewong.vercel.app/projects/equity-research) documents the architecture, retrieval, evaluation and limitations in detail.

---

## Status

A research prototype, not investment advice.

| | State at this commit |
|---|---|
| Pipeline | Runs end to end; the real runs recorded in DEVLOG.md are on a US ticker (AAPL) |
| Retrieval | Measured: 45–95% of checked filing facts reach the model on five tuning filings, **30% on the held-out filing** |
| Brief quality | Checked by hand on one real run (13 of 13 filing figures exact); no automated evaluation |
| Valuation | Not implemented: the fair value is the model's own and was circular in the one checked run |
| Tests | 49, no API calls |

---

## Architecture

```
START
  │
  ▼
data_agent          yfinance, Tavily, Sina Finance, SET, SEC EDGAR (no LLM)
  │                 keeps the 10-K index current; retrieves 24 filing passages
  ▼
analytics_node      ratios, growth rates, data-quality flags (no LLM)
  │
  ▼
sentiment_agent     LLM: news sentiment and themes (structured output)
  │
  ▼
thesis_agent        LLM: rating, conviction, bull/bear case (structured output)
  │
  ▼
writer_agent        LLM: markdown brief, 600–900 words
  │
  ▼
qa_agent            LLM: PASS or NEEDS_REVISION against 6 criteria (structured output)
  │
  ├── PASS ─────────────────────────────→ finalize_report → END
  ├── NEEDS_REVISION, ≤ 2 revisions ────→ thesis_agent (edits the previous thesis)
  └── still failing after 2 revisions ──→ finalize_report (warning banner) → END
```

Every node reads and writes one shared `ResearchState` (`src/graph/state.py`). The order is fixed; the only conditional edge is `route_after_qa` in `src/agents/qa_agent.py`.

### Design choices

**Ratios are computed in Python, not by the model.** `src/analytics/compute.py` produces 18 metrics before any prompt is built. Most valuation and margin ratios come precomputed from yfinance's `.info`; ROIC, revenue and earnings CAGR, gross-margin trend, interest coverage, FCF yield and capex/revenue are computed from the statements. Missing inputs become `None` plus a data-quality flag. This keeps the model's arithmetic out of the figures it is given, though it can still misquote or invent a number, which is what the QA step checks for.

**Structured output by forced tool use.** `call_llm` (`src/utils/llm.py`) turns a Pydantic model into a tool definition, forces the model to call it, and validates the result. The sentiment, thesis and QA agents use this; the writer returns free text. The schema does not restrict fields such as the recommendation to fixed values, and a response without the tool call raises without a retry.

**QA sees what the author saw.** `src/agents/evidence.py` formats every source once for both the thesis and QA agents, and a test checks that they receive identical filing excerpts. QA scores six named criteria and returns `unsupported_numbers`, so each verdict can be audited.

**Bounded revisions that say when they stop.** Up to two revisions (three QA passes). A revision edits the previous thesis, and any rating change is logged to `errors`. Every path ends at `finalize_report`, which records `qa_status` and puts a warning banner on a brief QA never approved.

---

## Install

Requires Python 3.11+.

```bash
git clone https://github.com/Preussens/equity-research-agent.git
cd equity-research-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env      # then add your keys
```

- `ANTHROPIC_API_KEY`: required for real runs.
- `TAVILY_API_KEY`: optional; without it there is no English news.

yfinance, SEC EDGAR, Sina Finance and SET need no keys.

---

## Usage

```bash
python main.py AAPL --date 2026-06-22                 # US stock: includes 10-K retrieval
python main.py DBS --date 2026-06-22                  # SGX: a few names map to codes (DBS → D05.SI); otherwise pass D05.SI
python main.py PTT.BK --date 2026-06-22               # SET stock: use the .BK suffix
python main.py AAPL --output reports/AAPL.md          # choose the report path
python main.py AAPL --dump-state                      # also save the final state as JSON
python main.py AAPL --mock-llm                        # real data, no API calls; prompts saved to data/mock_llm/
```

The first run on a ticker downloads and indexes its 10-K (30–60 seconds). Data is cached in `data/cache/` and the index in `data/chroma_db/`; neither is committed. Ticker and date are not validated.

**`--date` is only partly point-in-time.** The 10-K is the latest filed on or before the date, and English news comes from the 30 days before it. Prices, ratios and statements from yfinance, and Chinese and Thai news, are as of the day the code runs.

---

## Project structure

```
src/
├── graph/
│   ├── state.py               ResearchState, QAVerdict, make_initial_state
│   └── pipeline.py            StateGraph and edges
├── agents/
│   ├── data_agent.py          fetches everything; re-indexes the 10-K when EDGAR has a newer one
│   ├── analytics_node.py      wraps compute_financial_metrics
│   ├── evidence.py            formats sources once for thesis and QA
│   ├── sentiment_agent.py     news sentiment
│   ├── thesis_agent.py        investment thesis; revisions edit the previous thesis
│   ├── writer_agent.py        markdown brief
│   └── qa_agent.py            QA verdict, route_after_qa, finalize_report
├── analytics/compute.py       ratios, CAGR, margin trend, data-quality flags
├── rag/
│   ├── sec_fetcher.py         EDGAR lookup, 10-K download, HTML cleaning
│   ├── chunker.py             1,500-character chunks with 300 overlap
│   └── retriever.py           ChromaDB, BM25, rank fusion, MD&A detection, context selection
├── ingestion/multilingual.py  Sina Finance, SET, translation with fallback
├── tools/market_data.py       yfinance, Tavily, SGX ticker map, file cache
└── utils/llm.py               Anthropic wrapper: forced tool use, mock mode
eval/
├── datasets/                  six 20-question sets, one per 10-K
├── results/                   committed baselines
└── run_retrieval_eval.py      retrieval eval (no LLM calls)
tests/                         49 tests
main.py                        CLI
streamlit_app.py               dashboard
DEVLOG.md                      every problem found, and how it was found and fixed
```

---

## Retrieval

The thesis and QA agents each receive 24 passages (~8,500 tokens) from the 10-K:

1. **Cleaning** keeps every number: only script, style and the hidden inline-XBRL header are removed. (An earlier cleaner split on every "." and turned Apple's 39.3% product margin into "39. 2 %".)
2. **Chunking**: 1,500 characters with 300 overlap, cut at paragraph or sentence breaks.
3. **Start of the MD&A** (8 passages), chosen by position: the chunks after the Item 7 heading. For cross-reference 10-Ks, where Item 7 is a one-line stub, the MD&A is found from its running page headers and the slots start at its "Executive Overview"; without that heading no slots are reserved.
4. **16 checklist queries** (16 passages): revenue, segments, margins, EPS, tax rate, cash flow, capex, buybacks, headcount, operating metrics, risks and more, searched only over the narrative before Item 8. Each query runs **hybrid search**: local all-MiniLM-L6-v2 embeddings (cosine) and Okapi BM25 (k1 = 1.5, b = 0.75), top 20 each, merged by reciprocal rank fusion (k = 60, BM25 weight 0.5).
5. **Selection** takes each query's best match first, then each query's second-best, until 24 are taken. The eval uses the same function.

No reranker, no table parsing: tables are flattened to rows of text.

---

## Evaluation

```bash
python -m eval.run_retrieval_eval                                               # Apple, against its baseline
python -m eval.run_retrieval_eval --dataset eval/datasets/jpm_10k_fy2025.json   # any other set
```

Each dataset holds 20 questions about one 10-K, each with an answer and a verbatim evidence quote checked by hand. Per question the eval records whether the evidence survives cleaning, its rank when the question itself is the search query, and whether it is in the 24 passages the thesis agent receives. Matching is a substring test after normalising spacing and entities; it never repairs lost content. No LLM calls, so it is free, and reruns reproduce exactly. See [eval/README.md](eval/README.md).

## Results

| 10-K | Role | hit@1 | hit@5 | Facts reaching the LLM |
|---|---|---|---|---|
| Apple FY2026 | tuning | 40% | 95% | 95% |
| Microsoft FY2026 | tuning | 45% | 75% | 70% |
| Costco FY2026 | tuning | 45% | 90% | 45% |
| Goldman Sachs 2025 | tuning (bank) | 20% | 70% | 65% |
| Morgan Stanley 2025 | tuning (bank) | 25% | 70% | 75% |
| **JPMorgan Chase 2025** | **held out** | **0%** | **45%** | **30%** |

All six: 100% of evidence survives cleaning; ~8,300–8,500 tokens of filing context.

Retrieval settings were chosen while looking at the five tuning filings, so their scores are optimistic. The held-out JPMorgan number is the better estimate for a new ticker, with a caveat: its individual misses have never been read, but its score was checked around three decisions and its layout was inspected once ([DEVLOG.md](DEVLOG.md) #18–#20). When the eval was first built, 0 of Apple's 20 facts reached the model.

**One real run** (AAPL, 2026-12-02): 19 of the 20 eval facts were in the thesis prompt and the brief used 10; all 13 filing figures it cited matched the 10-K; QA rejected the first draft for one invented figure and approved the revision; the rating stayed HOLD. The fair value ($351–$361) was the current price to the 52-week high, and total net sales was left out. This is one run checked by hand, not a benchmark.

### Cost

That run used ~59.5k tokens, roughly $0.25–0.30 at claude-sonnet-4-6 pricing ($3 / $15 per million input / output tokens). Input and output are not logged separately, so the dollar figure is an estimate.

| Agent | Calls | Tokens |
|---|---|---|
| sentiment_agent | 1 | ~1,700 |
| thesis_agent | 2 | ~24,000 |
| writer_agent | 2 | ~6,500 |
| qa_agent | 2 | ~27,200 |
| **Total** | | **~59,500** |

Thesis and QA both carry the filing passages, which is most of the cost. Use `--mock-llm` to check data and prompts for free first.

---

## Testing

```bash
pytest
```

49 tests, a few seconds, no API calls: financial ratios and data-quality flags on fixed inputs; HTML cleaning that keeps numbers intact; multilingual ingestion and translation fallback; the QA loop (revision limit, warning banner, identical sources for thesis and QA); BM25 and fusion; MD&A detection for table-of-contents entries, em-dash headings, quoted cross-references, stub headings and running headers. Nothing tests the quality of LLM output.

---

## Known limitations

- **No valuation model.** The fair value comes from the model and tends to anchor to the current price.
- **Retrieval on unfamiliar layouts is weak.** 30% on the held-out bank filing.
- **Not point-in-time** for yfinance data and Chinese/Thai news; unsuitable for backtesting.
- **No answer-quality evaluation.** The brief used about half the facts it was given and can omit the headline revenue figure.
- **The writer does not see the filing**, only the thesis; paraphrase drift and one date slip went through QA in the checked run.
- **QA uses the same model** as the agents it reviews and sometimes lists supported numbers as unsupported.
- **US 10-K filers only** for filing context; no 10-Q, so filing data can be up to a year old.
- **Small eval:** 20 questions per filing, so one question is 5 points.

---

## Roadmap

In rough priority order; none of these is implemented.

1. A deterministic valuation step (multiples against history or peers, or a simple DCF) whose range the thesis must cite and QA can check.
2. Answer-quality checks on the brief: headline figures present, valuation not anchored to the price.
3. Score a filing that has never been looked at, to replace JPMorgan as the held-out set.
4. Table-aware parsing and section-aware chunks, aimed at bank filings.
5. Point-in-time prices and statements.
6. Per-call input/output token logging, then prompt caching for the shared evidence block.

[DEVLOG.md](DEVLOG.md) records every change, including those that were measured and rejected.
