# Multilingual Equity Research Pipeline

An AI-powered equity research pipeline built with LangGraph and Claude. Takes a stock ticker as input and produces an institutional-quality research brief as output — grounded in real financial data, SEC filings, and multilingual news from English, Mandarin, and Thai sources.

Built as a portfolio project targeting roles in quantitative research and AI engineering at organisations like GovTech Singapore and MAS.

---

## What it does

```bash
python main.py AAPL --date 2026-06-22
```

Produces a 700–900 word institutional research brief with:
- Investment recommendation (BUY / HOLD / SELL) with conviction level
- Valuation analysis grounded in pre-computed financial ratios
- Bull and bear case arguments traceable to specific data points
- Sentiment analysis across English, Mandarin, and Thai news sources
- SEC 10-K filing excerpts retrieved via RAG (US-listed stocks), measured against hand-verified ground truth
- QA loop that checks every number against the same sources the thesis used, revises the brief if it fails, and flags it if it never passes

---

## Architecture

```
START
  │
  ▼
data_agent          ← yfinance + Tavily + Sina Finance + SET Thailand + SEC EDGAR
  │
  ▼
analytics_node      ← pure pandas, zero LLM calls (16 unit tests)
  │
  ▼
sentiment_agent     ← LLM call #1: structured sentiment across 3 languages
  │
  ▼
thesis_agent        ← LLM call #2: investment thesis grounded in pre-computed metrics
  │
  ▼
writer_agent        ← LLM call #3: 700–900 word institutional brief
  │
  ▼
qa_agent            ← LLM call #4: structured verdict against 6 explicit criteria
  │
  ├── PASS ─────────────────────────────────────────→ finalize_report → END
  ├── NEEDS_REVISION (up to 2 revisions) ───────────→ thesis_agent (edits, doesn't rewrite)
  └── still failing after 2 revisions ──────────────→ finalize_report (warning banner) → END
```

### Key design decisions

**The LLM never calculates.** Every financial ratio — P/E, ROE, CAGR, FCF yield, debt/equity, ROIC, interest coverage — is computed deterministically by `src/analytics/compute.py` using pandas before any LLM sees a number. The LLM only narrates pre-verified facts. This eliminates hallucinated arithmetic entirely.

**Structured output via tool use.** The sentiment, thesis, and QA agents all return Pydantic models via Anthropic's tool_use API, not free-form text. This means every agent output is validated and type-safe before it enters the shared state.

**Explicit QA criteria, same evidence as the author.** The QA agent evaluates against six enumerated criteria (`thesis_supported_by_provided_metrics`, `no_invented_numbers`, `bull_bear_balance`, `news_themes_referenced`, `professional_tone_and_format`, `data_gaps_acknowledged`) — not whatever the LLM decides to check. It sees exactly the sources the thesis was built from (`src/agents/evidence.py` formats them once for both), so it can tell a real 10-K figure from an invented one, and it returns `unsupported_numbers` so every verdict can be audited.

**Circuit breaker on the revision loop.** The QA→thesis→writer loop allows up to 2 revision rounds (3 QA passes) via `route_after_qa()`. A revision edits the previous thesis to fix only QA's issues, and any rating change is logged. Every route ends at `finalize_report`, which sets `qa_status`; a brief QA never approved gets a warning banner listing the failed criteria instead of looking like an approved one.

**RAG over SEC filings, tuned against ground truth.** US-listed stocks trigger a fetch of the most recent 10-K from SEC EDGAR (re-indexed whenever a newer filing appears). The filing is cleaned without corrupting numbers, split into 1,500-character overlapping chunks and indexed into ChromaDB with local embeddings (all-MiniLM-L6-v2, no API key needed). The thesis agent then gets ~8,500 tokens of filing text:

- **The opening of MD&A** (8 chunks): the year's summary, found by the Item 7 heading — or, in cross-reference 10-Ks like the big banks', by the MD&A's running page headers and its "Executive Overview".
- **16 checklist queries** (16 chunks): one per standard item an analyst pulls (revenue, segments, margins, EPS, tax rate, cash flow, capex, buybacks, headcount, operating metrics, risks), worded for any company and searched over the narrative only (Items 1–7), with **hybrid search**: embeddings plus BM25 keyword scoring, merged by reciprocal rank fusion.

Every one of these settings was chosen by measuring how many hand-verified filing facts reach the LLM (see [Evaluation](#evaluation)), not by guesswork.

**Multilingual information advantage.** Material news about Asian companies often breaks in Mandarin or Thai sources hours before English coverage. The pipeline ingests Sina Finance (Chinese) and SET Thailand (Thai), translates via deep-translator, and tracks language coverage in the sentiment output. The LLM synthesises across all three languages.

---

## Project structure

```
equity-research-agent/
├── src/
│   ├── graph/
│   │   ├── state.py          # ResearchState TypedDict + make_initial_state()
│   │   └── pipeline.py       # LangGraph StateGraph with conditional QA edge
│   ├── agents/
│   │   ├── data_agent.py     # Data retrieval (no LLM)
│   │   ├── evidence.py       # Formats the sources once, for both thesis and QA
│   │   ├── analytics_node.py # Financial ratio computation (no LLM)
│   │   ├── sentiment_agent.py # Structured sentiment via tool_use
│   │   ├── thesis_agent.py   # Investment thesis via tool_use
│   │   ├── writer_agent.py   # Markdown brief generation
│   │   └── qa_agent.py       # QA verdict + conditional routing
│   ├── analytics/
│   │   └── compute.py        # Pure pandas: PE, ROE, CAGR, ROIC, margin trend
│   ├── rag/
│   │   ├── sec_fetcher.py    # SEC EDGAR 10-K downloader
│   │   ├── chunker.py        # Overlapping text chunker with section detection
│   │   └── retriever.py      # ChromaDB + BM25 hybrid search, MD&A detection, context selection
│   ├── ingestion/
│   │   └── multilingual.py   # Sina Finance + SET Thailand scrapers + translation
│   ├── tools/
│   │   └── market_data.py    # yfinance + Tavily + SGX normalisation + dev cache
│   └── utils/
│       └── llm.py            # Anthropic API wrapper with structured output support
├── eval/
│   ├── datasets/             # 20-question ground-truth sets for six 10-Ks
│   ├── results/              # Committed baselines to compare changes against
│   └── run_retrieval_eval.py # Retrieval eval (no LLM calls)
├── tests/                    # 49 unit tests, zero API calls
├── main.py                   # CLI entrypoint
├── streamlit_app.py          # Dashboard
├── DEVLOG.md                 # Every problem found, how it was fixed, what it taught
└── pyproject.toml            # Dependencies
```

---

## Differentiators vs existing open-source repos

The closest comparable project is [virattt/ai-hedge-fund](https://github.com/virattt/ai-hedge-fund). Key differences:

| Feature | This project | virattt/ai-hedge-fund |
|---|---|---|
| LLM arithmetic | LLM never calculates — pandas computes all ratios | LLM reasons over raw JSON numbers |
| Structured output | Pydantic models via tool_use for all agents | Mix of structured and free-form |
| QA loop | Explicit criteria, sees the same sources as the author, circuit breaker, audit trail | No QA layer |
| RAG | SEC 10-K hybrid retrieval, measured on six filings with held-out evaluation | No RAG |
| Multilingual | Mandarin (Sina Finance) + Thai (SET) + English | English only |
| Tests and evals | 49 unit tests plus a retrieval eval, zero API calls | No analytics unit tests |
| SGX support | Ticker normalisation for Singapore stocks | US stocks only |

---

## Setup

**Prerequisites:** Python 3.11+, pip

```bash
# Clone and install
git clone https://github.com/Preussens/equity-research-agent.git
cd equity-research-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Configure API keys
cp .env.example .env
# Edit .env and add:
# ANTHROPIC_API_KEY=sk-ant-...
# TAVILY_API_KEY=tvly-...
```

**API keys needed:**
- `ANTHROPIC_API_KEY` — required. Get from [console.anthropic.com](https://console.anthropic.com). Add $5 credit to activate.
- `TAVILY_API_KEY` — optional but recommended for news. Free tier at [app.tavily.com](https://app.tavily.com) (1,000 searches/month).

No other API keys needed. yfinance, SEC EDGAR, Sina Finance, and SET Thailand are all free with no authentication.

---

## Usage

```bash
# US stock (triggers SEC RAG on first run)
python main.py AAPL --date 2026-06-22

# Singapore stock (SGX normalisation applied)
python main.py DBS --date 2026-06-22

# Thai stock (multilingual news from SET Thailand)
python main.py PTT --date 2026-06-22

# Save report to file
python main.py AAPL --output reports/AAPL.md

# Dump full state JSON after run
python main.py AAPL --dump-state

# Free dry run: real data, every Claude call replaced by a placeholder,
# prompts saved to data/mock_llm/ for inspection (no API key needed)
python main.py AAPL --mock-llm
```

**First run on a new ticker** takes 30–60 seconds while the SEC 10-K is downloaded and indexed. Subsequent runs are faster due to the file-based dev cache in `data/cache/` and ChromaDB persistence in `data/chroma_db/`.

---

## Running tests

```bash
pytest
```

49 tests, a few seconds, zero API calls. They cover:
- Financial ratios (P/E, ROE, CAGR, FCF yield, ROIC, debt/equity normalisation, `_safe_div` edge cases) and data-quality flags
- SEC text cleaning that keeps every number intact (e.g. "39.3%" never becomes "39. 3%")
- Multilingual ingestion and translation fallbacks
- The QA loop: revision cap at the boundary, rejected-brief banner, QA and thesis seeing identical sources
- Retrieval: BM25 scoring and fusion, MD&A detection (table-of-contents entries, em-dash headings, quoted cross-references, cross-reference 10-K stubs, running headers)

---

## Evaluation

```bash
python -m eval.run_retrieval_eval                                          # Apple, vs its baseline
python -m eval.run_retrieval_eval --dataset eval/datasets/jpm_10k_fy2025.json  # any other set
```

Each set has 20 questions about one 10-K, with the answer and a verbatim evidence quote checked by hand. The eval scores, per question, whether the evidence survives cleaning, whether search finds it, and whether it reaches the thesis agent. No LLM calls, no cost.

| 10-K | Role | Facts reaching the LLM |
| --- | --- | --- |
| Apple FY2026 | tuning | 95% |
| Microsoft FY2026 | tuning | 70% |
| Costco FY2026 | tuning | 45% |
| Goldman Sachs 2025 | tuning (bank layout) | 65% |
| Morgan Stanley 2025 | tuning (bank layout) | 75% |
| **JPMorgan Chase 2025** | **held-out** | **30%** |

Settings are chosen on tuning sets; the held-out set is only ever scored, never studied, so its number is the honest estimate for a new ticker. When it started, **0%** of Apple's facts reached the LLM. [DEVLOG.md](DEVLOG.md) records each step, including the changes that didn't work. Details in [eval/README.md](eval/README.md).

**End to end.** In a real Apple run (2026-12-02), 19 of the 20 eval facts were in the thesis prompt, all 13 filing figures in the brief matched the 10-K exactly, and QA caught the one invented number.

---

## Cost

Measured on a real AAPL run (2026-12-02, one QA revision): **59.5k tokens, roughly $0.25–0.30** at claude-sonnet-4-6 pricing ($3 / $15 per million input / output tokens). Most of it is the ~8,500 tokens of 10-K context, which both the thesis and QA agents read.

| Agent | Tokens (one revision) |
|---|---|
| sentiment_agent | ~1,700 |
| thesis_agent | ~24,000 |
| writer_agent | ~6,500 |
| qa_agent | ~27,200 |
| **Total** | **~59,500** |

Use `--mock-llm` to check data and prompts for free before spending on a real run.

---

## Known limitations

- **Valuation is weak.** There is no valuation model yet (multiples against history or peers, or a DCF), so the LLM tends to anchor fair value to the current price and 52-week high.
- **The brief uses about half the filing facts it is given** (10 of 19 on Apple) and can omit the headline revenue figure.
- **Bank 10-Ks are harder.** The held-out JPMorgan set scores 30%: cross-reference layouts and ~4× longer filings.
- **Point-in-time.** `--date` limits which filing is used, but yfinance data is always today's.

---

## Technical decisions worth discussing

**Why TypedDict for state instead of Pydantic BaseModel?**
LangGraph's `StateGraph` requires a TypedDict — it uses the type annotations to validate partial state updates from each node. Pydantic is used for structured agent *outputs* (SentimentOutput, ThesisOutput, QAOutput) but not for the shared state itself.

**Why ChromaDB with local embeddings instead of OpenAI embeddings?**
Local embeddings (all-MiniLM-L6-v2 via ONNX) eliminate a second paid API dependency and remove network latency from the indexing step. Their weakness is exact terms and number-heavy tables, which a small model blurs. Rather than pay for a bigger embedding model, BM25 keyword scoring runs alongside them: on the held-out set at the time (Costco), that took the share of facts found in the top 5 from 55% to 90%.

**Why a pandas analytics node instead of letting the LLM compute ratios?**
LLMs are inconsistent at arithmetic. If I ask Claude to compute a 3-year CAGR from raw revenue figures, I'll get slightly different numbers each run, and it will hallucinate plausible-looking figures when data is missing. Computing deterministically in pandas means the numbers are always correct, always auditable, and fully unit-testable without any API calls.

**Why a circuit breaker at 2 revisions?**
Without a hard cap, a sufficiently strict QA prompt will loop indefinitely. The circuit breaker ensures the pipeline always terminates in bounded time regardless of QA behaviour. Two revisions is enough in practice — if the brief still fails after two passes, the problem is usually data quality (missing metrics) rather than writing quality. Stopping must also be visible: a brief that hits the cap without passing is saved with a warning banner, not as if it had been approved.

**Why build an eval before tuning retrieval?**
Every serious bug in this project was silent: the pipeline ran, the tests passed, and the LLM still saw none of the filing facts it needed. A small hand-verified ground-truth set turned "seems fine" into a number (0%), showed which stage lost the facts, and kept each change honest — including two that were reverted because the held-out score went down.

**Why Anthropic over other providers?**
Claude's 200K context window is useful for long SEC filings. The tool_use API enforces structured output at the API level — the model cannot produce malformed JSON even if prompted adversarially. Extended thinking (available in claude-sonnet-4-6) can be enabled for the thesis agent on high-complexity analyses by changing one parameter in `llm.py`.

---

## Author

Built by Wei Jie as a portfolio project for quantitative research and AI engineering roles.