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
- SEC 10-K filing excerpts retrieved via RAG (US-listed stocks)
- QA loop that revises the brief if it fails quality criteria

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
  ├── PASS ──────────────────────────────────────────→ END
  └── NEEDS_REVISION (max 2 revisions) ────────────→ thesis_agent
```

### Key design decisions

**The LLM never calculates.** Every financial ratio — P/E, ROE, CAGR, FCF yield, debt/equity, ROIC, interest coverage — is computed deterministically by `src/analytics/compute.py` using pandas before any LLM sees a number. The LLM only narrates pre-verified facts. This eliminates hallucinated arithmetic entirely.

**Structured output via tool use.** The sentiment, thesis, and QA agents all return Pydantic models via Anthropic's tool_use API, not free-form text. This means every agent output is validated and type-safe before it enters the shared state.

**Explicit QA criteria.** The QA agent evaluates against six enumerated criteria (`thesis_supported_by_provided_metrics`, `no_invented_numbers`, `bull_bear_balance`, `news_themes_referenced`, `professional_tone_and_format`, `data_gaps_acknowledged`) — not whatever the LLM decides to check. This makes the QA process auditable.

**Circuit breaker on the revision loop.** The QA→thesis→writer loop is capped at 2 revisions via `route_after_qa()`. After that, the pipeline forces END regardless of verdict — preventing infinite LLM loops.

**RAG over SEC filings.** US-listed stocks trigger a fetch of the most recent 10-K from SEC EDGAR. The filing is chunked into 800-token overlapping segments, indexed into ChromaDB using local embeddings (all-MiniLM-L6-v2, no API key needed), and the 14 most relevant chunks are retrieved across 5 targeted queries before the thesis agent runs. The thesis is grounded in actual filing language, not training data.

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
│   │   └── retriever.py      # ChromaDB vector store + similarity search
│   ├── ingestion/
│   │   └── multilingual.py   # Sina Finance + SET Thailand scrapers + translation
│   ├── tools/
│   │   └── market_data.py    # yfinance + Tavily + SGX normalisation + dev cache
│   └── utils/
│       └── llm.py            # Anthropic API wrapper with structured output support
├── tests/
│   └── test_analytics.py     # 16 unit tests for compute.py (zero API calls)
├── main.py                   # CLI entrypoint
└── pyproject.toml            # Dependencies
```

---

## Differentiators vs existing open-source repos

The closest comparable project is [virattt/ai-hedge-fund](https://github.com/virattt/ai-hedge-fund). Key differences:

| Feature | This project | virattt/ai-hedge-fund |
|---|---|---|
| LLM arithmetic | LLM never calculates — pandas computes all ratios | LLM reasons over raw JSON numbers |
| Structured output | Pydantic models via tool_use for all agents | Mix of structured and free-form |
| QA loop | Explicit criteria, circuit breaker, audit trail | No QA layer |
| RAG | SEC 10-K chunks in ChromaDB, semantic retrieval | No RAG |
| Multilingual | Mandarin (Sina Finance) + Thai (SET) + English | English only |
| Unit tests | 16 tests for analytics node, zero API calls | No analytics unit tests |
| SGX support | Ticker normalisation for Singapore stocks | US stocks only |

---

## Setup

**Prerequisites:** Python 3.11+, pip

```bash
# Clone and install
git clone https://github.com/YOUR_USERNAME/equity-research-agent.git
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
```

**First run on a new ticker** takes 30–60 seconds while the SEC 10-K is downloaded and indexed. Subsequent runs are faster due to the file-based dev cache in `data/cache/` and ChromaDB persistence in `data/chroma_db/`.

---

## Running tests

```bash
pytest tests/test_analytics.py -v
```

16 tests, ~0.03 seconds, zero API calls. Tests cover:
- Valuation ratio extraction (P/E, P/B, EV/EBITDA)
- Profitability metrics (ROE, EBITDA margin)
- CAGR computation with known inputs
- Gross margin trend classification
- Debt/equity normalisation (yfinance returns as percentage)
- FCF yield computation
- Data quality flag generation
- `_safe_div` edge cases (zero denominator, None inputs)

---

## Cost

A typical run costs approximately **$0.03–0.08** depending on whether the QA loop triggers a revision.

| Agent | Typical tokens |
|---|---|
| sentiment_agent | ~2,900 |
| thesis_agent | ~3,000 (×2 if revision) |
| writer_agent | ~2,800 (×2 if revision) |
| qa_agent | ~4,000 (×2 if revision) |
| **Total (no revision)** | **~12,700** |
| **Total (one revision)** | **~22,500** |

At claude-sonnet-4-6 pricing, this is well under $0.10 per run.

---

## Technical decisions worth discussing

**Why TypedDict for state instead of Pydantic BaseModel?**
LangGraph's `StateGraph` requires a TypedDict — it uses the type annotations to validate partial state updates from each node. Pydantic is used for structured agent *outputs* (SentimentOutput, ThesisOutput, QAOutput) but not for the shared state itself.

**Why ChromaDB with local embeddings instead of OpenAI embeddings?**
Local embeddings (all-MiniLM-L6-v2 via ONNX) eliminate a second paid API dependency and remove network latency from the indexing step. The quality difference for financial text retrieval is minimal — we're doing keyword-proximity search over structured SEC language, not semantic reasoning.

**Why a pandas analytics node instead of letting the LLM compute ratios?**
LLMs are inconsistent at arithmetic. If I ask Claude to compute a 3-year CAGR from raw revenue figures, I'll get slightly different numbers each run, and it will hallucinate plausible-looking figures when data is missing. Computing deterministically in pandas means the numbers are always correct, always auditable, and fully unit-testable without any API calls.

**Why a circuit breaker at 2 revisions?**
Without a hard cap, a sufficiently strict QA prompt will loop indefinitely. The circuit breaker ensures the pipeline always terminates in bounded time regardless of QA behaviour. Two revisions is empirically sufficient — if the brief still fails after two passes, the problem is usually data quality (missing metrics) rather than writing quality.

**Why Anthropic over other providers?**
Claude's 200K context window is useful for long SEC filings. The tool_use API enforces structured output at the API level — the model cannot produce malformed JSON even if prompted adversarially. Extended thinking (available in claude-sonnet-4-6) can be enabled for the thesis agent on high-complexity analyses by changing one parameter in `llm.py`.

---

## Author

Built by Wei Jie as a portfolio project for quantitative research and AI engineering roles.

Background: [Your background — e.g. econometrics training, multilingual (Mandarin, Thai, English), Singapore financial markets focus]

Contact: [your email or LinkedIn]
