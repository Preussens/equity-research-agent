# Changelog

Notable changes, newest first. The reasoning, measurements and dead ends behind each one are in [DEVLOG.md](DEVLOG.md) (numbers like #14 refer to its entries).

## 2026-12-02 — Retrieval that generalises

### Added
- Ground-truth eval sets for five more 10-Ks: Microsoft, Costco, Goldman Sachs and Morgan Stanley (tuning), and JPMorgan Chase as the held-out set (#12, #13, #18, #20, #21).
- Hybrid search: BM25 keyword scoring alongside embeddings, merged by reciprocal rank fusion (#15).
- The opening of MD&A is always passed to the thesis agent: 8 chunks from the Item 7 heading (#14).
- Support for cross-reference 10-Ks (common for large banks): stub headings are detected, and the MD&A is found by its running page headers, with reserved slots anchored at its "Executive Overview" (#18–#20).

### Changed
- Retrieval queries: 16 company-neutral checklist queries, one per standard item an analyst needs, searched over the narrative only (Items 1–7) (#12, #16).
- Context sent to the thesis agent: 8 MD&A chunks + 16 query chunks, about 8,500 tokens (was 12 chunks, about 4,200).
- Item heading detection accepts "Item 7—", words split by stray spaces, and skips quoted cross-references (#17).

### Fixed
- The MD&A step silently did nothing on filings with em-dash headings, such as Costco's (#17).
- Cross-reference 10-K stubs made narrative-only search drop the entire MD&A (#18).

### Results
- Facts reaching the LLM: Apple 75% → 95%, Microsoft 40% → 70%, Costco 25% → 45%, held-out JPMorgan 30%.
- First real run since the retrieval work (AAPL): 13 of 13 filing figures in the brief exact; QA caught the one invented number; about $0.25–0.30 per run (#22).

## 2026-12-01 — From silently wrong to measured

### Added
- Retrieval eval: 20 hand-verified questions on Apple's FY2026 10-K, scored per pipeline stage, with no LLM calls (#5).
- `--mock-llm`: a free dry run with real data and placeholder LLM responses; prompts are saved for inspection.
- `finalize_report` step: sets `qa_status` and puts a warning banner on briefs QA never approved (#9).
- DEVLOG.md.

### Changed
- QA sees every source the thesis used (price, all metrics, news articles, 10-K excerpts) through a shared `evidence.py`, and lists any `unsupported_numbers` (#8).
- Revisions edit the previous thesis instead of rewriting it; rating changes are logged (#11).
- Smaller chunks (1,500 characters), queries worded like 10-K sections, and whole chunks passed to the LLM: Apple 0% → 75% of facts reaching it (#5).

### Fixed
- yfinance field renames, NaN-padded years and a sign flip that produced wrong metrics without errors (#1).
- News sources failing silently (#2).
- A year-old 10-K used in a current report; the index now refreshes when a newer filing appears (#3).
- SEC text cleaning that split numbers ("39.3%" → "39. 3%") (#4).
- The eval scoring a stale index (#6).
- The revision cap was off by one: it now allows 2 revisions, as documented (#10).
- Missing plotly dependency, UTF-8 crashes on Windows, and the vector store being committed to git (#7).

## 2026-06-22 — First version

### Added
- LangGraph pipeline: data → analytics (pandas, no LLM) → sentiment → thesis → writer → QA with a revision loop.
- SEC 10-K RAG with ChromaDB and local embeddings.
- Multilingual news: English (Tavily), Mandarin (Sina Finance) and Thai (SET), with translation.
- Streamlit dashboard.
