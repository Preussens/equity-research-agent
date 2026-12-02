# Dev log

## 2026-12-02 (part 10) — First real run since the retrieval work: AAPL

One full pipeline run on Apple with Claude (claude-sonnet-4-6), to answer the oldest open question: does more filing context make the brief better? The report is in `reports/` (gitignored).

| | Last real run (#8) | This run |
| --- | --- | --- |
| 10-K context given to the thesis agent | ~500 tokens, 5 chunks | ~8,500 tokens, 24 chunks |
| Eval facts in the thesis prompt | 0/20 (eval at the time) | **19/20** (matches the eval's 95%) |
| Eval facts the brief actually uses | not measured | **10/20** |
| 10-K figures in the brief traced to the filing | 8 of 9 exact | **13 of 13 exact** |
| QA | rejected twice, saved with no warning | rejected once (a real invented number), approved after one revision |
| Rating change during revision | BUY → HOLD | none (HOLD kept; `errors` empty) |
| Tokens / cost | not recorded | 59.5k tokens, roughly $0.25–0.30 |

### 22. Better context, accurate brief, weak valuation

**What improved.** Every filing figure in the brief is exact: iPhone $254.1B (+21%), Greater China +28%, Services $123.3B (+13%) with a 76.2% gross margin, total gross margin 48.8% vs 46.9%, R&D $45.8B (+32%), $85.8B buybacks, $15.7B dividends, Wearables flat at $35.6B, iPad flat, the April 30 2026 $100B authorization, $89.7B manufacturing obligations ($82.7B within 12 months), and the tariff countries. The news claims (Siri AI publisher deals, Claude on Apple Watch, the #12 hedge-fund ranking) trace to fetched articles. The production prompt check (19/20 facts present, QA sees the same) confirms the eval measures what the LLM really gets.

**QA now earns its place.** The first draft gave two fair-value ranges, and the $345 floor in one of them had no source. QA caught exactly that, the revision fixed only that, and the rating held: the fixes from #8–#11 work in a real run. It still lists a number it judged supported under `unsupported_numbers` (48.8%), the noise #8 noted.

**What's still weak:**
1. **The valuation is circular.** The fair-value range is "$351 (current price) to $361 (52-week high)". That's a description of where the stock trades, not a valuation, and it makes HOLD almost automatic. The pipeline has no valuation step (multiples vs history or peers, or a simple DCF), so the LLM falls back to the price. This is now the brief's biggest weakness.
2. **The headline number is missing.** Total net sales of $478.8B (+15%) is in the prompt but not the brief, which shows only yfinance's 3-year revenue CAGR (7.7%), a figure that understates this year. Half of the 19 facts given are unused (Mac, Americas, Products margin, opex, headcount, and the "why" behind Services, R&D and China).
3. **One date slip.** "Siri AI launched in Q4 FY2026", but the Reuters story is dated 30 Nov–1 Dec 2026, Apple's fiscal Q1 2027.

**Lesson.** Retrieval was the bottleneck, and fixing it fixed accuracy. The next bottleneck is analysis: what the LLM does with correct numbers. An answer-quality eval needs its own checks (headline figures present, a valuation that isn't anchored to the price), not just retrieval scores.

## 2026-12-02 (part 9) — Morgan Stanley: the executive-overview anchor holds up

A second bank tuning set: 20 questions on Morgan Stanley's 2025 10-K. The detector finds none of its Item headings, so its MD&A is located only by running headers (chunks 122–253), with reserved slots at its "Executive Summary" (127).

| | hit@5 | Reaches the LLM |
| --- | --- | --- |
| Morgan Stanley (tuning) | 70% | **75%** |

### 21. A fresh check of #20, and what's left is slot budget

**Result.** All 15 questions from the Executive Summary and segment write-ups (revenue, net income, EPS, ROE/ROTCE, efficiency ratio, CET1/SLR, segment revenues, expenses, provision, Equity revenues) reach the LLM. I had seen Morgan Stanley's *layout* when designing #20's anchor, but none of these questions, so this is a fair check that the anchor works beyond Goldman.

**The five misses** (Wealth Management client assets, deposits and cost of deposits; headcount; a liquidity sentence) are all inside the narrative and rank 3rd for some query (8th for the liquidity sentence). With 16 query slots, only each query's best chunk gets in. That's slot budget, not a bug, and more slots didn't pay on Apple or Microsoft (#12).

**Not reproduced.** JPMorgan's problem, a running-header run that starts after the executive overview, doesn't occur here. Morgan Stanley prints the header on every MD&A page.

## 2026-12-02 (part 8) — Goldman Sachs as bank tuning data; the fallback, fixed

#19 left the running-header fallback switched off, and the next variant needed bank tuning data that wasn't the held-out JPMorgan set. I wrote 20 questions on Goldman Sachs' 2025 10-K, a cross-reference filing like JPMorgan's. Its misses can be studied freely.

| Facts reaching the LLM | Goldman Sachs (tuning) | Apple | Microsoft | Costco | JPMorgan (held-out) |
| --- | --- | --- | --- | --- | --- |
| Before | 10% | 95% | 70% | 45% | 25% |
| After | **65%** | 95% | 70% | 45% | **30%** |

hit@5: Goldman 65% → 70%, JPMorgan 30% → 45%. Context stays ~8,300–8,500 tokens.

### 20. Anchor the reserved slots at the executive overview

**What the variants showed on Goldman.** All three scored 10%: the current behaviour (stub headings, so search the whole filing), the #19 fallback with reserved slots, and a cut-off-only fallback. So the MD&A's location wasn't the problem.

**Why.** About 12 of the 20 facts (net earnings, EPS, ROE, book value, revenue drivers, credit provision, expenses, efficiency ratio, capital returned, CET1) sit in three chunks of the MD&A's "Executive Overview". No query ranked those chunks above 20th, for the reason #14 found: a mixed summary matches no single topic. The #19 fallback reserved its slots at the run's first chunk (265), 20 chunks before the overview (285).

**Fix.** When the MD&A is found by running headers, the reserved slots start at the first "Executive Overview" or "Executive Summary" heading inside it. That's common in bank MD&As: Goldman's at chunk 285, and Morgan Stanley's "Executive Summary – Overview of Financial Results" at 127. **If there is no such heading, no slots are reserved**: without a confident anchor, reserved slots displaced better search results on Costco (#17) and JPMorgan (#19).

**The held-out check.** Before scoring, a structural check showed the anchor isn't found on JPMorgan: its detected run (372–512) apparently starts after the real overview. Under the new safeguard, JPMorgan therefore gets the cut-off-only behaviour, never scored before. Rule fixed in advance: adopt if JPMorgan stays at or above 25%. It went to 30%. Adopted, `RUNNING_HEADER_FALLBACK = True`.

**What's left.** JPMorgan's running-header run misses the start of its MD&A, so it gets no reserved slots, and its executive overview never reaches the LLM. Fixing that means understanding JPMorgan's page headers, which would turn the held-out set into tuning data. The next step needs another cross-reference bank as tuning data (Morgan Stanley or Citi), or a new held-out filing once JPMorgan is used.

**Lesson.** Diagnose on data you're allowed to look at. JPMorgan only said "worse"; Goldman showed exactly why, and the fix carried over.

## 2026-12-02 (part 7) — Finding the real MD&A in cross-reference 10-Ks: not adopted

#18 left cross-reference 10-Ks with no MD&A step and no narrative-only search. I built a fallback that finds the MD&A by its running page headers. It made search better on JPMorgan, but it cut what reaches the LLM, so by the rule set beforehand it ships switched off.

| JPMorgan (held-out) | hit@5 | Reaches the LLM |
| --- | --- | --- |
| Stubs detected, whole filing searched (#18) | 30% | 25% |
| Running-header fallback | 45% | **15%** |

### 19. Running headers find the MD&A, but the reserved slots hurt

**Idea.** Annual-report MD&As print "Management's discussion and analysis" as a page header, so the real MD&A is the longest dense run of chunks that mention it.

**Designed on other banks, not JPMorgan.** A survey of five bank 10-Ks found as many layouts: Bank of America has normal headings; Goldman Sachs has stubs like JPMorgan; Morgan Stanley and Citi have no Item headings the detector finds; Wells Fargo puts its MD&A in an exhibit. I built the rule on Goldman (stubs) and Morgan Stanley (no headings). Allowing gaps of up to 10 chunks between mentions, their MD&As come out as runs of 93 and 39 mentions; stray mentions elsewhere form runs of 8 or fewer. So the MD&A is the longest run with at least 15 mentions, and Item 8 is taken to start just after it.

**One look at JPMorgan's structure.** With a 6-chunk gap, JPMorgan's run was only 39 chunks long for a ~115-page MD&A. Annual-report layouts often print the section name on alternate pages only, so I widened the gap to 10, checking first that Goldman and Morgan Stanley were unaffected. I'm recording that this choice saw JPMorgan's layout (not its misses). The run then covered chunks 372–512, ending in the fair-value discussion that closes an MD&A, but starting in what reads like risk-management text: probably not the true start.

**Rule set before scoring:** keep the fallback if JPMorgan doesn't fall below 25%. It fell to 15%, though hit@5 rose 30% → 45%. Narrowing the search to the narrative helped search, but the 8 reserved "MD&A opening" slots went to mid-MD&A text and displaced better results, as they did on Costco (#17).

**Decision.** Not adopted. The code and its tests stay, behind `RUNNING_HEADER_FALLBACK = False`. The obvious next variant (use the fallback for the search cut-off but not the reserved slots) comes from JPMorgan's result, so testing it on JPMorgan would turn the held-out set into tuning data. It needs a question set on Goldman Sachs or Morgan Stanley first.

**Lesson.** Better search and better context are different things. A step can raise hit@5 and still lower what the model sees, if it spends fixed slots badly. Fix the rule first, and accept a "no".

## 2026-12-02 (part 6) — A bank as the fourth held-out filing

Costco had settled three decisions, so I added a fourth filing from a different kind of business: JPMorgan Chase's 2025 10-K. A bank has no gross margin or product sales; its thesis rests on net interest income, credit costs (provision, charge-offs, allowance) and capital (CET1, tangible book value). The 20 questions cover those. The filing is also ~1.4M characters, four times the tech 10-Ks.

| | Apple | Microsoft | Costco | JPMorgan (held-out) |
| --- | --- | --- | --- | --- |
| Question as query, hit@5 | 95% | 75% | 90% | 30% |
| Reaches the LLM | 95% | 70% | 45% | **25%** |

### 18. A cross-reference 10-K switched off the MD&A

**What went wrong.** The first score was 10% reaching the LLM, with 15% hit@5.

**Why.** JPMorgan files a *cross-reference* 10-K, a format many large banks use. Its "Item 7" and "Item 8" headings are stubs, both in one chunk (147 of 1,060), saying where in the annual report each section appears; the real MD&A comes later. The heading detection from #17 accepted the stubs, so the two structural steps did the opposite of their purpose. The MD&A step reserved 8 slots for the stub chunks, and the narrative-only search (#16) cut the filing off at chunk 147, excluding the entire MD&A.

**How it was found.** By following #17's lesson: checking where each structural step fired on the new filing before trusting its score. I didn't look at which questions missed.

**Fix.** A sanity rule that knows nothing about JPMorgan: a real MD&A spans many chunks (the shortest seen, Apple's, is 19), so if Item 8 starts fewer than 5 chunks after Item 7, the headings are stubs. Both steps then stand down: no reserved MD&A chunks, and search covers the whole filing. A test covers the stub layout, and the other three filings are unchanged.

**Result.** JPMorgan 10% → 25% reaching the LLM; hit@5 15% → 30%. That's the honest number for a bank right now. Even searching with the exact question finds under a third of the facts, against 75–95% elsewhere. Likely causes, none tested yet: four times as many chunks competing for each query, and a narrative made of many similar segment write-ups ("net income was … up …" once per business line).

**Held-out status.** JPMorgan is now the held-out set; Costco becomes tuning data (eval/README.md). JPMorgan has been scored twice, around one structural bug fix, and its misses haven't been read.

**Lesson.** Standard forms aren't standard. "Item 7" can be a 50-page section or a one-line pointer, so check a structural step's assumptions (here, that a section has length) before using it.

## 2026-12-02 (part 5) — Sharper queries, searched over the narrative only

One query per standard 10-K item an analyst pulls (revenue, segments, regions, margins, operating income, EPS, expenses, tax rate, cash flow, capex, buybacks, cash and debt, employees, operating metrics, risks), searched only over Items 1–7. Also a correction to #14: its MD&A step had never applied to Costco.

| | Apple | Microsoft | Costco (held-out) |
| --- | --- | --- | --- |
| Reaches the LLM, end of #15 (as recorded) | 90% | 65% | 45%* |
| Same settings, heading bug fixed | 90% | 65% | 30% |
| **Checklist queries, narrative only, 16 slots** | **95%** | **70%** | **45%** |
| Context tokens | ~7,100 → ~8,500 | ~7,000 → ~8,300 | ~7,000 → ~8,500 |

\* Not a valid figure: the MD&A step silently did nothing on Costco (see below).

### 16. Specific queries need a narrower haystack

**What went wrong first.** The 16 checklist queries did *worse* than the 8 broad ones over the whole filing: Microsoft fell from 65% to 40% at the same 12 slots. Printing where each query landed showed why. Segment, margin and operating-income queries all hit the same segment-accounting note. EPS hit the share-count note, and "number of employees" a stock-compensation note. With hybrid search, the long financial-statement notes win on keywords and drown out the MD&A sentences that state the year's figures.

**Fix.** `NARRATIVE_ONLY`: searches skip everything from the Item 8 heading on. That finds Item 8 the same way #14 finds Item 7, so it needed the heading detection fixed first (next section).

**Choosing, on Apple and Microsoft only:**

| Queries | Searched | Slots | Apple | Microsoft |
| --- | --- | --- | --- | --- |
| broad 8 | whole filing | 12 | 90% | 65% |
| checklist 16 | whole filing | 12 / 16 / 20 | 90% / 90% / 90% | 40% / 50% / 60% |
| checklist 16 | narrative | 12 / 16 / 20 | 80% / 95% / 95% | 65% / 70% / 70% |
| broad 8, control | narrative | 16 | 90% | 70% |

The control shows the checklist itself adds only one Apple fact over the broad queries at the same size. That was too thin to decide on, so the rule was fixed before scoring Costco: adopt it only if Costco gains at least 2 facts (10 points). Costco: 30% → 45%. Adopted.

**Cost.** ~1,400 more input tokens per run (~$0.005).

### 17. The MD&A heading was never found on Costco (correction to #14)

**What went wrong.** #14 reported Costco 25% → 35% from always including the MD&A opening. In fact the heading detection failed on Costco, so no MD&A chunks were added. All 20 slots went to search results, and the gain came from the bigger context alone. Microsoft's Item 8 heading wasn't found either.

**Why.** Filings write headings differently. Costco uses an em dash ("Item 7—Management's"), and Microsoft's HTML splits words with stray spaces ("FINANCIAL STATE MENTS"). A looser pattern brings a new trap: Costco's risk factors quote the heading as a cross-reference ('see "Item 7-Management's Discussion…"').

**How it was found.** While building the Item 8 check, by printing each filing's detected heading positions. Costco's MD&A came back empty.

**Fix.** One heading pattern for any item: it accepts "." or dashes after the number, any apostrophe, and stray spaces inside words; it skips table-of-contents entries (the next item follows within 200 characters) and quoted cross-references. Tests cover each case. All three filings now resolve: Item 7 / Item 8 at chunks 116 / 135 (Apple), 128 / 177 (Microsoft) and 73 / 103 (Costco).

**What it means.** With the MD&A step actually working, Costco scored 30%, not 45%. On Costco the 8 reserved chunks displaced search results that did better. #16 recovers the 45%, this time from a configuration that does what it says.

**Lesson.** A step that silently does nothing looks the same as a step that works. Log or test that each structural step actually fired on every eval filing, not just that the score moved.

### Held-out budget

Costco has now settled three decisions (#14, #15, #16), by score only. Its misses are still unexamined, but each decision fits the settings to it a little. Add a fourth filing (a bank: no gross margin, net interest income instead) before the next tuning round.

## 2026-12-02 (part 4) — Hybrid search: embeddings + BM25

Search with the exact question found only 55% of Costco's facts in the top 5, so search itself had become the limit. Each query now runs two searches: the embedding search, and BM25 keyword scoring over the same chunks. The two top-20 lists are merged with reciprocal rank fusion.

| | Apple | Microsoft | Costco (held-out) |
| --- | --- | --- | --- |
| Search with the question, hit@5: embeddings | 75% | 65% | 55% |
| hit@5: hybrid | **100%** | **70%** | **90%** |
| Reaches the LLM: embeddings | 95% | 60% | 35% |
| Reaches the LLM: hybrid | 90% | **65%** | **45%** |
| Context tokens | ~7,100 | ~7,000 | ~7,000 |

### 15. Keywords find what a small embedding model blurs

**Problem.** The local embedding model (all-MiniLM-L6-v2, 384 dimensions) captures roughly what a chunk is about, but not exact terms. "Membership fee", "renewal rate" or "Azure" in a question didn't reliably pull the one chunk that contains them, especially number-heavy table chunks whose embeddings are mostly noise.

**Fix.** A small Okapi BM25 in `retriever.py`, with no new dependency. Numbers are kept whole ("5,907" → "5907") and stopwords dropped. The index is built from the stored chunks on first use and cached. For each query the top 20 from each method are merged by reciprocal rank fusion (k = 60), and the per-query `top_k` is kept as before.

**Choosing the BM25 weight, on Apple and Microsoft only:**

| BM25 weight | Apple: hit@5 / reaches LLM | Microsoft: hit@5 / reaches LLM |
| --- | --- | --- |
| off | 75% / 95% | 65% / 60% |
| 0.3 | 90% / 90% | 70% / 60% |
| 0.5 | 100% / 90% | 70% / 65% |
| 0.7 | 100% / 85% | 70% / 65% |
| 1.0 | 100% / 85% | 70% / 65% |

On the pipeline score, 0.5 tied embeddings-only across the two tuning filings (155 points each), while searching was clearly better. With a tie, I set the rule before scoring Costco: adopt it if Costco doesn't fall below 35%. Costco went 35% → 45%, and its hit@5 55% → 90%.

**Why the pipeline gains less than search.** The pipeline queries are generic ("revenue by reportable segment and geographic region"), and BM25 on generic words rewards chunks that just repeat them. That's why Apple lost a point of context (95% → 90%) while every question-style search improved. Search can now find the facts; the queries asking for them are the weak link.

**Lesson.** Measure search and the pipeline separately. A better search engine helps only as much as the questions you put to it. And when the tuning data can't separate two options, decide the rule first, then let the held-out set decide.

## 2026-12-02 (part 3) — Always include the opening of MD&A

Most 10-Ks open MD&A (Item 7) with the year's summary: highlights, the headline results table, revenue by segment or product. On the tuning filings that is where many missed facts sit: Microsoft's highlights begin ~1.9k characters after the Item 7 heading, Apple's net-sales and product tables ~5–6k after. So instead of hoping a query matches them, the retriever now finds the MD&A heading and always passes its first chunks to the thesis agent.

| | Apple | Microsoft | Costco (held-out) |
| --- | --- | --- | --- |
| Before (12 query chunks) | 75% | 50% | 25% |
| After (8 MD&A + 12 query chunks) | **95%** | **60%** | **35%** |
| Context tokens | 4,200 → 7,000 | 4,200 → 7,000 | 4,150 → 7,000 |

### 14. Position beats similarity for the summary section

**Problem.** The summary at the start of MD&A is dense with exactly the figures a thesis needs, but its chunks mix many topics, so no single query ranks them first (the same blur as in #5).

**Fix.** `retriever.mda_opening_chunks` finds the Item 7 heading in the body. The table-of-contents entry for the same heading is followed by "Item 7A" and is skipped. It returns the next chunks in filing order, ranked ahead of every query so they always get a slot. No reindex was needed, since every chunk already stores its position. The eval's search-with-the-question measure (hit@k) leaves them out, so it still measures search alone.

**Choosing the size, on Apple and Microsoft only:**

| MD&A chunks | Total chunks | Apple | Microsoft |
| --- | --- | --- | --- |
| 0 | 12 | 75% | 50% |
| 4 | 12 (taken from queries) | 50% | 60% |
| 8 | 12 (taken from queries) | 70% | 20% |
| 4 | 16 | 75% | 60% |
| 8 | 20 | 95% | 60% |
| 0, control | 20 query chunks | 75% | 55% |

Taking slots from the queries made things worse: the queries still find what the opening doesn't cover (buybacks, liquidity, risks). Adding the opening on top helped, and the control shows it isn't just more context: 20 query chunks at the same token count gave 75% and 55%.

**Held-out check.** Costco was scored once, after the setting was fixed: 25% → 35%. Its misses weren't examined, so it stays held-out.

**Cost.** ~2,800 more input tokens per run, about $0.01.

**Lesson.** Some information is found by where it sits, not what it says. Documents with a standard structure let you skip search for the parts you always need.

## 2026-12-02 (part 2) — A clean held-out filing: Costco

Microsoft stopped being a clean test once I used its misses to reword the queries (#12). I wrote a third 20-question set from Costco's FY2026 10-K (filed 2026-10-07). It's a retailer with its own measures (comparable sales, membership fees, renewal rates, warehouse count). I scored it once, with nothing changed, and looked only at the summary scores.

| | Apple | Microsoft | Costco |
| --- | --- | --- | --- |
| Role | tuning | tuning (was held-out) | **held-out** |
| Evidence survives cleaning | 100% | 100% | 100% |
| Question as query, hit@5 | 75% | 65% | 55% |
| Reaches the LLM | 75% | 50% | **25%** |
| Context tokens | ~4,200 | ~4,200 | ~4,150 |

### 13. The honest number is 25%, not 75%

**What it shows.** The scores fall in step with how much each filing shaped the settings: 75% on the filing they were tuned on, 50% on the one whose misses were studied, 25% on one never seen. The clean held-out score is the number that predicts a new ticker, and it means the thesis agent sees about a quarter of the filing facts an analyst would want.

**Did #12's neutral wording generalise?** It did no harm: old and neutral queries both score 25% on Costco. But it didn't help either, since Costco also says "net sales". So the 40% → 50% gain on Microsoft fixed Microsoft's wording, not retrieval in general.

**Why this matters for the next change.** Even searching with the exact question finds only 55% of Costco's facts in the top 5, so better query wording alone has a low ceiling. The structural ideas from the open questions (always include the MD&A highlights and summary tables, hybrid keyword + vector search) are the next candidates. Each will be judged by its Costco score, without studying Costco's misses.

**Lesson.** Every look at a test set's failures turns it into training data. Keep at least one set you only ever score, and report that number, not the best one.

## 2026-12-02 — Testing the RAG settings on a held-out filing

The retrieval settings were tuned on 20 questions about Apple's 10-K, and the DEVLOG flagged that the 75% needed confirming on another company. I wrote a second 20-question set from Microsoft's FY2026 10-K (filed 2026-07-29) and scored it without changing anything first.

| | Apple (tuning set) | Microsoft (held-out) |
| --- | --- | --- |
| Evidence survives cleaning | 100% | 100% |
| Question as query, hit@5 | 75% | 65% |
| Reaches the LLM, before | 75% | **40%** |
| Reaches the LLM, after neutral queries | 75% | **50%** |
| Context tokens | ~4,200 | ~4,200 |

### 12. The "company-agnostic" queries were written in Apple's words

**What went wrong.** On Microsoft only 40% of facts reached the thesis agent, against 75% on Apple.

**Why.** Cleaning and embeddings held up: searching with the question itself still found 65% of the evidence in the top 5. The loss was in the fixed pipeline queries, which were meant to be company-agnostic but used Apple's vocabulary. "Net sales by product category" matched a sales-and-marketing expense paragraph, because Microsoft reports "revenue" by segment. "Gross margin… for products and services" matched boilerplate about how costs are allocated to segments.

**How it was found.** By printing the 12 chunks each query put in front of the LLM for Microsoft, next to the questions that missed.

**Fix.** I reworded the queries in neutral terms ("revenue or net sales by product, service or segment", "gross margin and gross margin percentage") and scored every variant on both filings:

| Variant | Apple | Microsoft |
| --- | --- | --- |
| Original queries, 12 chunks | 75% | 40% |
| Neutral wording, 12 chunks | 75% | 50% |
| + a "summary of financial results" query | 55% | 50% |
| + a "highlights of the fiscal year" query too | 50% | 50% |
| Any of the above at 16 chunks | 75% | 40–50% |

Extra queries made things worse: with 12 slots shared round-robin, each new topic pushes out another topic's best chunk. More chunks didn't help either. I kept only the neutral wording.

**Result.** Microsoft 40% → 50%, Apple unchanged at 75%, same token budget. Still missing on Microsoft: the MD&A summary table (operating income, net income, EPS), the highlights bullets (Microsoft Cloud $214.4B, RPO $678B, Azure +41%, cloud gross margin 66%), cash from operations, headcount and the AI-capex risk.

**Lesson.** A held-out set tests the words you chose as well as the numbers you tuned. And it can be used only once: having now read Microsoft's misses, any further tuning would fit Microsoft the way the old queries fit Apple. The next change needs a fresh held-out filing.

## 2026-12-01 (part 2) — A QA step that can actually check the brief

After the RAG fixes I ran the pipeline for real on AAPL. The brief now quoted the current 10-K correctly (8 of 9 filing figures exact), but the run exposed four problems in the QA loop: QA couldn't verify most numbers, a rejected brief was saved as if it had passed, the revision cap was off by one, and the rating flipped during a revision.

| | Before | After |
| --- | --- | --- |
| Sources QA sees | 5 metrics, thesis, news themes | price, all metrics, news articles, 10-K excerpts, sentiment |
| Real 10-K / news figures | looked invented to QA | ~30 traced to their source |
| Real invention ("2.2B+ installed base") | caught partly by luck | the only number flagged |
| Brief QA rejected | saved with no warning | warning banner + `qa_status` |
| Revision rounds allowed | 1 (README said 2) | 2 |
| Revision | rewrote the thesis; BUY → HOLD | edits the previous thesis; rating changes logged |

Verified with one real QA call (~$0.04) on the brief that had failed. Tests: 24 → 36, none using the API. Not yet verified with a full real run: whether revisions now keep the rating stable.

### 8. QA couldn't see the sources it was checking

**What went wrong.** QA failed the brief for "invented numbers". Some were real figures from the 10-K ($85.8B buybacks, 76.2% Services gross margin); one was a genuine invention, "2.2B+ installed base", which appears in no source.

**Why.** QA received only 5 of the computed metrics, the thesis JSON and the news themes. It never saw the 10-K excerpts, the news articles, the price data or metrics like EV/EBITDA and FCF yield. So it couldn't tell a real filing figure from a made-up one, and it treated the LLM-written thesis as a "source of truth".

**How it was found.** By checking each 10-K figure in the brief against the filing text (8 of 9 exact), then reading what the QA prompt actually contained.

**Fix.** A shared `src/agents/evidence.py` formats every source once; the thesis agent and QA both use it, so QA sees exactly what the thesis was built from (a test checks they see identical 10-K excerpts). QA's prompt now spells out what counts as supported: the number appears in a source, allowing for rounding and unit changes, or it is correct simple arithmetic on source numbers. The thesis is marked as LLM-written, not a source. QA also returns `unsupported_numbers`, so its verdicts can be audited.

**Result.** Re-running only QA on the failed brief: it flagged "2.2B+ installed base" and nothing else, traced about 30 real figures to their sources, and checked the brief's arithmetic ("within 2% of the 52-week high" = 1.89%). It also put two numbers it had judged *supported* into `unsupported_numbers`; I tightened that field's description.

**Lesson.** A checker is only as good as its evidence. If the reviewer sees less than the author, it raises false alarms and misses real errors in the same pass.

### 9. A rejected brief looked like an approved one

**What went wrong.** QA rejected both versions of the brief, the revision cap ended the run, and the report was saved with no sign that it had failed review.

**Why.** The router simply ended the graph when the cap was reached; nothing recorded or showed the final verdict.

**Fix.** A new `finalize_report` node that every route ends at. It sets `qa_status`, and if QA never passed the brief it puts a warning banner at the top listing the failed criteria and unsupported numbers. The CLI prints whether QA approved the brief, and the dashboard shows the banner.

**Lesson.** A safety limit that stops a loop must also say it stopped. Otherwise "gave up" and "succeeded" produce the same output.

### 10. The revision cap was off by one

**What went wrong.** `MAX_REVISIONS = 2`, and the README promised 2 revisions, but the pipeline only ever made 1.

**Why.** `revision_count` counts QA rejections, not revisions done. The router stopped when the count reached 2, which happens at the second rejection, after only one revision.

**Fix.** Allow another revision while `revision_count <= MAX_REVISIONS`: up to 2 revision rounds and 3 QA passes. Also removed a dead route to `writer_agent`, which isn't a graph edge. A whole-graph test with always-failing QA checks it stops after exactly 3 passes.

**Lesson.** Name counters for exactly what they count, and test loop limits at the boundary.

### 11. The rating flipped during a revision

**What went wrong.** The first QA pass only asked for one missing news theme to be mentioned. After the revision, the recommendation had changed from BUY to HOLD.

**Why.** A revision re-ran the thesis agent from scratch with QA's notes attached. It never saw its previous thesis, so it re-derived the whole view and landed somewhere else.

**Fix.** A revision now gets the previous thesis and is told to fix only QA's issues and keep the recommendation and conviction unless QA showed they are unsupported. If the rating still changes, the run records it in `errors`.

**Lesson.** An LLM asked to "do it again" will give a different answer. To get a targeted fix, give it the previous output and ask for an edit.

## 2026-12-01 — From silently wrong to measured and fixed

I came back to this project four months after building it. Data drift had broken the metrics, the news and the SEC filing without a single crash. I fixed those, then built a free retrieval eval, which showed that **0%** of 20 checked 10-K facts reached the LLM. Two measured fixes raised that to **75%**.

- Pull requests: [#1](https://github.com/Preussens/equity-research-agent/pull/1) (data drift, `--mock-llm`, SEC refresh), [#2](https://github.com/Preussens/equity-research-agent/pull/2) (plotly), and `feat/eval-set` (eval + two RAG fixes)
- Tests: 16 → 24
- A real AAPL run costs about $0.07–0.09

| Metric (20 AAPL FY2026 10-K questions) | Start | Now |
| --- | --- | --- |
| Facts surviving text cleaning | 75% | 100% |
| hit@5 (search with the question) | 45% | 75% |
| Facts reaching the LLM | 0% | 75% |

## Problems and solutions

Seven problems, in the order I found them.

### 1. yfinance data drift: wrong metrics, no errors

**What went wrong.** The analytics step reported revenue growth as `NaN`, and ROIC, P/S and interest coverage as empty for every stock. The pipeline still ran and produced a brief, so nothing looked broken.

**Why.** yfinance changed in four ways since June:

- It now returns five years of financials, with the oldest year blank (NaN). The growth calculation started from that blank year, so the result was NaN.
- Equity was renamed from "Total Stockholder Equity" to "Stockholders Equity", so ROIC never found it.
- The code had always used the wrong P/S key (`TrailingTwelveMonths` instead of `Trailing12Months`).
- Interest expense is now reported as a positive number, but the code only accepted negative ones.

**How it was found.** By running the data and analytics steps on live AAPL data and reading the output, not just checking that the run succeeded. All 16 unit tests passed, because they used hand-made sample data in the old format.

**Fix.** Treat NaN as missing; look up equity under both names; use the correct P/S key; accept interest expense of either sign. Growth now always spans the latest three years, not the whole range.

**Result.** AAPL revenue growth reads 7.7% (checked by hand: (478.8 / 383.3)^(1/3) − 1), ROIC 69.3%, P/S 10.7x.

**Lesson.** Tests built on invented data can't catch drift in real data. Check real outputs, and treat free APIs as unstable.

### 2. News sources failing silently

**What went wrong.** The news feeding the sentiment step was a mix of untranslated, unrelated and fake items:

- **Translation.** Chinese and Thai headlines reached the LLM untranslated.
- **Sina (Chinese news).** When no headline mentioned the company, the code filled the gap with 5 random market headlines, so AAPL's "sentiment" came from Chinese property news.
- **Settrade (Thai news).** For non-Thai stocks it returned a website menu link ("Investment news") as if it were an article.
- **Tavily (English news).** It returned months-old earnings pages, quote pages, and entries from Tavily's own company directory, two of them unrelated firms that happen to be called "AAPL".

**Why.** Every source caught its own errors and returned something, so nothing ever failed loudly. Google now serves a CAPTCHA page to scripted translation requests, and that error was swallowed. Sina's padding was a design choice that hid "no data". The Tavily search had no date limit and no news-only filter.

**How it was found.** By printing the actual headlines and the translation result for each item, then probing each source directly (Google redirected to its "sorry" CAPTCHA page; the SET API returned 403).

**Fix.** A MyMemory fallback when Google fails. Sina returns only company-related items and reports "no related news" otherwise. Settrade keeps only links tied to the ticker. Tavily searches news only, within the 30 days before `--date`, and drops undated results.

**Result.** AAPL gets 8 recent, relevant English articles. Unrelated foreign news no longer reaches the sentiment step.

**Lesson.** "No data" is better than wrong data. A component that hides its failures makes the whole system untrustworthy.

### 3. A year-old 10-K inside a current report

**What went wrong.** The first real AAPL brief quoted Services revenue of $109.2B and a 36.1% products margin. Those are fiscal 2025 figures, mixed in with fiscal 2026 prices and news, and nothing in the brief said so.

**Why.** The pipeline downloaded the 10-K once (in June) and then only checked whether *any* index existed for the ticker, never whether it was current. It also stored the run date as the "filing date", so the index couldn't tell how old its filing was.

**How it was found.** By checking figures in the real brief against Apple's results, then comparing the indexed filing with EDGAR's latest 10-K (filed 2026-11-03).

**Fix.** Each run makes a free metadata call to EDGAR for the latest 10-K filed on or before `--date`. If its filing number differs from the indexed one, the index is rebuilt. The old index is only deleted after the new filing has downloaded. The real filing date goes into the index and into the prompt.

**Result.** AAPL re-indexed to the November 2026 10-K. A `--date 2026-06-22` run correctly picks the October 2025 filing, so a backdated analysis can't see a filing from its future.

**Lesson.** Every cache needs a way to know it is stale. In finance, every data source also needs an "as of" date, or backtests quietly use future information (lookahead bias).

### 4. Text cleaning that invented numbers

**What went wrong.** A quarter of the 10-K facts never made it into the search index. Worse, some numbers came out wrong but believable: Apple's products gross margin row, "39.3% 36.8% 37.2%", became "39. 2 %". That reads as 39.2%, but the true figure is 39.3%; the "2" came from 2024's 37.2%.

**Why.** The HTML-to-text cleaner split the whole filing on every "." and threw away any piece shorter than 40 characters, to remove "table artifacts". A decimal point is a ".", so every decimal number was cut in two. Short pieces like "3% 36" were deleted, and what was left joined up into new numbers. It also left HTML codes such as `&#8217;` undecoded.

**How it was found.** While writing the eval questions, I searched the cleaned text for known facts and saw "$ 85. The Company" where the filing says "$85.8 billion". The eval then measured it: only 75% of facts survived cleaning.

**Fix.** A new cleaner that removes only what isn't content: script and style blocks, and the hidden inline-XBRL data block. It decodes every HTML code and never splits or drops text. Each index records a version number, so indexes built by the old cleaner are rebuilt automatically.

**Result.** 100% of facts survive cleaning, and the margin row reads "39.3% 36.8% 37.2%". Four tests lock this in (`tests/test_sec_cleaning.py`).

**Lesson.** In RAG, extraction is the foundation: no retrieval trick can recover text the cleaner destroyed. Read the extracted text by eye, and never delete content to make it look tidier.

### 5. The LLM saw almost none of the 10-K

**What went wrong.** Even after the cleaning fix, **0 of 20** checked facts reached the thesis agent. What it actually received was a balance-sheet fragment, two pieces of generic risk boilerplate, the forward-looking-statements disclaimer, and one revenue table without growth rates.

**Why.** Three causes stacked up:

1. **Vague queries.** Searches like "forward looking guidance outlook" match boilerplate that appears in every 10-K, not the facts a thesis needs.
2. **Chunks too big.** 3,000-character chunks mixed several tables together. One chunk held 11 of the 20 facts, yet ranked only third for "net sales by product category": an embedding of mixed content matches no single topic well.
3. **Too little context, badly chosen.** The thesis agent got only the top 5 chunks by score, each cut to 400 characters. Ranking by score let boilerplate that loosely matched several queries take every slot.

**How it was found.** The eval's "reaches LLM" score was 0%. Printing the five excerpts showed it was real, not a bug in the eval.

**Fix.** I tested one change at a time (an ablation):

| Change | Facts reaching the LLM | Context tokens |
| --- | --- | --- |
| Original | 0/20 | ~500 |
| Whole chunks instead of 400 chars | 1/20 | ~3,700 |
| + Queries phrased like 10-K sections, one per thesis topic (5 chunks) | 5/20 | ~3,600 |
| + Chunks 1,500 chars instead of 3,000 (8 chunks) | 10/20 | ~2,800 |
| + 12 chunks, each query's best match first | 15/20 | ~4,200 |

The queries use standard 10-K wording that fits any company, not wording from the eval questions. The eval and the thesis agent share one selection function (`retriever.select_context_chunks`), so the score always matches what the LLM sees.

**Result.** 75% of facts reach the LLM, for about 4,200 tokens of filing context (~$0.01–0.02 extra per run). The product-sales table (iPhone, Services, Mac) is still missed.

**Lesson.** Change one thing at a time to learn what actually helped: here, query wording and chunk size did nearly all the work. Because the settings were chosen on these same 20 questions, the 75% needs confirming on a held-out filing.

### 6. The eval scored a stale index

**What went wrong.** After switching to 1,500-character chunks, the eval reported only 30% of facts reaching the LLM, with ~8,800 tokens of context. Both numbers were wrong: it was still scoring the old 3,000-character index.

**Why.** To avoid rebuilding its index on every run, the eval named its index after a fingerprint of the cleaned text. Changing the chunk size doesn't change the text, so the fingerprint stayed the same and the old index was reused: the very problem the fingerprint was meant to prevent.

**How it was found.** The token count didn't add up: 8,755 tokens is 12 chunks of 3,000 characters, not 1,500. Comparing with the separate ablation script, which built fresh indexes, confirmed the mismatch.

**Fix.** The fingerprint now covers everything that shapes the index: the cleaned text, chunk size, overlap and index version. Outdated eval indexes are deleted automatically.

**Result.** The rerun matched the ablation exactly: 75% of facts reach the LLM, ~4,200 tokens.

**Lesson.** Evals can be wrong too. Sanity-check the numbers around the score (token counts, chunk counts), and cross-check a surprising result with an independent method before believing it.

### 7. Setup and repo problems

Smaller issues, each easy to fix once spotted, but each would have tripped up anyone cloning the project.

- **Folder not connected to GitHub.** The local copy was a ZIP download, so no change was tracked. *Fix:* linked the folder to the GitHub repo in place, then worked on branches with pull requests so each change is reviewed before it reaches `main`.
- **Commits credited to nobody.** The earlier commits used git's placeholder author, so GitHub didn't count them as mine. *Fix:* set my GitHub username and private noreply email for this repo.
- **Dashboard crashed on a fresh install.** `streamlit_app.py` imports plotly, but plotly was never listed as a dependency; it only worked before because it was installed by hand. *Fix:* added it to `pyproject.toml`.
- **Crashes on Windows.** Printing ⚠ or Chinese text, or saving a report containing →, failed because Windows defaults to an old text encoding (cp1252). *Fix:* force UTF-8 for console output and report files.
- **Generated data in git.** The ChromaDB vector store was committed and grew from 2.7 MB to 4.8 MB on one rebuild. *Fix:* removed from git and ignored; it rebuilds itself on first run.

**Lesson.** A project isn't reproducible until a fresh clone installs and runs. Declare every dependency, keep secrets and generated files out of git, and test on the platform you actually use.

## Learning outcomes

The biggest lesson: passing tests and a clean run proved nothing. Every serious bug here was silent, and only measuring against known answers exposed it.

| Lesson | Where it showed up | Takeaway |
| --- | --- | --- |
| Silent failures do more damage than crashes | NaN growth, empty ROIC, untranslated news, a stale 10-K: no errors, just wrong output | Check outputs, not just whether code runs. Prefer "no data" over wrong data, and log why. |
| External data drifts | In 4 months yfinance renamed fields, padded years with NaN and flipped a sign | Test assumptions against real samples; treat free APIs as unstable. |
| Measure before fixing | The eval found 0% of facts reached the LLM; nobody would have guessed | Build a small ground-truth set first; it turns opinions into numbers. |
| Score each pipeline stage separately | Cleaning, retrieval and context failed for different reasons | A single end-to-end score hides where the loss is. |
| Text extraction is the base of RAG | Splitting on "." turned 39.3% into a wrong but plausible number | Check extracted text by eye; never drop content to "clean" it. |
| Ablation: change one thing at a time | Query wording 1 → 5 of 20; chunk size 5 → 10; more context 10 → 15 | Know which change earned the gain. |
| Chunk size shapes embeddings | 3,000-char chunks mixing three tables matched no query well | Smaller, topic-coherent chunks; section-aware chunking is next. |
| Ranking by score crowds in boilerplate | Generic risk text and disclaimers took the top 5 slots | Give each query a slot (round robin) so every topic is represented. |
| Caches go stale | The pipeline kept a June 10-K; the eval once scored an old index | Version or fingerprint every cache by what built it. |
| One source of truth for eval and production | Eval and thesis agent share the same selection code | An eval that copies production logic drifts from it. |
| Don't overfit to your eval | Chunk settings were picked on the same 20 questions | Keep a held-out set (another company) to confirm gains. |
| Point-in-time correctness | A past `--date` could see a later 10-K, and still sees today's yfinance data | Every source needs an "as of" date to avoid lookahead bias. |
| Test cheaply first | `--mock-llm`, free EDGAR metadata calls, local embeddings | Spend API money only once the free checks pass. |
| Repo hygiene | ZIP copy, placeholder author, undeclared plotly, committed vector DB | Clone, branch, PR; declare every dependency; never commit secrets or generated data. |

## Open questions

- [x] Does 75% hold on a held-out filing from another company? No: 40% on Microsoft, 50% after neutral query wording (#12).
- [x] Do the highlights bullets and summary table at the top of MD&A need section-aware retrieval? Yes (#14): always including the MD&A opening took Costco 25% → 35%.
- [x] Hybrid BM25 + vector search (#15): Costco hit@5 55% → 90%, reaching the LLM 35% → 45%.
- [x] Would more specific, company-agnostic queries close the search/pipeline gap? Only when searched over the narrative (#16): Costco 30% → 45%. The gap (90% vs 45%) remains.
- [ ] Should the MD&A opening reserve fewer chunks? On Costco it displaced better search results (#17).
- [x] Which third filing is the next held-out set? Costco FY2026 (#13): 25% reaches the LLM.
- [x] A bank 10-K as a fourth held-out set (#18): JPMorgan, 25% reaching the LLM.
- [x] For cross-reference 10-Ks, can the real MD&A be found by its running headers? Found roughly, but it cut JPMorgan's context score 25% → 15%; off (#19).
- [x] Goldman Sachs question set as bank tuning data (#20): fallback with executive-overview anchor; GS 10% → 65%, JPMorgan 25% → 30%.
- [ ] Why does the running-header run on JPMorgan start after its executive overview? Needs another cross-reference bank (Morgan Stanley, Citi) as tuning data, or a fresh held-out set before JPMorgan is studied.
- [ ] Bank of America's Item 7 is detected at chunk 11 of 792, which looks like a cross-reference index rather than the MD&A. Check before using BAC.
- [ ] Why does search with the exact question find only 30% on JPMorgan? Filing length, or many look-alike segment write-ups?
- [ ] Why does the product-sales table (iPhone, Services, Mac) still miss every query?
- [x] Does more 10-K context make the brief better? Yes for accuracy (13/13 filing figures exact, #22). The brief uses only 10 of the 19 facts it gets, and its valuation is circular.
- [ ] Add a valuation step (multiples vs 5-year history or peers, or a simple DCF) so fair value isn't anchored to the current price.
- [ ] Answer-quality checks for the brief: headline revenue/EPS present, every figure traced, fair value not equal to the price range.
- [x] Would hybrid BM25 + vector search fix number-heavy tables that embeddings rank poorly? Largely yes for search (#15).
- [ ] Can I explain cosine similarity, chunk overlap and hit@k without notes?
