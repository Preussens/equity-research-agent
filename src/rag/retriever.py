# src/rag/retriever.py

"""
ChromaDB vector store for SEC filing chunks.

Architecture decisions:

1. Persistent local store (not in-memory)
   - Chunks are stored in data/chroma_db/ between runs
   - Re-indexing only happens when a new filing is available
   - Development runs are instant after first index

2. One collection per ticker
   - Isolates AAPL chunks from DBS chunks
   - Allows per-ticker deletion/re-index without affecting others

3. Embedding model: ChromaDB default (all-MiniLM-L6-v2)
   - Runs locally, no API key needed
   - 384-dimensional embeddings, fast on CPU
   - Good enough for semantic search over financial text
   - Trade-off vs OpenAI embeddings: slightly lower quality,
     but zero cost and no latency for embedding calls

4. Query strategy:
   - We run multiple targeted queries per analysis
     (one per key topic: risk factors, revenue, competition)
   - Deduplicate by chunk_id before returning
   - Return top-k most relevant chunks across all queries
"""

from __future__ import annotations

import math
import re

from pathlib import Path
from typing import Optional
import chromadb
from chromadb.config import Settings


CHROMA_DB_PATH = Path(__file__).parent.parent.parent / "data" / "chroma_db"
CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)

# How many chunks to retrieve per query
DEFAULT_TOP_K = 3

# Bump whenever text cleaning (sec_fetcher._clean_html) or chunking
# (chunker.py) changes: indexes built with an older version are rebuilt.
INDEX_VERSION = 3

# Original generic queries (kept for comparison in the eval)
LEGACY_ANALYSIS_QUERIES = [
    "revenue growth drivers and business segments",
    "risk factors competition regulatory",
    "management discussion operating results margins",
    "liquidity capital resources debt obligations",
    "forward looking guidance outlook",
]

# One query per standard item an equity analyst pulls from a 10-K, worded the
# way any filer reports it (DEVLOG #16). They must be searched over the
# narrative only (NARRATIVE_ONLY): over the whole filing, specific terms like
# "effective tax rate" or "number of employees" land in the financial-statement
# notes instead of MD&A.
ANALYSIS_QUERIES = [
    "total revenue or net sales and percentage change from prior year",
    "revenue by product line, service or reportable segment",
    "revenue by geographic region",
    "gross margin and gross margin percentage",
    "operating income and operating margin",
    "net income and diluted earnings per share",
    "research and development, sales and marketing, general and administrative expenses",
    "effective tax rate",
    "factors that drove the change in revenue compared with the prior year",
    "net cash provided by operating activities",
    "capital expenditures and purchases of property and equipment",
    "share repurchases and dividends paid",
    "cash, cash equivalents, investments and debt",
    "number of employees",
    "key operating metrics such as customers, subscribers, members, units or locations",
    "risk factors competition regulation",
]

# What the thesis agent receives from the filing (see select_context_chunks):
# the MD&A opening chunks plus 16 query results, 24 x 1500 chars ≈ 8.5K tokens.
# MD&A opening chosen in DEVLOG #14, queries and slots in #16. Facts reaching
# the LLM: Apple 95%, Microsoft 70%, held-out Costco 45%.
MDA_OPENING_CHUNKS = 8      # first chunks of the MD&A body, always included
QUERY_CHUNKS = 16           # best search results, one query's best match at a time
CONTEXT_CHUNKS = MDA_OPENING_CHUNKS + QUERY_CHUNKS   # chunks passed to the LLM
CONTEXT_CHARS = None        # per-chunk character cap; None = whole chunk

# The opening of MD&A (Item 7) is where most 10-Ks put the year's summary:
# highlights, the headline results table, revenue by segment or product. These
# chunks are added ahead of the query results, so they always get a slot.

def _heading_pattern(item: str, title: str) -> re.Pattern:
    """
    A 10-K item heading, tolerant of how filings write it: "Item 7." or
    "Item 7—", any apostrophe, and words broken up by stray spaces from the
    HTML ("FINANCIAL STATE MENTS").
    """
    def word(w: str) -> str:
        return r"\s?".join(re.escape(ch) for ch in w)
    words = r"\W{0,3}\s*".join(word(w) for w in title.split())
    return re.compile(rf"item\s*{item}\s*[.:\-\u2013\u2014]?\s*{words}", re.IGNORECASE)


# The Item 7 heading in the body. The table-of-contents entry for the same
# heading is followed by a page number and "Item 7A", so it is skipped, as is
# a quoted cross-reference ('see "Item 7-Management's Discussion..."').
_MDA_HEADING = _heading_pattern("7", "management s discussion and analysis")
_TOC_AFTER_HEADING = re.compile(r"item\s*7a", re.IGNORECASE)

# Search only the narrative part of the filing (Items 1-7), not the financial
# statements and notes (Item 8 onward): the notes are long and dense with the
# same keywords, so they outrank the MD&A sentences that state the year's figures.
NARRATIVE_ONLY = True
_ITEM8_HEADING = _heading_pattern("8", "financial statements and supplementary data")
_TOC_AFTER_ITEM8 = re.compile(r"item\s*9", re.IGNORECASE)


def get_collection(ticker: str) -> chromadb.Collection:
    """
    Get or create a ChromaDB collection for a ticker.
    Collection name is lowercase ticker (ChromaDB requirement).
    """
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    collection_name = f"sec_{ticker.lower().replace('.', '_')}"
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"ticker": ticker, "hnsw:space": "cosine"},
    )
    return collection


def index_chunks(ticker: str, chunks: list[dict]) -> int:
    """
    Store chunks in ChromaDB. Skips chunks already indexed (by chunk_id).
    Returns number of chunks newly added.
    """
    if not chunks:
        return 0

    collection = get_collection(ticker)

    # Check which chunk_ids already exist
    existing = set()
    try:
        existing_ids = collection.get(
            ids=[c["chunk_id"] for c in chunks]
        )["ids"]
        existing = set(existing_ids)
    except Exception:
        pass

    new_chunks = [c for c in chunks if c["chunk_id"] not in existing]

    if not new_chunks:
        print(f"[retriever] {ticker}: all {len(chunks)} chunks already indexed")
        return 0

    # Add to ChromaDB
    collection.add(
        documents=[c["text"] for c in new_chunks],
        ids=[c["chunk_id"] for c in new_chunks],
        metadatas=[
            {
                "ticker": c["ticker"],
                "form_type": c["form_type"],
                "filing_date": c["filing_date"],
                "accession_number": c.get("accession_number", ""),
                "index_version": c.get("index_version", 1),
                "section_hint": c["section_hint"],
                "chunk_index": c["chunk_index"],
                "char_start": c["char_start"],
            }
            for c in new_chunks
        ],
    )

    print(f"[retriever] {ticker}: indexed {len(new_chunks)} new chunks "
          f"({len(existing)} already existed)")
    return len(new_chunks)


def _heading_chunk(chunks: list[tuple[str, dict]], heading: re.Pattern,
                   toc_follows: re.Pattern) -> Optional[int]:
    """chunk_index of the first body (not table-of-contents) match of heading."""
    for doc, meta in chunks:
        for m in heading.finditer(doc):
            quoted = re.search(r"[\"\u201c\u2018']\s*$", doc[max(0, m.start() - 3):m.start()])
            if not quoted and not toc_follows.search(doc[m.end():m.end() + 200]):
                return meta.get("chunk_index", 0)
    return None


# A real MD&A runs for many chunks (Apple's, the shortest seen, is 19). If
# Item 8 starts sooner than this after Item 7, the headings are stubs in a
# cross-reference 10-K (common for large banks: "Item 7 ... appears on pages
# 45-160"), and the real sections sit elsewhere in the document.
MIN_MDA_CHUNKS = 5


# Fallback for filings whose Item headings are stubs or missing: MD&A pages
# carry a running header ("Management's discussion and analysis"), so the
# real MD&A is the longest run of chunks that mention it, allowing gaps of up
# to MDA_RUN_GAP chunks: a page spans ~3-4 chunks, and annual-report layouts
# often print the section name on alternate pages only. Chosen on Goldman Sachs
# and Morgan Stanley 10-Ks (DEVLOG #19): their MD&As give runs of 93 and 39
# mentions; stray cross-references elsewhere give runs of 8 or fewer.
_MDA_PHRASE = re.compile(r"management\W{0,3}s\s+discussion\s+and\s+analysis", re.IGNORECASE)
MDA_RUN_GAP = 10
MIN_MDA_RUN_MENTIONS = 15
# On since DEVLOG #20. With slots reserved at the run's start it failed on
# JPMorgan (#19); anchoring them at an executive overview, and reserving none
# without one, took Goldman Sachs 10% -> 65% and held-out JPMorgan 25% -> 30%.
RUNNING_HEADER_FALLBACK = True
# When MD&A is located by running headers, reserve the MD&A opening slots at
# its executive overview (none if there isn't one).
RUNNING_HEADER_MDA_SLOTS = True


# Inside an MD&A found by running headers, the run's first chunk can be a stray
# mention before the real start. Many MD&As (banks especially) open with an
# "Executive Overview" / "Executive Summary" holding the year's results, so the
# reserved MD&A slots start there when it exists (Goldman Sachs: chunk 285 of
# a run starting at 265; Morgan Stanley: 127 of 122).
_EXECUTIVE_OVERVIEW = re.compile(r"executive\s+(?:overview|summary)", re.IGNORECASE)


def _mda_from_running_headers(chunks: list[tuple[str, dict]]) -> tuple[Optional[int], Optional[int]]:
    """(MD&A start, first chunk after it) from running headers, or (None, None)."""
    best = None  # [first, last, mentions]
    run = None
    for doc, meta in chunks:
        if not _MDA_PHRASE.search(doc):
            continue
        i = meta.get("chunk_index", 0)
        if run and i - run[1] <= MDA_RUN_GAP:
            run[1], run[2] = i, run[2] + 1
        else:
            run = [i, i, 1]
        if best is None or run[2] > best[2]:
            best = list(run)
    if best is None or best[2] < MIN_MDA_RUN_MENTIONS:
        return None, None
    return best[0], best[1] + 1


def _filing_layout(ticker: str, with_method: bool = False):
    """
    (chunks in filing order, MD&A start, Item 8 start). When the Item 7
    heading is a cross-reference stub or missing, MD&A is located by its
    running page headers instead, and "Item 8 start" is the first chunk after
    it. Both are None when neither works, so callers treat the filing as one
    undivided document.
    """
    def out(chunks, mda, fs, method):
        return (chunks, mda, fs, method) if with_method else (chunks, mda, fs)

    collection = get_collection(ticker)
    if collection.count() == 0:
        return out([], None, None, None)
    got = collection.get(include=["documents", "metadatas"])
    chunks = sorted(zip(got["documents"], got["metadatas"]),
                    key=lambda dm: dm[1].get("chunk_index", 0))
    mda = _heading_chunk(chunks, _MDA_HEADING, _TOC_AFTER_HEADING)
    fs = _heading_chunk(chunks, _ITEM8_HEADING, _TOC_AFTER_ITEM8)
    stubs = mda is not None and fs is not None and fs - mda < MIN_MDA_CHUNKS
    if stubs and not RUNNING_HEADER_FALLBACK:
        print(f"[retriever] {ticker}: Item 7 and Item 8 headings are "
              f"cross-reference stubs; searching the whole filing")
        return out(chunks, None, None, None)
    if RUNNING_HEADER_FALLBACK and (stubs or mda is None):
        mda, fs = _mda_from_running_headers(chunks)
        how = "cross-reference stubs" if stubs else "not found"
        if mda is None:
            print(f"[retriever] {ticker}: Item 7 heading {how}, no MD&A running "
                  f"headers; searching the whole filing")
        else:
            print(f"[retriever] {ticker}: Item 7 heading {how}; MD&A found by "
                  f"running headers at chunks {mda}-{fs - 1}")
            return out(chunks, mda, fs, "running_headers")
        return out(chunks, None, None, None)
    return out(chunks, mda, fs, "headings")


def financial_statements_start(ticker: str) -> Optional[int]:
    """chunk_index where Item 8 begins in the body, or None if not found."""
    return _filing_layout(ticker)[2]


def mda_opening_chunks(ticker: str, n: int = MDA_OPENING_CHUNKS) -> list[dict]:
    """
    The first n chunks of the MD&A body, in filing order, or [] if no MD&A
    heading is found (e.g. a 10-Q, a filing that words the heading oddly, or
    a cross-reference 10-K whose Item 7 is only a stub).
    """
    if n <= 0:
        return []
    chunks, start, end, method = _filing_layout(ticker, with_method=True)
    if start is None or (method == "running_headers" and not RUNNING_HEADER_MDA_SLOTS):
        return []
    if method == "running_headers":
        # Reserve slots only with a confident anchor: without one the run's
        # start may be mid-MD&A, and reserved slots there displaced better
        # search results (Costco #17, JPMorgan #19).
        start = next((m.get("chunk_index", 0) for doc, m in chunks
                      if start <= m.get("chunk_index", 0) < end
                      and _EXECUTIVE_OVERVIEW.search(doc)), None)
        if start is None:
            return []

    return [
        {
            "text": doc,
            "metadata": meta,
            "relevance_score": 1.0,
            "query": "mda_opening",
            "query_rank": -1,  # ahead of every query's best match
        }
        for doc, meta in chunks
        if start <= meta.get("chunk_index", 0) < start + n
    ]


# Hybrid search: each query's top candidates by embedding and by BM25 keyword
# score are merged with reciprocal rank fusion. Embeddings match meaning; BM25
# matches exact terms ("membership fee", "renewal rate", "Azure") that a small
# embedding model blurs, which matters most for number-heavy tables.
# Chosen with eval/ (DEVLOG #15): on the held-out Costco set, search with the
# question found 90% of facts in the top 5 (embeddings alone: 55%) and 45% reached
# the LLM (35%). BM25 weight 0.5 tied embeddings-only on the tuning filings'
# pipeline score; 1.0 cost Apple 10 points.
HYBRID_SEARCH = True
HYBRID_CANDIDATES = 20      # per method, before fusion
RRF_K = 60                  # standard reciprocal-rank-fusion constant
BM25_WEIGHT = 0.5           # BM25 share of the fused score (embeddings = 1)

_STOPWORDS = frozenset(
    "a an and are as at be by did do does for from had has have how in is it its "
    "of on or the to was were what when which who why with during their this that".split()
)
_TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")


def _tokenize(text: str) -> list[str]:
    return [t.replace(",", "") for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25:
    """Okapi BM25 over a fixed set of documents."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = []
        df: dict[str, int] = {}
        for doc in docs:
            tf: dict[str, int] = {}
            for tok in _tokenize(doc):
                tf[tok] = tf.get(tok, 0) + 1
            self.tfs.append(tf)
            for tok in tf:
                df[tok] = df.get(tok, 0) + 1
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = set(_tokenize(query))
        out = []
        for tf, length in zip(self.tfs, self.lengths):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1))
            for t in terms:
                f = tf.get(t)
                if f:
                    score += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(score)
        return out


_bm25_cache: dict[tuple, tuple] = {}


def _bm25_index(collection, name: str):
    """(ids, documents, metadatas, BM25) for a collection, cached per size."""
    key = (name, collection.count())
    if key not in _bm25_cache:
        got = collection.get(include=["documents", "metadatas"])
        _bm25_cache.clear()  # keep only the latest collection in memory
        _bm25_cache[key] = (got["ids"], got["documents"], got["metadatas"],
                            BM25(got["documents"]))
    return _bm25_cache[key]


def _search(collection, name: str, query: str, top_k: int,
            where: Optional[dict], hybrid: bool,
            before_chunk: Optional[int] = None) -> list[tuple[str, dict, float]]:
    """One query's ranked (document, metadata, relevance) results, from chunks
    with chunk_index < before_chunk when it is given."""
    if before_chunk is not None:
        limit = {"chunk_index": {"$lt": before_chunk}}
        where = {"$and": [where, limit]} if where else limit
    n = min(HYBRID_CANDIDATES if hybrid else top_k, collection.count())
    res = collection.query(query_texts=[query], n_results=n, where=where,
                           include=["documents", "metadatas", "distances"])
    vector = [
        (doc, meta, round(1 - dist, 4))  # cosine: lower distance = more relevant
        for doc, meta, dist in zip(res.get("documents", [[]])[0],
                                   res.get("metadatas", [[]])[0],
                                   res.get("distances", [[]])[0])
    ]
    if not hybrid:
        return vector[:top_k]

    _, docs, metas, bm25 = _bm25_index(collection, name)
    allowed = [i for i, m in enumerate(metas)
               if (before_chunk is None or m.get("chunk_index", 0) < before_chunk)
               and all(m.get(k) == v for k, v in (where or {}).items()
                       if not k.startswith("$") and k != "chunk_index")]
    scores = bm25.scores(query)
    keyword = sorted((i for i in allowed if scores[i] > 0),
                     key=lambda i: scores[i], reverse=True)[:HYBRID_CANDIDATES]

    fused: dict[int, list] = {}  # chunk_index -> [doc, meta, rrf]
    for rank, (doc, meta, _) in enumerate(vector):
        fused.setdefault(meta.get("chunk_index"), [doc, meta, 0.0])[2] += 1 / (RRF_K + rank + 1)
    for rank, i in enumerate(keyword):
        fused.setdefault(metas[i].get("chunk_index"), [docs[i], metas[i], 0.0])[2] += BM25_WEIGHT / (RRF_K + rank + 1)
    best = (1 + BM25_WEIGHT) / (RRF_K + 1)  # top of both lists
    ranked = sorted(fused.values(), key=lambda x: x[2], reverse=True)[:top_k]
    return [(doc, meta, round(rrf / best, 4)) for doc, meta, rrf in ranked]


def retrieve_relevant_chunks(
    ticker: str,
    queries: Optional[list[str]] = None,
    top_k: int = DEFAULT_TOP_K,
    section_filter: Optional[str] = None,
    mda_opening: int = MDA_OPENING_CHUNKS,
    hybrid: Optional[bool] = None,
) -> list[dict]:
    """
    Retrieve the most relevant SEC chunks for a set of queries.

    Runs each query independently and deduplicates results.
    Returns list of chunk dicts ordered by relevance score.

    Args:
        ticker: Stock ticker
        queries: List of query strings. Defaults to ANALYSIS_QUERIES.
        top_k: Number of results per query before deduplication
        section_filter: If set, only return chunks from this section
                       (e.g. "risk_factors", "mda")
        mda_opening: Also return the first this-many chunks of the MD&A body,
                     ranked ahead of every query (0 = search results only)
        hybrid: Embedding + BM25 search (default HYBRID_SEARCH); False =
                embedding search only
    """
    collection = get_collection(ticker)

    if collection.count() == 0:
        print(f"[retriever] {ticker}: no chunks in store — skipping retrieval")
        return []

    queries = queries or ANALYSIS_QUERIES
    seen_ids = set()
    results = []

    for chunk in mda_opening_chunks(ticker, mda_opening):
        meta = chunk["metadata"]
        seen_ids.add(f"{meta.get('ticker')}_{meta.get('form_type')}_{meta.get('chunk_index')}")
        results.append(chunk)

    where_filter = {"section_hint": section_filter} if section_filter else None
    before_chunk = financial_statements_start(ticker) if NARRATIVE_ONLY else None

    for query in queries:
        try:
            hits = _search(collection, ticker, query, top_k, where_filter,
                           HYBRID_SEARCH if hybrid is None else hybrid, before_chunk)
            for rank, (doc, meta, score) in enumerate(hits):
                chunk_id = f"{meta.get('ticker')}_{meta.get('form_type')}_{meta.get('chunk_index')}"
                if chunk_id not in seen_ids:
                    seen_ids.add(chunk_id)
                    results.append({
                        "text": doc,
                        "metadata": meta,
                        "relevance_score": score,
                        "query": query,
                        "query_rank": rank,  # 0 = this query's best match
                    })

        except Exception as e:
            print(f"[retriever] Query failed for '{query}': {e}")
            continue

    # Sort by relevance score descending
    results.sort(key=lambda x: x["relevance_score"], reverse=True)

    print(f"[retriever] {ticker}: retrieved {len(results)} unique chunks "
          f"across {len(queries)} queries")

    return results


def select_context_chunks(
    chunks: list[dict],
    max_chunks: int = CONTEXT_CHUNKS,
    round_robin: bool = True,
) -> list[dict]:
    """
    Choose which retrieved chunks go to the LLM.

    round_robin=True takes each query's best match first, then each query's
    second-best, and so on, so every topic gets represented. Ranking purely by
    similarity score (round_robin=False) lets generic boilerplate that scores
    well on several queries crowd out specific sections.
    """
    if not round_robin:
        return sorted(chunks, key=lambda c: c["relevance_score"], reverse=True)[:max_chunks]
    ordered = sorted(chunks, key=lambda c: (c.get("query_rank", 0), -c["relevance_score"]))
    return ordered[:max_chunks]


def context_text(chunk: dict, max_chars: Optional[int] = CONTEXT_CHARS) -> str:
    """The part of a chunk's text the LLM sees."""
    return chunk["text"] if max_chars is None else chunk["text"][:max_chars]


def is_indexed(ticker: str) -> bool:
    """Check if a ticker already has chunks in the store."""
    try:
        collection = get_collection(ticker)
        return collection.count() > 0
    except Exception:
        return False


def indexed_filing(ticker: str) -> Optional[dict]:
    """
    Which filing the ticker's index was built from: {"accession_number",
    "filing_date", "form_type"}, or None if nothing is indexed.
    Indexes built before accession tracking return accession_number "".
    """
    try:
        collection = get_collection(ticker)
        if collection.count() == 0:
            return None
        meta = collection.get(limit=1, include=["metadatas"])["metadatas"][0]
        return {
            "accession_number": meta.get("accession_number", ""),
            "filing_date": meta.get("filing_date", ""),
            "form_type": meta.get("form_type", ""),
            # Indexes from before version tracking count as v1
            "index_version": meta.get("index_version", 1),
        }
    except Exception:
        return None


def reset_collection(ticker: str) -> None:
    """Delete a ticker's collection so it can be rebuilt from a newer filing."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        client.delete_collection(f"sec_{ticker.lower().replace('.', '_')}")
    except Exception:
        pass  # didn't exist


def chunk_count(ticker: str) -> int:
    """Return number of chunks stored for a ticker."""
    try:
        return get_collection(ticker).count()
    except Exception:
        return 0