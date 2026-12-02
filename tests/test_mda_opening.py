"""
The MD&A opening chunks: found from the body heading, never the table of
contents, and always ahead of query results. No network calls, no embeddings.
"""

import src.rag.retriever as retriever

TOC = ("Item 7. Management's Discussion and Analysis of Financial Condition and "
       "Results of Operations 24 Item 7A. Quantitative and Qualitative Disclosures")
BODY = ("Item 7. Management’s Discussion and Analysis of Financial Condition and "
        "Results of Operations The following discussion should be read in conjunction")


class FakeCollection:
    def __init__(self, docs):
        # stored out of order, as a vector store may return them
        self.items = list(enumerate(docs))[::-1]

    def count(self):
        return len(self.items)

    def get(self, include=None):
        return {
            "documents": [d for _, d in self.items],
            "metadatas": [{"ticker": "T", "form_type": "10-K", "chunk_index": i}
                          for i, _ in self.items],
        }


def _use(monkeypatch, docs):
    monkeypatch.setattr(retriever, "get_collection", lambda ticker: FakeCollection(docs))


def test_skips_table_of_contents_and_returns_body_in_order(monkeypatch):
    _use(monkeypatch, ["cover", TOC, "business", "risk factors", BODY, "highlights", "segments", "liquidity"])
    chunks = retriever.mda_opening_chunks("T", 3)
    assert [c["metadata"]["chunk_index"] for c in chunks] == [4, 5, 6]
    assert all(c["query_rank"] == -1 for c in chunks)


def test_no_heading_returns_nothing(monkeypatch):
    _use(monkeypatch, ["cover", TOC, "business"])
    assert retriever.mda_opening_chunks("T", 3) == []


def test_zero_chunks_requested(monkeypatch):
    _use(monkeypatch, [BODY, "highlights"])
    assert retriever.mda_opening_chunks("T", 0) == []


def test_mda_opening_selected_before_query_results():
    query_hit = {"text": "q", "relevance_score": 0.9, "query_rank": 0}
    mda = {"text": "m", "relevance_score": 1.0, "query_rank": -1}
    assert retriever.select_context_chunks([query_hit, mda], max_chunks=1) == [mda]


def test_heading_with_em_dash_and_broken_words():
    assert retriever._MDA_HEADING.search("Item 7—Management's Discussion and Analysis of")
    assert retriever._ITEM8_HEADING.search("ITEM 8. FINANCIAL STATE MENTS AND SUPPLEMENTARY DATA INC OME")


def test_quoted_cross_reference_is_not_the_heading(monkeypatch):
    xref = "see the section titled “Item 7-Management's Discussion and Analysis of Financial Condition” and"
    _use(monkeypatch, [TOC, xref, "business", BODY, "highlights"])
    assert [c["metadata"]["chunk_index"] for c in retriever.mda_opening_chunks("T", 1)] == [3]


def test_financial_statements_start_skips_toc(monkeypatch):
    toc8 = "Item 8. Financial Statements and Supplementary Data 31 Item 9. Changes in"
    body8 = "Item 8. Financial Statements and Supplementary Data Index to Consolidated Statements"
    mda_body = ["MD&A text"] * retriever.MIN_MDA_CHUNKS
    _use(monkeypatch, [toc8, "business", BODY, *mda_body, body8, "notes"])
    assert retriever.financial_statements_start("T") == 3 + retriever.MIN_MDA_CHUNKS


def test_cross_reference_10k_stubs_disable_both_steps(monkeypatch):
    stub7 = ("Item 7. Management's Discussion and Analysis of Financial Condition. "
             "Management's discussion and analysis appears on pages 45-160.")
    stub8 = ("Item 8. Financial Statements and Supplementary Data. The Consolidated "
             "Financial Statements appear on pages 161-300.")
    _use(monkeypatch, [TOC, "business", stub7 + " " + stub8, "annual report", "MD&A", "notes"])
    assert retriever.financial_statements_start("T") is None
    assert retriever.mda_opening_chunks("T", 3) == []


def test_running_headers_locate_mda_when_headings_are_stubs(monkeypatch):
    monkeypatch.setattr(retriever, "RUNNING_HEADER_FALLBACK", True)
    stub = ("Item 7. Management's Discussion and Analysis appears on pages 45-160. "
            "Item 8. Financial Statements and Supplementary Data appear on pages 161-300.")
    page = "Form 10-K 47 Management's discussion and analysis net revenue was"
    mda = [page if i % 3 == 0 else "MD&A text" for i in range(3 * retriever.MIN_MDA_RUN_MENTIONS)]
    filler = ["risk factors"] * (retriever.MDA_RUN_GAP + 1)  # stub is far from the real MD&A
    docs = [TOC, "business", stub, *filler, *mda, "auditor's report", "notes"]
    _use(monkeypatch, docs)
    first = 3 + len(filler)
    after = first + 3 * (retriever.MIN_MDA_RUN_MENTIONS - 1) + 1
    assert retriever.financial_statements_start("T") == after
    # no executive overview in the run: no reserved slots
    assert retriever.mda_opening_chunks("T", 2) == []
    # with one, the slots start there
    docs[first + 4] = "Executive Overview We generated net earnings of $17.18 billion"
    _use(monkeypatch, docs)
    assert [c["metadata"]["chunk_index"] for c in retriever.mda_opening_chunks("T", 2)] == [first + 4, first + 5]


def test_few_stray_mentions_are_not_an_mda(monkeypatch):
    monkeypatch.setattr(retriever, "RUNNING_HEADER_FALLBACK", True)
    stray = "see Management's discussion and analysis"
    _use(monkeypatch, ["cover", stray, "x", stray, "y", "notes"])
    assert retriever.mda_opening_chunks("T", 2) == []
    assert retriever.financial_statements_start("T") is None
