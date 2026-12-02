"""
BM25 keyword scoring and its fusion with embedding results. No embeddings
are computed: the vector side is a fake collection with fixed results.
"""

import src.rag.retriever as retriever
from src.rag.retriever import BM25, _tokenize

DOCS = [
    "Membership fee revenue increased 11% driven by renewals.",
    "Net sales increased 10% driven by comparable sales.",
    "Risk factors: competition and regulation may affect results.",
]


def test_tokenize_keeps_numbers_whole_and_drops_stopwords():
    assert _tokenize("The fee was $5,907 or 11.09% of sales") == ["fee", "5907", "11.09", "sales"]


def test_bm25_ranks_exact_terms_first():
    scores = BM25(DOCS).scores("membership fee revenue")
    assert scores[0] > scores[1] and scores[0] > scores[2]
    assert BM25(DOCS).scores("unrelated words")[0] == 0


class FakeCollection:
    """Embedding search always returns the docs in reverse order."""

    def count(self):
        return len(DOCS)

    def get(self, include=None):
        return {"ids": [str(i) for i in range(len(DOCS))], "documents": DOCS,
                "metadatas": [{"chunk_index": i} for i in range(len(DOCS))]}

    def query(self, query_texts, n_results, where=None, include=None):
        order = list(range(len(DOCS)))[::-1][:n_results]
        return {"documents": [[DOCS[i] for i in order]],
                "metadatas": [[{"chunk_index": i} for i in order]],
                "distances": [[0.5] * len(order)]}


def test_hybrid_lifts_keyword_match_above_embedding_order(monkeypatch):
    monkeypatch.setattr(retriever, "_bm25_cache", {})
    coll = FakeCollection()
    vector_only = retriever._search(coll, "fake", "membership fee revenue", 3, None, hybrid=False)
    hybrid = retriever._search(coll, "fake", "membership fee revenue", 3, None, hybrid=True)
    assert vector_only[0][1]["chunk_index"] == 2
    assert hybrid[0][1]["chunk_index"] == 0
    assert all(0 < score <= 1 for _, _, score in hybrid)
