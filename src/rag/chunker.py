# src/rag/chunker.py

from __future__ import annotations

import re
from typing import Optional


SEC_SECTION_PATTERNS = [
    (r"item\s+1[^a-z]", "business_overview"),
    (r"item\s+1a", "risk_factors"),
    (r"item\s+1b", "unresolved_staff_comments"),
    (r"item\s+2", "properties"),
    (r"item\s+3", "legal_proceedings"),
    (r"item\s+7[^a-z]", "mda"),
    (r"item\s+7a", "quantitative_market_risk"),
    (r"item\s+8", "financial_statements"),
    (r"item\s+9a", "controls_procedures"),
    (r"forward.looking statements", "forward_looking"),
    (r"results of operations", "results_of_operations"),
    (r"liquidity and capital", "liquidity"),
]

# 1500/300 chosen with eval/: vs 3000/400, twice the facts reach the LLM
# at half the tokens (mixed tables in one big chunk blur its embedding)
CHUNK_SIZE_CHARS = 1500
OVERLAP_CHARS = 300


def detect_section(text_fragment: str) -> str:
    fragment_lower = text_fragment.lower()
    for pattern, label in SEC_SECTION_PATTERNS:
        if re.search(pattern, fragment_lower):
            return label
    return "unknown"


def split_into_chunks(
    text: str,
    ticker: str,
    form_type: str = "10-K",
    filing_date: str = "",
    chunk_size: int = CHUNK_SIZE_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[dict]:
    if not text or len(text) < 100:
        return []

    text = _preprocess(text)
    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunk_text = text[start:].strip()
            if len(chunk_text) > 100:
                chunks.append(_make_chunk(
                    text=chunk_text,
                    ticker=ticker,
                    form_type=form_type,
                    filing_date=filing_date,
                    chunk_index=chunk_index,
                    char_start=start,
                ))
            break

        break_point = _find_break_point(text, end)
        chunk_text = text[start:break_point].strip()

        if len(chunk_text) > 100:
            chunks.append(_make_chunk(
                text=chunk_text,
                ticker=ticker,
                form_type=form_type,
                filing_date=filing_date,
                chunk_index=chunk_index,
                char_start=start,
            ))
            chunk_index += 1

        start = break_point - overlap
        if start <= 0:
            start = break_point

    print(f"[chunker] {ticker} {form_type}: {len(chunks)} chunks "
          f"from {len(text):,} chars")

    return chunks


def _find_break_point(text: str, target: int) -> int:
    search_start = max(0, target - 300)
    segment = text[search_start:target]

    para_match = list(re.finditer(r"\n\n|\. [A-Z]", segment))
    if para_match:
        return search_start + para_match[-1].end() - 1

    sent_match = list(re.finditer(r"\. ", segment))
    if sent_match:
        return search_start + sent_match[-1].end() - 1

    space_match = list(re.finditer(r" ", segment))
    if space_match:
        return search_start + space_match[-1].end() - 1

    return target


def _make_chunk(
    text: str,
    ticker: str,
    form_type: str,
    filing_date: str,
    chunk_index: int,
    char_start: int,
) -> dict:
    return {
        "text": text,
        "ticker": ticker,
        "form_type": form_type,
        "filing_date": filing_date,
        "chunk_index": chunk_index,
        "section_hint": detect_section(text[:200]),
        "char_start": char_start,
        "chunk_id": f"{ticker}_{form_type}_{chunk_index}",
    }


def _preprocess(text: str) -> str:
    text = re.sub(r"-\s*\d+\s*-", " ", text)
    text = re.sub(r"[Pp]age\s+\d+", " ", text)
    text = re.sub(r"\.{3,}\s*\d+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
