"""
eval/filing_text.py

Two views of the same SEC filing, used to score the RAG layer:

  reference_text  — a careful HTML→text conversion (tags stripped, HTML entities
                    decoded, nothing else removed). Ground-truth evidence quotes
                    in the eval set must appear here verbatim (after normalise()).

  indexed_text    — exactly what the pipeline chunks and indexes
                    (sec_fetcher._clean_html + chunker._preprocess).

If an evidence quote is in reference_text but not in indexed_text, the fact was
lost during cleaning and retrieval cannot possibly find it.
"""

from __future__ import annotations

import html as html_lib
import re
from pathlib import Path

from src.rag.chunker import _preprocess
from src.rag.sec_fetcher import _clean_html, fetch_filing_html

CACHE_DIR = Path(__file__).parent.parent / "data" / "cache"


def load_filing_html(cik: str, accession_number: str) -> str:
    """Raw filing HTML, cached on disk so eval runs don't re-download."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"eval_filing_{accession_number}.html"
    if path.exists():
        return path.read_text(encoding="utf-8")
    raw = fetch_filing_html(cik, accession_number)
    if not raw:
        raise RuntimeError(f"Could not download filing {accession_number}")
    path.write_text(raw, encoding="utf-8")
    return raw


def reference_text(raw_html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html,
                  flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_lib.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def indexed_text(raw_html: str) -> str:
    return _preprocess(_clean_html(raw_html))


def normalise(text: str) -> str:
    """
    Make matching robust to layout-only differences (table cells split "$" from
    the number, entities, spacing) — but NOT to lost content: "39. 2 %" stays
    different from "39.2%".
    """
    text = html_lib.unescape(text).lower()
    text = text.replace("’", "'").replace("—", "-").replace(" ", " ")
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\$ (?=\d)", "$", text)
    text = re.sub(r"(?<=[\d)]) %", "%", text)
    text = re.sub(r"\( ", "(", text)
    text = re.sub(r" \)", ")", text)
    return text.strip()
