"""
src/ingestion/multilingual.py

Multilingual news ingestion — your primary differentiator.

Architecture:
  1. fetch_multilingual_news() fetches from language-specific sources
  2. translate_news_items() normalises all items to English
  3. Returns list[NewsItem] that merges with English Tavily results

Day 1-2 implementation: stubs that return empty lists.
Day 3-4: wire in real sources and deep-translator.

Design rationale (for README and interviews):
  Material information about Asian companies often breaks in local-language
  media hours before English sources pick it up. SGX-listed companies with
  Thai or Chinese operations are especially affected. An English-only pipeline
  has a structural information lag. This layer closes it.

  The translation pipeline:
    - Uses deep-translator (free, no API key required for basic use)
    - Falls back gracefully if translation fails (items marked translated=False)
    - Logs which languages were successfully ingested in SentimentResult.language_coverage
"""

from __future__ import annotations

import os
from typing import Any


# ---------------------------------------------------------------------------
# Source fetchers (stubs for Day 1-2; wire real sources in Day 3-4)
# ---------------------------------------------------------------------------

def fetch_mandarin_news(ticker: str, company_name: str, analysis_date: str) -> list[dict]:
    """
    Fetch Chinese-language financial news.

    Day 3-4 targets:
      - Sina Finance RSS: https://finance.sina.com.cn/
      - Simple HTTP GET + BeautifulSoup parsing of headline + summary
      - No paid API required for basic scraping

    Returns list of dicts with:
      title, summary, source, url, published_at, language_original="zh", translated=False
    """
    # STUB — returns empty for Day 1-2
    # TODO Day 3: implement Sina Finance scraper
    return []


def fetch_thai_news(ticker: str, company_name: str, analysis_date: str) -> list[dict]:
    """
    Fetch Thai-language financial news.

    Day 3-4 targets:
      - SET (Stock Exchange of Thailand) news feed
      - Krungsri Research / Kasikorn Research RSS if available

    Returns list of dicts with language_original="th"
    """
    # STUB — returns empty for Day 1-2
    # TODO Day 3: implement SET news scraper
    return []


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def translate_to_english(text: str, source_lang: str) -> tuple[str, bool]:
    """
    Translate text to English using deep-translator.
    Returns (translated_text, success_bool).

    Falls back to original text if translation fails (non-fatal).
    Install: pip install deep-translator
    """
    if source_lang == "en":
        return text, True

    try:
        from deep_translator import GoogleTranslator
        translated = GoogleTranslator(source=source_lang, target="en").translate(text)
        return translated, True
    except ImportError:
        # deep-translator not installed yet — non-fatal stub behaviour
        return text, False
    except Exception:
        return text, False


def translate_news_items(news_items: list[dict]) -> list[dict]:
    """
    Translate all non-English news items in place.
    Items with language_original="en" pass through unchanged.
    Translation failures are non-fatal; item is included with translated=False.
    """
    result = []
    for item in news_items:
        lang = item.get("language_original", "en")
        if lang == "en":
            result.append(item)
            continue

        # Translate title and summary
        title_en, t1_ok = translate_to_english(item.get("title", ""), lang)
        summary_en, t2_ok = translate_to_english(item.get("summary", ""), lang)

        translated_item = dict(item)
        translated_item["title"] = title_en
        translated_item["summary"] = summary_en
        translated_item["translated"] = t1_ok and t2_ok
        result.append(translated_item)

    return result


# ---------------------------------------------------------------------------
# Main entry point called by the data agent
# ---------------------------------------------------------------------------

def fetch_multilingual_news(
    ticker: str,
    company_name: str,
    analysis_date: str,
) -> list[dict]:
    """
    Fetch and translate non-English news items.

    Called by the data agent AFTER fetch_english_news().
    Results are merged with English news before storing in state.

    Returns list of NewsItem-compatible dicts, all normalised to English.
    """
    raw_items: list[dict] = []

    # Fetch from each source
    raw_items.extend(fetch_mandarin_news(ticker, company_name, analysis_date))
    raw_items.extend(fetch_thai_news(ticker, company_name, analysis_date))

    # Translate all non-English items
    translated = translate_news_items(raw_items)

    return translated
