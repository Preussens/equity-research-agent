# src/ingestion/multilingual.py

"""
Multilingual news ingestion — primary differentiator vs virattt.

Sources implemented:
  1. Sina Finance (新浪财经) JSON API — leading Chinese financial news portal
     - Uses feed.mix.sina.com.cn JSON endpoint (no API key required)
     - Returns real-time Chinese financial news
     - Filters by company name keyword match

  2. SET (Stock Exchange of Thailand) IR API
     - Uses set.or.th public IR data endpoint
     - Company-specific news for Thai-listed stocks (e.g. PTT.BK)
     - Falls back to Settrade search for general Thai market news

Interview talking point:
  "Material information about Asian companies often breaks in local-language
  media hours before English sources pick it up. SGX-listed companies with
  Thai or Chinese operations are especially affected. An English-only pipeline
  has a structural information lag. This layer closes it by ingesting Sina
  Finance and SET news, translating via deep-translator, and tagging each
  item with language_original so the sentiment agent can report language
  coverage in its output."
"""

from __future__ import annotations

import json
import re
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any


# ─────────────────────────────────────────────
# Sina Finance — Chinese language news
# ─────────────────────────────────────────────

# Sina Finance rolling news JSON API — no auth required
SINA_ROLL_URL = (
    "https://feed.mix.sina.com.cn/api/roll/get"
    "?pageid=153&lid=2509&k=&num=50&page=1"
)

SINA_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Referer": "https://finance.sina.com.cn/",
    "Accept": "application/json, */*",
}


def fetch_mandarin_news(
    ticker: str,
    company_name: str,
    analysis_date: str,
    max_results: int = 5,
) -> list[dict]:
    """
    Fetch Chinese-language financial news from Sina Finance JSON API.

    Fetches the latest 50 rolling news items and filters by keyword
    match on company name or ticker. Returns up to max_results items.

    Returns NewsItem-compatible dicts with language_original="zh".
    """
    try:
        req = urllib.request.Request(SINA_ROLL_URL, headers=SINA_HEADERS)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))

        all_items = data.get("result", {}).get("data", [])

        # Keep only items that mention the company name or ticker. Never pad
        # with unrelated headlines — that would pollute the sentiment signal.
        keywords = _build_keywords(ticker, company_name)
        matched = [
            item for item in all_items
            if any(
                kw.lower() in (item.get("title", "") + " " + item.get("intro", "")).lower()
                for kw in keywords
            )
        ]

        if not matched:
            print(f"[multilingual] Sina Finance: no related news for "
                  f"'{company_name or ticker}' (scanned {len(all_items)} headlines)")
            return []

        result = []
        for item in matched[:max_results]:
            ctime = item.get("ctime", "")
            pub_date = _unix_to_date(ctime) if ctime else analysis_date

            result.append({
                "title": item.get("title", "").strip(),
                "summary": item.get("intro", "").strip()[:300],
                "source": "sina_finance",
                "url": item.get("url", ""),
                "published_at": pub_date,
                "language_original": "zh-CN",
                "translated": False,
            })

        print(f"[multilingual] Sina Finance: {len(result)} related items "
              f"for '{company_name or ticker}'")
        return result

    except Exception as e:
        print(f"[multilingual] Sina Finance fetch failed: {e}")
        return []


def _build_keywords(ticker: str, company_name: str) -> list[str]:
    """Build keyword list for relevance filtering."""
    keywords = []
    if company_name:
        keywords.append(company_name)
        # Add first word of company name (e.g. "Apple" from "Apple Inc.")
        first_word = company_name.split()[0]
        if len(first_word) > 2:
            keywords.append(first_word)
    # Add ticker without exchange suffix
    clean_ticker = ticker.upper().replace(".SI", "").replace(".BK", "").replace(".HK", "")
    if len(clean_ticker) > 1:
        keywords.append(clean_ticker)
    return list(set(keywords))


def _unix_to_date(unix_ts: str) -> str:
    """Convert Unix timestamp string to YYYY-MM-DD."""
    try:
        return datetime.fromtimestamp(int(unix_ts)).strftime("%Y-%m-%d")
    except Exception:
        return ""


# ─────────────────────────────────────────────
# SET Thailand — Thai language news
# ─────────────────────────────────────────────

# SET IR website public API for company news
SET_IR_NEWS_URL = (
    "https://www.set.or.th/api/set/news/search"
    "?symbol={symbol}&lang=th&limit=10"
)

# Settrade search as fallback
SETTRADE_SEARCH_URL = (
    "https://www.settrade.com/C13_CorporateActionNew.jsp"
    "?Detail=Search&txtSymbol={symbol}&selectPage=1"
)

SET_HEADERS = {
    "User-Agent": "equity-research-agent contact@example.com",
    "Accept": "application/json, text/html, */*",
    "Referer": "https://www.set.or.th/",
}


def fetch_thai_news(
    ticker: str,
    company_name: str,
    analysis_date: str,
    max_results: int = 5,
) -> list[dict]:
    """
    Fetch Thai-language news from SET Thailand.

    For Thai-listed tickers (.BK suffix or known Thai symbols),
    queries SET's IR news API for company announcements.
    Falls back to general SET market news RSS if company-specific fails.

    Returns NewsItem-compatible dicts with language_original="th".
    """
    # Extract clean symbol (SET uses bare symbols without .BK)
    symbol = ticker.upper().replace(".BK", "").replace(".SI", "").replace(".HK", "")

    items = _fetch_set_ir_news(symbol, max_results)

    if not items:
        items = _fetch_settrade_news(symbol, max_results)

    print(f"[multilingual] SET Thailand: {len(items)} items for '{symbol}'")
    return items


def _fetch_set_ir_news(symbol: str, max_results: int) -> list[dict]:
    """Fetch company news from SET IR API."""
    try:
        url = SET_IR_NEWS_URL.format(symbol=urllib.parse.quote(symbol))
        req = urllib.request.Request(url, headers=SET_HEADERS)

        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))

        # Handle both list and dict responses
        news_list = data if isinstance(data, list) else (
            data.get("newsInfoList") or
            data.get("data") or
            data.get("news") or
            []
        )

        items = []
        for item in news_list[:max_results]:
            headline = (
                item.get("headline") or
                item.get("title") or
                item.get("newsHeadline") or ""
            ).strip()

            if not headline:
                continue

            pub_dt = (
                item.get("newsDatetime") or
                item.get("datetime") or
                item.get("publishedDate") or ""
            )

            news_id = item.get("id") or item.get("newsId") or ""

            items.append({
                "title": headline,
                "summary": (item.get("body") or item.get("content") or "")[:300],
                "source": "set_thailand",
                "url": f"https://www.set.or.th/th/market/news-and-alert/news/{news_id}",
                "published_at": str(pub_dt)[:10],
                "language_original": "th",
                "translated": False,
            })

        return items

    except Exception:
        return []


def _fetch_settrade_news(symbol: str, max_results: int) -> list[dict]:
    """
    Fallback: fetch from Settrade.com news search.
    Returns general Thai market news if company-specific fails.
    """
    try:
        # Use Settrade's public news endpoint
        url = f"https://www.settrade.com/th/equities/quote/{symbol}/news"
        req = urllib.request.Request(url, headers={
            **SET_HEADERS,
            "Accept": "text/html,*/*",
        })
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")

        # Extract news items from HTML
        items = []
        # Look for news headline patterns in Settrade HTML
        pattern = re.compile(
            r'<a[^>]+href="([^"]*news[^"]*)"[^>]*>\s*([^<]{10,200})\s*</a>',
            re.IGNORECASE
        )
        matches = pattern.findall(html)

        for url_path, title in matches:
            if len(items) >= max_results:
                break
            title_clean = re.sub(r"\s+", " ", title).strip()
            # Skip site-navigation links: keep only items tied to this symbol
            relevant = (
                f"symbol={symbol}".lower() in url_path.lower()
                or symbol.lower() in title_clean.lower()
            )
            if len(title_clean) > 10 and relevant:
                full_url = (
                    url_path if url_path.startswith("http")
                    else f"https://www.settrade.com{url_path}"
                )
                items.append({
                    "title": title_clean,
                    "summary": "",
                    "source": "settrade",
                    "url": full_url,
                    "published_at": "",
                    "language_original": "th",
                    "translated": False,
                })

        return items

    except Exception:
        return []


# ─────────────────────────────────────────────
# Translation
# ─────────────────────────────────────────────

def translate_to_english(text: str, source_lang: str) -> tuple[str, bool]:
    """
    Translate text to English using deep-translator.
    Returns (translated_text, success_bool).
    Falls back to original text if translation fails — non-fatal.
    """
    if not text or source_lang == "en":
        return text, True

    try:
        from deep_translator import GoogleTranslator
        translated = GoogleTranslator(source=source_lang, target="en").translate(text)
        if translated:
            return translated, True
    except Exception:
        pass

    # Fallback: Google's unofficial endpoint frequently rate-limits / CAPTCHAs
    # scripted traffic. MyMemory is free and keyless (lower quality).
    try:
        from deep_translator import MyMemoryTranslator
        mm_lang = _MYMEMORY_LANGS.get(source_lang, source_lang)
        translated = MyMemoryTranslator(source=mm_lang, target="en-GB").translate(text)
        if translated:
            return translated, True
    except Exception:
        pass

    return text, False


# deep-translator's MyMemory backend wants region-qualified codes
_MYMEMORY_LANGS = {"zh-CN": "zh-CN", "zh": "zh-CN", "th": "th-TH"}


def translate_news_items(news_items: list[dict]) -> list[dict]:
    """
    Translate all non-English news items to English in place.
    Items with language_original="en" pass through unchanged.
    Translation failures are non-fatal.
    """
    result = []
    for item in news_items:
        lang = item.get("language_original", "en")
        if lang == "en":
            result.append(item)
            continue

        title_en, t1_ok = translate_to_english(item.get("title", ""), lang)
        summary_en, t2_ok = translate_to_english(item.get("summary", ""), lang)

        translated_item = dict(item)
        translated_item["title"] = title_en
        translated_item["summary"] = summary_en
        translated_item["translated"] = t1_ok and t2_ok
        result.append(translated_item)

    return result


# ─────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────

def fetch_multilingual_news(
    ticker: str,
    company_name: str,
    analysis_date: str,
) -> list[dict]:
    """
    Fetch and translate non-English news items.
    Called by data_agent AFTER fetch_english_news().
    Results merged with English news before storing in state.
    Returns list of NewsItem-compatible dicts, all normalised to English.
    """
    raw_items: list[dict] = []

    raw_items.extend(fetch_mandarin_news(ticker, company_name, analysis_date))
    raw_items.extend(fetch_thai_news(ticker, company_name, analysis_date))

    return translate_news_items(raw_items)