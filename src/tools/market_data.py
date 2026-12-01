"""
src/tools/market_data.py

Market data and news fetching tools.

What we borrow from virattt:
  - yfinance as the free-tier data source
  - Tavily for English-language news search

What we change:
  - Output types are our PriceData / raw_financials dicts, not virattt's
    FinancialDatasets API wrappers
  - We add SGX ticker normalisation (e.g. "D05" → "D05.SI")
  - We include a response cache (file-based, keyed by ticker+date) so you
    don't burn API calls on repeated runs during development
  - All functions are pure (no side effects beyond disk cache); they return
    data or raise, never print
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import yfinance as yf

# How far back before analysis_date to look for English news
NEWS_LOOKBACK_DAYS = 30

CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Ticker normalisation
# ---------------------------------------------------------------------------

_SGX_COMMON = {
    # Singapore banks
    "DBS": "D05.SI", "OCBC": "O39.SI", "UOB": "U11.SI",
    # Telcos
    "SINGTEL": "Z74.SI",
    # REITs
    "CAPITALAND": "9CI.SI",
}


def normalise_ticker(ticker: str) -> str:
    """
    Add exchange suffix when the user passes a bare SGX ticker code.
    US tickers pass through unchanged.
    """
    t = ticker.upper().strip()
    if t in _SGX_COMMON:
        return _SGX_COMMON[t]
    # Heuristic: 1-3 char uppercase with no dot = might be SGX
    # We don't force-add .SI automatically; user must be explicit or use the
    # common name map above. This avoids misclassifying "IBM" as SGX.
    return t


# ---------------------------------------------------------------------------
# File-based dev cache
# ---------------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    safe = key.replace("/", "_").replace(".", "_")
    return CACHE_DIR / f"{safe}.json"


def _cache_get(key: str) -> Optional[dict]:
    p = _cache_path(key)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _cache_set(key: str, data: dict) -> None:
    try:
        _cache_path(key).write_text(json.dumps(data, default=str))
    except Exception:
        pass  # cache failure is non-fatal


# ---------------------------------------------------------------------------
# Price data
# ---------------------------------------------------------------------------

def fetch_price_data(ticker: str, analysis_date: str) -> dict[str, Any]:
    """
    Returns a dict matching PriceData TypedDict.

    Uses yfinance .info for summary stats.
    Caches by ticker + date so re-runs during development are instant.

    What virattt does differently:
      - Uses FinancialDatasets API (paid for non-FAANG tickers)
      - Returns a different schema tied to their internal models
    """
    norm = normalise_ticker(ticker)
    cache_key = f"price_{norm}_{analysis_date}"
    cached = _cache_get(cache_key)
    if cached:
        return cached

    t = yf.Ticker(norm)
    info = t.info

    # yfinance field names vary by exchange; use .get() with fallbacks
    result = {
        "ticker": norm,
        "current_price": (
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("navPrice")
        ),
        "price_52w_high": info.get("fiftyTwoWeekHigh"),
        "price_52w_low": info.get("fiftyTwoWeekLow"),
        "market_cap": info.get("marketCap"),
        "avg_volume_30d": info.get("averageVolume30Day") or info.get("averageVolume"),
        "beta": info.get("beta"),
        "currency": info.get("currency", "USD"),
    }

    _cache_set(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# Raw financials
# ---------------------------------------------------------------------------

def fetch_raw_financials(ticker: str, analysis_date: str) -> dict[str, Any]:
    """
    Returns a dict with:
      - info:          full yfinance .info dict (valuation ratios, summary stats)
      - income_stmt:  last 4 annual income statement rows as list[dict]
      - balance_sheet: last 4 annual balance sheet rows as list[dict]
      - cash_flow:    last 4 annual cash flow rows as list[dict]

    The analytics node (src/analytics/compute.py) processes this into
    FinancialMetrics. The LLM never sees raw_financials directly.
    """
    norm = normalise_ticker(ticker)
    cache_key = f"financials_{norm}_{analysis_date}"
    cached = _cache_get(cache_key)
    if cached:
        return cached

    t = yf.Ticker(norm)

    def _df_to_records(df) -> list[dict]:
        """Convert a yfinance DataFrame (columns = dates) to list of row dicts."""
        if df is None or df.empty:
            return []
        # Transpose so rows = dates, cols = line items
        df = df.T.reset_index()
        df.columns = [str(c) for c in df.columns]
        return df.to_dict(orient="records")

    result = {
        "info": dict(t.info),
        "income_stmt": _df_to_records(t.financials),
        "balance_sheet": _df_to_records(t.balance_sheet),
        "cash_flow": _df_to_records(t.cashflow),
    }

    _cache_set(cache_key, result)
    return result


# ---------------------------------------------------------------------------
# English news via Tavily
# ---------------------------------------------------------------------------

def fetch_english_news(
    ticker: str,
    company_name: str,
    analysis_date: str,
    max_results: int = 10,
) -> list[dict[str, Any]]:
    """
    Returns a list of dicts matching NewsItem (language_original="en", translated=False).

    Requires TAVILY_API_KEY in environment.
    Returns empty list (non-fatal) if key is missing or Tavily call fails.

    What virattt does:
      - Same Tavily call, but results flow directly to an LLM as raw text
      - No structured NewsItem schema, no language tagging
    What we do:
      - Return typed NewsItem-compatible dicts
      - Tag language and translated=False
      - The multilingual ingestion layer (src/ingestion/) supplements these
        with Mandarin / Thai sources
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []

    cache_key = f"news_en_{ticker}_{analysis_date}"
    cached = _cache_get(cache_key)
    if cached:
        return cached

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=api_key)

        # News articles only (not quote/financials pages), published in the
        # NEWS_LOOKBACK_DAYS before analysis_date — so --date backtests also
        # get news from that period rather than whatever is newest.
        end = datetime.strptime(analysis_date, "%Y-%m-%d").date()
        start = end - timedelta(days=NEWS_LOOKBACK_DAYS)

        query = f"{company_name} ({ticker}) stock news"
        response = client.search(
            query=query,
            topic="news",
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            search_depth="advanced",
            # Over-fetch (same credit cost per search) since undated
            # results are filtered out below; trimmed to max_results.
            max_results=min(max_results * 2, 20),
            include_answer=False,
        )

        items = []
        for r in response.get("results", []):
            # Real articles carry a publish date. Undated results are Tavily's
            # own company-directory entries (tavily.com/knowledge/...), which
            # often describe unrelated firms with similar names — skip them.
            if not r.get("published_date"):
                continue
            items.append({
                "title": r.get("title", ""),
                "summary": r.get("content", "")[:500],
                "source": r.get("url", "").split("/")[2] if r.get("url") else "",
                "url": r.get("url", ""),
                "published_at": r.get("published_date", analysis_date),
                "language_original": "en",
                "translated": False,
            })

        items = items[:max_results]
        _cache_set(cache_key, items)
        return items

    except Exception as e:
        # Non-fatal: pipeline continues without news
        print(f"[market_data] Tavily search failed: {e}")
        return []
