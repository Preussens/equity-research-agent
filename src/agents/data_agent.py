"""
src/agents/data_agent.py

Data retrieval agent node.

Responsibilities:
  - Fetch price data (yfinance)
  - Fetch raw financials (yfinance)
  - Fetch English news (Tavily)
  - Fetch multilingual news and merge (src/ingestion/multilingual)
  - Populate state: price_data, raw_financials, news_items

What this is NOT:
  - It does not call any LLM
  - It does not compute ratios (that's src/analytics/compute.py)
  - It does not translate in place (that's src/ingestion/multilingual.py)

LangGraph contract:
  - Input:  ResearchState (reads: ticker, analysis_date)
  - Output: partial dict (writes: price_data, raw_financials, news_items, errors)
"""

from __future__ import annotations

import traceback
from typing import Any

from src.graph.state import ResearchState
from src.tools.market_data import (
    fetch_english_news,
    fetch_price_data,
    fetch_raw_financials,
    normalise_ticker,
)
from src.ingestion.multilingual import fetch_multilingual_news


def data_agent(state: ResearchState) -> dict[str, Any]:
    """
    LangGraph node function for data retrieval.

    Returns a partial state update dict. Errors are non-fatal:
    the pipeline continues with whatever data was successfully fetched,
    and error descriptions are appended to state["errors"].
    """
    ticker = state["ticker"]
    analysis_date = state["analysis_date"]
    errors = list(state.get("errors", []))

    print(f"\n[data_agent] Fetching data for {ticker} as of {analysis_date}")

    # ------------------------------------------------------------------
    # Price data
    # ------------------------------------------------------------------
    price_data = None
    try:
        price_data = fetch_price_data(ticker, analysis_date)
        company_name = _get_company_name(ticker)
        print(f"[data_agent] Price data: {price_data.get('current_price')} "
              f"{price_data.get('currency')} | MCap: {price_data.get('market_cap')}")
    except Exception as e:
        errors.append(f"price_data_fetch_failed: {e}")
        print(f"[data_agent] WARNING: price fetch failed: {e}")

    # ------------------------------------------------------------------
    # Raw financials
    # ------------------------------------------------------------------
    raw_financials = None
    try:
        raw_financials = fetch_raw_financials(ticker, analysis_date)
        company_name = raw_financials.get("info", {}).get("longName", ticker)
        n_income_rows = len(raw_financials.get("income_stmt", []))
        print(f"[data_agent] Financials: {n_income_rows} income statement periods")
    except Exception as e:
        errors.append(f"financials_fetch_failed: {e}")
        company_name = ticker
        print(f"[data_agent] WARNING: financials fetch failed: {e}")

    # ------------------------------------------------------------------
    # News — English (Tavily) + Multilingual
    # ------------------------------------------------------------------
    news_items = []
    company_name = (
        raw_financials.get("info", {}).get("longName", ticker)
        if raw_financials
        else ticker
    )

    try:
        en_news = fetch_english_news(ticker, company_name, analysis_date, max_results=10)
        news_items.extend(en_news)
        print(f"[data_agent] English news: {len(en_news)} items")
    except Exception as e:
        errors.append(f"english_news_fetch_failed: {e}")
        print(f"[data_agent] WARNING: English news fetch failed: {e}")

    try:
        ml_news = fetch_multilingual_news(ticker, company_name, analysis_date)
        news_items.extend(ml_news)
        if ml_news:
            langs = set(item.get("language_original") for item in ml_news)
            print(f"[data_agent] Multilingual news: {len(ml_news)} items | langs: {langs}")
        else:
            print(f"[data_agent] Multilingual news: 0 items (stubs active)")
    except Exception as e:
        errors.append(f"multilingual_news_fetch_failed: {e}")
        print(f"[data_agent] WARNING: multilingual news failed: {e}")

    print(f"[data_agent] Total news items: {len(news_items)}")
    print(f"[data_agent] Errors: {errors if errors else 'none'}")
    print(f"[data_agent] Done.\n")

    return {
        "price_data": price_data,
        "raw_financials": raw_financials,
        "news_items": news_items if news_items else [],
        "errors": errors,
    }


def _get_company_name(ticker: str) -> str:
    """Best-effort company name from ticker."""
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        return info.get("longName", ticker)
    except Exception:
        return ticker
