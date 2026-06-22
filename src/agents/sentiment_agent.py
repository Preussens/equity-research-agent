"""
src/agents/sentiment_agent.py

Sentiment analysis agent.

Reads news_items from state (already translated to English by the data agent).
Calls the LLM once with structured output (Pydantic SentimentOutput).
Tracks which languages were represented in the news corpus.

What virattt does:
  - news_sentiment.py passes headline strings to call_llm with a Sentiment Pydantic model
  - Only English news, no language coverage tracking

What we do differently:
  - Pass pre-translated items (may include zh, th originals)
  - Track language_coverage in the output (interview: "we can measure our multilingual
    ingestion pipeline's actual contribution")
  - Structured confidence score (0.0–1.0) for downstream QA

LangGraph contract:
  - Input:  ResearchState (reads: ticker, news_items)
  - Output: partial dict (writes: sentiment_result, token_usage["sentiment"])
"""

from __future__ import annotations

from typing import Any, Optional
from pydantic import BaseModel, Field

from src.graph.state import ResearchState
from src.utils.llm import call_llm


# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------

class SentimentOutput(BaseModel):
    """Structured sentiment output — what the LLM must return via tool_use."""
    signal: str = Field(
        description="Overall sentiment signal. Must be one of: 'bullish', 'bearish', 'neutral'"
    )
    confidence: float = Field(
        description="Confidence in the signal, between 0.0 and 1.0",
        ge=0.0, le=1.0
    )
    key_themes: list[str] = Field(
        description="3-5 key themes identified across the news corpus",
        min_length=1, max_length=5
    )
    notable_items: list[str] = Field(
        description="Top 3 specific headline summaries most influential to the signal",
        max_length=3
    )


SYSTEM_PROMPT = """You are a professional financial news analyst.

Your task is to analyse a set of news headlines and summaries for a publicly traded company
and return a structured sentiment assessment.

Rules:
- Base your signal ONLY on the provided news items, not prior knowledge of the company.
- If fewer than 3 news items are available, set confidence below 0.5.
- key_themes should be specific and actionable (e.g. "earnings beat guidance" not "positive news").
- notable_items should quote or closely paraphrase the most impactful headlines.
- signal must be exactly "bullish", "bearish", or "neutral" (lowercase).
"""


def sentiment_agent(state: ResearchState) -> dict[str, Any]:
    """
    LangGraph node: analyse news sentiment with structured output.
    """
    ticker = state["ticker"]
    news_items = state.get("news_items") or []
    token_usage = dict(state.get("token_usage", {}))

    print(f"\n[sentiment_agent] Analysing {len(news_items)} news items for {ticker}")

    if not news_items:
        print("[sentiment_agent] No news items — returning neutral with zero confidence")
        return {
            "sentiment_result": {
                "signal": "neutral",
                "confidence": 0.0,
                "key_themes": ["insufficient_news_data"],
                "notable_items": [],
                "language_coverage": {},
            },
            "token_usage": token_usage,
        }

    # ------------------------------------------------------------------
    # Build language coverage map BEFORE calling LLM
    # ------------------------------------------------------------------
    lang_coverage: dict[str, int] = {}
    for item in news_items:
        lang = item.get("language_original", "en")
        lang_coverage[lang] = lang_coverage.get(lang, 0) + 1

    # ------------------------------------------------------------------
    # Format news for LLM prompt
    # ------------------------------------------------------------------
    news_text_parts = []
    for i, item in enumerate(news_items[:20], 1):  # cap at 20 to control context
        translated_flag = " [translated]" if item.get("translated") else ""
        news_text_parts.append(
            f"{i}. [{item.get('source', 'unknown')}{translated_flag}]\n"
            f"   Title: {item.get('title', '')}\n"
            f"   Summary: {item.get('summary', '')[:300]}\n"
            f"   Date: {item.get('published_at', 'unknown')}"
        )

    news_text = "\n\n".join(news_text_parts)

    user_message = (
        f"Company: {ticker}\n"
        f"News items ({len(news_items)} total, showing up to 20):\n\n"
        f"{news_text}\n\n"
        f"Language breakdown: {lang_coverage}\n\n"
        f"Return a structured sentiment assessment for {ticker} based on this news."
    )

    # ------------------------------------------------------------------
    # LLM call with structured output
    # ------------------------------------------------------------------
    result, tokens = call_llm(
        system_prompt=SYSTEM_PROMPT,
        user_message=user_message,
        response_model=SentimentOutput,
    )

    token_usage["sentiment"] = token_usage.get("sentiment", 0) + tokens

    sentiment_result = {
        "signal": result.signal,
        "confidence": result.confidence,
        "key_themes": result.key_themes,
        "notable_items": result.notable_items,
        "language_coverage": lang_coverage,
    }

    print(f"[sentiment_agent] Signal: {result.signal} | "
          f"Confidence: {result.confidence:.2f} | "
          f"Tokens: {tokens}")
    print(f"[sentiment_agent] Themes: {result.key_themes}")
    print(f"[sentiment_agent] Language coverage: {lang_coverage}")
    print(f"[sentiment_agent] Done.\n")

    return {
        "sentiment_result": sentiment_result,
        "token_usage": token_usage,
    }
