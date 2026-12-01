"""
src/agents/thesis_agent.py

Investment thesis formation agent.

Reads financial_metrics (computed by analytics_node) and sentiment_result,
synthesises them into a structured ThesisJSON. The LLM interprets
pre-computed numbers — it does not compute anything.

Key interview talking point:
  "The LLM receives computed P/E, margin trends, and CAGR figures — it never
   sees raw financial statement rows. This means any numerical claim in the
   thesis is grounded in verified Python output, not LLM arithmetic."

LangGraph contract:
  - Input:  ResearchState (reads: ticker, price_data, financial_metrics, sentiment_result)
  - Output: partial dict (writes: thesis_json, token_usage["thesis"])
"""

from __future__ import annotations

import json
from typing import Any, Optional
from pydantic import BaseModel, Field

from src.graph.state import ResearchState
from src.agents.evidence import format_metrics, format_price, format_sec_excerpts
from src.utils.llm import call_llm


# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------

class ThesisOutput(BaseModel):
    """Structured investment thesis — what the LLM must return via tool_use."""
    recommendation: str = Field(
        description="Investment recommendation. Must be one of: 'BUY', 'HOLD', 'SELL'"
    )
    conviction: str = Field(
        description="Conviction level. Must be one of: 'HIGH', 'MEDIUM', 'LOW'"
    )
    target_price_rationale: str = Field(
        description="Brief rationale for valuation, referencing specific metrics provided"
    )
    bull_case: list[str] = Field(
        description="3-5 specific bullish arguments grounded in the provided metrics and news themes",
        min_length=2, max_length=5
    )
    bear_case: list[str] = Field(
        description="2-4 specific risk factors grounded in the provided data",
        min_length=1, max_length=4
    )
    key_metrics_cited: list[str] = Field(
        description="Names of specific metrics from the provided data that drove this thesis"
    )
    news_themes_cited: list[str] = Field(
        description="News themes from the sentiment analysis that influenced this thesis"
    )


SYSTEM_PROMPT = """You are a senior equity research analyst at an institutional fund.

Your task is to synthesise pre-computed financial metrics and news sentiment into a
structured investment thesis.

Critical rules:
- You are interpreting numbers that were computed for you — do NOT perform your own
  calculations. Reference the provided metrics by name and value.
- All claims in bull_case and bear_case must be traceable to specific metrics or news
  themes in the input. Do not make claims not grounded in the provided data.
- recommendation must be exactly 'BUY', 'HOLD', or 'SELL'.
- conviction must be exactly 'HIGH', 'MEDIUM', or 'LOW'.
- If data quality flags are present, lower conviction accordingly.
- key_metrics_cited should name the specific metrics (e.g. "pe_ratio", "revenue_cagr_3y")
  that most influenced the recommendation.
"""


def thesis_agent(state: ResearchState) -> dict[str, Any]:
    """
    LangGraph node: synthesise financial metrics and sentiment into a thesis.
    """
    ticker = state["ticker"]
    price_data = state.get("price_data") or {}
    financial_metrics = state.get("financial_metrics") or {}
    sentiment_result = state.get("sentiment_result") or {}
    sec_chunks = state.get("sec_chunks") or []
    token_usage = dict(state.get("token_usage", {}))
    qa_history = state.get("qa_history", [])

    print(f"\n[thesis_agent] Forming thesis for {ticker} "
          f"(revision: {state.get('revision_count', 0)})")

    # On a revision, EDIT the previous thesis rather than writing a new one.
    # Re-deriving from scratch let the rating flip (BUY -> HOLD in the 1 Dec
    # run) when QA had only asked for a missing news theme.
    previous_thesis = state.get("thesis_json") or {}
    revision_context = ""
    if qa_history and qa_history[-1].get("verdict") != "PASS":
        last_qa = qa_history[-1]
        unsupported = last_qa.get("unsupported_numbers") or []
        revision_context = (
            f"\n\n=== REVISION REQUEST (from QA) ===\n"
            f"Your previous thesis is below. Revise it to fix ONLY the issues QA "
            f"raised, and keep everything else as it is. In particular, keep the "
            f"recommendation and conviction unless a QA issue directly shows they "
            f"are unsupported by the data.\n\n"
            f"QA notes:\n{last_qa.get('revision_notes', '')}\n"
            f"Failed criteria: {last_qa.get('failed_criteria', [])}\n"
            + (f"Unsupported numbers to remove or source: {unsupported}\n" if unsupported else "")
            + f"\nPrevious thesis:\n{json.dumps(previous_thesis, indent=2)}\n"
            f"==================================\n"
        )

    # Format sentiment
    sentiment_text = (
        f"Signal: {sentiment_result.get('signal', 'N/A')} "
        f"(confidence: {sentiment_result.get('confidence', 0):.2f})\n"
        f"Key themes: {', '.join(sentiment_result.get('key_themes', []))}\n"
        f"Notable news: {'; '.join(sentiment_result.get('notable_items', []))}\n"
        f"Language coverage: {sentiment_result.get('language_coverage', {})}"
    )

    # Same formatting QA uses to check the brief (src/agents/evidence.py)
    price_text = format_price(price_data)
    sec_excerpts = format_sec_excerpts(sec_chunks)
    sec_context = f"\n\n{sec_excerpts}" if sec_excerpts else ""

    user_message = (
        f"Company: {ticker}\n"
        f"Analysis date: {state['analysis_date']}\n\n"
        f"=== PRICE DATA ===\n{price_text}\n\n"
        f"=== FINANCIAL METRICS (pre-computed) ===\n"
        f"{format_metrics(financial_metrics)}\n\n"
        f"=== NEWS SENTIMENT ===\n{sentiment_text}"
        f"{sec_context}"
        f"{revision_context}\n\n"
        + (f"Return the revised thesis for {ticker}." if revision_context
           else f"Form a structured investment thesis for {ticker}.")
    )

    result, tokens = call_llm(
        system_prompt=SYSTEM_PROMPT,
        user_message=user_message,
        response_model=ThesisOutput,
    )

    token_usage["thesis"] = token_usage.get("thesis", 0) + tokens

    thesis_json = {
        "recommendation": result.recommendation,
        "conviction": result.conviction,
        "target_price_rationale": result.target_price_rationale,
        "bull_case": result.bull_case,
        "bear_case": result.bear_case,
        "key_metrics_cited": result.key_metrics_cited,
        "news_themes_cited": result.news_themes_cited,
    }

    print(f"[thesis_agent] Recommendation: {result.recommendation} "
          f"({result.conviction} conviction) | Tokens: {tokens}")
    print(f"[thesis_agent] Bull cases: {len(result.bull_case)} | "
          f"Bear cases: {len(result.bear_case)}")

    update: dict[str, Any] = {"thesis_json": thesis_json, "token_usage": token_usage}

    # A revision should not move the rating; record it if it does
    before = (previous_thesis.get("recommendation"), previous_thesis.get("conviction"))
    after = (result.recommendation, result.conviction)
    if revision_context and before[0] and before != after:
        note = (f"rating_changed_on_revision: {before[0]} ({before[1]}) -> "
                f"{after[0]} ({after[1]})")
        print(f"[thesis_agent] WARNING: {note}")
        update["errors"] = list(state.get("errors", [])) + [note]

    print(f"[thesis_agent] Done.\n")
    return update
