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
from src.rag.retriever import context_text, select_context_chunks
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


def _format_metrics(metrics: dict) -> str:
    """Format FinancialMetrics dict as a readable section for the LLM prompt."""
    if not metrics:
        return "No financial metrics available."

    lines = []
    lines.append("=== VALUATION ===")
    lines.append(f"P/E ratio:     {_fmt(metrics.get('pe_ratio'))}x")
    lines.append(f"P/B ratio:     {_fmt(metrics.get('pb_ratio'))}x")
    lines.append(f"EV/EBITDA:     {_fmt(metrics.get('ev_ebitda'))}x")
    lines.append(f"P/S ratio:     {_fmt(metrics.get('ps_ratio'))}x")

    lines.append("\n=== PROFITABILITY ===")
    lines.append(f"Gross margin:  {_pct(metrics.get('gross_margin'))}")
    lines.append(f"Operating margin: {_pct(metrics.get('operating_margin'))}")
    lines.append(f"Net margin:    {_pct(metrics.get('net_margin'))}")
    lines.append(f"ROE:           {_pct(metrics.get('roe'))}")
    lines.append(f"ROA:           {_pct(metrics.get('roa'))}")
    lines.append(f"ROIC:          {_pct(metrics.get('roic'))}")

    lines.append("\n=== GROWTH ===")
    lines.append(f"Revenue CAGR (3Y):  {_pct(metrics.get('revenue_cagr_3y'))}")
    lines.append(f"Earnings CAGR (3Y): {_pct(metrics.get('earnings_cagr_3y'))}")
    lines.append(f"Gross margin trend: {metrics.get('gross_margin_trend', 'N/A')}")

    lines.append("\n=== SOLVENCY ===")
    lines.append(f"Debt/Equity:   {_fmt(metrics.get('debt_to_equity'))}x")
    lines.append(f"Current ratio: {_fmt(metrics.get('current_ratio'))}x")
    lines.append(f"Interest coverage: {_fmt(metrics.get('interest_coverage'))}x")

    lines.append("\n=== CASH FLOW ===")
    lines.append(f"FCF yield:     {_pct(metrics.get('fcf_yield'))}")
    lines.append(f"CapEx/Revenue: {_pct(metrics.get('capex_to_revenue'))}")

    flags = metrics.get("data_quality_flags", [])
    if flags:
        lines.append(f"\n⚠ DATA QUALITY FLAGS: {', '.join(flags)}")

    return "\n".join(lines)


def _fmt(v) -> str:
    if v is None:
        return "N/A"
    return f"{v:.2f}"


def _pct(v) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100:.1f}%"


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

    # Include revision notes from previous QA pass if this is a revision
    revision_context = ""
    if qa_history:
        last_qa = qa_history[-1]
        revision_context = (
            f"\n\n=== REVISION INSTRUCTIONS (from QA agent) ===\n"
            f"{last_qa.get('revision_notes', '')}\n"
            f"Failed criteria to address: {last_qa.get('failed_criteria', [])}\n"
            f"===========================================\n"
        )

    # Format sentiment
    sentiment_text = (
        f"Signal: {sentiment_result.get('signal', 'N/A')} "
        f"(confidence: {sentiment_result.get('confidence', 0):.2f})\n"
        f"Key themes: {', '.join(sentiment_result.get('key_themes', []))}\n"
        f"Notable news: {'; '.join(sentiment_result.get('notable_items', []))}\n"
        f"Language coverage: {sentiment_result.get('language_coverage', {})}"
    )

    # Format price context
    price_text = (
        f"Current price: {price_data.get('current_price', 'N/A')} "
        f"{price_data.get('currency', 'USD')}\n"
        f"52W high: {price_data.get('price_52w_high', 'N/A')} | "
        f"52W low: {price_data.get('price_52w_low', 'N/A')}\n"
        f"Market cap: {price_data.get('market_cap', 'N/A')}\n"
        f"Beta: {price_data.get('beta', 'N/A')}"
    )

    # Format SEC chunks
    sec_context = ""
    if sec_chunks:
        # Same selection the eval scores (eval/run_retrieval_eval.py):
        # each query's best match first, whole chunks
        sec_text_parts = []
        for i, chunk in enumerate(select_context_chunks(sec_chunks), 1):
            meta = chunk.get("metadata", {})
            sec_text_parts.append(
                f"{i}. [{meta.get('section_hint', 'unknown')} | "
                f"relevance: {chunk.get('relevance_score', 0):.3f}]\n"
                f"{context_text(chunk)}"
            )
        sec_context = (
            f"\n\n=== SEC FILING EXCERPTS ({meta.get('form_type', '10-K')}, "
            f"filed {meta.get('filing_date') or 'unknown date'}) ===\n"
            + "\n\n".join(sec_text_parts)
        )

    user_message = (
        f"Company: {ticker}\n"
        f"Analysis date: {state['analysis_date']}\n\n"
        f"=== PRICE DATA ===\n{price_text}\n\n"
        f"=== FINANCIAL METRICS (pre-computed) ===\n"
        f"{_format_metrics(financial_metrics)}\n\n"
        f"=== NEWS SENTIMENT ===\n{sentiment_text}"
        f"{revision_context}\n\n"
        f"{sec_context}\n\n"
        f"Form a structured investment thesis for {ticker}."
        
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
    print(f"[thesis_agent] Done.\n")

    return {
        "thesis_json": thesis_json,
        "token_usage": token_usage,
    }
