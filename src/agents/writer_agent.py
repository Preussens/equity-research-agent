"""
src/agents/writer_agent.py

Research brief writer agent.

Converts the structured thesis_json into a well-formatted markdown research
brief. Receives revision_notes from the QA agent when revising.

The separation between thesis_agent (structured JSON) and writer_agent (prose)
is deliberate: it means the QA agent can validate both the structure (via
thesis_json) and the prose (via report_md) independently.

LangGraph contract:
  - Input:  ResearchState (reads: ticker, thesis_json, financial_metrics,
                           sentiment_result, qa_history)
  - Output: partial dict (writes: report_md, token_usage["writer"])
"""

from __future__ import annotations

import json
from typing import Any

from src.graph.state import ResearchState
from src.utils.llm import call_llm


SYSTEM_PROMPT = """You are a professional equity research analyst writing a client-facing
investment research brief.

Format requirements:
- Use clean markdown: headers (##), bullet lists, bold for key numbers
- Length: 600-900 words
- Include all sections: Executive Summary, Investment Thesis, Financial Analysis,
  Risks, and Conclusion
- Every numerical claim must be traceable to the provided metrics
- Tone: professional, direct, institutional

Do NOT invent numbers. If a metric is N/A, acknowledge the data gap rather than estimating.
"""


def writer_agent(state: ResearchState) -> dict[str, Any]:
    """
    LangGraph node: render thesis JSON to markdown research brief.
    """
    ticker = state["ticker"]
    thesis_json = state.get("thesis_json") or {}
    financial_metrics = state.get("financial_metrics") or {}
    sentiment_result = state.get("sentiment_result") or {}
    price_data = state.get("price_data") or {}
    token_usage = dict(state.get("token_usage", {}))
    qa_history = state.get("qa_history", [])

    print(f"\n[writer_agent] Writing brief for {ticker} "
          f"(revision: {state.get('revision_count', 0)})")

    # Pass revision instructions if revising
    revision_note = ""
    if qa_history:
        last = qa_history[-1]
        if last.get("verdict") == "NEEDS_REVISION":
            revision_note = (
                f"\n\n⚠ REVISION REQUIRED. Address these issues:\n"
                f"{last.get('revision_notes', '')}\n"
                f"Failed criteria: {last.get('failed_criteria', [])}\n"
            )

    user_message = (
        f"Write a research brief for {ticker} based on the following structured thesis.\n\n"
        f"=== INVESTMENT THESIS (structured) ===\n"
        f"{json.dumps(thesis_json, indent=2)}\n\n"
        f"=== KEY FINANCIAL METRICS ===\n"
        f"P/E: {financial_metrics.get('pe_ratio', 'N/A')}x | "
        f"P/B: {financial_metrics.get('pb_ratio', 'N/A')}x | "
        f"EV/EBITDA: {financial_metrics.get('ev_ebitda', 'N/A')}x\n"
        f"Net margin: {_pct(financial_metrics.get('net_margin'))} | "
        f"ROE: {_pct(financial_metrics.get('roe'))} | "
        f"FCF yield: {_pct(financial_metrics.get('fcf_yield'))}\n"
        f"Revenue CAGR (3Y): {_pct(financial_metrics.get('revenue_cagr_3y'))} | "
        f"Debt/Equity: {financial_metrics.get('debt_to_equity', 'N/A')}x\n\n"
        f"=== NEWS SENTIMENT ===\n"
        f"Signal: {sentiment_result.get('signal', 'N/A')} "
        f"(confidence: {sentiment_result.get('confidence', 0):.2f})\n"
        f"Key themes: {', '.join(sentiment_result.get('key_themes', []))}\n\n"
        f"Current price: {price_data.get('current_price', 'N/A')} "
        f"{price_data.get('currency', 'USD')}"
        f"{revision_note}"
    )

    report_md, tokens = call_llm(
        system_prompt=SYSTEM_PROMPT,
        user_message=user_message,
        response_model=None,  # Free-form markdown output
    )

    token_usage["writer"] = token_usage.get("writer", 0) + tokens

    word_count = len(report_md.split())
    print(f"[writer_agent] Brief written: {word_count} words | Tokens: {tokens}")
    print(f"[writer_agent] Done.\n")

    return {
        "report_md": report_md,
        "token_usage": token_usage,
    }


def _pct(v) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100:.1f}%"
