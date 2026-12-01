# src/graph/state.py

from __future__ import annotations
from typing import TypedDict, Optional, Any
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────
# QA data structures
# ─────────────────────────────────────────────

class QAVerdict(TypedDict):
    """
    One QA evaluation pass. Stored in qa_history list
    so every revision is auditable.
    """
    verdict: str                    # "PASS" or "NEEDS_REVISION"
    confidence: float
    revision_number: int
    passed_criteria: list[str]
    failed_criteria: list[str]
    revision_notes: str
    unsupported_numbers: list[str]  # Brief's numbers found in no source


# ─────────────────────────────────────────────
# The shared LangGraph state
# ─────────────────────────────────────────────

class ResearchState(TypedDict):
    """
    Single shared state TypedDict that every LangGraph node
    reads from and writes to. Each node receives the full state
    and returns only the keys it modifies.
    """

    # ── Input ──────────────────────────────────────────────────
    ticker: str                          # e.g. "AAPL", "D05.SI", "PTT.BK"
    analysis_date: str                   # e.g. "2026-06-22" — YYYY-MM-DD
    language_hint: Optional[str]         # e.g. "zh", "th", "en"

    # ── Data layer (populated by data_agent) ───────────────────
    price_data: Optional[dict[str, Any]]         # fetch_price_data() output
    raw_financials: Optional[dict[str, Any]]     # fetch_raw_financials() output
    news_items: Optional[list[dict]]             # English + multilingual news
    sec_chunks: Optional[list[dict]]         # Retrieved SEC filing chunks (RAG)

    # ── Analytics layer (populated by analytics_node — no LLM) ─
    financial_metrics: Optional[dict[str, Any]]  # compute_financial_metrics() output

    # ── Agent outputs ──────────────────────────────────────────
    sentiment_result: Optional[dict[str, Any]]   # SentimentAgent output
    thesis_json: Optional[dict[str, Any]]        # ThesisAgent structured output
    report_md: Optional[str]                     # WriterAgent markdown brief

    # ── QA loop ────────────────────────────────────────────────
    qa_history: list[QAVerdict]          # Full audit trail of every QA pass
    revision_count: int                  # How many NEEDS_REVISION verdicts so far
    qa_status: Optional[str]             # "passed" | "failed" (set by finalize_report)

    # ── Observability ──────────────────────────────────────────
    token_usage: dict[str, int]          # Per-agent token counts
    errors: list[str]                    # Non-fatal errors accumulated


# ─────────────────────────────────────────────
# Initial state factory
# ─────────────────────────────────────────────

def make_initial_state(ticker: str, analysis_date: str) -> ResearchState:
    """
    Creates a clean initial state for a new pipeline run.
    Called by main.py before invoking the graph.
    """
    return ResearchState(
        ticker=ticker,
        analysis_date=analysis_date,
        language_hint=None,
        price_data=None,
        raw_financials=None,
        news_items=None,
        sec_chunks=None,
        financial_metrics=None,
        sentiment_result=None,
        thesis_json=None,
        report_md=None,
        qa_history=[],
        revision_count=0,
        qa_status=None,
        token_usage={},
        errors=[],
    )