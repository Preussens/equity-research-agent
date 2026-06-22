from __future__ import annotations
from typing import TypedDict, Optional, Any
from pydantic import BaseModel, Field


class QACriterion(BaseModel):
    criterion: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    notes: str = ""


class QAVerdict(BaseModel):
    overall_pass: bool
    criteria: list[QACriterion]
    revision_instructions: Optional[str] = None
    revision_count: int = 0


class ResearchState(TypedDict):
    ticker: str
    language_hint: Optional[str]
    raw_market_data: Optional[dict[str, Any]]
    raw_news_articles: Optional[list[dict]]
    raw_sec_chunks: Optional[list[str]]
    computed_metrics: Optional[dict[str, Any]]
    sentiment_summary: Optional[str]
    investment_thesis: Optional[str]
    research_brief: Optional[str]
    qa_verdict: Optional[QAVerdict]
    revision_history: list[str]
    error: Optional[str]
    current_node: Optional[str]
