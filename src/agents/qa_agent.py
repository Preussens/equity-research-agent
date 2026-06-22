"""
src/agents/qa_agent.py

Quality assurance agent.

Evaluates the written research brief against the structured thesis and
financial metrics. Returns a typed QAVerdict that drives the conditional
edge in the LangGraph graph.

Key design decisions:
  1. QA criteria are explicitly enumerated (not LLM-defined) — this means
     an interviewer can ask "what does your QA agent check?" and you have
     a precise list, not "whatever the LLM decides"
  2. QAVerdict is a Pydantic model stored in qa_history — full audit trail
  3. revision_notes are specific and actionable — the writer agent can act
     on them without ambiguity
  4. The circuit breaker (revision_count >= MAX_REVISIONS) is enforced in
     the router, not here — QA just evaluates honestly

LangGraph contract:
  - Input:  ResearchState (reads: report_md, thesis_json, financial_metrics,
                           sentiment_result, revision_count)
  - Output: partial dict (writes: qa_history, revision_count, token_usage["qa"])
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

from src.graph.state import ResearchState, QAVerdict
from src.utils.llm import call_llm

MAX_REVISIONS = 2  # After this many NEEDS_REVISION, force END regardless

# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------

# The QA criteria the LLM evaluates against — explicitly enumerated
QA_CRITERIA = [
    "thesis_supported_by_provided_metrics",    # Claims trace back to financial_metrics
    "no_invented_numbers",                      # LLM did not hallucinate figures
    "bull_bear_balance",                        # Both cases are substantive
    "news_themes_referenced",                   # Sentiment findings appear in brief
    "professional_tone_and_format",             # Meets institutional quality bar
    "data_gaps_acknowledged",                   # Missing data flagged, not ignored
]


class QAOutput(BaseModel):
    """Structured QA verdict — what the LLM must return via tool_use."""
    verdict: str = Field(
        description="Must be exactly 'PASS' or 'NEEDS_REVISION'"
    )
    confidence: float = Field(
        description="Confidence in the verdict, 0.0 to 1.0",
        ge=0.0, le=1.0
    )
    passed_criteria: list[str] = Field(
        description="List of criteria names from the provided list that this brief passes"
    )
    failed_criteria: list[str] = Field(
        description="List of criteria names from the provided list that this brief fails"
    )
    revision_notes: str = Field(
        description=(
            "If verdict is NEEDS_REVISION: specific, actionable instructions for the writer. "
            "If verdict is PASS: empty string."
        )
    )


SYSTEM_PROMPT = f"""You are a senior research editor reviewing an equity research brief.

Evaluate the brief against these criteria:
{chr(10).join(f'  - {c}' for c in QA_CRITERIA)}

Rules:
- verdict must be exactly 'PASS' or 'NEEDS_REVISION'
- passed_criteria and failed_criteria must contain criterion names from the list above
- If ANY criterion fails, verdict must be 'NEEDS_REVISION'
- revision_notes must be specific enough that the writer can act on them:
  BAD: "improve the analysis"
  GOOD: "The bear_case mentions 'regulatory risk' but the brief does not explain
         what specific regulation poses a risk. Add one sentence citing the relevant
         data quality flag or news theme."
- Be strict: institutional research must be accurate and traceable
"""


def qa_agent(state: ResearchState) -> dict[str, Any]:
    """
    LangGraph node: evaluate the research brief and return a structured verdict.
    """
    ticker = state["ticker"]
    report_md = state.get("report_md") or ""
    thesis_json = state.get("thesis_json") or {}
    financial_metrics = state.get("financial_metrics") or {}
    sentiment_result = state.get("sentiment_result") or {}
    revision_count = state.get("revision_count", 0)
    qa_history = list(state.get("qa_history", []))
    token_usage = dict(state.get("token_usage", {}))

    this_revision_number = revision_count + 1
    print(f"\n[qa_agent] Evaluating brief for {ticker} "
          f"(revision #{this_revision_number})")

    if not report_md:
        print("[qa_agent] No report_md in state — auto-failing")
        verdict_obj: QAVerdict = {
            "verdict": "NEEDS_REVISION",
            "confidence": 1.0,
            "revision_number": this_revision_number,
            "failed_criteria": ["no_report_generated"],
            "revision_notes": "No report was written. Writer agent must produce report_md.",
            "passed_criteria": [],
        }
        qa_history.append(verdict_obj)
        return {
            "qa_history": qa_history,
            "revision_count": revision_count + 1,
            "token_usage": token_usage,
        }

    # Format data for QA prompt
    import json
    user_message = (
        f"Review this equity research brief for {ticker}.\n\n"
        f"=== RESEARCH BRIEF (to evaluate) ===\n"
        f"{report_md}\n\n"
        f"=== STRUCTURED THESIS (source of truth) ===\n"
        f"{json.dumps(thesis_json, indent=2)}\n\n"
        f"=== FINANCIAL METRICS PROVIDED TO WRITER ===\n"
        f"P/E: {financial_metrics.get('pe_ratio', 'N/A')}x | "
        f"P/B: {financial_metrics.get('pb_ratio', 'N/A')}x | "
        f"Net margin: {_pct(financial_metrics.get('net_margin'))} | "
        f"ROE: {_pct(financial_metrics.get('roe'))} | "
        f"Revenue CAGR (3Y): {_pct(financial_metrics.get('revenue_cagr_3y'))}\n"
        f"Data quality flags: {financial_metrics.get('data_quality_flags', [])}\n\n"
        f"=== NEWS SENTIMENT ===\n"
        f"Signal: {sentiment_result.get('signal', 'N/A')} | "
        f"Themes: {', '.join(sentiment_result.get('key_themes', []))}\n\n"
        f"Evaluate the brief against the criteria and return a structured verdict."
    )

    result, tokens = call_llm(
        system_prompt=SYSTEM_PROMPT,
        user_message=user_message,
        response_model=QAOutput,
    )

    token_usage["qa"] = token_usage.get("qa", 0) + tokens

    verdict_obj: QAVerdict = {
        "verdict": result.verdict,
        "confidence": result.confidence,
        "revision_number": this_revision_number,
        "failed_criteria": result.failed_criteria,
        "revision_notes": result.revision_notes,
        "passed_criteria": result.passed_criteria,
    }

    qa_history.append(verdict_obj)

    new_revision_count = revision_count + (1 if result.verdict == "NEEDS_REVISION" else 0)

    print(f"[qa_agent] Verdict: {result.verdict} | "
          f"Confidence: {result.confidence:.2f} | "
          f"Tokens: {tokens}")
    print(f"[qa_agent] Passed: {result.passed_criteria}")
    if result.failed_criteria:
        print(f"[qa_agent] Failed: {result.failed_criteria}")
        print(f"[qa_agent] Notes: {result.revision_notes[:200]}")
    print(f"[qa_agent] Done.\n")

    return {
        "qa_history": qa_history,
        "revision_count": new_revision_count,
        "token_usage": token_usage,
    }


def route_after_qa(state: ResearchState) -> str:
    """
    Conditional edge function — called by LangGraph after the qa_agent node.
    Returns the name of the next node.

    Circuit breaker: if revision_count has hit MAX_REVISIONS, force END
    regardless of the verdict. This prevents infinite LLM loops.
    """
    qa_history = state.get("qa_history", [])
    revision_count = state.get("revision_count", 0)

    if not qa_history:
        return "writer_agent"  # Shouldn't happen, but safe default

    last_verdict = qa_history[-1].get("verdict", "NEEDS_REVISION")

    # Circuit breaker: don't loop forever
    if revision_count >= MAX_REVISIONS:
        print(f"[router] Circuit breaker: {revision_count} revisions reached. "
              f"Forcing END (last verdict: {last_verdict})")
        return "END"

    if last_verdict == "PASS":
        print(f"[router] QA PASSED — routing to END")
        return "END"
    else:
        print(f"[router] QA NEEDS_REVISION — routing back to thesis_agent "
              f"(revision {revision_count}/{MAX_REVISIONS})")
        return "thesis_agent"


def _pct(v) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100:.1f}%"
