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

from src.agents.evidence import format_metrics, format_news, format_price, format_sec_excerpts
from src.graph.state import ResearchState, QAVerdict
from src.utils.llm import call_llm

MAX_REVISIONS = 2  # Revision rounds allowed before the circuit breaker stops the loop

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
    unsupported_numbers: list[str] = Field(
        default_factory=list,
        description=(
            "ONLY the numbers you judged unsupported: each one quoted as it "
            "appears in the brief, with a few words of context. Do not list "
            "numbers you checked and found supported, and do not write your "
            "reasoning here (use revision_notes). Empty list if none."
        ),
    )


SYSTEM_PROMPT = f"""You are a senior research editor reviewing an equity research brief.

Evaluate the brief against these criteria:
{chr(10).join(f'  - {c}' for c in QA_CRITERIA)}

You are given the brief and every SOURCE the analysts worked from: price data,
the computed financial metrics, the news articles, the news sentiment summary,
the SEC filing excerpts, and the structured thesis.

How to judge no_invented_numbers:
- Check EVERY number in the brief (prices, %, $ amounts, multiples, counts, dates).
- A number is supported if it appears in any SOURCE section, allowing for
  rounding and unit changes ($45,765 million = $45.8B; 0.2638 = 26.4%).
- A number is also supported if it is correct simple arithmetic on source
  numbers (a difference, ratio or % change). Check the arithmetic.
- Anything else is unsupported, however plausible, including facts the
  writer may know from memory. List each one in unsupported_numbers.
- The structured thesis is itself written by an LLM: a number that appears
  only in the thesis, and in no other source, is unsupported.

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
    price_data = state.get("price_data") or {}
    news_items = state.get("news_items") or []
    sec_chunks = state.get("sec_chunks") or []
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
            "unsupported_numbers": [],
        }
        qa_history.append(verdict_obj)
        return {
            "qa_history": qa_history,
            "revision_count": revision_count + 1,
            "token_usage": token_usage,
        }

    # QA must see every source the thesis/writer saw, formatted identically
    # (src/agents/evidence.py) — otherwise real filing/news figures look
    # invented, and genuine inventions can't be told apart from them.
    import json
    sec_excerpts = format_sec_excerpts(sec_chunks) or "=== SEC FILING EXCERPTS ===\nNone."
    user_message = (
        f"Review this equity research brief for {ticker} "
        f"(analysis date {state.get('analysis_date', 'unknown')}).\n\n"
        f"=== RESEARCH BRIEF (to evaluate) ===\n"
        f"{report_md}\n\n"
        f"##### SOURCES #####\n\n"
        f"=== SOURCE: PRICE DATA ===\n{format_price(price_data)}\n\n"
        f"=== SOURCE: FINANCIAL METRICS (computed in Python) ===\n"
        f"{format_metrics(financial_metrics)}\n\n"
        f"=== SOURCE: NEWS SENTIMENT SUMMARY ===\n"
        f"Signal: {sentiment_result.get('signal', 'N/A')} | "
        f"Themes: {', '.join(sentiment_result.get('key_themes', []))}\n"
        f"Notable news: {'; '.join(sentiment_result.get('notable_items', []))}\n\n"
        f"=== SOURCE: NEWS ARTICLES ===\n{format_news(news_items)}\n\n"
        f"SOURCE: {sec_excerpts}\n\n"
        f"=== STRUCTURED THESIS (LLM-written; not a source of numbers) ===\n"
        f"{json.dumps(thesis_json, indent=2)}\n\n"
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
        "unsupported_numbers": result.unsupported_numbers,
    }

    qa_history.append(verdict_obj)

    new_revision_count = revision_count + (1 if result.verdict == "NEEDS_REVISION" else 0)

    print(f"[qa_agent] Verdict: {result.verdict} | "
          f"Confidence: {result.confidence:.2f} | "
          f"Tokens: {tokens}")
    print(f"[qa_agent] Passed: {result.passed_criteria}")
    if result.unsupported_numbers:
        print(f"[qa_agent] Unsupported numbers: {result.unsupported_numbers}")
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

    revision_count = the number of NEEDS_REVISION verdicts so far. Revisions
    already done = revision_count - 1, so another revision is allowed while
    revision_count <= MAX_REVISIONS. With MAX_REVISIONS = 2 that is up to two
    revision rounds (three QA passes) before the circuit breaker stops the loop.

    Every path ends at finalize_report, which flags a brief QA never passed.
    """
    qa_history = state.get("qa_history", [])
    revision_count = state.get("revision_count", 0)

    if not qa_history:
        return "finalize"  # Shouldn't happen; finalize flags it as unreviewed

    last_verdict = qa_history[-1].get("verdict", "NEEDS_REVISION")

    if last_verdict == "PASS":
        print(f"[router] QA PASSED — finalizing")
        return "finalize"

    if revision_count > MAX_REVISIONS:
        print(f"[router] Circuit breaker: {MAX_REVISIONS} revisions done and QA still "
              f"fails — finalizing with a warning")
        return "finalize"

    print(f"[router] QA NEEDS_REVISION — revision {revision_count} of {MAX_REVISIONS}")
    return "thesis_agent"


def finalize_report(state: ResearchState) -> dict[str, Any]:
    """
    Last node. Records whether QA approved the brief, and if it did not, puts
    a warning banner at the top of report_md so a rejected brief can never be
    mistaken for an approved one (CLI output, saved file and dashboard alike).
    """
    qa_history = state.get("qa_history", [])
    report_md = state.get("report_md") or ""
    last = qa_history[-1] if qa_history else None

    if last and last.get("verdict") == "PASS":
        return {"qa_status": "passed"}

    if last is None:
        detail = "QA never reviewed it."
    else:
        revisions = max(len(qa_history) - 1, 0)
        detail = (f"It failed review after {revisions} revision(s) and was released "
                  f"because the revision limit was reached.")
    lines = [f"> **⚠ QA did not approve this brief.** {detail}"]
    if last and last.get("failed_criteria"):
        lines.append(f"> Failed criteria: {', '.join(last['failed_criteria'])}.")
    if last and last.get("unsupported_numbers"):
        lines.append(f"> Unsupported numbers: {'; '.join(last['unsupported_numbers'])}.")
    lines.append("> Check its figures against the sources before relying on it.")

    print(f"[finalize] QA did not approve the brief — warning banner added")
    return {
        "qa_status": "failed",
        "report_md": "\n>\n".join(lines) + "\n\n" + report_md,
    }
