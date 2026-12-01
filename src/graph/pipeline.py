"""
src/graph/pipeline.py

Builds and compiles the LangGraph research pipeline.

Graph structure:
    START
      │
      ▼
  data_agent          ← fetches price, financials, news (incl. multilingual)
      │
      ▼
  analytics_node      ← pure pandas: computes all financial ratios (NO LLM)
      │
      ▼
  sentiment_agent     ← LLM: structured sentiment from translated news
      │
      ▼
  thesis_agent        ← LLM: synthesises metrics + sentiment into ThesisJSON
      │
      ▼
  writer_agent        ← LLM: renders ThesisJSON to markdown brief
      │
      ▼
  qa_agent            ← LLM: structured verdict (PASS / NEEDS_REVISION)
      │
      ├─── PASS ──────────────────────────────────────────────▶ END
      │
      └─── NEEDS_REVISION (revision_count < MAX_REVISIONS) ──▶ thesis_agent
           NEEDS_REVISION (circuit breaker triggered)     ──▶ END

The conditional edge (route_after_qa) is the key LangGraph-specific feature
demonstrated here — it shows understanding of stateful routing, not just
linear chains.
"""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from src.graph.state import ResearchState
from src.agents.data_agent import data_agent
from src.agents.analytics_node import analytics_node
from src.agents.sentiment_agent import sentiment_agent
from src.agents.thesis_agent import thesis_agent
from src.agents.writer_agent import writer_agent
from src.agents.qa_agent import finalize_report, qa_agent, route_after_qa


def build_pipeline(use_checkpointer: bool = True):
    """
    Build and compile the equity research pipeline.

    Args:
        use_checkpointer: If True, attach MemorySaver so the graph can be
                          resumed after interruption. Set False for testing.

    Returns:
        Compiled LangGraph app (callable with .invoke() or .stream())
    """
    builder = StateGraph(ResearchState)

    # --- Register nodes ---
    builder.add_node("data_agent", data_agent)
    builder.add_node("analytics_node", analytics_node)
    builder.add_node("sentiment_agent", sentiment_agent)
    builder.add_node("thesis_agent", thesis_agent)
    builder.add_node("writer_agent", writer_agent)
    builder.add_node("qa_agent", qa_agent)

    # --- Linear edges ---
    builder.add_edge(START, "data_agent")
    builder.add_edge("data_agent", "analytics_node")
    builder.add_edge("analytics_node", "sentiment_agent")
    builder.add_edge("sentiment_agent", "thesis_agent")
    builder.add_edge("thesis_agent", "writer_agent")
    builder.add_edge("writer_agent", "qa_agent")

    builder.add_node("finalize_report", finalize_report)

    # --- Conditional edge: QA verdict drives routing ---
    builder.add_conditional_edges(
        "qa_agent",
        route_after_qa,
        {
            "thesis_agent": "thesis_agent",     # revision loop back
            "finalize": "finalize_report",      # pass or circuit breaker
        },
    )
    builder.add_edge("finalize_report", END)

    # --- Compile ---
    checkpointer = MemorySaver() if use_checkpointer else None
    app = builder.compile(checkpointer=checkpointer)

    return app
