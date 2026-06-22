"""
src/agents/analytics_node.py

Analytics node — computes FinancialMetrics from raw_financials.
This is a deterministic Python node, NOT an LLM call.

LangGraph contract:
  - Input:  ResearchState (reads: raw_financials)
  - Output: partial dict (writes: financial_metrics)

The separation of this node from the thesis_agent is the key design decision
that makes the system trustworthy and testable.
"""

from __future__ import annotations

from typing import Any

from src.graph.state import ResearchState
from src.analytics.compute import compute_financial_metrics


def analytics_node(state: ResearchState) -> dict[str, Any]:
    """
    LangGraph node: compute financial metrics from raw yfinance data.
    No LLM involved. All outputs are deterministic and unit-testable.
    """
    print(f"\n[analytics_node] Computing metrics for {state['ticker']}")

    raw = state.get("raw_financials")
    if raw is None:
        print("[analytics_node] WARNING: no raw_financials in state, skipping")
        return {
            "financial_metrics": {
                "pe_ratio": None, "pb_ratio": None, "ev_ebitda": None,
                "ps_ratio": None, "gross_margin": None, "operating_margin": None,
                "net_margin": None, "roe": None, "roa": None, "roic": None,
                "revenue_cagr_3y": None, "earnings_cagr_3y": None,
                "gross_margin_trend": "insufficient_data",
                "debt_to_equity": None, "current_ratio": None,
                "interest_coverage": None, "fcf_yield": None,
                "capex_to_revenue": None,
                "data_quality_flags": ["no_raw_financials"],
            }
        }

    metrics = compute_financial_metrics(raw)

    print(f"[analytics_node] P/E: {metrics.get('pe_ratio')} | "
          f"P/B: {metrics.get('pb_ratio')} | "
          f"EV/EBITDA: {metrics.get('ev_ebitda')}")
    print(f"[analytics_node] Net margin: {metrics.get('net_margin')} | "
          f"ROE: {metrics.get('roe')} | "
          f"FCF yield: {metrics.get('fcf_yield')}")
    print(f"[analytics_node] Rev CAGR 3Y: {metrics.get('revenue_cagr_3y')} | "
          f"Margin trend: {metrics.get('gross_margin_trend')}")
    print(f"[analytics_node] Data flags: {metrics.get('data_quality_flags') or 'none'}")
    print(f"[analytics_node] Done.\n")

    return {"financial_metrics": metrics}
