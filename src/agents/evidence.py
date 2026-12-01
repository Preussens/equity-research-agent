"""
src/agents/evidence.py

Formats the source data agents reason over, in one place, so that every agent
which must agree on "what the evidence was" sees the same text:

  - thesis_agent builds its thesis from these sources
  - qa_agent checks the brief's numbers against the SAME sources

If QA saw less than the thesis agent did, it would flag real filing or news
figures as invented (and could not tell genuine inventions apart).
"""

from __future__ import annotations

from src.rag.retriever import context_text, select_context_chunks


def _fmt(v) -> str:
    return "N/A" if v is None else f"{v:.2f}"


def _pct(v) -> str:
    return "N/A" if v is None else f"{v * 100:.1f}%"


def format_metrics(metrics: dict) -> str:
    """FinancialMetrics (computed by analytics_node) as a readable block."""
    if not metrics:
        return "No financial metrics available."

    lines = [
        "=== VALUATION ===",
        f"P/E ratio:     {_fmt(metrics.get('pe_ratio'))}x",
        f"P/B ratio:     {_fmt(metrics.get('pb_ratio'))}x",
        f"EV/EBITDA:     {_fmt(metrics.get('ev_ebitda'))}x",
        f"P/S ratio:     {_fmt(metrics.get('ps_ratio'))}x",
        "\n=== PROFITABILITY ===",
        f"Gross margin:  {_pct(metrics.get('gross_margin'))}",
        f"Operating margin: {_pct(metrics.get('operating_margin'))}",
        f"Net margin:    {_pct(metrics.get('net_margin'))}",
        f"ROE:           {_pct(metrics.get('roe'))}",
        f"ROA:           {_pct(metrics.get('roa'))}",
        f"ROIC:          {_pct(metrics.get('roic'))}",
        "\n=== GROWTH ===",
        f"Revenue CAGR (3Y):  {_pct(metrics.get('revenue_cagr_3y'))}",
        f"Earnings CAGR (3Y): {_pct(metrics.get('earnings_cagr_3y'))}",
        f"Gross margin trend: {metrics.get('gross_margin_trend', 'N/A')}",
        "\n=== SOLVENCY ===",
        f"Debt/Equity:   {_fmt(metrics.get('debt_to_equity'))}x",
        f"Current ratio: {_fmt(metrics.get('current_ratio'))}x",
        f"Interest coverage: {_fmt(metrics.get('interest_coverage'))}x",
        "\n=== CASH FLOW ===",
        f"FCF yield:     {_pct(metrics.get('fcf_yield'))}",
        f"CapEx/Revenue: {_pct(metrics.get('capex_to_revenue'))}",
    ]
    flags = metrics.get("data_quality_flags", [])
    if flags:
        lines.append(f"\n⚠ DATA QUALITY FLAGS: {', '.join(flags)}")
    return "\n".join(lines)


def format_price(price_data: dict) -> str:
    return (
        f"Current price: {price_data.get('current_price', 'N/A')} "
        f"{price_data.get('currency', 'USD')}\n"
        f"52W high: {price_data.get('price_52w_high', 'N/A')} | "
        f"52W low: {price_data.get('price_52w_low', 'N/A')}\n"
        f"Market cap: {price_data.get('market_cap', 'N/A')}\n"
        f"Beta: {price_data.get('beta', 'N/A')}"
    )


def format_news(news_items: list[dict], limit: int = 20) -> str:
    """The raw articles (title + summary) the sentiment step analysed."""
    if not news_items:
        return "No news articles."
    parts = []
    for i, item in enumerate(news_items[:limit], 1):
        translated = " [translated]" if item.get("translated") else ""
        parts.append(
            f"{i}. [{item.get('source', 'unknown')}{translated} | "
            f"{item.get('published_at', 'unknown date')}]\n"
            f"   Title: {item.get('title', '')}\n"
            f"   Summary: {item.get('summary', '')}"
        )
    return "\n\n".join(parts)


def format_sec_excerpts(sec_chunks: list[dict]) -> str:
    """
    The 10-K excerpts given to the LLM: each query's best match first, whole
    chunks (same selection the retrieval eval scores). "" when none.
    """
    if not sec_chunks:
        return ""
    selected = select_context_chunks(sec_chunks)
    parts = []
    for i, chunk in enumerate(selected, 1):
        meta = chunk.get("metadata", {})
        parts.append(
            f"{i}. [{meta.get('section_hint', 'unknown')} | "
            f"relevance: {chunk.get('relevance_score', 0):.3f}]\n"
            f"{context_text(chunk)}"
        )
    meta = selected[0].get("metadata", {})
    return (
        f"=== SEC FILING EXCERPTS ({meta.get('form_type', '10-K')}, "
        f"filed {meta.get('filing_date') or 'unknown date'}) ===\n"
        + "\n\n".join(parts)
    )
