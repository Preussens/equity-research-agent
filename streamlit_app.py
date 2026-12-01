# streamlit_app.py

"""
Streamlit dashboard for the Multilingual Equity Research Pipeline.

Features:
  - Ticker input with example tickers
  - Live node-by-node progress tracking
  - Financial metrics panel with charts
  - Sentiment analysis display with language coverage
  - Full research brief with download button
  - Token usage and cost summary
  - QA audit trail
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from datetime import date
import sys
import os
from io import StringIO
import threading
import queue
import time

# ── Page config — must be first Streamlit call ──────────────────────────────
st.set_page_config(
    page_title="Equity Research Pipeline",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load env before any pipeline imports ────────────────────────────────────
from dotenv import load_dotenv
load_dotenv()

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border: 1px solid #313244;
        border-radius: 8px;
        padding: 16px;
        margin: 4px 0;
    }
    .node-complete { color: #a6e3a1; }
    .node-running  { color: #f9e2af; }
    .node-pending  { color: #6c7086; }
    .pass-badge {
        background: #a6e3a1;
        color: #1e1e2e;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.8em;
    }
    .fail-badge {
        background: #f38ba8;
        color: #1e1e2e;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: bold;
        font-size: 0.8em;
    }
    .recommendation-buy  { color: #a6e3a1; font-size: 2em; font-weight: bold; }
    .recommendation-hold { color: #f9e2af; font-size: 2em; font-weight: bold; }
    .recommendation-sell { color: #f38ba8; font-size: 2em; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📊 Equity Research")
    st.caption("Multilingual AI Pipeline")

    st.divider()

    ticker = st.text_input(
        "Ticker Symbol",
        value="AAPL",
        placeholder="e.g. AAPL, DBS, PTT",
        help="US, SGX (.SI), or Thai (.BK) tickers supported"
    ).upper().strip()

    analysis_date = st.date_input(
        "Analysis Date",
        value=date.today(),
        help="Date for the analysis"
    )

    st.caption("**Example tickers:**")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("AAPL", use_container_width=True):
            ticker = "AAPL"
    with col2:
        if st.button("DBS", use_container_width=True):
            ticker = "DBS"
    with col3:
        if st.button("PTT", use_container_width=True):
            ticker = "PTT"

    st.divider()

    run_button = st.button(
        "🚀 Run Pipeline",
        type="primary",
        use_container_width=True,
        disabled=not ticker,
    )

    st.divider()
    st.caption("**Pipeline nodes:**")
    st.caption("1. 📡 data_agent")
    st.caption("2. 🧮 analytics_node")
    st.caption("3. 📰 sentiment_agent")
    st.caption("4. 💡 thesis_agent")
    st.caption("5. ✍️ writer_agent")
    st.caption("6. ✅ qa_agent")


# ── Main area ────────────────────────────────────────────────────────────────
st.title(f"📊 Equity Research Pipeline")

if not run_button:
    # Landing state
    st.markdown("""
    ### How it works

    Enter a ticker in the sidebar and click **Run Pipeline**. The pipeline will:

    1. **Fetch** price data, financials, SEC filings, and multilingual news (English + Mandarin + Thai)
    2. **Compute** all financial ratios deterministically in pandas — the LLM never calculates
    3. **Analyse** news sentiment across 3 languages with language coverage tracking
    4. **Form** a structured investment thesis grounded in pre-computed metrics
    5. **Write** a 700–900 word institutional research brief
    6. **QA** the brief against 6 explicit criteria, revising if needed (max 2 revisions)

    ---

    | Feature | Detail |
    |---|---|
    | LLM | Claude claude-sonnet-4-6 via Anthropic API |
    | Data | yfinance + Tavily + SEC EDGAR (free, no extra keys) |
    | Multilingual | Sina Finance (zh-CN) + SET Thailand (th) |
    | RAG | SEC 10-K → ChromaDB with local embeddings |
    | Cost | ~$0.03–0.08 per run |
    """)

else:
    # ── Run the pipeline ─────────────────────────────────────────────────────
    date_str = analysis_date.strftime("%Y-%m-%d")

    # Progress tracking
    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    NODE_LABELS = {
        "data_agent":      "📡 Fetching data",
        "analytics_node":  "🧮 Computing metrics",
        "sentiment_agent": "📰 Analysing sentiment",
        "thesis_agent":    "💡 Forming thesis",
        "writer_agent":    "✍️  Writing brief",
        "qa_agent":        "✅ QA evaluation",
        "finalize_report": "🏁 Finalizing report",
    }
    NODES = list(NODE_LABELS.keys())

    # Capture stdout for live progress
    log_lines = []

    class LogCapture:
        def __init__(self, original):
            self.original = original
        def write(self, text):
            self.original.write(text)
            if text.strip():
                log_lines.append(text.strip())
        def flush(self):
            self.original.flush()

    sys.stdout = LogCapture(sys.__stdout__)

    # Progress display
    with progress_placeholder.container():
        st.subheader(f"Running pipeline for **{ticker}** — {date_str}")
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_expander = st.expander("Live logs", expanded=False)

    try:
        from src.graph.state import make_initial_state
        from src.graph.pipeline import build_pipeline

        app = build_pipeline(use_checkpointer=False)
        initial_state = make_initial_state(ticker=ticker, analysis_date=date_str)

        # Update progress as each node completes
        def update_progress(node_name, step):
            pct = min((step) / len(NODES), 1.0)
            progress_bar.progress(pct)
            status_text.markdown(f"**{NODE_LABELS.get(node_name, node_name)}...**")
            with log_expander:
                for line in log_lines[-10:]:
                    st.caption(line)

        # Run pipeline — stream events for progress
        final_state = None
        step = 0

        for event in app.stream(initial_state):
            for node_name in event:
                step += 1
                update_progress(node_name, step)
                time.sleep(0.1)  # let UI update

        # Get final state via invoke for the complete result
        sys.stdout = sys.__stdout__
        app2 = build_pipeline(use_checkpointer=False)
        final_state = app2.invoke(make_initial_state(ticker=ticker, analysis_date=date_str))

        progress_bar.progress(1.0)
        status_text.markdown("**✅ Pipeline complete!**")

    except Exception as e:
        sys.stdout = sys.__stdout__
        st.error(f"Pipeline failed: {e}")
        st.stop()

    sys.stdout = sys.__stdout__

    # ── Results ──────────────────────────────────────────────────────────────
    progress_placeholder.empty()

    if not final_state:
        st.error("No output from pipeline.")
        st.stop()

    # Extract state fields
    ticker_display = ticker
    price_data         = final_state.get("price_data") or {}
    financial_metrics  = final_state.get("financial_metrics") or {}
    sentiment_result   = final_state.get("sentiment_result") or {}
    thesis_json        = final_state.get("thesis_json") or {}
    report_md          = final_state.get("report_md") or ""
    qa_history         = final_state.get("qa_history") or []
    token_usage        = final_state.get("token_usage") or {}
    errors             = final_state.get("errors") or []
    sec_chunks         = final_state.get("sec_chunks") or []

    recommendation = thesis_json.get("recommendation", "N/A")
    conviction     = thesis_json.get("conviction", "N/A")

    # ── Header row ───────────────────────────────────────────────────────────
    col_rec, col_price, col_mcap, col_beta = st.columns(4)

    rec_color = {
        "BUY": "recommendation-buy",
        "HOLD": "recommendation-hold",
        "SELL": "recommendation-sell",
    }.get(recommendation, "recommendation-hold")

    with col_rec:
        st.markdown(f'<div class="{rec_color}">{recommendation}</div>', unsafe_allow_html=True)
        st.caption(f"Conviction: {conviction}")

    with col_price:
        price = price_data.get("current_price")
        currency = price_data.get("currency", "USD")
        st.metric("Current Price", f"{price:.2f} {currency}" if price else "N/A")

    with col_mcap:
        mcap = price_data.get("market_cap")
        if mcap:
            if mcap >= 1e12:
                mcap_str = f"${mcap/1e12:.2f}T"
            elif mcap >= 1e9:
                mcap_str = f"${mcap/1e9:.2f}B"
            else:
                mcap_str = f"${mcap/1e6:.2f}M"
        else:
            mcap_str = "N/A"
        st.metric("Market Cap", mcap_str)

    with col_beta:
        beta = price_data.get("beta")
        st.metric("Beta", f"{beta:.2f}" if beta else "N/A")

    st.divider()

    # ── Main content tabs ────────────────────────────────────────────────────
    tab_brief, tab_metrics, tab_sentiment, tab_thesis, tab_qa, tab_meta = st.tabs([
        "📄 Research Brief",
        "📊 Financial Metrics",
        "📰 Sentiment",
        "💡 Thesis",
        "✅ QA Audit",
        "⚙️ Meta",
    ])

    # ── Tab 1: Research Brief ────────────────────────────────────────────────
    with tab_brief:
        if report_md:
            st.markdown(report_md)
            st.divider()
            st.download_button(
                label="⬇️ Download Brief (.md)",
                data=report_md,
                file_name=f"{ticker}_{date_str}_research_brief.md",
                mime="text/markdown",
            )
        else:
            st.warning("No brief generated.")

    # ── Tab 2: Financial Metrics ─────────────────────────────────────────────
    with tab_metrics:
        if not financial_metrics:
            st.warning("No financial metrics available.")
        else:
            def fmt_pct(v):
                return f"{v*100:.1f}%" if v is not None else "N/A"
            def fmt_x(v):
                return f"{v:.2f}x" if v is not None else "N/A"
            def fmt_num(v):
                return f"{v:.2f}" if v is not None else "N/A"

            # Valuation
            st.subheader("Valuation")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("P/E Ratio",   fmt_x(financial_metrics.get("pe_ratio")))
            c2.metric("P/B Ratio",   fmt_x(financial_metrics.get("pb_ratio")))
            c3.metric("EV/EBITDA",   fmt_x(financial_metrics.get("ev_ebitda")))
            c4.metric("P/S Ratio",   fmt_x(financial_metrics.get("ps_ratio")))

            st.subheader("Profitability")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Gross Margin",     fmt_pct(financial_metrics.get("gross_margin")))
            c2.metric("Operating Margin", fmt_pct(financial_metrics.get("operating_margin")))
            c3.metric("Net Margin",       fmt_pct(financial_metrics.get("net_margin")))
            c4.metric("ROE",              fmt_pct(financial_metrics.get("roe")))

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("ROA",  fmt_pct(financial_metrics.get("roa")))
            c2.metric("ROIC", fmt_pct(financial_metrics.get("roic")))
            c3.metric("Revenue CAGR 3Y",  fmt_pct(financial_metrics.get("revenue_cagr_3y")))
            c4.metric("Earnings CAGR 3Y", fmt_pct(financial_metrics.get("earnings_cagr_3y")))

            st.subheader("Solvency & Cash Flow")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Debt/Equity",       fmt_x(financial_metrics.get("debt_to_equity")))
            c2.metric("Current Ratio",     fmt_x(financial_metrics.get("current_ratio")))
            c3.metric("FCF Yield",         fmt_pct(financial_metrics.get("fcf_yield")))
            c4.metric("CapEx/Revenue",     fmt_pct(financial_metrics.get("capex_to_revenue")))

            # Margin trend chart
            margin_trend = financial_metrics.get("gross_margin_trend", "insufficient_data")
            trend_color = {
                "improving": "#a6e3a1",
                "stable": "#f9e2af",
                "deteriorating": "#f38ba8",
                "insufficient_data": "#6c7086",
            }.get(margin_trend, "#6c7086")

            st.subheader("Margin Trend")
            st.markdown(
                f'<span style="color:{trend_color}; font-size:1.2em; font-weight:bold;">'
                f'▶ {margin_trend.replace("_", " ").title()}</span>',
                unsafe_allow_html=True
            )

            # Data quality flags
            flags = financial_metrics.get("data_quality_flags", [])
            if flags:
                st.subheader("⚠️ Data Quality Flags")
                for flag in flags:
                    st.caption(f"• {flag}")

            # Metrics radar chart
            radar_metrics = {
                "Gross Margin":    financial_metrics.get("gross_margin"),
                "Net Margin":      financial_metrics.get("net_margin"),
                "ROE (norm)":      min(financial_metrics.get("roe") or 0, 1.0),
                "FCF Yield":       financial_metrics.get("fcf_yield"),
                "Rev CAGR":        financial_metrics.get("revenue_cagr_3y"),
            }
            valid_radar = {k: v for k, v in radar_metrics.items() if v is not None and v >= 0}

            if len(valid_radar) >= 3:
                st.subheader("Profitability Radar")
                categories = list(valid_radar.keys())
                values = list(valid_radar.values())
                values_pct = [v * 100 for v in values]

                fig = go.Figure(data=go.Scatterpolar(
                    r=values_pct,
                    theta=categories,
                    fill="toself",
                    line_color="#89b4fa",
                    fillcolor="rgba(137, 180, 250, 0.2)",
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, max(values_pct) * 1.2])),
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=350,
                )
                st.plotly_chart(fig, use_container_width=True)

    # ── Tab 3: Sentiment ─────────────────────────────────────────────────────
    with tab_sentiment:
        signal = sentiment_result.get("signal", "N/A")
        confidence = sentiment_result.get("confidence", 0)
        lang_coverage = sentiment_result.get("language_coverage", {})
        themes = sentiment_result.get("key_themes", [])
        notable = sentiment_result.get("notable_items", [])

        signal_color = {
            "bullish": "#a6e3a1",
            "neutral": "#f9e2af",
            "bearish": "#f38ba8",
        }.get(signal, "#cdd6f4")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f'<div style="font-size:2em; font-weight:bold; color:{signal_color};">'
                f'{signal.upper()}</div>',
                unsafe_allow_html=True
            )
            st.caption(f"Confidence: {confidence:.0%}")

            st.subheader("Key Themes")
            for theme in themes:
                st.markdown(f"• {theme}")

            if notable:
                st.subheader("Notable Items")
                for item in notable:
                    st.caption(f"› {item}")

        with col2:
            st.subheader("Language Coverage")
            if lang_coverage:
                total = sum(lang_coverage.values())
                lang_labels = {
                    "en": "English",
                    "zh-CN": "Mandarin (zh-CN)",
                    "th": "Thai",
                }
                labels = [lang_labels.get(k, k) for k in lang_coverage]
                values = list(lang_coverage.values())

                fig = px.pie(
                    names=labels,
                    values=values,
                    color_discrete_sequence=["#89b4fa", "#f38ba8", "#a6e3a1"],
                    hole=0.4,
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    showlegend=True,
                    legend=dict(font=dict(color="#cdd6f4")),
                )
                fig.update_traces(textinfo="percent+label")
                st.plotly_chart(fig, use_container_width=True)
                st.caption(f"Total news items: {total}")

    # ── Tab 4: Thesis ────────────────────────────────────────────────────────
    with tab_thesis:
        if not thesis_json:
            st.warning("No thesis available.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Recommendation", thesis_json.get("recommendation", "N/A"))
                st.metric("Conviction", thesis_json.get("conviction", "N/A"))

                st.subheader("Bull Case")
                for point in thesis_json.get("bull_case", []):
                    st.success(f"▲ {point}")

            with col2:
                st.subheader("Bear Case")
                for point in thesis_json.get("bear_case", []):
                    st.error(f"▼ {point}")

                st.subheader("Target Price Rationale")
                st.info(thesis_json.get("target_price_rationale", "N/A"))

            st.subheader("Metrics Cited")
            metrics_cited = thesis_json.get("key_metrics_cited", [])
            if metrics_cited:
                st.code(", ".join(metrics_cited))

            st.subheader("News Themes Cited")
            themes_cited = thesis_json.get("news_themes_cited", [])
            for theme in themes_cited:
                st.caption(f"• {theme}")

            if sec_chunks:
                st.subheader(f"SEC Filing Context ({len(sec_chunks)} chunks retrieved)")
                for i, chunk in enumerate(sec_chunks[:3], 1):
                    meta = chunk.get("metadata", {})
                    score = chunk.get("relevance_score", 0)
                    with st.expander(
                        f"Chunk {i} — {meta.get('section_hint', 'unknown')} "
                        f"(relevance: {score:.3f})"
                    ):
                        st.caption(chunk.get("text", "")[:600] + "...")

    # ── Tab 5: QA Audit ──────────────────────────────────────────────────────
    with tab_qa:
        if not qa_history:
            st.warning("No QA history.")
        else:
            for i, qa in enumerate(qa_history, 1):
                verdict = qa.get("verdict", "N/A")
                confidence = qa.get("confidence", 0)
                badge_class = "pass-badge" if verdict == "PASS" else "fail-badge"

                st.markdown(
                    f"**Pass {i}** — "
                    f'<span class="{badge_class}">{verdict}</span> '
                    f"(confidence: {confidence:.0%})",
                    unsafe_allow_html=True
                )

                passed = qa.get("passed_criteria", [])
                failed = qa.get("failed_criteria", [])

                if passed:
                    for c in passed:
                        st.markdown(f'<span style="color:#a6e3a1">✓</span> {c}', unsafe_allow_html=True)
                if failed:
                    for c in failed:
                        st.markdown(f'<span style="color:#f38ba8">✗</span> {c}', unsafe_allow_html=True)

                notes = qa.get("revision_notes", "")
                if notes:
                    with st.expander("Revision instructions"):
                        st.caption(notes)

                if i < len(qa_history):
                    st.divider()

    # ── Tab 6: Meta ──────────────────────────────────────────────────────────
    with tab_meta:
        st.subheader("Token Usage")
        if token_usage:
            total = sum(token_usage.values())
            cost_est = total * 0.000003  # approx claude-sonnet-4-6 blended rate

            cols = st.columns(len(token_usage) + 1)
            for i, (agent, tokens) in enumerate(token_usage.items()):
                cols[i].metric(agent, f"{tokens:,}")
            cols[-1].metric("TOTAL", f"{total:,}")

            st.caption(f"Estimated cost: ~${cost_est:.4f}")

            # Token bar chart
            fig = px.bar(
                x=list(token_usage.keys()),
                y=list(token_usage.values()),
                labels={"x": "Agent", "y": "Tokens"},
                color=list(token_usage.values()),
                color_continuous_scale="Blues",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                coloraxis_showscale=False,
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

        if errors:
            st.subheader("⚠️ Non-fatal Errors")
            for e in errors:
                st.caption(f"• {e}")
        else:
            st.success("No errors during pipeline run.")

        st.subheader("Pipeline Info")
        st.caption(f"Ticker: {ticker}")
        st.caption(f"Analysis date: {date_str}")
        st.caption(f"QA passes: {len(qa_history)}")
        st.caption(f"SEC chunks retrieved: {len(sec_chunks)}")
        lang_coverage = sentiment_result.get("language_coverage", {})
        st.caption(f"Language coverage: {lang_coverage}")