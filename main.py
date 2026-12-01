"""
main.py — CLI entrypoint for the equity research pipeline.

Usage:
    python main.py AAPL
    python main.py D05.SI --date 2025-06-01
    python main.py AAPL --output reports/AAPL.md

The pipeline runs synchronously. State is printed at each node for visibility.
Final report is written to stdout and optionally to a file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# Windows consoles/pipes default to cp1252, which can't print ⚠/✗ or
# translated CJK/Thai text — force UTF-8 so output never crashes.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

def _check_env(require_anthropic: bool = True):
    missing = []
    if require_anthropic and not os.getenv("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if not os.getenv("TAVILY_API_KEY"):
        # Non-fatal — pipeline runs without news, but warns
        print("⚠  TAVILY_API_KEY not set — news ingestion will be skipped")
    if missing:
        print(f"✗ Missing required environment variables: {', '.join(missing)}")
        print("  Copy .env.example to .env and fill in your keys.")
        sys.exit(1)


from src.graph.state import make_initial_state
from src.graph.pipeline import build_pipeline
from src.utils.llm import enable_mock_llm

MOCK_LOG_DIR = Path(__file__).parent / "data" / "mock_llm"


def run_pipeline(ticker: str, analysis_date: str, output_path: str | None = None):
    """Run the full research pipeline for a given ticker and date."""

    print(f"\n{'='*60}")
    print(f"  Equity Research Pipeline")
    print(f"  Ticker: {ticker} | Date: {analysis_date}")
    print(f"{'='*60}\n")

    # Build pipeline with MemorySaver checkpointer
    app = build_pipeline(use_checkpointer=True)

    # Initial state
    initial_state = make_initial_state(ticker=ticker, analysis_date=analysis_date)

    # Thread config for MemorySaver (each run gets its own thread)
    thread_id = f"{ticker}_{analysis_date}"
    config = {"configurable": {"thread_id": thread_id}}

    # Run the graph
    final_state = app.invoke(initial_state, config=config)

    # --- Print summary ---
    print(f"\n{'='*60}")
    print(f"  Pipeline Complete")
    print(f"{'='*60}")

    # Token usage summary
    token_usage = final_state.get("token_usage", {})
    total_tokens = sum(token_usage.values())
    print(f"\nToken usage:")
    for agent, tokens in token_usage.items():
        print(f"  {agent:<15} {tokens:>6} tokens")
    print(f"  {'TOTAL':<15} {total_tokens:>6} tokens")

    # QA history summary
    qa_history = final_state.get("qa_history", [])
    print(f"\nQA passes: {len(qa_history)}")
    for i, qa in enumerate(qa_history, 1):
        print(f"  Pass {i}: {qa.get('verdict')} "
              f"(confidence: {qa.get('confidence', 0):.2f})")
    if final_state.get("qa_status") == "passed":
        print("  ✓ Brief approved by QA")
    else:
        print("  ⚠ Brief NOT approved by QA — a warning banner is at the top of the report")

    # Errors
    errors = final_state.get("errors", [])
    if errors:
        print(f"\nNon-fatal errors during run:")
        for e in errors:
            print(f"  ⚠ {e}")

    # Final report
    report_md = final_state.get("report_md", "")
    if not report_md:
        print("\n✗ No report generated.")
        return final_state

    print(f"\n{'='*60}")
    print("  Research Brief")
    print(f"{'='*60}\n")
    print(report_md)

    # Write to file if requested
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(report_md, encoding="utf-8")
        print(f"\n✓ Report written to {output_path}")

    return final_state


def main():
    parser = argparse.ArgumentParser(
        description="Equity Research Pipeline — AI-powered multilingual research brief generator"
    )
    parser.add_argument(
        "ticker",
        help="Stock ticker (e.g. AAPL, D05.SI, 9988.HK)"
    )
    parser.add_argument(
        "--date",
        default=str(date.today()),
        help="Analysis date in YYYY-MM-DD format (default: today)"
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the markdown report (e.g. reports/AAPL.md)"
    )
    parser.add_argument(
        "--dump-state",
        action="store_true",
        help="Dump final state JSON to stdout after the report"
    )

    parser.add_argument(
        "--mock-llm",
        action="store_true",
        help="Fetch real data but replace every Claude call with a placeholder "
             "response (no API key needed, no cost). Prompts are saved to "
             "data/mock_llm/ for inspection.",
    )

    args = parser.parse_args()

    _check_env(require_anthropic=not args.mock_llm)

    mock_dir = None
    if args.mock_llm:
        mock_dir = enable_mock_llm(MOCK_LOG_DIR)
        print(f"⚠  --mock-llm: no Claude calls will be made. "
              f"Prompts will be saved to {mock_dir}")

    final_state = run_pipeline(
        ticker=args.ticker,
        analysis_date=args.date,
        output_path=args.output,
    )

    if args.dump_state:
        print("\n\n=== FINAL STATE (JSON) ===")
        # Remove large text fields for readability
        state_summary = {k: v for k, v in final_state.items() if k != "report_md"}
        print(json.dumps(state_summary, indent=2, default=str))

    if mock_dir:
        print(f"\n⚠  Mock run — token counts above are rough input-only estimates.")
        print(f"   Prompts that would have been sent: {mock_dir}")


if __name__ == "__main__":
    main()
