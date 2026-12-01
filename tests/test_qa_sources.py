"""
QA must check the brief against every source the thesis agent used.
No API calls: call_llm is replaced with a stub that records the prompt.
"""

from src.agents import qa_agent as qa_mod
from src.agents import thesis_agent as thesis_mod
from src.agents.qa_agent import QAOutput
from src.agents.thesis_agent import ThesisOutput


def _sec_chunk(text, query_rank, score):
    return {
        "text": text,
        "metadata": {"section_hint": "mda", "form_type": "10-K", "filing_date": "2026-11-03"},
        "relevance_score": score,
        "query": "q",
        "query_rank": query_rank,
    }


STATE = {
    "ticker": "AAPL",
    "analysis_date": "2026-12-01",
    "price_data": {"current_price": 354.0, "currency": "USD", "price_52w_high": 360.83},
    "financial_metrics": {"pe_ratio": 39.42, "ev_ebitda": 30.22, "fcf_yield": 0.0264,
                          "data_quality_flags": []},
    "sentiment_result": {"signal": "bullish", "confidence": 0.7,
                         "key_themes": ["record iPhone revenue"], "notable_items": ["Q4 beat"]},
    "news_items": [{"title": "Apple beats estimates", "source": "example.com",
                    "summary": "Revenue rose 12% to $114.5 billion.", "published_at": "2026-11-02"}],
    "sec_chunks": [_sec_chunk("repurchased 297 million shares for $85.8 billion", 0, 0.5),
                   _sec_chunk("Gross margin percentage: Products 39.3 % 36.8 %", 0, 0.4)],
    "thesis_json": {"recommendation": "HOLD"},
    "report_md": "## Brief\nApple trades at $354.",
    "qa_history": [],
    "revision_count": 0,
    "token_usage": {},
}


def _capture(monkeypatch, module, model):
    prompts = []

    def fake_call_llm(system_prompt, user_message, response_model=None, **kw):
        prompts.append(user_message)
        if model is QAOutput:
            return QAOutput(verdict="PASS", confidence=0.9, passed_criteria=[],
                            failed_criteria=[], revision_notes=""), 10
        return ThesisOutput(recommendation="HOLD", conviction="LOW", target_price_rationale="r",
                            bull_case=["a", "b"], bear_case=["c"], key_metrics_cited=[],
                            news_themes_cited=[]), 10

    monkeypatch.setattr(module, "call_llm", fake_call_llm)
    return prompts


def test_qa_prompt_contains_every_source(monkeypatch):
    prompts = _capture(monkeypatch, qa_mod, QAOutput)
    qa_mod.qa_agent(dict(STATE))
    p = prompts[0]
    assert "$85.8 billion" in p                 # SEC excerpt
    assert "39.3 % 36.8 %" in p                 # SEC excerpt, whole chunk
    assert "$114.5 billion" in p                # news article summary
    assert "30.22x" in p and "2.6%" in p        # metrics QA used to never see
    assert "360.83" in p                        # price data


def test_qa_and_thesis_see_identical_sec_excerpts(monkeypatch):
    thesis_prompts = _capture(monkeypatch, thesis_mod, ThesisOutput)
    thesis_mod.thesis_agent(dict(STATE))
    qa_prompts = _capture(monkeypatch, qa_mod, QAOutput)
    qa_mod.qa_agent(dict(STATE))

    start = thesis_prompts[0].index("=== SEC FILING EXCERPTS")
    sec_block = thesis_prompts[0][start:].split("\n\nForm a structured")[0].strip()
    assert sec_block in qa_prompts[0]


def test_unsupported_numbers_recorded(monkeypatch):
    def fake_call_llm(system_prompt, user_message, response_model=None, **kw):
        return QAOutput(verdict="NEEDS_REVISION", confidence=0.8, passed_criteria=[],
                        failed_criteria=["no_invented_numbers"], revision_notes="remove it",
                        unsupported_numbers=["2.2B+ installed base"]), 10

    monkeypatch.setattr(qa_mod, "call_llm", fake_call_llm)
    out = qa_mod.qa_agent(dict(STATE))
    assert out["qa_history"][-1]["unsupported_numbers"] == ["2.2B+ installed base"]
