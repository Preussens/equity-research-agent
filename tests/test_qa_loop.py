"""
The QA revision loop: cap, warning banner on rejected briefs, and revisions
that edit the thesis instead of rewriting it. No API calls (stubbed LLM).
"""

from src.agents import qa_agent as qa_mod
from src.agents import thesis_agent as thesis_mod
from src.agents import writer_agent as writer_mod
from src.agents.qa_agent import MAX_REVISIONS, QAOutput, finalize_report, route_after_qa
from src.agents.thesis_agent import ThesisOutput
from src.graph import pipeline
from src.graph.state import make_initial_state

FAIL = {"verdict": "NEEDS_REVISION", "failed_criteria": ["no_invented_numbers"],
        "unsupported_numbers": ["2.2B+ installed base"], "revision_notes": "remove 2.2B"}
PASS = {"verdict": "PASS", "failed_criteria": [], "unsupported_numbers": [], "revision_notes": ""}


# ---------------------------------------------------------------- router

def test_router_allows_max_revisions_then_stops():
    # revision_count = number of NEEDS_REVISION verdicts so far
    for count in range(1, MAX_REVISIONS + 1):
        assert route_after_qa({"qa_history": [FAIL] * count, "revision_count": count}) == "thesis_agent"
    n = MAX_REVISIONS + 1
    assert route_after_qa({"qa_history": [FAIL] * n, "revision_count": n}) == "finalize"


def test_router_pass_and_empty_history_finalize():
    assert route_after_qa({"qa_history": [FAIL, PASS], "revision_count": 1}) == "finalize"
    assert route_after_qa({"qa_history": [], "revision_count": 0}) == "finalize"


# ---------------------------------------------------------------- finalize

def test_finalize_flags_rejected_brief():
    out = finalize_report({"qa_history": [FAIL, FAIL, FAIL], "report_md": "## Brief"})
    assert out["qa_status"] == "failed"
    assert out["report_md"].startswith("> **⚠ QA did not approve this brief.**")
    assert "2 revision(s)" in out["report_md"]
    assert "2.2B+ installed base" in out["report_md"]
    assert out["report_md"].endswith("## Brief")


def test_finalize_leaves_approved_brief_untouched():
    out = finalize_report({"qa_history": [FAIL, PASS], "report_md": "## Brief"})
    assert out == {"qa_status": "passed"}


# ---------------------------------------------------------------- thesis revision

def _thesis_result(rec="BUY", conv="MEDIUM"):
    return ThesisOutput(recommendation=rec, conviction=conv, target_price_rationale="r",
                        bull_case=["a", "b"], bear_case=["c"], key_metrics_cited=[],
                        news_themes_cited=[])


def _revision_state():
    s = make_initial_state("AAPL", "2026-12-01")
    s.update(thesis_json={"recommendation": "BUY", "conviction": "MEDIUM", "bull_case": ["x"]},
             qa_history=[FAIL], revision_count=1)
    return s


def test_revision_prompt_edits_previous_thesis(monkeypatch):
    prompts = []

    def fake(system_prompt, user_message, response_model=None, **kw):
        prompts.append(user_message)
        return _thesis_result(), 10

    monkeypatch.setattr(thesis_mod, "call_llm", fake)
    out = thesis_mod.thesis_agent(_revision_state())
    p = prompts[0]
    assert "Previous thesis" in p and '"recommendation": "BUY"' in p
    assert "keep the\nrecommendation" in p or "keep the recommendation" in p.replace("\n", " ")
    assert "2.2B+ installed base" in p
    assert p.rstrip().endswith("Return the revised thesis for AAPL.")
    assert "errors" not in out  # rating unchanged -> nothing recorded


def test_rating_change_on_revision_is_recorded(monkeypatch):
    monkeypatch.setattr(thesis_mod, "call_llm",
                        lambda *a, **k: (_thesis_result("HOLD", "MEDIUM"), 10))
    out = thesis_mod.thesis_agent(_revision_state())
    assert out["errors"] == ["rating_changed_on_revision: BUY (MEDIUM) -> HOLD (MEDIUM)"]


def test_first_thesis_has_no_revision_request(monkeypatch):
    prompts = []

    def fake(system_prompt, user_message, response_model=None, **kw):
        prompts.append(user_message)
        return _thesis_result(), 10

    monkeypatch.setattr(thesis_mod, "call_llm", fake)
    thesis_mod.thesis_agent(make_initial_state("AAPL", "2026-12-01"))
    assert "REVISION REQUEST" not in prompts[0]
    assert prompts[0].rstrip().endswith("Form a structured investment thesis for AAPL.")


# ---------------------------------------------------------------- whole graph

def _run_graph(monkeypatch, qa_verdicts):
    calls = {"thesis": 0, "qa": 0}
    monkeypatch.setattr(pipeline, "data_agent", lambda s: {"news_items": [], "sec_chunks": []})
    monkeypatch.setattr(pipeline, "analytics_node", lambda s: {"financial_metrics": {}})
    monkeypatch.setattr(pipeline, "sentiment_agent", lambda s: {"sentiment_result": {}})

    def fake_thesis(*a, **k):
        calls["thesis"] += 1
        return _thesis_result(), 10

    def fake_qa(*a, **k):
        v = qa_verdicts[min(calls["qa"], len(qa_verdicts) - 1)]
        calls["qa"] += 1
        return QAOutput(confidence=0.9, passed_criteria=[], **v), 10

    monkeypatch.setattr(thesis_mod, "call_llm", fake_thesis)
    monkeypatch.setattr(writer_mod, "call_llm", lambda *a, **k: ("## Brief", 10))
    monkeypatch.setattr(qa_mod, "call_llm", fake_qa)
    app = pipeline.build_pipeline(use_checkpointer=False)
    return app.invoke(make_initial_state("AAPL", "2026-12-01")), calls


def test_graph_always_failing_qa_stops_after_max_revisions(monkeypatch):
    final, calls = _run_graph(monkeypatch, [FAIL])
    assert calls["qa"] == MAX_REVISIONS + 1
    assert calls["thesis"] == MAX_REVISIONS + 1
    assert final["qa_status"] == "failed"
    assert final["report_md"].startswith("> **⚠ QA did not approve this brief.**")


def test_graph_passing_on_revision_has_no_banner(monkeypatch):
    final, calls = _run_graph(monkeypatch, [FAIL, PASS])
    assert calls["qa"] == 2
    assert final["qa_status"] == "passed"
    assert final["report_md"] == "## Brief"
