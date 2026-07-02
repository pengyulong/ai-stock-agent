import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakeTool:
    def __init__(self, result=None, error=None):
        self.result = result if result is not None else []
        self.error = error

    def search(self, query):
        if self.error is not None:
            raise self.error
        return self.result


def _advisor_with_tools(tools):
    from knowledge_base.kb_expert import ExpertAdvisor

    advisor = ExpertAdvisor(config={"enabled": True}, kb=None, embedder=None)
    advisor.tools = tools
    advisor._current_run_id = "test-run"
    return advisor


def test_execute_searches_logs_start_success_empty_and_failure(caplog):
    advisor = _advisor_with_tools({
        "success_tool": _FakeTool(result=[{"title": "ok"}, {"title": "ok2"}]),
        "empty_tool": _FakeTool(result=[]),
        "failing_tool": _FakeTool(error=RuntimeError("boom")),
    })
    search_plan = [
        {"tool": "success_tool", "query": "success query"},
        {"tool": "empty_tool", "query": "empty query"},
        {"tool": "failing_tool", "query": "failing query"},
    ]

    with caplog.at_level(logging.INFO, logger="knowledge_base.kb_expert"):
        results = advisor._execute_searches(search_plan)

    messages = [record.getMessage() for record in caplog.records]
    assert len(results) == 3
    assert any("Expert Advisor event=search_start" in msg and "tool=success_tool" in msg for msg in messages)
    assert any("Expert Advisor event=search_success" in msg and "tool=success_tool" in msg and "count=2" in msg for msg in messages)
    assert any("Expert Advisor event=search_empty" in msg and "tool=empty_tool" in msg for msg in messages)
    assert any("Expert Advisor event=search_failed" in msg and "tool=failing_tool" in msg and "boom" in msg for msg in messages)


def test_synthesize_logs_start_and_fallback_failure(caplog):
    advisor = _advisor_with_tools({})
    advisor.llm_client = None
    search_results = [{"tool": "web_search", "query": "q", "results": []}]
    state = {
        "dominant_category": "risk_adjusted_momentum",
        "stagnation_level": "mild",
        "needs_exploration": False,
    }

    with caplog.at_level(logging.INFO, logger="knowledge_base.kb_expert"):
        entries = advisor._synthesize_knowledge(search_results, state)

    messages = [record.getMessage() for record in caplog.records]
    assert entries == []
    assert any("Expert Advisor event=synthesis_start" in msg for msg in messages)
    assert any("Expert Advisor event=synthesis_complete" in msg and "count=0" in msg for msg in messages)
