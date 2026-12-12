from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from scout.graph import analyse_batch, build_scout_graph, route_after_fetch
from scout.state import (
    ClarityAssessment,
    InsightItem,
    MarketBrief,
    Recommendations,
    SearchPlan,
)
from scout.tools import deduplicate_postings, normalize_annual_salary, normalize_skill


def _make_fake_postings(count: int) -> list[dict]:
    return [
        {
            "id": f"job-{i}",
            "title": f"Data Analyst {i}",
            "company": f"Company {i % 4}",
            "location": "Bangalore",
            "salary_min_annual": 900_000 + i * 10_000,
            "salary_max_annual": 1_200_000 + i * 10_000,
            "currency": "INR",
            "salary_disclosed": True,
            "description": "Looking for SQL, Python, Postgres, and Tableau skills.",
            "source": "adzuna",
        }
        for i in range(count)
    ]


def test_salary_and_skill_normalization_and_dedupe():
    assert normalize_skill("postgres") == "PostgreSQL"
    assert normalize_skill("PowerBI") == "Power BI"

    # Hourly rate -> annual
    s_min, s_max = normalize_annual_salary(50, 60, "Analyst ($50/hr)", "hourly contract")
    assert s_min == 104_000.0
    assert s_max == 124_800.0

    # Missing salary -> (None, None)
    assert normalize_annual_salary(None, None) == (None, None)

    dupes = [
        {"title": "Data Analyst", "company": "Acme", "location": "Bangalore"},
        {"title": "data analyst ", "company": "ACME", "location": "bangalore"},
    ]
    assert len(deduplicate_postings(dupes)) == 1


def test_route_after_fetch_send_batches_for_over_200_postings():
    big_postings = _make_fake_postings(215)
    sends = route_after_fetch({"postings": big_postings, "min_postings_threshold": 8, "retry_count": 0})
    assert isinstance(sends, list)
    assert len(sends) == 5  # 50 + 50 + 50 + 50 + 15


def test_analyse_batch_counts_skill_once_per_posting():
    batch = [
        {
            "title": "Python SQL Developer",
            "company": "Joveo",
            "description": "Python and Postgres and PostgreSQL required.",
            "salary_min_annual": 1_000_000,
            "salary_max_annual": 1_200_000,
        }
    ]
    res = analyse_batch({"batch_index": 0, "batch_postings": batch})
    analysis = res["batch_analyses"][0]
    assert analysis["skills_counts"]["Python"] == 1
    assert analysis["skills_counts"]["PostgreSQL"] == 1
    assert analysis["disclosed_count"] == 1


def test_ambiguous_request_triggers_interrupt_and_resumes():
    store = InMemoryStore()
    graph = build_scout_graph(checkpointer=MemorySaver(), store=store)
    fake_postings = _make_fake_postings(12)

    def fake_structured(schema, messages, **kwargs):
        if schema is ClarityAssessment:
            text = messages[-1].content
            if "Engineer, Texas" in text:
                return ClarityAssessment(
                    is_clear=False,
                    questions=["Which engineering discipline?", "Which city in Texas?"],
                    reasoning="Both role and state are broad.",
                )
            return ClarityAssessment(is_clear=True, questions=[], reasoning="Clear.")
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Software Engineer"],
                location="Austin, TX",
                country_code="us",
            )
        if schema is MarketBrief:
            return MarketBrief(
                summary="Austin has steady demand for Software Engineers.",
                insights=[
                    InsightItem(
                        finding="12 active postings across 4 employers.",
                        confidence="Medium",
                        evidence_postings=12,
                    )
                ],
                recommendations=Recommendations(
                    suggested_job_title="Software Engineer",
                    recommended_salary_band="$110,000 - $145,000",
                    top_skills_to_lead_with=["Python", "SQL", "PostgreSQL"],
                ),
                hiring_outlook="Competitive",
                outlook_reason="Multiple employers competing for Python + SQL talent.",
                run_notes="Clarified role and city via HITL pause.",
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value.invoke.return_value = MagicMock(
        tool_calls=[{"args": {"query": "Software Engineer", "location": "Austin, TX"}}]
    )

    with (
        patch("scout.graph.invoke_structured_with_fallback", side_effect=fake_structured),
        patch("scout.graph.build_gemini_llm", return_value=mock_llm),
        patch("scout.graph.search_jobs") as mock_tool,
    ):
        mock_tool.invoke.return_value = {"provider": "adzuna", "count": 12, "postings": fake_postings, "error": None}
        cfg = {"configurable": {"thread_id": "t-hitl"}}

        paused = graph.invoke(
            {"raw_request": "Engineer, Texas", "user_id": "u1", "plan_approved": True},
            config=cfg,
        )
        assert "__interrupt__" in paused
        assert paused["__interrupt__"][0].value["type"] == "clarification"

        resumed = graph.invoke(
            Command(resume="Software Engineer in Austin, TX, USD"),
            config=cfg,
        )
        assert "__interrupt__" not in resumed
        assert resumed["brief_json"]["hiring_outlook"] == "Competitive"
        assert "Software Engineer" in resumed["brief_markdown"]
        # Currency preference saved in LangGraph Store
        saved = store.get(("user_prefs", "u1"), "currency")
        assert saved.value["currency"] == "USD"


def test_broaden_search_stops_after_max_2_retries():
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())
    few_postings = _make_fake_postings(2)

    def fake_structured(schema, messages, **kwargs):
        if schema is ClarityAssessment:
            return ClarityAssessment(is_clear=True, questions=[], reasoning="Clear.")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Niche COBOL"], location="Shillong", country_code="in")
        if schema is MarketBrief:
            return MarketBrief(
                summary="Very thin local market.",
                insights=[InsightItem(finding="Only 2 postings found after 2 retries.", confidence="Low", evidence_postings=2)],
                recommendations=Recommendations(
                    suggested_job_title="COBOL Developer",
                    recommended_salary_band="Not disclosed",
                    top_skills_to_lead_with=["COBOL"],
                ),
                hiring_outlook="Hard to fill",
                outlook_reason="Very few active postings in target region.",
                run_notes="Broadened search twice (2 retries used).",
            )
        raise AssertionError(schema)

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value.invoke.return_value = MagicMock(tool_calls=[])

    with (
        patch("scout.graph.invoke_structured_with_fallback", side_effect=fake_structured),
        patch("scout.graph.build_gemini_llm", return_value=mock_llm),
        patch("scout.graph.search_jobs") as mock_tool,
    ):
        mock_tool.invoke.return_value = {"provider": "adzuna", "count": 2, "postings": few_postings, "error": None}
        res = graph.invoke(
            {"raw_request": "Niche COBOL, Shillong", "plan_approved": True},
            config={"configurable": {"thread_id": "t-retry"}},
        )
        assert res["retry_count"] == 2
        assert res["brief_json"]["hiring_outlook"] == "Hard to fill"


def test_handles_api_error_gracefully_with_zero_postings():
    graph = build_scout_graph(checkpointer=MemorySaver(), store=InMemoryStore())

    def fake_structured(schema, messages, **kwargs):
        if schema is ClarityAssessment:
            return ClarityAssessment(is_clear=True, questions=[], reasoning="Clear.")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Rust Engineer"], location="Pune", country_code="in")
        if schema is MarketBrief:
            return MarketBrief(
                summary="Jobs API returned an error; no live postings could be retrieved.",
                insights=[InsightItem(finding="0 postings retrieved due to API timeout.", confidence="Low", evidence_postings=0)],
                recommendations=Recommendations(
                    suggested_job_title="Rust Engineer",
                    recommended_salary_band="Not disclosed",
                    top_skills_to_lead_with=["Rust"],
                ),
                hiring_outlook="Hard to fill",
                outlook_reason="Insufficient live posting evidence due to upstream API error.",
                run_notes="API timeout handled gracefully after 2 retries.",
            )
        raise AssertionError(schema)

    mock_llm = MagicMock()
    mock_llm.bind_tools.return_value.invoke.return_value = MagicMock(tool_calls=[])

    with (
        patch("scout.graph.invoke_structured_with_fallback", side_effect=fake_structured),
        patch("scout.graph.build_gemini_llm", return_value=mock_llm),
        patch("scout.graph.search_jobs") as mock_tool,
    ):
        mock_tool.invoke.return_value = {"provider": "none", "count": 0, "postings": [], "error": "429 Rate Limit"}
        res = graph.invoke(
            {"raw_request": "Rust Engineer, Pune", "plan_approved": True},
            config={"configurable": {"thread_id": "t-err"}},
        )
        assert res["retry_count"] == 2
        assert "429 Rate Limit" in res["fetch_errors"]
        assert res["brief_json"]["recommendations"]["recommended_salary_band"] == "Not disclosed"
