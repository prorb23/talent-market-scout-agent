from __future__ import annotations

import os
import statistics
from collections import Counter
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.config import get_store
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send, interrupt

from scout.state import (
    BatchAnalysis,
    ClarityAssessment,
    MarketBrief,
    ScoutState,
    SearchPlan,
)
from scout.tools import deduplicate_postings, normalize_skill, search_jobs

BATCH_SIZE = 50


def build_gemini_llm(model_name: str | None = None, temperature: float = 0.1) -> ChatGoogleGenerativeAI:
    """Create a Gemini chat model using GEMINI_API_KEY from environment."""
    primary = model_name or os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    return ChatGoogleGenerativeAI(
        model=primary,
        google_api_key=api_key,
        temperature=temperature,
    )


def get_model_chain() -> list[str]:
    """Return ordered, deduplicated Gemini fallback chain across separate free-tier quotas."""
    primary = os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.5-flash")
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    candidates = [
        primary,
        fallback,
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
    ]
    seen: set[str] = set()
    chain: list[str] = []
    for m in candidates:
        if m and m not in seen:
            seen.add(m)
            chain.append(m)
    return chain


def invoke_structured_with_fallback(
    schema: type[Any],
    messages: list[Any],
    llm_factory: Callable[[str | None], Any] = build_gemini_llm,
) -> Any:
    """Invoke Gemini models in fallback order with structured output."""
    last_err: Exception | None = None

    for model in get_model_chain():
        try:
            llm = llm_factory(model)
            structured = llm.with_structured_output(schema)
            return structured.invoke(messages)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"All models in fallback chain failed: {last_err}") from last_err


def _safe_get_store():
    try:
        return get_store()
    except RuntimeError:
        return None


def intake_request(state: ScoutState) -> dict[str, Any]:
    """Assess whether the hiring request is clear or needs HITL clarification."""
    raw = state.get("raw_request", "").strip()
    user_id = state.get("user_id", "default_csm")

    # Long-term memory (LangGraph Store): recall preferred currency if not explicitly set
    currency = state.get("currency") or "INR"
    store = _safe_get_store()
    if store is not None:
        saved = store.get(("user_prefs", user_id), "currency")
        if saved and isinstance(saved.value, dict) and not state.get("currency"):
            currency = saved.value.get("currency", currency)

    prompt = [
        SystemMessage(
            content=(
                "You are a Talent Market Scout intake router. Determine if the hiring request "
                "specifies both a concrete role (e.g. 'Data Analyst', 'Backend Software Engineer', "
                "not just broad 'Engineer' or 'Manager') and a specific target city/metro "
                "(e.g. 'Bangalore' or 'Austin, TX', not just a large state like 'Texas'). "
                "Seniority, remote/on-site, and currency are OPTIONAL—do NOT ask clarifying questions "
                "just for optional details when role and city are already clear. "
                "If ambiguous, set is_clear=False and ask 1-3 concise clarifying questions."
            )
        ),
        HumanMessage(content=f"Hiring request: {raw}"),
    ]
    assessment: ClarityAssessment = invoke_structured_with_fallback(ClarityAssessment, prompt)
    return {
        "currency": currency,
        "is_clear": assessment.is_clear,
        "clarifying_questions": assessment.questions[:3],
        "retry_count": state.get("retry_count", 0),
        "min_postings_threshold": state.get("min_postings_threshold", 8),
        "postings": state.get("postings", []),
        "fetch_errors": state.get("fetch_errors", []),
    }


def route_after_intake(state: ScoutState) -> str:
    """Route to HITL clarification pause if ambiguous, else directly to planning."""
    return "plan_search" if state.get("is_clear", False) else "clarify_user"


def clarify_user(state: ScoutState) -> dict[str, Any]:
    """Pause execution using LangGraph interrupt() to collect 1-3 clarifying answers."""
    questions = state.get("clarifying_questions") or [
        "Which specific engineering/role specialization are you hiring for?",
        "Which city or metro area should we target?",
    ]
    answers = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "raw_request": state.get("raw_request", ""),
        }
    )
    answers_str = str(answers).strip()

    # Persist currency preference in LangGraph Store if mentioned
    user_id = state.get("user_id", "default_csm")
    currency = state.get("currency", "INR")
    store = _safe_get_store()
    upper = answers_str.upper()
    for code in ("USD", "INR", "GBP", "EUR"):
        if code in upper:
            currency = code
            if store is not None:
                store.put(("user_prefs", user_id), "currency", {"currency": code})
            break

    return {
        "clarifying_answers": answers_str,
        "currency": currency,
        "is_clear": True,
    }


def plan_search(state: ScoutState) -> dict[str, Any]:
    """Draft a structured SearchPlan from the request and any HITL clarifications."""
    raw = state.get("raw_request", "")
    answers = state.get("clarifying_answers", "")
    prompt = [
        SystemMessage(
            content=(
                "Create a structured SearchPlan for a jobs API. Provide 1-3 realistic title_variants, "
                "the resolved location, two-letter Adzuna country_code ('in' for India, 'us' for USA, "
                "'gb' for UK), days_old=30, and target_postings=30."
            )
        ),
        HumanMessage(content=f"Request: {raw}\nClarifications: {answers or 'None'}"),
    ]
    plan: SearchPlan = invoke_structured_with_fallback(SearchPlan, prompt)
    return {
        "search_plan": plan.model_dump(),
        "role": plan.title_variants[0] if plan.title_variants else raw,
        "location": plan.location,
    }


def approve_plan(state: ScoutState) -> dict[str, Any]:
    """Optional second HITL pause letting the user approve or edit the search plan."""
    if state.get("plan_approved"):
        return {"plan_approved": True}

    plan = state.get("search_plan", {})
    decision = interrupt(
        {
            "type": "plan_approval",
            "search_plan": plan,
        }
    )
    if isinstance(decision, dict) and decision.get("search_plan"):
        return {"search_plan": decision["search_plan"], "plan_approved": True}
    return {"plan_approved": True}


def fetch_postings(state: ScoutState) -> dict[str, Any]:
    """Use Gemini bound with @tool search_jobs to fetch and deduplicate real postings."""
    plan = state.get("search_plan", {})
    variants = plan.get("title_variants") or [state.get("role") or state.get("raw_request", "")]
    location = plan.get("location") or state.get("location", "")
    country_code = plan.get("country_code", "in")
    days_old = plan.get("days_old", 30)

    collected = list(state.get("postings", []))
    errors = list(state.get("fetch_errors", []))
    tool_calls: list[dict[str, Any]] = []

    instruction = (
        f"Call the search_jobs tool to gather postings for title_variants={variants}, "
        f"location='{location}', country_code='{country_code}', days_old={days_old}, max_results=50."
    )
    for model_name in get_model_chain():
        try:
            llm = build_gemini_llm(model_name)
            llm_with_tools = llm.bind_tools([search_jobs])
            ai_msg = llm_with_tools.invoke(
                [
                    SystemMessage(content="You must invoke search_jobs for the requested variants."),
                    HumanMessage(content=instruction),
                ]
            )
            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            break
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Tool-call model {model_name} fallback: {type(exc).__name__}")

    if not tool_calls:
        # Deterministic safety fallback if both models hit rate limit or emitted no tool call
        tool_calls = [
            {
                "args": {
                    "query": variants[0],
                    "location": location,
                    "country_code": country_code,
                    "days_old": days_old,
                    "max_results": 50,
                }
            }
        ]

    for call in tool_calls[:2]:
        args = call.get("args", {})
        res = search_jobs.invoke(args)
        if res.get("error"):
            errors.append(str(res["error"]))
        collected.extend(res.get("postings", []))

    deduped = deduplicate_postings(collected)
    return {"postings": deduped, "fetch_errors": errors}


def broaden_search(state: ScoutState) -> dict[str, Any]:
    """Broaden the search plan when too few postings are returned (max 2 retries)."""
    plan = dict(state.get("search_plan", {}))
    retries = state.get("retry_count", 0) + 1
    plan["days_old"] = min(90, int(plan.get("days_old", 30)) + 30)

    if retries == 1:
        # First retry: widen title variants to simpler base terms
        variants = list(plan.get("title_variants", []))
        if variants:
            words = variants[0].split()
            if len(words) > 1:
                variants.append(" ".join(words[-2:]))
        plan["title_variants"] = variants[:3]
    else:
        # Second retry: broaden location to country/remote level
        plan["location"] = ""

    return {"search_plan": plan, "retry_count": retries}


def route_after_fetch(state: ScoutState) -> str | list[Send]:
    """Retry up to 2 times if too few postings; otherwise fan out parallel batch analysis."""
    postings = state.get("postings", [])
    threshold = state.get("min_postings_threshold", 8)
    retries = state.get("retry_count", 0)

    if len(postings) < threshold and retries < 2:
        return "broaden_search"

    if not postings:
        return "write_brief"

    batches = [
        postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)
    ]
    return [
        Send("analyse_batch", {"batch_index": idx, "batch_postings": batch})
        for idx, batch in enumerate(batches)
    ]


def analyse_batch(payload: dict[str, Any]) -> dict[str, Any]:
    """Analyse a single batch (<=50 postings) for employers, pay, and normalized skills."""
    batch_index = int(payload.get("batch_index", 0))
    batch = payload.get("batch_postings", [])

    employers: Counter[str] = Counter()
    skills: Counter[str] = Counter()
    salaries: list[float] = []
    disclosed = 0

    for p in batch:
        comp = str(p.get("company") or "Unknown").strip()
        if comp:
            employers[comp] += 1

        s_min = p.get("salary_min_annual")
        s_max = p.get("salary_max_annual")
        if s_min is not None or s_max is not None:
            disclosed += 1
            vals = [v for v in (s_min, s_max) if isinstance(v, (int, float)) and v > 0]
            if vals:
                salaries.append(sum(vals) / len(vals))

        # Count each canonical skill at most once per posting
        text = f"{p.get('title', '')} {p.get('description', '')}".lower()
        matched_in_posting: set[str] = set()
        for raw_kw in (
            "python", "sql", "postgres", "postgresql", "excel", "tableau", "power bi",
            "powerbi", "aws", "gcp", "docker", "kubernetes", "react", "typescript",
            "javascript", "fastapi", "java", "spark", "snowflake", "langchain", "langgraph",
        ):
            if raw_kw in text:
                matched_in_posting.add(normalize_skill(raw_kw))
        for sk in matched_in_posting:
            skills[sk] += 1

    analysis = BatchAnalysis(
        batch_index=batch_index,
        posting_count=len(batch),
        top_employers=[name for name, _ in employers.most_common(5)],
        skills_counts=dict(skills),
        annual_salaries=salaries,
        disclosed_count=disclosed,
    )
    return {"batch_analyses": [analysis.model_dump()]}


def write_brief(state: ScoutState) -> dict[str, Any]:
    """Merge batch analyses and generate Pydantic MarketBrief (JSON + Markdown)."""
    postings = state.get("postings", [])
    total = len(postings)
    batches = state.get("batch_analyses", [])

    merged_skills: Counter[str] = Counter()
    merged_employers: list[str] = []
    all_salaries: list[float] = []
    disclosed_total = 0

    for b in batches:
        for k, v in (b.get("skills_counts") or {}).items():
            merged_skills[k] += int(v)
        merged_employers.extend(b.get("top_employers") or [])
        all_salaries.extend(b.get("annual_salaries") or [])
        disclosed_total += int(b.get("disclosed_count") or 0)

    top_skills = [s for s, _ in merged_skills.most_common(8)]
    disclosed_pct = round((disclosed_total / total) * 100, 1) if total > 0 else 0.0

    median_sal = round(statistics.median(all_salaries), 0) if all_salaries else None
    p25 = p75 = None
    if len(all_salaries) >= 4:
        qs = statistics.quantiles(all_salaries, n=4)
        p25, p75 = round(qs[0], 0), round(qs[2], 0)

    confidence = "High" if total >= 15 else ("Medium" if total >= 5 else "Low")
    currency = state.get("currency", "INR")
    stats_context = {
        "role": state.get("role") or state.get("raw_request"),
        "location": state.get("location"),
        "total_postings_analysed": total,
        "retries_used": state.get("retry_count", 0),
        "top_employers": list(dict.fromkeys(merged_employers))[:5],
        "top_skills_with_counts": merged_skills.most_common(8),
        "salary_disclosed_pct": disclosed_pct,
        "median_annual_salary": median_sal,
        "middle_50_pct_range": [p25, p75] if p25 and p75 else None,
        "currency": currency,
        "default_confidence_threshold": confidence,
        "clarifying_questions": state.get("clarifying_questions", []),
        "clarifying_answers": state.get("clarifying_answers", ""),
        "fetch_errors": state.get("fetch_errors", []),
    }

    prompt = [
        SystemMessage(
            content=(
                "You are a senior Joveo Customer Success AI analyst. Generate a strictly grounded "
                "MarketBrief from the verified statistics provided. Every number in your brief "
                "MUST match the verified statistics. Never invent salaries if median_annual_salary is null."
            )
        ),
        HumanMessage(content=f"Verified market metrics:\n{stats_context}"),
    ]
    brief: MarketBrief = invoke_structured_with_fallback(MarketBrief, prompt)
    brief_dict = brief.model_dump()

    # Render clean, client-ready Markdown
    lines = [
        f"# Talent Market Brief: {stats_context['role']} ({stats_context['location'] or 'Broad'})",
        "",
        "## Summary",
        brief.summary,
        "",
        f"## Hiring Outlook: **{brief.hiring_outlook}**",
        f"> {brief.outlook_reason}",
        "",
        "## Evidence-Backed Insights",
    ]
    for ins in brief.insights:
        lines.append(
            f"- **[{ins.confidence} Confidence | {ins.evidence_postings} postings]** {ins.finding}"
        )
    lines.extend(
        [
            "",
            "## Campaign Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Recommended Salary Band:** {brief.recommendations.recommended_salary_band}",
            f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills_to_lead_with or top_skills[:5])}",
            "",
            "## Run Notes",
            brief.run_notes,
        ]
    )
    return {
        "brief_json": brief_dict,
        "brief_markdown": "\n".join(lines),
    }


def build_scout_graph(
    checkpointer: Any | None = None,
    store: Any | None = None,
):
    """Compile and return the Talent Market Scout LangGraph StateGraph."""
    builder = StateGraph(ScoutState)
    builder.add_node("intake_request", intake_request)
    builder.add_node("clarify_user", clarify_user)
    builder.add_node("plan_search", plan_search)
    builder.add_node("approve_plan", approve_plan)
    builder.add_node("fetch_postings", fetch_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyse_batch", analyse_batch)
    builder.add_node("write_brief", write_brief)

    builder.add_edge(START, "intake_request")
    builder.add_conditional_edges(
        "intake_request",
        route_after_intake,
        {"clarify_user": "clarify_user", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify_user", "plan_search")
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"broaden_search": "broaden_search", "write_brief": "write_brief"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyse_batch", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
    )
