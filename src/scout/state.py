from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

ConfidenceLevel = Literal["High", "Medium", "Low"]
HiringOutlook = Literal["Favourable", "Competitive", "Hard to fill"]


class JobPosting(BaseModel):
    """Normalized job posting returned by the jobs API tool."""

    id: str
    title: str
    company: str
    location: str
    created_at: Optional[str] = None
    salary_min_annual: Optional[float] = None
    salary_max_annual: Optional[float] = None
    currency: str = "INR"
    salary_disclosed: bool = False
    description: str = ""
    source: str = "adzuna"
    url: str = ""


class SearchPlan(BaseModel):
    """Structured search plan drafted before calling the jobs API."""

    title_variants: list[str] = Field(
        description="1 to 3 normalized job title variants to query."
    )
    location: str = Field(description="Resolved city, state, or country.")
    country_code: str = Field(
        default="in",
        description="Two-letter Adzuna country code (e.g. 'in', 'us', 'gb').",
    )
    days_old: int = Field(default=30, description="Lookback window in days.")
    target_postings: int = Field(
        default=30, description="Minimum relevant postings desired before analysis."
    )


class ClarityAssessment(BaseModel):
    """Output of the intake clarity check."""

    is_clear: bool = Field(
        description="True if role and location are specific enough to search."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions when is_clear is False.",
    )
    reasoning: str = Field(description="Brief explanation of why the request is clear or ambiguous.")


class BatchAnalysis(BaseModel):
    """Structured extraction from a single batch of job postings."""

    batch_index: int
    posting_count: int
    top_employers: list[str] = Field(default_factory=list)
    skills_counts: dict[str, int] = Field(
        default_factory=dict,
        description="Skill name -> number of postings in this batch mentioning it (once per posting).",
    )
    annual_salaries: list[float] = Field(
        default_factory=list,
        description="Midpoint annual salaries extracted from postings that disclose pay.",
    )
    disclosed_count: int = 0
    notes: list[str] = Field(default_factory=list)


class InsightItem(BaseModel):
    """Single evidence-backed finding with confidence tag and posting count."""

    finding: str
    confidence: ConfidenceLevel
    evidence_postings: int


class Recommendations(BaseModel):
    """Actionable CSM recommendations for the client campaign."""

    suggested_job_title: str
    recommended_salary_band: str
    top_skills_to_lead_with: list[str]


class MarketBrief(BaseModel):
    """Final structured Talent Market Brief (JSON + rendered Markdown)."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightItem]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    outlook_reason: str = Field(description="Exactly one-line reason for the hiring outlook.")
    run_notes: str = Field(
        description="Questions asked, answers given, postings analysed, retries, and assumptions."
    )


class ScoutState(TypedDict, total=False):
    """Typed LangGraph state schema shared across all nodes."""

    # User & session metadata
    user_id: str
    raw_request: str
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: str

    # Step 2 HITL clarification
    is_clear: bool
    clarifying_questions: list[str]
    clarifying_answers: str

    # Step 3 search planning & 2-retry broadening loop
    search_plan: dict[str, Any]
    plan_approved: bool
    retry_count: int
    min_postings_threshold: int
    postings: list[dict[str, Any]]
    fetch_errors: list[str]

    # Step 4 parallel batch analysis (accumulated via LangGraph Send API)
    batch_analyses: Annotated[list[dict[str, Any]], operator.add]

    # Step 5 final outputs
    brief_json: dict[str, Any]
    brief_markdown: str
