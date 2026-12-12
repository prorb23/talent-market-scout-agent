from __future__ import annotations

import os
import re
from typing import Any
import httpx
from langchain_core.tools import tool

# Common skill variants merged deterministically before/during analysis
SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "py": "Python",
    "python": "Python",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "sql": "SQL",
    "excel": "Excel",
    "tableau": "Tableau",
    "fastapi": "FastAPI",
    "langgraph": "LangGraph",
    "langchain": "LangChain",
    "docker": "Docker",
}


def normalize_skill(skill: str) -> str:
    """Merge common skill spelling variants (e.g. Postgres -> PostgreSQL)."""
    cleaned = skill.strip()
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def normalize_annual_salary(
    salary_min: float | None,
    salary_max: float | None,
    title: str = "",
    description: str = "",
) -> tuple[float | None, float | None]:
    """Convert likely hourly/monthly rates to annual (2080 hrs/yr or 12 mos/yr)."""
    if salary_min is None and salary_max is None:
        return None, None

    text = f"{title} {description}".lower()
    is_hourly = bool(re.search(r"\b(per hour|/hr|hourly|/hour)\b", text))
    is_monthly = bool(re.search(r"\b(per month|/mo|monthly|/month)\b", text))

    def _scale(val: float | None) -> float | None:
        if val is None or val <= 0:
            return None
        if is_hourly or val < 250:
            return round(val * 2080, 2)
        if is_monthly or (250 <= val < 15_000):
            # Values under 15k in annual-salary APIs are typically monthly
            return round(val * 12, 2)
        return round(val, 2)

    return _scale(salary_min), _scale(salary_max)


def deduplicate_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove duplicate postings by (normalized title + company + location) or id."""
    seen_keys: set[str] = set()
    unique: list[dict[str, Any]] = []
    for p in postings:
        key = (
            f"{str(p.get('title', '')).strip().lower()}::"
            f"{str(p.get('company', '')).strip().lower()}::"
            f"{str(p.get('location', '')).strip().lower()}"
        )
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(p)
    return unique


@tool
def search_jobs(
    query: str,
    location: str,
    country_code: str = "in",
    days_old: int = 30,
    max_results: int = 50,
) -> dict[str, Any]:
    """Search real public job postings via Adzuna API (with Arbeitnow public fallback).

    Args:
        query: Job title or keywords to search.
        location: City, state, or region (e.g. 'Bangalore', 'Austin, TX').
        country_code: Two-letter Adzuna country code ('in', 'us', 'gb').
        days_old: Maximum age of postings in days.
        max_results: Number of postings requested (capped at 50 per call).
    """
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    per_page = max(5, min(50, max_results))

    if app_id and app_key:
        url = f"https://api.adzuna.com/v1/api/jobs/{country_code.lower()}/search/1"
        params = {
            "app_id": app_id,
            "app_key": app_key,
            "what": query,
            "where": location,
            "max_days_old": days_old,
            "results_per_page": per_page,
            "content-type": "application/json",
        }
        try:
            with httpx.Client(timeout=12.0) as client:
                resp = client.get(url, params=params)
                resp.raise_for_status()
                data = resp.json()
            postings = []
            for item in data.get("results", []):
                s_min, s_max = normalize_annual_salary(
                    item.get("salary_min"),
                    item.get("salary_max"),
                    item.get("title", ""),
                    item.get("description", ""),
                )
                postings.append(
                    {
                        "id": str(item.get("id", "")),
                        "title": item.get("title", ""),
                        "company": (item.get("company") or {}).get("display_name", "Unknown"),
                        "location": (item.get("location") or {}).get("display_name", location),
                        "created_at": item.get("created"),
                        "salary_min_annual": s_min,
                        "salary_max_annual": s_max,
                        "currency": "USD" if country_code.lower() == "us" else "INR",
                        "salary_disclosed": s_min is not None or s_max is not None,
                        "description": (item.get("description") or "")[:600],
                        "source": "adzuna",
                        "url": item.get("redirect_url", ""),
                    }
                )
            return {
                "provider": "adzuna",
                "count": len(postings),
                "postings": deduplicate_postings(postings),
                "error": None,
            }
        except httpx.HTTPError as exc:
            # Fall through gracefully to Arbeitnow or return structured error
            adzuna_err = f"Adzuna API error: {exc}"
        else:
            adzuna_err = None
    else:
        adzuna_err = "ADZUNA_APP_ID/KEY not set; used Arbeitnow public API fallback."

    # Public no-key fallback: Arbeitnow API
    try:
        with httpx.Client(timeout=12.0) as client:
            resp = client.get("https://www.arbeitnow.com/api/job-board-api")
            resp.raise_for_status()
            raw_jobs = resp.json().get("data", [])
        q_tokens = [t for t in query.lower().split() if len(t) > 2]
        loc_lower = location.lower()
        filtered = []
        for item in raw_jobs:
            title = str(item.get("title", ""))
            desc = str(item.get("description", ""))
            loc = str(item.get("location", ""))
            haystack = f"{title} {desc}".lower()
            if any(tok in haystack for tok in q_tokens) or not q_tokens:
                if loc_lower in loc.lower() or "remote" in loc.lower() or not loc_lower:
                    filtered.append(
                        {
                            "id": str(item.get("slug", "")),
                            "title": title,
                            "company": str(item.get("company_name", "Unknown")),
                            "location": loc or location,
                            "created_at": str(item.get("created_at", "")),
                            "salary_min_annual": None,
                            "salary_max_annual": None,
                            "currency": "USD",
                            "salary_disclosed": False,
                            "description": re.sub(r"<[^>]+>", " ", desc)[:600],
                            "source": "arbeitnow",
                            "url": str(item.get("url", "")),
                        }
                    )
            if len(filtered) >= per_page:
                break
        return {
            "provider": "arbeitnow",
            "count": len(filtered),
            "postings": deduplicate_postings(filtered),
            "error": adzuna_err,
        }
    except httpx.HTTPError as exc:
        return {
            "provider": "none",
            "count": 0,
            "postings": [],
            "error": f"{adzuna_err or ''} | Fallback failed: {exc}".strip(" |"),
        }
