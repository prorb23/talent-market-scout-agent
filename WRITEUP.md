# Talent Market Scout Agent — Architecture & Design Write-Up

## 1. Architecture (Graph & State)
The agent is built as an explicit LangGraph `StateGraph` backed by a typed `ScoutState` (`TypedDict`) and Pydantic v2 output schemas (`ClarityAssessment`, `SearchPlan`, `BatchAnalysis`, `MarketBrief`).

- **Why a typed state + Pydantic schemas:** Separating raw API payloads (`postings`), control flags (`is_clear`, `retry_count`, `plan_approved`), and accumulated batch results (`batch_analyses: Annotated[list, operator.add]`) keeps routing decisions deterministic and prevents free-text LLM parsing errors.
- **Tool Calling & Batching:** `fetch_postings` binds `@tool search_jobs` (Adzuna API with Arbeitnow public fallback) to Gemini so the model constructs the API queries. When postings exceed 50 (including >200 posting runs), `route_after_fetch` fans out parallel `analyse_batch` nodes via LangGraph's **`Send` API** so each LLM/analysis call stays within context limits before merging in `write_brief`.
- **Confidence Thresholds:** `High` (>=15 postings), `Medium` (5–14 postings), and `Low` (<5 postings) are computed from actual deduplicated posting counts and passed into `MarketBrief` so every insight is traceable.

## 2. Human-in-the-Loop (HITL)
- **Where it pauses:**
  1. `clarify_user` (Must-Have): When `intake_request` flags an ambiguous query (e.g., `"Engineer, Texas"`), `route_after_intake` routes to `clarify_user`, which calls `interrupt({"type": "clarification", "questions": ...})`.
  2. `approve_plan` (Recommended): Pauses after `plan_search` so the CSM can inspect or edit `title_variants` and `location` before hitting the jobs API (skippable via `--auto-approve`).
- **How resuming works:** `MemorySaver` checkpoints the graph state under `thread_id`. The CLI or FastAPI `/api/resume` endpoint passes the user's response via `Command(resume=...)`, resuming execution from the exact paused node without re-running `intake_request`. `InMemoryStore` also persists user currency preferences across threads.

## 3. Failure Modes (Honest Self-Assessment)
1. **Sparse or Missing Salary Data:** Many public job postings omit salary or mix hourly (`$50/hr`), monthly, and annual figures. While `normalize_annual_salary` scales hourly/monthly numbers, when <4 postings disclose pay, median/IQR ranges cannot be reliably computed and the brief must explicitly fall back to `"Not disclosed"`.
2. **Broadening Cap Trade-off:** `broaden_search` retries at most twice (expanding `days_old`, simplifying title variants, then dropping strict city filter). For hyper-niche local roles, this can still yield <5 postings or pull adjacent roles.
3. **API Rate Limits & Fallback Differences:** If Adzuna keys are missing or rate-limited, the fallback Arbeitnow API has a smaller geographic footprint outside Europe/remote, which lowers local volume.

## 4. What's Next (With More Time)
- Replace `MemorySaver`/`InMemoryStore` with **Postgres (`PostgresSaver` + `pgvector`)** for durable multi-tenant CSM sessions and semantic skill clustering.
- Add **multi-currency FX conversion** (e.g. normalizing USD/EUR/INR into the client's preferred currency) and **automated golden-set evals** in CI to catch prompt regressions.
