# Talent Market Scout Agent

A human-in-the-loop **LangGraph + LangChain** agent that turns any hiring request into an evidence-backed talent market brief (JSON + Markdown) for Customer Success Managers.

## Architecture

```mermaid
flowchart TD
    A["intake_request (ScoutState)"] --> B{"request_clear?"}
    B -- "no" --> C["clarify_user: interrupt() 1-3 questions"]
    C -- "Command(resume=...)" --> D["plan_search"]
    B -- "yes" --> D
    D --> E["approve_plan: optional 2nd interrupt()"]
    E --> F["fetch_postings (@tool search_jobs + dedupe)"]
    F --> G{"enough_postings?"}
    G -- "too few & retries < 2" --> H["broaden_search"] --> F
    G -- "yes or retries == 2" --> I["analyse_batch (LangGraph Send API)"]
    I --> J["write_brief (Pydantic MarketBrief -> JSON + Markdown)"]
```

### Key Features Implemented
- **Explicit LangGraph `StateGraph` (`src/scout/graph.py`):** Typed `ScoutState` (`src/scout/state.py`), conditional routing (`route_after_intake`, `route_after_fetch`), `MemorySaver` checkpointer, and `InMemoryStore` for cross-run currency preferences.
- **Human-in-the-Loop (`interrupt()` + `Command(resume=...)`):**
  1. `clarify_user`: Pauses when role or location is ambiguous (e.g. `"Engineer, Texas"`), asks 1–3 targeted questions, and resumes on the same `thread_id`.
  2. `approve_plan`: Optional second pause allowing the user to review or edit the search plan before querying the API.
- **Real Jobs API Tool Calling (`@tool search_jobs`):** Bound to Gemini (`langchain-google-genai`). Uses **Adzuna Jobs API** (`ADZUNA_APP_ID` + `ADZUNA_APP_KEY`) with automatic **Arbeitnow** public API fallback, deduplication, and hourly/monthly-to-annual salary normalization.
- **Parallel Batching & Fallback:** Uses LangGraph's **`Send` API** to split >200 postings into batches of 50, plus primary-to-fallback Gemini model retry (`gemini-3.5-flash` -> `gemini-3.5-flash-lite`) on structured output errors.
- **CLI & Minimal FastAPI Web UI:** Interactive terminal runner (`src/scout/cli.py`) and browser UI (`src/scout/server.py` + `static/index.html`) that handle `interrupt()` pauses.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY (and optional ADZUNA_APP_ID / ADZUNA_APP_KEY) to .env
```

## How to Run

### 1. Run Automated Tests
```bash
pytest -v
```

### 2. Run via CLI
```bash
PYTHONPATH=src python -m scout.cli "Data Analyst, Bangalore" --auto-approve
PYTHONPATH=src python -m scout.cli "Engineer, Texas" --save-dir samples/ambiguous_engineer_texas
```

### 3. Run Minimal Web UI
```bash
PYTHONPATH=src uvicorn scout.server:app --reload --port 8000
```
Open `http://localhost:8000` in your browser.

## Known Limitations
- **Salary Disclosure:** Public job APIs (especially Arbeitnow or certain Indian/US listings) frequently omit salary ranges; when disclosure is low, the brief marks confidence as `Low`/`Medium` and reports `"Not disclosed"` rather than fabricating numbers.
- **In-Memory Persistence:** `MemorySaver` and `InMemoryStore` reset on server restart (swap in `SqliteSaver` / `PostgresSaver` for production).
- **Skill Extraction:** Canonical skill matching uses a curated alias dictionary (`SKILL_ALIASES`) plus case-insensitive matching; niche domain acronyms outside the dictionary are not automatically normalized.
