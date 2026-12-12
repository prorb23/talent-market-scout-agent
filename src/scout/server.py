from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel

from scout.graph import build_scout_graph

load_dotenv()

app = FastAPI(title="Talent Market Scout Agent")
_checkpointer = MemorySaver()
_store = InMemoryStore()
_graph = build_scout_graph(checkpointer=_checkpointer, store=_store)

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


class StartRunRequest(BaseModel):
    raw_request: str
    user_id: str = "web_csm"
    auto_approve_plan: bool = False


class ResumeRunRequest(BaseModel):
    thread_id: str
    resume_value: Any


def _format_response(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        return {
            "status": "interrupted",
            "thread_id": thread_id,
            "interrupt": payload,
        }
    return {
        "status": "completed",
        "thread_id": thread_id,
        "brief_json": result.get("brief_json", {}),
        "brief_markdown": result.get("brief_markdown", ""),
        "postings_count": len(result.get("postings", [])),
        "retry_count": result.get("retry_count", 0),
    }


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/api/run")
def start_run(req: StartRunRequest):
    thread_id = f"web-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    try:
        res = _graph.invoke(
            {
                "raw_request": req.raw_request,
                "user_id": req.user_id,
                "plan_approved": req.auto_approve_plan,
            },
            config=config,
        )
        return _format_response(thread_id, res)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/resume")
def resume_run(req: ResumeRunRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        res = _graph.invoke(Command(resume=req.resume_value), config=config)
        return _format_response(req.thread_id, res)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
