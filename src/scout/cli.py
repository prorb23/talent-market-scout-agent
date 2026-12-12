from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from scout.graph import build_scout_graph


def run_cli(
    request_text: str,
    auto_approve_plan: bool = False,
    save_dir: str | None = None,
    user_id: str = "cli_csm",
) -> None:
    """Run the Talent Market Scout Agent interactively in the terminal."""
    load_dotenv()
    graph = build_scout_graph()
    thread_id = f"cli-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    state_input = {
        "raw_request": request_text,
        "user_id": user_id,
        "plan_approved": auto_approve_plan,
    }

    result = graph.invoke(state_input, config=config)
    asked_questions: list[str] = []
    given_answers: str = ""

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        kind = payload.get("type")

        if kind == "clarification":
            questions = payload.get("questions", [])
            asked_questions.extend(questions)
            print("\n--- Agent Needs Clarification ---")
            for idx, q in enumerate(questions, 1):
                print(f"  {idx}. {q}")
            ans = input("\nYour answer: ").strip()
            given_answers = ans
            result = graph.invoke(Command(resume=ans), config=config)

        elif kind == "plan_approval":
            print("\n--- Search Plan Ready ---")
            print(json.dumps(payload.get("search_plan", {}), indent=2))
            confirm = input("Approve plan? [Y/n]: ").strip().lower()
            if confirm in ("", "y", "yes"):
                result = graph.invoke(Command(resume={"approved": True}), config=config)
            else:
                new_loc = input("Enter revised location (or leave blank): ").strip()
                plan = dict(payload.get("search_plan", {}))
                if new_loc:
                    plan["location"] = new_loc
                result = graph.invoke(Command(resume={"search_plan": plan}), config=config)
        else:
            result = graph.invoke(Command(resume="proceed"), config=config)

    print("\n" + "=" * 60)
    print(result.get("brief_markdown", "No brief generated."))
    print("=" * 60)

    if save_dir:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(
            json.dumps(result.get("brief_json", {}), indent=2), encoding="utf-8"
        )
        (out / "brief.md").write_text(
            result.get("brief_markdown", ""), encoding="utf-8"
        )
        (out / "run_log.json").write_text(
            json.dumps(
                {
                    "raw_request": request_text,
                    "clarifying_questions": asked_questions,
                    "clarifying_answers": given_answers,
                    "postings_count": len(result.get("postings", [])),
                    "retry_count": result.get("retry_count", 0),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved sample output to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent CLI")
    parser.add_argument("request", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--auto-approve", action="store_true", help="Skip 2nd plan-approval pause")
    parser.add_argument("--save-dir", default=None, help="Directory to save brief.json & brief.md")
    args = parser.parse_args()
    run_cli(args.request, auto_approve_plan=args.auto_approve, save_dir=args.save_dir)


if __name__ == "__main__":
    main()
