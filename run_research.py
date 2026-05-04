"""
CLI entry point for the Deep Research Agent.
"""

from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))

try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

try:
    import keys  # noqa: F401
except ImportError:
    print(
        "Warning: keys.py not found. Set OPENAI_API_KEY and TAVILY_API_KEY "
        "via environment or copy keys.env.example to .env."
    )

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from deep_research_agent.cli_display import format_messages
from deep_research_agent.research_agent_full import deep_researcher_builder

try:
    from rich.console import Console
    from rich.markdown import Markdown

    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    print("Warning: install `rich` for formatted terminal output: pip install rich")


async def run_research(
    query: str, thread_id: str = "1", recursion_limit: int = 50
):
    """Run the research agent with a given query, handling interactive clarification."""
    checkpointer = InMemorySaver()
    full_agent = deep_researcher_builder.compile(checkpointer=checkpointer)
    thread = {
        "configurable": {
            "thread_id": thread_id,
            "recursion_limit": recursion_limit,
        }
    }

    print(f"\n[STARTING] Research query: {query}\n")
    print("-" * 80)

    current_state: dict = {"messages": [HumanMessage(content=query)]}
    max_clarification_rounds = 5
    clarification_round = 0
    result: dict = {}

    while clarification_round < max_clarification_rounds:
        print(f"\n[WORKFLOW] Starting iteration {clarification_round + 1}")
        print(
            f"[WORKFLOW] Current messages count: {len(current_state.get('messages', []))}"
        )

        try:
            print("[WORKFLOW] Invoking agent workflow...")
            result = await full_agent.ainvoke(current_state, config=thread)
            print("[WORKFLOW] Agent workflow completed")
        except Exception as e:
            print(f"\n[ERROR] Error during agent execution: {e}")
            import traceback

            traceback.print_exc()
            raise

        print("\n[CONVERSATION]\n")
        format_messages(result["messages"])

        if "final_report" in result and result.get("final_report"):
            print("\n" + "=" * 80)
            print("[FINAL RESEARCH REPORT]")
            print("=" * 80 + "\n")
            if HAS_RICH:
                console.print(Markdown(result["final_report"]))
            else:
                print(result["final_report"])
            return result

        messages = result.get("messages", [])
        if messages:
            last_message = messages[-1]
            is_ai_message = isinstance(last_message, AIMessage)
            has_no_report = not result.get("final_report")

            if is_ai_message and has_no_report:
                content = (
                    last_message.content
                    if hasattr(last_message, "content")
                    else str(last_message)
                )
                is_question = isinstance(content, str) and (
                    "?" in content
                    or any(
                        word in content.lower()
                        for word in [
                            "please",
                            "clarify",
                            "specify",
                            "which",
                            "what",
                            "how",
                            "could you",
                            "would you",
                        ]
                    )
                )

                if is_question:
                    print("\n" + "-" * 80)
                    print("[CLARIFICATION NEEDED]")
                    print("-" * 80)
                    print("\nPlease provide your response to continue research:\n")
                    user_response = input("Your response: ").strip()
                    if not user_response:
                        print("[WARNING] Empty response. Continuing with original query...")
                        user_response = query

                    all_messages = result["messages"] + [
                        HumanMessage(content=user_response)
                    ]
                    current_state = {"messages": all_messages}
                    clarification_round += 1
                    print(
                        f"\n[INFO] Continuing with clarification (round {clarification_round})...\n"
                    )
                    continue

        print("\n[INFO] Research process completed. Showing results...\n")
        break

    if clarification_round >= max_clarification_rounds:
        print("\n[WARNING] Maximum clarification rounds reached.\n")

    print("\n[FINAL CONVERSATION]\n")
    format_messages(result.get("messages", []))
    return result


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python run_research.py <research_query> [thread_id] [recursion_limit]")
        print("\nExample:")
        print('  python run_research.py "Compare Gemini to OpenAI Deep Research agents."')
        sys.exit(1)

    query = sys.argv[1]
    thread_id = sys.argv[2] if len(sys.argv) > 2 else "1"
    recursion_limit = int(sys.argv[3]) if len(sys.argv) > 3 else 50

    try:
        asyncio.run(run_research(query, thread_id, recursion_limit))
    except KeyboardInterrupt:
        print("\n\n[WARNING] Research interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
