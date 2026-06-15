"""
Warehouse AI assistant CLI.
Loads simulation_state.json and answers natural language questions via Claude API.
"""

import json
import sys
from pathlib import Path

import anthropic

STATE_FILE = Path(__file__).parent / "simulation_state.json"

SYSTEM_PROMPT = """You are a warehouse AI assistant.
You receive JSON state from a warehouse simulation.

Rules:
- Use ONLY the provided JSON state
- If data is missing or unknown, say "unknown"
- Be short and factual"""


def get_simulation_state() -> dict | None:
    if not STATE_FILE.exists():
        return None
    try:
        return json.loads(STATE_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def ask_claude(question: str, state: dict) -> str:
    client = anthropic.Anthropic()

    user_message = (
        f"User question: {question}\n\n"
        f"JSON state:\n{json.dumps(state, indent=2)}"
    )

    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_message}],
    )

    for block in response.content:
        if block.type == "text":
            return block.text.strip()
    return "(no response)"


def main():
    print("Warehouse AI Assistant")
    print("Type your question (or 'quit' to exit).\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not question:
            continue
        if question.lower() in {"quit", "exit", "q"}:
            print("Goodbye.")
            break

        state = get_simulation_state()
        if state is None:
            print(
                "Assistant: No simulation data found. "
                "Make sure robot_simulator.py is running.\n"
            )
            continue

        print("Assistant: ", end="", flush=True)
        answer = ask_claude(question, state)
        print(answer)
        print()


if __name__ == "__main__":
    main()
