import os
import json
from dataclasses import dataclass, asdict, field
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI
from e2b_code_interpreter import Sandbox

from json_output import generate_plan  # your planner file

load_dotenv()

# -------------------------
# CONFIG
# -------------------------
MODEL = "gpt-4o-mini"
STATE_FILE = "agent_state.json"
MAX_STEPS = 20


# -------------------------
# STATE
# -------------------------
@dataclass
class AgentState:
    goal: str
    plan: List[str] = field(default_factory=list)
    current_step: int = 0


def save_state(state: AgentState):
    with open(STATE_FILE, "w") as f:
        json.dump(asdict(state), f, indent=2)


def load_state() -> AgentState | None:
    if not os.path.exists(STATE_FILE):
        return None
    with open(STATE_FILE, "r") as f:
        data = json.load(f)
    return AgentState(**data)


# -------------------------
# AGENT
# -------------------------
def main():
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        timeout=20.0,
        max_retries=2,
    )

    state = load_state()

    if not state:
        goal = input("Enter agent goal: ")
        state = AgentState(goal=goal)

        print("\nGenerating execution plan...")
        state.plan = generate_plan(client, state.goal)
        state.current_step = 0
        save_state(state)
        print(state)

        print("\nExecution Plan:")
        for i, step in enumerate(state.plan):
            print(f"{i+1}. {step}")

    if not state.plan:
        print("No execution plan found.")
        return

    # -------------------------
    # PERSISTENT SANDBOX
    # -------------------------
    with Sandbox.create() as sandbox:

        while state.current_step < len(state.plan):

            if state.current_step >= MAX_STEPS:
                print("Max step limit reached.")
                break

            current_instruction = state.plan[state.current_step]

            print(f"\n--- Executing Step {state.current_step + 1} ---")
            print(current_instruction)

            # -------------------------
            # LLM CODE GENERATION
            # -------------------------
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an autonomous coding agent.\n"
                            "Rules:\n"
                            "- Do NOT use input() or raw_input().\n"
                            "- Do NOT request interactive input.\n"
                            "- If user input is required, hardcode example values.\n"
                            "- Respond ONLY with raw Python code.\n"
                            "- No markdown. No explanations."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Write Python code to perform ONLY this step:\n"
                            f"{current_instruction}"
                        ),
                    },
                ],
                temperature=0,
            )

            if not response.choices:
                print("Model returned no output.")
                break

            generated_code = response.choices[0].message.content.strip()

            print("\nGenerated Code:\n")
            print(generated_code)

            # -------------------------
            # EXECUTE IN SANDBOX
            # -------------------------
            execution = sandbox.run_code(generated_code)

            stdout = ""
            stderr = ""

            if execution.logs:
                stdout = "".join(execution.logs.stdout or [])
                stderr = "".join(execution.logs.stderr or [])

            print("\n--- STDOUT ---")
            print(stdout if stdout else "None")

            print("\n--- STDERR ---")
            print(stderr if stderr else "None")

            if execution.error:
                print("Execution error detected. Stopping.")
                break

            # -------------------------
            # EXTRACT FILES
            # -------------------------
            try:
                files = sandbox.files.list("/")
                for f in files:
                    content = sandbox.files.read(f.path)
                    os.makedirs(os.path.dirname(f.path), exist_ok=True)
                    with open(f.path, "w") as local_file:
                        local_file.write(content)
                print("Files synchronized from sandbox.")
            except Exception as e:
                print("File extraction failed:", e)

            # Advance step
            state.current_step += 1
            save_state(state)

        print("\nAgent execution complete.")

    print("Sandbox closed.")


if __name__ == "__main__":
    main()
