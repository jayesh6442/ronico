import os
import json
from dataclasses import dataclass, asdict, field
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI
from e2b_code_interpreter import Sandbox

load_dotenv()

# -------------------------
# CONFIG
# -------------------------
MODEL = "gpt-4o-mini"
MAX_ITERATIONS = 5
STATE_FILE = "agent_state.json"

# -------------------------
# STATE
# -------------------------
@dataclass
class AgentState:
    goal: str
    history: List[Dict] = field(default_factory=list)
    iterations: int = 0
    last_stdout: str = ""
    last_stderr: str = ""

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
        max_retries=2
    )

    state = load_state()

    if not state:
        goal = input("Enter agent goal: ")
        state = AgentState(goal=goal)
        state.history.append({
            "role": "system",
            "content": (
                "You are an autonomous coding agent. "
                "Respond ONLY with raw Python code. "
                "No markdown. No explanations."
            )
        })
        state.history.append({
            "role": "user",
            "content": goal
        })

    while state.iterations < MAX_ITERATIONS:
        print(f"\n--- Iteration {state.iterations + 1} ---")

        # -------------------------
        # LLM GENERATION
        # -------------------------
        response = client.chat.completions.create(
            model=MODEL,
            messages=state.history
        )

        if not response.choices:
            print("No response from model.")
            break

        generated_code = response.choices[0].message.content.strip()

        print("\nGenerated Code:\n")
        print(generated_code)

        state.history.append({
            "role": "assistant",
            "content": generated_code
        })

        # -------------------------
        # SANDBOX EXECUTION
        # -------------------------
        with Sandbox.create() as sandbox:
            execution = sandbox.run_code(generated_code)

            stdout = ""
            stderr = ""

            if execution.logs:
                stdout = "".join(execution.logs.stdout or [])
                stderr = "".join(execution.logs.stderr or [])

            state.last_stdout = stdout
            state.last_stderr = stderr

            print("\n--- STDOUT ---")
            print(stdout if stdout else "None")

            print("\n--- STDERR ---")
            print(stderr if stderr else "None")

            # Pull all files created in sandbox
            try:
                files = sandbox.files.list()
                for f in files:
                    content = sandbox.files.read(f.path)
                    os.makedirs(os.path.dirname(f.path), exist_ok=True)
                    with open(f.path, "w") as local_file:
                        local_file.write(content)
                print("\nFiles pulled from sandbox.")
            except Exception as e:
                print("File extraction failed:", e)

        # -------------------------
        # FEEDBACK LOOP
        # -------------------------
        state.history.append({
            "role": "user",
            "content": (
                f"Execution result:\n"
                f"STDOUT:\n{stdout}\n"
                f"STDERR:\n{stderr}\n"
                f"If task is complete, say TASK COMPLETE."
            )
        })

        state.iterations += 1
        save_state(state)

        if "TASK COMPLETE" in generated_code:
            print("\nAgent finished task.")
            break

    print("\nAgent stopped.")

if __name__ == "__main__":
    main()