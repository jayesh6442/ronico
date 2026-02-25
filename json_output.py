from openai import OpenAI
from typing import List

MODEL = "gpt-4o-mini"


def generate_plan(client: OpenAI, goal: str) -> List[str]:
    prompt = (
        "Break the following goal into a clear, ordered, "
        "deterministic list of execution steps.\n"
        "Return only a numbered list. No explanations.\n\n"
        f"Goal: {goal}"
    )

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a planning engine."},
            {"role": "user", "content": prompt},
        ],
        temperature=0,  # deterministic planning
    )

    if not response.choices:
        raise RuntimeError("Planner returned no output")

    plan_text = response.choices[0].message.content.strip()

    steps = []
    for line in plan_text.split("\n"):
        if "." in line:
            try:
                step = line.split(".", 1)[1].strip()
                if step:
                    steps.append(step)
            except Exception:
                continue

    if not steps:
        raise RuntimeError("Planner failed to produce valid steps")

    return steps
