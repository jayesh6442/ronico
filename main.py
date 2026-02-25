import os
from openai import OpenAI
from e2b_code_interpreter import Sandbox
from dotenv import load_dotenv

load_dotenv()
# Initialize the OpenAI client (ensure OPENAI_API_KEY is in your environment variables)
client = OpenAI()

# 1. Define the agent's behavior
system_prompt = """
You are a helpful autonomous coding assistant. 
You execute Python code in a secure cloud environment .
Only respond with the raw Python code to be executed. 
Do not use markdown formatting, code blocks, or backticks.
"""

# Instruct the agent to write and read a file
user_prompt = """
Write a Python script that does the following:
1.write python script fact.py that takes user input 
2. compute the factorial
3. and print it in console
"""


def main():
    print("Thinking...")
    # 2. Ask the LLM to generate the execution plan (the code)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    # FIX: Added  to correctly extract the message from the choices list
    generated_code = response.choices[0].message.content.strip()
    print("Agent wrote the following code:\n", generated_code)
    print("\n--- Executing in E2B Sandbox ---\n")

    # 3. Create an ephemeral cloud sandbox and run the code
    # (Ensure E2B_API_KEY is in your environment variables)
    with Sandbox.create() as sbx:
        # Run the AI-generated python code
        execution = sbx.run_code(generated_code)
        # Output the standard output/error from the sandbox
        if execution.error:
            print("Execution Error:", execution.error)
        else:
            output = "".join(execution.logs.stdout)
            if output.strip():
                print("Sandbox Output:")
                print(output)
            file_content = sbx.files.read("fact.py")
            with open("fact.py", "w") as f:
                f.write(file_content)


if __name__ == "__main__":
    main()
