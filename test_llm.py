# test_llm.py
# The smallest possible proof that your Groq key works.
# Run it from the RAG APP folder:   python test_llm.py

import os

from dotenv import load_dotenv
from groq import Groq

# Read GROQ_API_KEY from the .env file sitting next to this script.
# The key lives in .env and NOT in this file, and .env is listed in .gitignore,
# which is what stops it from ever being uploaded to GitHub.
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit(
        "No GROQ_API_KEY found. Create a file called .env in this folder "
        "(copy .env.example) and put your key after the = sign."
    )

# One client, reused for every call in this file.
client = Groq(api_key=api_key)

# Model id, exactly as listed on https://console.groq.com/docs/models
# If Groq retires this model, change this one line. Nothing else in the
# project hard-codes a model name.
MODEL = "openai/gpt-oss-120b"

response = client.chat.completions.create(
    model=MODEL,
    messages=[
        # "system" sets how the model should behave, "user" is the actual question.
        # Every LLM call in this project has this same two-part shape.
        {"role": "system", "content": "Answer in two or three sentences."},
        {"role": "user", "content": "What is a security deposit?"},
    ],
)

# choices[0] is the single reply we asked for; .message.content is its text.
print(response.choices[0].message.content)
