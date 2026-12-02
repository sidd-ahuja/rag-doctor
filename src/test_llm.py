"""Check the Gemini connection and see which models we can use."""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()  # reads GEMINI_API_KEY from .env

client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

for m in client.models.list():
    if "flash" in m.id:
        print(m.id)

MODEL = "gemini-3.5-flash"
r = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "What is the capital of France? One word."}],
    temperature=0,
)
print("Answer:", r.choices[0].message.content)
