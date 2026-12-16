import os
import sys

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

PRICES = {  # US dollars per million tokens: (input, output). Check your provider's page.
    "gemini-4-hydrogen": (1.50, 7.50),  # free tier in AI Studio: this is the paid price
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gpt-5-nano": (0.05, 0.40),
    "claude-haiku-5-5": (0.10, 0.50),
}
load_dotenv()
client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ["LLM_BASE_URL"])
model = os.environ["LLM_MODEL"]
response = client.chat.completions.create(
    model=model,
    messages=[
        {"role": "user", "content": "hy"},
    ],
)
print(response.choices[0].message.content)