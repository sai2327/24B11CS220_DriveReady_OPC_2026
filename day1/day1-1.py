
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("Groq_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[{
            "role": "system",
            "content": "You are a funny joker."},{
            "role": "user",
            "content": "Tell me a joke.,reason in telugu"
        }
    ]
)

print(response.choices[0].message.content)
