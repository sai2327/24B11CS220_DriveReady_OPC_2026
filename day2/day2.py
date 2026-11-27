

import json
import functools

from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError

# Load environment variables
load_dotenv()

api_key = os.getenv("groq_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Groq client
client = OpenAI(
    api_key=api_key,
    base_url="https://api.groq.com/openai/v1"
)

MODEL = "openai/gpt-oss-20b"

# 1. Menu as a dictionary
MENU = {
    "plum cake": 500,
    "chocolate cake": 650,
    "cupcake": 80
}

# 2. System prompt
SYSTEM = f"""ROLE: You are the friendly assistant for Sweet Crumbs Home Bakery.

FACTS:
Menu with prices in rupees: {json.dumps(MENU)}
Orders need 24 hours' notice.
All cakes have eggless versions.

RULES:
Never promise a delivery time.
If something isn't in FACTS, say "I'll check with the owner."
Remember the customer's name and order during the chat.

FORMAT:
Under 50 words.
Be friendly.
Reply in English or Telugu matching the customer.
"""

# 3. Decorator
def log_call(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        print(f"[log] {func.__name__}{args} -> {result!r}")
        return result

    return wrapper


# 4. Function with type hints and docstring
@log_call
def get_price(item: str, qty: int = 1) -> int:
    """Return the total price in rupees for qty of an item on the menu."""
    return MENU[item.lower().strip()] * qty


# 5. Conversation history
history = [
    {"role": "system", "content": SYSTEM}
]

MAX_TURNS = 8


def chat(user_text: str) -> str:
    # Add the user's message
    history.append({
        "role": "user",
        "content": user_text
    })

    # Send system prompt + recent messages
    recent = [history[0]] + history[1:][-MAX_TURNS:]

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=recent,
            temperature=0.3
        )

        reply = response.choices[0].message.content

    except RateLimitError:
        reply = "We're a little busy. Please try again in a minute."

    except APIConnectionError:
        reply = "I can't reach the server right now. Please try again shortly."

    # Save the assistant's response
    history.append({
        "role": "assistant",
        "content": reply
    })

    return reply


# 6. Test the price function
print("Total for 6 cupcakes:", get_price("cupcake", 6))


# 7. Chatbot loop
while True:
    user_text = input("\nYou: ")

    if user_text.lower().strip() in ("bye", "exit", "quit"):
        print("Bot: Thank you for visiting Sweet Crumbs!")
        break

    print("Bot:", chat(user_text))
