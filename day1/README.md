# Day 1: LLMs and the first API call

## Tasks

1. Send a prompt to the Groq chat completions API through its OpenAI-compatible endpoint.
2. Create a bakery assistant with a system prompt that limits answers to supplied business facts.
3. Check how the assistant handles an eggless cake request and print the response usage.

## Implementation

`day1-1.py` creates an `OpenAI` client pointed at Groq and asks the model for a joke in Telugu. `day1-2.py` sends system and user messages for the Sweet Crumbs bakery, including menu prices, ordering rules, and response-style instructions.

Both scripts load environment variables with `python-dotenv` and use the `openai/gpt-oss-20b` model. Each run makes a live API request.

## Run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe .\day1\day1-1.py
.\.venv\Scripts\python.exe .\day1\day1-2.py
```

Set a Groq API key in the root `.env` file before running. The scripts currently use different key spellings: `day1-1.py` reads `Groq_API_KEY`, while `day1-2.py` reads `GROQ_API_KEY`. Environment variable names are case-sensitive; use a consistent spelling in the code and `.env`.
