# Day 2: Prompts, memory, and Python helpers

## Tasks

1. Build a bakery-support prompt containing business facts and response rules.
2. Preserve recent messages so the assistant can refer to the current conversation.
3. Add a Python price lookup, a logging decorator, and friendly handling for rate-limit and connection errors.
4. Run the interactive chat until entering `bye`, `exit`, or `quit`.

## Implementation

`day2.py` defines the bakery menu and system prompt, keeps a bounded conversation history, and calls the Groq chat completions API for each user message. The `get_price` function calculates a menu total, and `log_call` prints function calls and results.

The script runs the price example and starts the interactive chat immediately when executed. Chat messages make live API requests.

## Run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe .\day2\day2.py
```

Set a Groq API key in the root `.env` file. The active API-key lookup in the script uses `groq_API_KEY` (lowercase `g`), while an earlier client setup uses `GROQ_API_KEY`. These names are case-sensitive, so the script may report a missing key if the `.env` uses only the uppercase spelling.
