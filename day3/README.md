# Day 3: LangChain chains, conversation history, and agents

## Tasks

1. Create a laptop-service assistant with two versions of its system prompt.
2. Keep recent conversation messages and use them as input to a LangChain prompt/model/parser chain.
3. Run CSV-based prompt tests and compare the results for the two prompt versions.
4. Compare responses at a higher temperature, preview an agent, and test repair-price and availability functions.

## Implementation

`day3.py` creates a `ChatGroq` model and composes `ChatPromptTemplate`, `MessagesPlaceholder`, the model, and `StrOutputParser` into a chain. It also defines CSV testing, prompt comparison, a temperature experiment, an agent preview, and standalone business functions.

The CSV test runner looks for `tests.csv` in the `day3` folder and expects `question` and `must_include` columns. The workspace's `tests.csv` is currently in the project root, so place a copy in `day3` or update the path before using the CSV test menu option.

## Run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe .\day3\day3.py
```

The script currently defines `main()` but does not call it, so running the command above exits without displaying the menu. Add a `__main__` entry point before expecting the menu to run. The script also loads `.env` from the `day3` folder and reads `groq_API_KEY`; ensure that file and key spelling match, or update the configuration to use the root `.env` and the standard `GROQ_API_KEY` spelling. LLM menu actions make live API requests.
