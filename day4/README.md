# Day 4: Tools, structured output, and service-request storage

## Tasks

1. Expose repair-price and opening-hours functions as LangChain tools.
2. Extract customer details into a validated Pydantic service-request model.
3. Save complete service requests to Google Sheets when configured, or to a local CSV file otherwise.
4. Run the support-agent chat, structured-output examples, tool trace, business-function checks, and tool-naming experiment.

## Implementation

`day4.py` configures a Groq chat model, defines repair prices and business hours, and creates the `ServiceRequest` schema. The agent can call tools for exact prices, availability, and validated request logging. The main menu also includes structured-output examples and a comparison of clearly and vaguely named tools.

Storage uses Google Sheets when a service-account file, sheet name, and `gspread` are available. Otherwise, requests are stored in `service_requests.csv` beside the script.

## Run

From the project root in PowerShell:

```powershell
.\.venv\Scripts\python.exe .\day4\day4.py
```

The script looks for `.env` in the `day4` folder. Configure `GROQ_API_KEY` there before starting. Set `GROQ_MODEL` only if you want to override the default model. Google Sheets is optional; configure `GOOGLE_SERVICE_ACCOUNT_FILE` and `GOOGLE_SHEET_NAME` and install `gspread` to use it. Without those requirements, the application uses local CSV storage. Chat, structured-output, and tool-naming options make live API requests.
