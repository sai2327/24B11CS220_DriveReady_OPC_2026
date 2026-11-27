
import os
import csv
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError
from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain.agents import create_agent


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not API_KEY:
    raise ValueError(
        "GROQ_API_KEY not found. Check your .env file."
    )

llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0.2,
    api_key=API_KEY,
    max_retries=3
)


# =========================================================
# 2. LAPTOP SERVICE CENTRE BUSINESS DATA
# =========================================================

REPAIR_PRICES = {
    "diagnosis": 299,
    "windows reinstall": 799,
    "ssd labour": 499,
    "ram labour": 299
}

BUSINESS_HOURS = {
    "monday": "10 AM to 7 PM",
    "tuesday": "10 AM to 7 PM",
    "wednesday": "10 AM to 7 PM",
    "thursday": "10 AM to 7 PM",
    "friday": "10 AM to 7 PM",
    "saturday": "10 AM to 7 PM",
    "sunday": "Closed"
}


# =========================================================
# 3. PYDANTIC MODEL
# =========================================================

class ServiceRequest(BaseModel):
    """Validated record for a laptop service request."""

    customer_name: str = Field(
        min_length=1,
        description="Customer's full name"
    )

    laptop_brand: str = Field(
        min_length=1,
        description="Laptop brand such as HP, Dell or Lenovo"
    )

    issue: str = Field(
        min_length=3,
        description="Problem reported by the customer"
    )

    appointment_day: Optional[str] = Field(
        default=None,
        description="Requested appointment day"
    )

    phone: Optional[str] = Field(
        default=None,
        description="Customer's contact number"
    )


# =========================================================
# 4. GOOGLE SHEETS / LOCAL CSV STORAGE
# =========================================================

CSV_FILE = BASE_DIR / "service_requests.csv"

HEADERS = [
    "customer_name",
    "laptop_brand",
    "issue",
    "appointment_day",
    "phone"
]

worksheet = None


def initialize_storage():
    """
    Connect to Google Sheets when credentials are configured.
    Otherwise, initialize a local CSV file.
    """

    global worksheet

    credentials_file = os.getenv(
        "GOOGLE_SERVICE_ACCOUNT_FILE"
    )

    sheet_name = os.getenv(
        "GOOGLE_SHEET_NAME",
        "Laptop Service Requests"
    )

    if credentials_file:
        credentials_path = Path(credentials_file)

        if not credentials_path.is_absolute():
            credentials_path = BASE_DIR / credentials_path

        if credentials_path.exists():
            try:
                import gspread

                gc = gspread.service_account(
                    filename=str(credentials_path)
                )

                spreadsheet = gc.open(sheet_name)
                worksheet = spreadsheet.sheet1

                if not worksheet.get_all_values():
                    worksheet.append_row(HEADERS)

                print("Google Sheets connected successfully.")
                print("Sheet:", spreadsheet.url)
                return

            except Exception as e:
                print("Google Sheets connection failed:", e)
                print("Switching to local CSV storage.")

    if not CSV_FILE.exists():
        with open(
            CSV_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:
            writer = csv.writer(file)
            writer.writerow(HEADERS)

    print("Using local CSV storage:", CSV_FILE)


def save_service_request(request: ServiceRequest):
    """Save a validated service request to the configured storage."""

    row = [
        request.customer_name,
        request.laptop_brand,
        request.issue,
        request.appointment_day or "",
        request.phone or ""
    ]

    if worksheet is not None:
        worksheet.append_row(row)
        return "Google Sheet"

    with open(
        CSV_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(row)

    return "local CSV"


# =========================================================
# 5. NORMAL PYTHON BUSINESS FUNCTIONS
# =========================================================

def repair_price_lookup(service: str) -> str:
    """Look up the repair price without using an LLM."""

    service = service.lower().strip()

    price = REPAIR_PRICES.get(service)

    if price is None:
        available = ", ".join(REPAIR_PRICES.keys())

        return (
            f"'{service}' is not available. "
            f"Available services: {available}."
        )

    return f"The price for {service} is Rs {price}."


def availability_lookup(day: str) -> str:
    """Check the service centre's opening hours for a weekday."""

    day = day.lower().strip()

    hours = BUSINESS_HOURS.get(day)

    if hours is None:
        return "Please provide a valid day of the week."

    if hours == "Closed":
        return f"We are closed on {day.capitalize()}."

    return (
        f"We are open on {day.capitalize()}, "
        f"from {hours}."
    )


# =========================================================
# 6. CONVERT PYTHON FUNCTIONS INTO LANGCHAIN TOOLS
# =========================================================

@tool
def get_repair_price(service: str) -> str:
    """
    Get the exact repair price in rupees for a laptop service.

    Use this tool whenever a customer asks about repair costs.
    Available services include diagnosis, Windows reinstall,
    SSD labour and RAM labour.

    Args:
        service: The repair service whose price is required.
    """

    return repair_price_lookup(service)


@tool
def check_availability(day: str) -> str:
    """
    Check whether the laptop service centre is open on a weekday.

    Use this tool when a customer asks about opening hours
    or wants to visit on a particular day.

    Args:
        day: Day of the week, such as Monday or Sunday.
    """

    return availability_lookup(day)


# =========================================================
# 7. STRUCTURED OUTPUT TESTING
# =========================================================

structured_llm = llm.with_structured_output(ServiceRequest)

MESSY_MESSAGES = [
    "Hi, I'm Ravi. My HP laptop screen is flickering. "
    "Can I visit on Monday? My number is 9876543210.",

    "This is Sravani. I use a Dell laptop and the keyboard "
    "is not working. I want to come Tuesday. Call me at 9876501234.",

    "Hello, my name is Arjun. Lenovo laptop is not booting. "
    "Can I bring it on Friday? Phone 9123456780.",

    "I'm Priya, using an Asus laptop. It becomes very slow "
    "and hangs frequently. I can visit Saturday. Number 9988776655.",

    "My name is Kiran. I have an HP laptop with a broken screen. "
    "I want an appointment on Wednesday. Contact: 9000012345."
]


def run_structured_output_tests():
    """Extract structured service records from five customer messages."""

    print("\n========== STRUCTURED OUTPUT TESTS ==========")

    for i, message in enumerate(MESSY_MESSAGES, start=1):
        print(f"\nTest {i}")
        print("Customer message:", message)

        prompt = f"""
        Extract the laptop service request from this message.

        Return only the fields defined by the ServiceRequest schema.
        Do not invent missing information.
        Use None for information that is not provided.

        Customer message:
        {message}
        """

        try:
            result = structured_llm.invoke(prompt)

            print("\nExtracted record:")
            print(result.model_dump())

        except Exception as e:
            print("Extraction failed:", e)


# =========================================================
# 8. LOG SERVICE REQUEST TOOL
# =========================================================

@tool
def log_service_request(
    customer_name: str,
    laptop_brand: str,
    issue: str,
    appointment_day: str,
    phone: str = ""
) -> str:
    """
    Save a customer's complete laptop service request.

    Use this tool only after the customer has provided their
    name, laptop brand, issue and requested appointment day.
    Ask the customer for any missing required information first.

    Args:
        customer_name: Customer's name.
        laptop_brand: Brand of the laptop.
        issue: Problem reported by the customer.
        appointment_day: Requested day for the appointment.
        phone: Customer's contact number, if provided.
    """

    try:
        request = ServiceRequest(
            customer_name=customer_name,
            laptop_brand=laptop_brand,
            issue=issue,
            appointment_day=appointment_day,
            phone=phone or None
        )

        if not request.appointment_day:
            return (
                "Appointment day is missing. "
                "Ask the customer before saving."
            )

        if request.appointment_day.lower().strip() not in BUSINESS_HOURS:
            return "Please provide a valid appointment day."

        if BUSINESS_HOURS[
            request.appointment_day.lower().strip()
        ] == "Closed":
            return (
                "We are closed on that day. "
                "Ask the customer to choose another day."
            )

        storage = save_service_request(request)

        return (
            f"Service request saved successfully to {storage}. "
            f"Customer: {request.customer_name}. "
            f"Laptop: {request.laptop_brand}. "
            f"Issue: {request.issue}. "
            f"Appointment: {request.appointment_day}."
        )

    except ValidationError as e:
        return (
            "Could not save the request because validation failed. "
            f"Please correct the details: {e}"
        )

    except Exception as e:
        return f"Could not save the request: {e}"


# =========================================================
# 9. AGENT SYSTEM PROMPT
# =========================================================

SYSTEM = """
ROLE:
You are a friendly customer-support assistant for a Laptop Service Centre.

BUSINESS FACTS:
- Diagnosis: Rs 299
- Windows reinstall: Rs 799
- SSD labour: Rs 499
- RAM labour: Rs 299
- Opening hours: Monday to Saturday, 10 AM to 7 PM
- Sunday: Closed
- Typical repair time: 2 to 3 business days
- Labour warranty: 30 days

RULES:
1. Always use get_repair_price for repair prices.
2. Always use check_availability for opening hours.
3. Never invent prices or opening hours.
4. Do not claim that a live appointment slot is confirmed.
5. Before saving a request, collect the customer's name,
   laptop brand, issue and appointment day.
6. Ask for missing required information.
7. Do not invent a phone number or customer details.
8. Never save an incomplete service request.
9. Use log_service_request only when the required details
   are available.
10. If the customer requests Sunday, explain that the centre
    is closed and ask for another day.
11. After saving, confirm the details to the customer.

RESPONSE STYLE:
- Be friendly and professional.
- Keep answers concise.
- Reply in the language used by the customer when possible.
"""


# =========================================================
# 10. CREATE AGENT
# =========================================================

TOOLS = [
    get_repair_price,
    check_availability,
    log_service_request
]

agent = create_agent(
    model=llm,
    tools=TOOLS,
    system_prompt=SYSTEM
)

history = []


def chat_with_agent():
    """Run a conversation with the service centre agent."""

    global history

    print("\nType 'exit' to return to the main menu.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:
            result = agent.invoke({
                "messages": history + [
                    {
                        "role": "user",
                        "content": question
                    }
                ]
            })

            history = result["messages"]

            print("\nAssistant:", history[-1].content)

        except Exception as e:
            print("\nAgent error:", e)
            print("Please wait a little and try again.")


# =========================================================
# 11. DISPLAY AGENT TRACE
# =========================================================

def show_agent_trace():
    """Display the messages and tool calls from the latest agent run."""

    if not history:
        print("\nNo agent conversation available.")
        return

    print("\n========== AGENT TRACE ==========")

    for message in history:
        message.pretty_print()


# =========================================================
# 12. TEST NORMAL BUSINESS FUNCTIONS
# =========================================================

def test_business_functions():
    """Test the original Python functions without an LLM."""

    print("\n========== REPAIR PRICE TESTS ==========")

    services = [
        "diagnosis",
        "windows reinstall",
        "ssd labour",
        "ram labour",
        "screen replacement"
    ]

    for service in services:
        print(service, "->", repair_price_lookup(service))

    print("\n========== AVAILABILITY TESTS ==========")

    days = [
        "Monday",
        "Friday",
        "Sunday",
        "InvalidDay"
    ]

    for day in days:
        print(day, "->", availability_lookup(day))


# =========================================================
# 13. BAD TOOL NAME EXPERIMENT
# =========================================================

@tool("tool1")
def vague_price_tool(service: str) -> str:
    """Does stuff."""

    return repair_price_lookup(service)


def tool_name_experiment():
    """
    Compare a clearly named tool with a poorly named tool.
    Inspect the trace to see which tool the model chooses.
    """

    print("\n========== TOOL NAME EXPERIMENT ==========")

    question = "What is the price of Windows reinstall?"

    print("\nQuestion:", question)

    print("\n1. Agent with a clear tool name")

    good_agent = create_agent(
        model=llm,
        tools=[get_repair_price],
        system_prompt=(
            "Answer customer repair-price questions. "
            "Use the available tool for exact prices."
        )
    )

    try:
        good_result = good_agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        for message in good_result["messages"]:
            message.pretty_print()

    except Exception as e:
        print("Clear tool experiment failed:", e)

    print("\n2. Agent with a vague tool name")

    bad_agent = create_agent(
        model=llm,
        tools=[vague_price_tool],
        system_prompt=(
            "Answer customer repair-price questions. "
            "Use the available tool for exact prices."
        )
    )

    try:
        bad_result = bad_agent.invoke({
            "messages": [
                {"role": "user", "content": question}
            ]
        })

        for message in bad_result["messages"]:
            message.pretty_print()

    except Exception as e:
        print("Vague tool experiment failed:", e)


# =========================================================
# 14. MAIN MENU
# =========================================================

def main():
    initialize_storage()

    while True:
        print("\n=======================================")
        print("        DAY 4 ASSIGNMENTS")
        print("=======================================")
        print("1. Chat with service assistant")
        print("2. Run structured output tests")
        print("3. Show agent trace")
        print("4. Test business functions")
        print("5. Tool naming experiment")
        print("6. Exit")
        print("=======================================")

        choice = input("Enter choice: ").strip()

        try:
            if choice == "1":
                chat_with_agent()

            elif choice == "2":
                run_structured_output_tests()

            elif choice == "3":
                show_agent_trace()

            elif choice == "4":
                test_business_functions()

            elif choice == "5":
                tool_name_experiment()

            elif choice == "6":
                print("Exiting Day 4 application.")
                break

            else:
                print("Invalid choice. Select 1 to 6.")

        except Exception as e:
            print("\nApplication error:", e)


if __name__ == "__main__":
    main()


