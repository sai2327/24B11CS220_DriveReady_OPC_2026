
import os
import csv

from pathlib import Path
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain.agents import create_agent


# ==========================================
# 1. GROQ CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("groq_API_KEY")

if not API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")


def get_llm(temperature=0.3):

    return ChatGroq(
        model="openai/gpt-oss-20b",
        temperature=temperature,
        max_retries=3
    )


# ==========================================
# 2. BUSINESS SYSTEM PROMPT
# ==========================================

SYSTEM_V1 = """
ROLE:
You are a friendly customer support assistant
for a Laptop Service Centre.

BUSINESS FACTS:
- Laptop diagnosis charge: Rs 299.
- Windows reinstallation: Rs 799.
- SSD upgrade labour charge: Rs 499.
- RAM installation labour charge: Rs 299.
- Working days: Monday to Saturday.
- Working hours: 10 AM to 7 PM.
- Sunday: Closed.
- Typical repair time: 2-3 business days after diagnosis.
- Service warranty: 30 days on repair labour.

RULES:
1. Give information only from business facts.
2. Never invent prices or services.
3. Do not promise same-day repairs.
4. Hardware parts are not included in labour charges.
5. If information is unavailable, say:
   "I don't have that information yet."

FORMAT:
- Friendly and professional.
- Concise answers.
- Simple English.
"""

SYSTEM_V2 = """
ROLE:
You are a friendly customer support assistant
for a Laptop Service Centre.

BUSINESS FACTS:
- Laptop diagnosis charge: Rs 299.
- Windows reinstallation: Rs 799.
- SSD upgrade labour charge: Rs 499.
- RAM installation labour charge: Rs 299.
- Working days: Monday to Saturday.
- Working hours: 10 AM to 7 PM.
- Sunday: Closed.
- Typical repair time: 2-3 business days after diagnosis.
- Service warranty: 30 days on repair labour.

RULES:
1. Give information only from business facts.
2. Never invent prices or services.
3. Do not promise same-day repairs.
4. Hardware parts are not included in labour charges.
5. For pickup or delivery questions, say:
   "I'll check with the owner."
6. Never guarantee repair time before diagnosis.
7. Explain clearly when information is unavailable.

FORMAT:
- Friendly and professional.
- Concise answers.
- Simple English.
"""


# ==========================================
# 3. CREATE LANGCHAIN CHAIN
# ==========================================

def build_chain(system_prompt=SYSTEM_V2, temperature=0.3):

    llm = get_llm(temperature)

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser()

    return chain


# ==========================================
# 4. CHAT WITH MEMORY
# ==========================================

def chat():

    print("\nLaptop Service Centre Assistant")
    print("Type 'exit' to stop.\n")

    chain = build_chain()

    history = []

    while True:

        question = input("Customer: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            answer = chain.invoke({
                "history": history,
                "question": question
            })

            print("\nAssistant:", answer, "\n")

            history.extend([
                ("human", question),
                ("ai", answer)
            ])

        except Exception as e:

            print("Error:", e)


# ==========================================
# 5. CSV AUTOMATED TESTING
# ==========================================

def run_tests(system_prompt=SYSTEM_V2, temperature=0.3):

    chain = build_chain(system_prompt, temperature)

    test_file = BASE_DIR / "tests.csv"

    with open(test_file, "r", encoding="utf-8", newline="") as file:

        rows = list(csv.DictReader(file))

    if not rows:
        print("No test cases found.")
        return 0, 0

    passed = 0

    print("\nRunning tests...\n")

    for index, row in enumerate(rows, start=1):

        question = row["question"]
        expected = row["must_include"]

        try:

            answer = chain.invoke({
                "history": [],
                "question": question
            })

            success = expected.lower() in answer.lower()

            if success:
                passed += 1

            print(f"\nTest {index}: {'PASS' if success else 'FAIL'}")
            print("Question:", question)
            print("Expected:", expected)
            print("Answer:", answer)

        except Exception as e:

            print(f"\nTest {index}: ERROR")
            print("Reason:", e)

    total = len(rows)

    print("\n========== TEST RESULTS ==========")
    print(f"Passed: {passed}/{total}")
    print(f"Failed: {total - passed}/{total}")
    print(f"Pass Rate: {passed / total * 100:.2f}%")

    return passed, total


# ==========================================
# 6. COMPARE PROMPT VERSIONS
# ==========================================

def compare_prompts():

    print("\nTesting SYSTEM_V1")

    v1_passed, total = run_tests(SYSTEM_V1)

    print("\nTesting SYSTEM_V2")

    v2_passed, _ = run_tests(SYSTEM_V2)

    print("\n========== COMPARISON ==========")

    print(f"V1: {v1_passed}/{total}")
    print(f"V2: {v2_passed}/{total}")

    if v2_passed > v1_passed:
        print("V2 performed better.")

    elif v2_passed < v1_passed:
        print("V1 performed better.")

    else:
        print("Both performed equally.")


# ==========================================
# 7. TEMPERATURE EXPERIMENT
# ==========================================

def temperature_experiment():

    chain = build_chain(
        system_prompt=SYSTEM_V2,
        temperature=1.0
    )

    question = "Can you repair my laptop today?"

    print("\nFirst response:")

    answer1 = chain.invoke({
        "history": [],
        "question": question
    })

    print(answer1)

    print("\nSecond response:")

    answer2 = chain.invoke({
        "history": [],
        "question": question
    })

    print(answer2)

    print("\nAre responses identical?", answer1 == answer2)


# ==========================================
# 8. BASIC AGENT PREVIEW
# ==========================================

def agent_preview():

    llm = get_llm()

    agent = create_agent(
        model=llm,
        tools=[],
        system_prompt=SYSTEM_V2
    )

    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": "What is your diagnosis charge?"
            }
        ]
    })

    print("\nAgent response:")
    print(result["messages"][-1].content)


# ==========================================
# 9. BUSINESS FUNCTIONS FOR DAY 4
# ==========================================

def get_repair_price(service: str) -> str:
    """
    Return the price of a laptop repair service.
    """

    prices = {
        "diagnosis": 299,
        "windows reinstallation": 799,
        "ssd upgrade": 499,
        "ram installation": 299
    }

    service = service.strip().lower()

    if service not in prices:
        return "Price not available. Check with the owner."

    return f"Price: Rs {prices[service]}"


def check_availability(day: str) -> str:
    """
    Check whether the service centre is open on a given day.
    """

    working_days = [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday"
    ]

    day = day.strip().lower()

    if day in working_days:
        return "Open from 10 AM to 7 PM."

    if day == "sunday":
        return "Closed on Sunday."

    return "Invalid day."


# ==========================================
# 10. MAIN MENU
# ==========================================

def main():

    while True:

        print("\n========== DAY 3 ASSIGNMENTS ==========")
        print("1. Chat with assistant")
        print("2. Run CSV tests")
        print("3. Compare prompt versions")
        print("4. Temperature experiment")
        print("5. Agent preview")
        print("6. Test business functions")
        print("7. Exit")
        print("=======================================")

        choice = input("Enter choice: ").strip()

        try:

            if choice == "1":
                chat()

            elif choice == "2":
                run_tests()

            elif choice == "3":
                compare_prompts()

            elif choice == "4":
                temperature_experiment()

            elif choice == "5":
                agent_preview()

            elif choice == "6":

                print(get_repair_price("ssd upgrade"))
                print(check_availability("Monday"))

            elif choice == "7":
                print("Day 3 completed.")
                break

            else:
                print("Invalid choice.")

        except Exception as e:

            print("\nApplication error:", e)


