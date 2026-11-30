"""
Day 6 - Workflows, Planning and LangGraph
Sweet Crumbs Home Bakery router

This is a standalone VS Code version of the Day 6 build.
It includes the Day 5 FAQ knowledge base (ChromaDB) and tools so
you do not need to paste notebook cells from Day 5 first.

IMPORTANT:
1. Add your GROQ_API_KEY to a .env file in this folder.
2. Fill PRODUCT_PRICES with the real prices from your Day 4 work.
3. Orders are saved to orders.csv when all required details are supplied.
4. Like the Day 6 lesson, this graph has no conversation memory yet.
"""

import os
import csv
from pathlib import Path
from typing import Literal, TypedDict

import chromadb
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langchain.agents import create_agent

from langgraph.graph import StateGraph, START, END


# ============================================================
# 1. ENVIRONMENT AND GROQ MODEL
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Create a .env file beside day6.py "
        "and add: GROQ_API_KEY=your_groq_api_key"
    )

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=0,
    api_key=GROQ_API_KEY
)


# ============================================================
# 2. SWEET CRUMBS DATA AND DAY 5 RAG KNOWLEDGE BASE
# ============================================================

FAQS = {
    "delivery": (
        "We deliver within 5 km of the bakery. Delivery is Rs 50, "
        "free for orders above Rs 1,000."
    ),
    "payment": (
        "We accept UPI and cash. Orders above Rs 1,000 need a "
        "50% advance by UPI."
    ),
    "cancellation": (
        "Cancellation is free up to 12 hours before pickup. "
        "After that, the advance is not refunded."
    ),
    "photo_cake": (
        "Photo cakes and custom designs need 48 hours' notice."
    ),
    "notice": "Regular orders need 24 hours' notice.",
    "eggless": "All our cakes have eggless versions at the same price.",
    "allergens": (
        "Plum cake contains nuts and dried fruit. "
        "Cupcakes and chocolate cake are nut-free."
    ),
    "storage": "Keep cakes in the fridge and eat them within 3 days.",
    "message": "A message on the cake is free, up to 20 letters.",
    "candles": "Candles are free with every cake.",
    "discounts": "Bulk-order discounts need the owner's approval.",
    "pickup": (
        "Pickup is during opening hours: Monday to Saturday 9 am to 8 pm, "
        "Sunday 10 am to 6 pm."
    ),
}

# Day 5 uses an in-memory ChromaDB collection.
chroma_client = chromadb.Client()
faq_collection = chroma_client.get_or_create_collection(
    name="sweet_crumbs_faq"
)
faq_collection.upsert(
    ids=list(FAQS.keys()),
    documents=list(FAQS.values())
)

print(f"Loaded {faq_collection.count()} FAQ facts into ChromaDB.")


# ============================================================
# 3. BAKERY TOOLS
# ============================================================

# Replace None with the actual per-item prices from your Day 4 project.
# Example format: "plum cake": 500
# Do not leave example prices in a real ordering system.
PRODUCT_PRICES = {
    "plum cake": None,
    "chocolate cake": None,
    "cupcake": None,
}


@tool
def get_price(item: str) -> str:
    """Get the confirmed per-item price for a bakery product."""
    item_name = item.strip().lower()

    for product, price in PRODUCT_PRICES.items():
        if product in item_name or item_name in product:
            if price is None:
                return (
                    f"The price for {product} has not been configured yet. "
                    "Do not guess; tell the customer the owner must confirm it."
                )
            return f"The price of one {product} is Rs {price}."

    return (
        f"I do not have a confirmed price for {item}. "
        "Please check with the owner."
    )


@tool
def is_open(day: str) -> str:
    """Check Sweet Crumbs bakery opening hours for a day."""
    day_name = day.strip().lower()

    if day_name == "sunday":
        return "On Sunday, we are open from 10 am to 6 pm."

    if day_name in {
        "monday", "tuesday", "wednesday", "thursday",
        "friday", "saturday"
    }:
        return "Monday to Saturday, we are open from 9 am to 8 pm."

    return "Please provide a weekday name so I can check the opening hours."


@tool
def search_faq(question: str) -> str:
    """Search Sweet Crumbs policies: delivery, payment, cancellation,
    photo cakes, notice period, eggless cakes, allergens, storage,
    candles, cake messages, discounts and pickup."""
    results = faq_collection.query(
        query_texts=[question],
        n_results=min(3, faq_collection.count())
    )

    documents = results.get("documents", [[]])[0]

    if not documents:
        return "No matching policy was found. Ask the owner to confirm."

    return "\n".join(f"- {doc}" for doc in documents)


@tool
def log_order(
    name: str,
    item: str,
    quantity: int,
    pickup_date: str
) -> str:
    """Save an order only after the customer has provided name, item,
    quantity and pickup date."""
    if not name.strip() or not item.strip() or quantity <= 0 or not pickup_date.strip():
        return "Order not saved. All order details must be valid."

    order_file = BASE_DIR / "orders.csv"
    file_exists = order_file.exists()

    with order_file.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["name", "item", "quantity", "pickup_date"])

        writer.writerow([name, item, quantity, pickup_date])

    return (
        f"Order saved: {name}, {quantity} x {item}, "
        f"pickup date: {pickup_date}."
    )


# ============================================================
# 4. LANGGRAPH STATE AND INTENT CLASSIFIER
# ============================================================

class BakeryState(TypedDict, total=False):
    message: str
    intent: str
    reply: str


class Intent(BaseModel):
    intent: Literal["order", "faq", "other"] = Field(
        description=(
            "order = customer wants to buy, book or place an order for cakes; "
            "faq = asks about prices, timings, delivery, payment, policies, "
            "ingredients or bakery information; "
            "other = greetings or unrelated requests. "
            "If the customer is only asking whether something is possible, "
            "classify it as faq unless they clearly ask to place an order."
        )
    )


classifier = ChatPromptTemplate.from_messages([
    (
        "system",
        "Classify the customer message as order, faq, or other. "
        "Use order only when the customer wants to place an order; use faq "
        "for questions about the bakery; use other for greetings or unrelated "
        "messages. Return only a JSON object with one field, intent, whose "
        "value is exactly one of: order, faq, other."
    ),
    ("human", "{message}")
]) | llm.with_structured_output(Intent, method="json_mode")


# ============================================================
# 5. TWO FOCUSED AGENTS
# ============================================================

FAQ_PROMPT = """
You answer questions for Sweet Crumbs Home Bakery.

Rules:
- Use get_price for product prices. Never invent or estimate a price.
- Use is_open for opening hours.
- Use search_faq for policies and answer only from the retrieved facts.
- If the retrieved facts do not answer the question, say:
  "I'll check with the owner."
- Do not save orders.
- Keep replies friendly and under 50 words.
- Reply in English or Telugu according to the customer's language.
"""

ORDER_PROMPT = """
You take cake orders for Sweet Crumbs Home Bakery.

Rules:
- Collect the customer's name, item, quantity and pickup date.
- If any detail is missing, ask for it. Do not call log_order yet.
- Use get_price to check a confirmed product price. Never invent prices.
- Only call log_order after all four required details are available.
- After saving, read the order details back to the customer.
- Keep replies friendly and under 60 words.
- Reply in English or Telugu according to the customer's language.
"""

faq_agent = create_agent(
    model=llm,
    tools=[search_faq, get_price, is_open],
    system_prompt=FAQ_PROMPT
)

order_agent = create_agent(
    model=llm,
    tools=[get_price, log_order],
    system_prompt=ORDER_PROMPT
)


def ask_agent(agent, message: str) -> str:
    """Send one message to a focused agent and return its final reply."""
    result = agent.invoke({
        "messages": [{"role": "user", "content": message}]
    })

    final_message = result["messages"][-1].content

    if isinstance(final_message, str):
        return final_message

    return str(final_message)


# ============================================================
# 6. LANGGRAPH NODES
# ============================================================

def classify(state: BakeryState) -> dict:
    """Classify the incoming customer message."""
    result = classifier.invoke({"message": state["message"]})
    return {"intent": result.intent}


def answer_faq(state: BakeryState) -> dict:
    """FAQ node: let the FAQ agent answer using its limited tools."""
    reply = ask_agent(faq_agent, state["message"])
    return {"reply": reply}


def take_order(state: BakeryState) -> dict:
    """Order node: let the order agent collect and save order details."""
    reply = ask_agent(order_agent, state["message"])
    return {"reply": reply}


def other(state: BakeryState) -> dict:
    """Fallback node for greetings and unrelated messages."""
    return {
        "reply": (
            "Hello from Sweet Crumbs! I can help with cakes, prices, "
            "orders and our bakery policies. What would you like to know?"
        )
    }


def route(state: BakeryState) -> str:
    """Choose the next node using the intent stored in graph state."""
    return state["intent"]


# ============================================================
# 7. BUILD THE GRAPH: NODES, EDGES AND CONDITIONAL EDGE
# ============================================================

builder = StateGraph(BakeryState)

builder.add_node("classify", classify)
builder.add_node("faq", answer_faq)
builder.add_node("order", take_order)
builder.add_node("other", other)

builder.add_edge(START, "classify")

builder.add_conditional_edges(
    "classify",
    route,
    {
        "order": "order",
        "faq": "faq",
        "other": "other"
    }
)

builder.add_edge("faq", END)
builder.add_edge("order", END)
builder.add_edge("other", END)

graph = builder.compile()


# ============================================================
# 8. DISPLAY THE GRAPH AS MERMAID
# ============================================================

def save_graph_diagram():
    """Save the Mermaid graph description so it can be viewed separately."""
    diagram = graph.get_graph().draw_mermaid()
    diagram_file = BASE_DIR / "day6_graph.mmd"
    diagram_file.write_text(diagram, encoding="utf-8")

    print("\nLangGraph workflow diagram (Mermaid):")
    print(diagram)
    print(f"\nDiagram source saved to: {diagram_file}")


# ============================================================
# 9. RUN AND STREAM THE GRAPH
# ============================================================

def run_message(message: str):
    """Invoke the graph and print every node update."""
    print("\n" + "=" * 65)
    print("Customer:", message)
    print("-" * 65)

    final_state = None

    for step in graph.stream(
        {"message": message},
        stream_mode="updates"
    ):
        print("Node update:", step)

        for node_update in step.values():
            if isinstance(node_update, dict):
                final_state = {
                    **(final_state or {}),
                    **node_update
                }

    if final_state and "reply" in final_state:
        print("\nBakery:", final_state["reply"])

    return final_state


# ============================================================
# 10. TEST EVERY ROUTING PATH
# ============================================================

def run_tests():
    """Test FAQ, order and other paths as required by Day 6."""
    tests = [
        "Do you deliver to my area?",
        "I am Ravi. I want to book 2 plum cakes for 24 December.",
        "Good morning!",
        "Is the plum cake nut-free?"
    ]

    print("\nRunning Day 6 routing tests...")

    for message in tests:
        run_message(message)


# ============================================================
# 11. INTERACTIVE CHAT MENU
# ============================================================

def interactive_chat():
    print("\nSweet Crumbs Home Bakery")
    print("Type 'exit' to return to the menu.")

    while True:
        message = input("\nYou: ").strip()

        if message.lower() in {"exit", "quit"}:
            break

        if message:
            run_message(message)


def main():
    while True:
        print("\n" + "=" * 55)
        print("DAY 6 - WORKFLOWS, PLANNING AND LANGGRAPH")
        print("=" * 55)
        print("1. Display/save the graph diagram")
        print("2. Run the Day 6 test messages")
        print("3. Start interactive bakery chat")
        print("4. Exit")

        choice = input("\nEnter choice: ").strip()

        if choice == "1":
            save_graph_diagram()
        elif choice == "2":
            run_tests()
        elif choice == "3":
            interactive_chat()
        elif choice == "4":
            print("Day 6 program closed.")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3 or 4.")


if __name__ == "__main__":
    main()
