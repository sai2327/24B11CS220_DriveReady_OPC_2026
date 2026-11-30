
import os
import chromadb

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver


# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)


# ==========================================
# 2. SWEET CRUMBS KNOWLEDGE BASE
# ==========================================

FAQS = {
    "delivery": "We deliver within 5 km of the bakery. Delivery is Rs 50, free for orders above Rs 1,000.",

    "payment": "We accept UPI and cash. Orders above Rs 1,000 need a 50% advance by UPI.",

    "cancellation": "Cancellation is free up to 12 hours before pickup. After that, the advance is not refunded.",

    "photo_cake": "Photo cakes and custom designs need 48 hours' notice.",

    "notice": "Regular orders need 24 hours' notice.",

    "eggless": "All our cakes have eggless versions at the same price.",

    "allergens": "Plum cake contains nuts and dried fruit. Cupcakes and chocolate cake are nut-free.",

    "storage": "Keep cakes in the fridge and eat them within 3 days.",

    "message": "A message on the cake is free, up to 20 letters.",

    "candles": "Candles are free with every cake.",

    "discounts": "Bulk-order discounts need the owner's approval.",

    "pickup": "Pickup is during opening hours: Monday to Saturday 9 am to 8 pm, Sunday 10 am to 6 pm."
}

FAQ_SEARCH_TERMS = {
    "delivery": "home delivery deliver cakes send cakes to my house address",
}


# ==========================================
# 3. CHROMADB VECTOR DATABASE
# ==========================================

client = chromadb.Client()

faq = client.get_or_create_collection(
    name="sweet_crumbs_faq"
)

faq.upsert(
    ids=list(FAQS.keys()),
    documents=[
        f"{key.replace('_', ' ')} {FAQ_SEARCH_TERMS.get(key, '')}: {answer}"
        for key, answer in FAQS.items()
    ],
    metadatas=[{"answer": answer} for answer in FAQS.values()]
)

print(f"{faq.count()} facts stored in ChromaDB")


# ==========================================
# 4. TEST VECTOR SEARCH
# ==========================================

def test_search():

    question = "Can you send the cake to my house?"

    results = faq.query(
        query_texts=[question],
        n_results=2
    )

    print("\nSearch Results:")

    for metadata in results["metadatas"][0]:
        print("-", metadata["answer"])


# ==========================================
# 5. RAG SEARCH TOOL
# ==========================================

@tool
def search_faq(question: str) -> str:
    """
    Search Sweet Crumbs policies and FAQs.

    Covers delivery, payment, cancellation,
    photo cakes, allergens, storage, candles
    and messages on cakes.

    Use for policy questions, not prices
    or opening hours.
    """

    results = faq.query(
        query_texts=[question],
        n_results=3
    )

    answers = [
        metadata["answer"]
        for metadata in results["metadatas"][0]
        if metadata is not None
    ]

    if not answers:
        return "No relevant information found."

    return "\n".join(answers)


# ==========================================
# 6. DAY 4 TOOLS
# ==========================================

# Replace these three implementations with
# your actual Day 4 tool implementations.

@tool
def get_price(item: str) -> str:
    """Get the price of a bakery item."""
    return "Please check the bakery menu for the current price."


@tool
def is_open(day: str) -> str:
    """Check bakery opening hours."""
    return (
        "Monday to Saturday: 9 am to 8 pm. "
        "Sunday: 10 am to 6 pm."
    )


@tool
def log_order(
    name: str,
    item: str,
    quantity: int,
    pickup_date: str
) -> str:
    """Record a customer's bakery order."""
    return (
        f"Order details received: {name}, "
        f"{quantity} {item}, pickup on {pickup_date}. "
        "Connect your Day 4 order-saving implementation here."
    )


# ==========================================
# 7. SYSTEM PROMPT
# ==========================================

SYSTEM = """
ROLE:
You are the friendly assistant for Sweet Crumbs Home Bakery.

RULES:

1. Use get_price for prices.
2. Use is_open for opening timings.
3. Never guess prices or timings.
4. For policy questions, use search_faq.
5. Answer policy questions ONLY using retrieved information.
6. If the answer is unavailable, say:
   "I'll check with the owner."
7. Before log_order, collect:
   - Customer name
   - Item
   - Quantity
   - Pickup date

FORMAT:
Keep responses under 60 words.
Use friendly English or Telugu matching the customer.
"""


# ==========================================
# 8. AGENT WITH CONVERSATION MEMORY
# ==========================================

memory = InMemorySaver()

agent = create_agent(
    model=llm,
    tools=[
        get_price,
        is_open,
        log_order,
        search_faq
    ],
    system_prompt=SYSTEM,
    checkpointer=memory
)


# ==========================================
# 9. CHAT FUNCTION
# ==========================================

def chat(thread_id: str, message: str) -> str:

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:

        result = agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": message
                    }
                ]
            },
            config
        )

        return result["messages"][-1].content

    except Exception as e:

        print("Agent Error:", e)

        return "Sorry, I'm a little busy. Please try again."


# ==========================================
# 10. TEST CASES
# ==========================================

def run_demo():

    print("\n========== DAY 5 DEMO ==========\n")

    print("Ravi:")
    print(chat(
        "ravi",
        "Hi, I'm Ravi. Do you deliver? My order is about Rs 1,300."
    ))

    print("\nRavi:")
    print(chat(
        "ravi",
        "Does the plum cake have nuts?"
    ))

    print("\nSravani:")
    print(chat(
        "sravani",
        "Can I cancel tomorrow morning if I pick up tomorrow evening?"
    ))

    print("\nRavi:")
    print(chat(
        "ravi",
        "What's my name, and will I pay for delivery?"
    ))


# ==========================================
# 11. INTERACTIVE CHAT
# ==========================================

def main():

    print("\n================================")
    print("     SWEET CRUMBS AI AGENT")
    print("================================")

    print("1. Test RAG search")
    print("2. Run Day 5 demo")
    print("3. Start interactive chat")
    print("4. Exit")

    while True:

        choice = input("\nEnter choice: ")

        if choice == "1":

            test_search()

        elif choice == "2":

            run_demo()

        elif choice == "3":

            thread_id = input("Customer ID: ")

            while True:

                message = input("\nYou: ")

                if message.lower() == "exit":
                    break

                response = chat(thread_id, message)

                print("\nAgent:", response)

        elif choice == "4":

            print("Goodbye!")
            break

        else:

            print("Invalid choice. Try again.")


if __name__ == "__main__":
    main()
