# Day 5 – Memory, RAG, and a Knowledge-Aware Agent

## 1. Task Overview

The objective of Day 5 is to extend the Day 4 Sweet Crumbs assistant so that it can:

1. **Remember a conversation** while the same customer thread is active.
2. **Retrieve business information** from a knowledge base instead of relying only on the language model's general knowledge.
3. **Answer policy-related questions** using the retrieved information.
4. **Continue using the Day 4 business tools** for prices, opening hours, and order logging.

The implementation combines two ideas:

- **Conversation memory:** keeps messages associated with a conversation/thread.
- **Retrieval-Augmented Generation (RAG):** searches a knowledge base for relevant information and supplies it to the language model as context.

The example business used in the task is **Sweet Crumbs**, a bakery.

---

## 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main implementation language |
| Groq API | Provides the chat language model |
| LangChain | Defines tools and connects the model to the agent |
| LangGraph | Provides the agent runtime and conversation checkpointing |
| ChromaDB | Stores FAQ documents and retrieves relevant information |
| python-dotenv | Loads the Groq API key from the `.env` file |

---

## 3. Implementation

### 3.1 Environment configuration

The application reads the Groq API key from a `.env` file. The key should not be written directly inside the Python source code.

Create a file named `.env` in the same directory as `day5.py`:

```env
GROQ_API_KEY=your_groq_api_key_here
```

The Python application loads this file using `python-dotenv` and creates a `ChatGroq` model.

### 3.2 FAQ knowledge base using ChromaDB

A collection of bakery policies is defined as FAQ documents. The information covers topics such as:

- Delivery distance and delivery charges
- Payment methods and advance payment
- Order cancellation
- Photo cakes and custom designs
- Allergens and nuts
- Cake storage
- Candles and cake messages

Each FAQ has a unique ID and a text document. The application stores these documents in a ChromaDB collection named `sweet_crumbs_faq`.

The collection is populated using `upsert`, so the same IDs can be inserted or updated without creating duplicate records.

### 3.3 Semantic retrieval

A function named `search_faq` is implemented as a LangChain tool.

When the customer asks a policy-related question:

1. The question is passed to `search_faq`.
2. ChromaDB searches the FAQ collection for semantically similar documents.
3. The top three matching documents are returned.
4. The agent uses the retrieved documents to prepare its response.

This is more useful than checking only for exact keywords. For example, a question such as *"Can you send the cake to my house?"* can retrieve the delivery policy even if the document uses the word *"delivery"*.

### 3.4 Conversation memory with thread IDs

The application uses LangGraph's `InMemorySaver` as the checkpointer for the agent.

The `chat()` function accepts a `thread_id`. That ID is passed through the agent configuration:

```python
config = {
    "configurable": {
        "thread_id": thread_id
    }
}
```

Messages sent with the same thread ID belong to the same conversation. A different thread ID represents a different conversation.

For example:

- `ravi` is used for Ravi's conversation.
- `sravani` is used for Sravani's conversation.

This allows the agent to use earlier messages from the same thread when responding to later questions.

**Important:** `InMemorySaver` stores conversation state in application memory. The conversation history is not persistent after the Python process stops. A persistent database-backed checkpointer would be needed for long-term storage.

### 3.5 Agent configuration

The Day 5 agent is created with the following tools:

| Tool | Responsibility |
|---|---|
| `get_price` | Retrieves the price of a bakery item |
| `is_open` | Provides bakery opening hours |
| `log_order` | Records the customer's order |
| `search_faq` | Retrieves relevant bakery policy information |

The system instructions guide the agent to:

- Use the price tool for price questions.
- Use the opening-hours tool for timing questions.
- Use `search_faq` for policy questions.
- Avoid guessing when information is unavailable.
- Ask for the required order details before logging an order.
- Keep replies short and friendly.
- Respond in English or Telugu according to the customer's language.

The agent is therefore able to combine conversation context, retrieved FAQ information, and business tools in one workflow.

---

## 4. RAG Workflow

RAG stands for **Retrieval-Augmented Generation**. It provides relevant external information to a language model before the model generates an answer.

The workflow has two main phases.

### 4.1 Indexing phase

1. **Load documents:** collect the source information, such as FAQs or company knowledge documents.
2. **Chunking:** divide long documents into smaller, manageable text sections.
3. **Embedding:** convert text chunks into numerical vector representations.
4. **Store:** save the vectors and their corresponding text in a vector database.

For the Sweet Crumbs implementation, the FAQ entries are stored as individual documents in ChromaDB.

### 4.2 Query phase

1. The user submits a question.
2. The question is represented in the same embedding space used for document retrieval.
3. The vector database finds the most semantically similar stored chunks.
4. The retrieved chunks are added to the prompt as context.
5. The language model generates an answer using the question and retrieved context.
6. The answer is returned to the user.

```text
INDEXING

Source Documents
      |
      v
   Chunking
      |
      v
  Embeddings
      |
      v
 Vector Database


QUERY

User Question
      |
      v
Question Embedding
      |
      v
Similarity Search
      |
      v
Retrieved Chunks
      |
      v
Question + Retrieved Context
      |
      v
      LLM
      |
      v
  Final Answer
```

### 4.3 RAG example from the learning material

The separate RAG demonstration uses a sample company knowledge document about **TechNova** and its product **LearnSphere**.

The knowledge contains facts such as:

- TechNova is a software company founded in 2018.
- Its headquarters are in Hyderabad.
- It develops AI-powered educational platforms.
- LearnSphere is its flagship product, launched in 2022.

For the question *"Which company developed LearnSphere, and where is it located?"*, retrieval supplies the relevant company information to the model. The grounded answer is that LearnSphere was developed by TechNova, which is headquartered in Hyderabad.

The example illustrates how retrieved document chunks are used as context. The answer should not be treated as independently verified information about a real company.

---

## 5. Running the Day 5 Application

### 5.1 Install dependencies

Open a terminal in the project directory and install the required packages:

```bash
pip install langchain langchain-groq langchain-core langgraph chromadb python-dotenv
```

### 5.2 Check the project structure

```text
project-folder/
│
├── day5.py
├── .env
└── README.md
```

### 5.3 Add the API key

Update `.env` with a valid Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Do not commit `.env` to a public Git repository. Add it to `.gitignore`:

```gitignore
.env
.venv/
__pycache__/
```

### 5.4 Start the program

```bash
python day5.py
```

The program provides menu options to:

1. Test FAQ retrieval.
2. Run the Day 5 demonstration.
3. Start an interactive chat.
4. Exit the application.

---

## 6. Testing the Implementation

### 6.1 Test FAQ retrieval

Try questions such as:

- `Do you deliver?`
- `Does the plum cake have nuts?`
- `Can I pay by UPI?`
- `How much notice is needed for a photo cake?`

Check whether the returned FAQ documents contain information relevant to each question.

### 6.2 Test conversation memory

Use the same thread ID for multiple messages:

```python
chat("ravi", "Hi, I'm Ravi. Do you deliver?")
chat("ravi", "Does the plum cake have nuts?")
chat("ravi", "What is my name?")
```

The final question checks whether the agent can use the earlier conversation in the same thread.

### 6.3 Test thread separation

Use another thread ID:

```python
chat("sravani", "Can I cancel an order?")
```

The `sravani` conversation should have a separate conversation history from `ravi`.

### 6.4 Test questions outside the knowledge base

Ask a question unrelated to the bakery policies, for example:

```text
Do you sell biryani?
```

The agent should not invent a bakery policy or product offering. It should indicate that the information is unavailable and follow the fallback instruction in the system prompt.

---

## 7. Important Implementation Notes

- The FAQ content in this example is sample bakery data. Replace it with accurate information for the business being modelled.
- The ChromaDB client in the single-file example is created in memory. Its collection should be treated as temporary unless persistent storage is configured.
- `InMemorySaver` provides thread-based conversation memory only while the application process is running.
- The `get_price`, `is_open`, and `log_order` functions in the standalone example are demonstration placeholders. Replace them with the actual Day 4 implementations to connect the agent to the real menu, opening-hours data, and order-storage logic.
- The RAG demonstration explains document loading, chunking, embeddings, vector search, context construction, and answer generation. The Sweet Crumbs implementation uses FAQ documents directly as ChromaDB records.
- Retrieval improves the relevance of answers but does not guarantee correctness. The quality of the response depends on the quality and completeness of the stored information.

---

## 8. Expected Outcome

After completing the task, the application should demonstrate:

- A Groq-powered conversational agent.
- FAQ storage and semantic retrieval using ChromaDB.
- A RAG-style workflow in which retrieved information guides the answer.
- Conversation continuity using thread IDs and `InMemorySaver`.
- Separation of conversations belonging to different thread IDs.
- Integration points for the Day 4 bakery tools.
- Safe handling of questions when the knowledge base does not contain the answer.

**Day 5 takeaway:** Conversation memory helps an agent remember what was said in a thread. RAG helps an agent look up relevant information outside the conversation. Combining both makes the assistant more useful and better grounded.
