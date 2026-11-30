# Enterprise IT Support Agentic RAG Copilot 

An end-to-end **Self-Corrective Agentic RAG** system built for enterprise IT support. Powered by **LangGraph**, **Groq**, **Pinecone**, **HuggingFace Embeddings**, **Tavily**, and **FastAPI**, the copilot intelligently routes incoming queries, retrieves internal IT documentation, grades evidence quality, falls back to live web search with automated query rewriting when internal docs fall short, and logs every execution trace in SQLite.

---

## Key Features

- **Intent-Based Query Routing:** Classifies incoming messages into `kb` (IT policies, VPN, MFA, software access, troubleshooting) or `direct` (greetings/casual chat) using structured JSON outputs.
- **Self-Corrective Retrieval & Grading:** Retrieves top chunks from Pinecone (`all-MiniLM-L6-v2` embeddings) and evaluates evidence sufficiency (`good` vs. `weak`) before generating an answer to prevent hallucinations.
- **Automated Web Search Fallback & Retry Loop:** When private KB evidence is weak, the agent falls back to Tavily web search, grades web results, and dynamically rewrites the query (up to `max_retries`) if needed.
- **Grounded Citations & Execution Trace:** Returns deduplicated document/web citations alongside a step-by-step agent decision trace (`Router → RETRIEVE_KB → GRADE_KB → ...`).
- **Admin-Protected Document Ingestion:** Supports uploading and indexing new IT support documents (`.pdf`, `.txt`, `.md`, `.docx`) via `/api/ingest` secured with an `X-Admin-Key` header.
- **SQLite Audit Trail:** Automatically persists every query, chosen source, and agent trace to a local SQLite database for observability and compliance.

---

## Agentic Workflow Architecture

```text
                         ┌─────────┐
                         │  START  │
                         └────┬────┘
                              ▼
                     ┌─────────────────┐
                     │ route_question  │
                     └────┬───────┬────┘
               (direct)   │       │   (kb)
             ┌────────────┘       └────────────┐
             ▼                                 ▼
      ┌──────────────┐                  ┌─────────────┐
      │direct_answer │                  │ retrieve_kb │
      └──────┬───────┘                  └──────┬──────┘
             │                                 ▼
             │                          ┌─────────────┐
             │                          │  grade_kb   │
             │                          └──┬───────┬──┘
             │                    (good)   │       │   (weak)
             │               ┌─────────────┘       └─────────────┐
             │               ▼                                   ▼
             │      ┌──────────────────┐                  ┌────────────┐
             │      │ generate_from_kb │                  │ search_web │
             │      └────────┬─────────┘                  └──────┬─────┘
             │               │                                   ▼
             │               │                            ┌────────────┐
             │               │                    ┌──────►│ grade_web  │
             │               │                    │       └──┬──┬───┬──┘
             │               │                    │          │  │   │
             │               │     (retry < max)  │   (good) │  │   │ (max retries)
             │               │     ┌──────────────┘          │  │   └───────────┐
             │               │     │                         ▼  │               ▼
             │               │ ┌───┴───────────┐   ┌───────────┴───────┐ ┌──────────────┐
             │               │ │ rewrite_query │   │ generate_from_web │ │ insufficient │
             │               │ └───────────────┘   └─────────┬─────────┘ └──────┬───────┘
             │               │                               │                  │
             └───────────────┴───────────────────────────────┴──────────────────┘
                                             │
                                             ▼
                                        ┌─────────┐
                                        │   END   │
                                        └─────────┘
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Agent Orchestration** | LangGraph (`StateGraph`), LangChain |
| **LLM Inference** | Groq (`langchain-groq`) |
| **Embeddings** | HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`) |
| **Vector Database** | Pinecone (`langchain-pinecone`) |
| **Web Search Fallback** | Tavily (`langchain-tavily`) |
| **Backend API** | FastAPI, Pydantic (`pydantic-settings`), Uvicorn |
| **Audit Storage** | SQLite |
| **Containerization** | Docker |

---

## Project Structure

```text
enterprise-agentic-rag-copilot/
├── app/
│   ├── api/
│   │   └── routes.py          # FastAPI endpoints (/health, /chat, /ingest)
│   ├── core/
│   │   ├── config.py          # Environment settings via pydantic-settings
│   │   └── logging.py         # Application logging setup
│   ├── rag/
│   │   ├── state.py           # TypedDict AgentState & Pydantic output schemas
│   │   ├── vectorstore.py     # Pinecone index auto-setup, retriever & indexing
│   │   └── workflow.py        # LangGraph nodes, conditional edges & graph compiler
│   ├── services/
│   │   ├── audit.py           # SQLite audit logging
│   │   └── ingestion.py       # Document loading & recursive text chunking
│   └── main.py                # FastAPI app initialization & static/template mounting
├── data/
│   └── sample_kb/             # Enterprise IT policy & runbook markdown files
├── static/                    # Frontend CSS/JS assets
├── templates/                 # Frontend HTML UI
├── Dockerfile                 # Production container image definition
├── ingest_sample_kb.py        # Script to index sample IT docs into Pinecone
├── requirements.txt           # Python dependencies
└── run.py                     # Uvicorn server entrypoint
```

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/cartel-leader/enterprise-agentic-rag-copilot.git](https://github.com/cartel-leader/enterprise-agentic-rag-copilot.git)
cd enterprise-agentic-rag-copilot
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
conda create -n ml_env python=3.10 -y
conda activate ml_env
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory and add your API keys:
```env
APP_NAME="Enterprise IT Support Agentic RAG Copilot"
GROQ_API_KEY="your_groq_api_key"
GROQ_MODEL="openai/gpt-oss-20b"
PINECONE_API_KEY="your_pinecone_api_key"
PINECONE_INDEX_NAME="fde-it-support-rag"
PINECONE_NAMESPACE="company-it-kb"
EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"
TAVILY_API_KEY="your_tavily_api_key"
ADMIN_API_KEY="your_secret_admin_key"
TOP_K=4
MAX_RETRIES=1
AUDIT_DB_PATH="data/audit.db"
UPLOAD_DIR="uploads"
```

### 4. Index Sample Knowledge Base & Run the Server
```bash
python ingest_sample_kb.py
python run.py
```
Open `http://127.0.0.1:8080` in your browser to interact with the copilot UI.

---

## Running with Docker

```bash
docker build -t enterprise-agentic-rag-copilot .
docker run -p 8080:8080 --env-file .env enterprise-agentic-rag-copilot
```
Once running, access the app at `http://localhost:8080`.

---

## API Reference

| Method | Endpoint | Description | Auth |
| :--- | :--- | :--- | :--- |
| `GET` | `/api/health` | Health check returning service status | None |
| `POST` | `/api/chat` | Runs the LangGraph RAG workflow for a user question | None |
| `POST` | `/api/ingest` | Uploads, chunks, and indexes a document into Pinecone | `X-Admin-Key` Header |


### Example `/api/chat` Request
```bash
curl -X POST [http://127.0.0.1:8080/api/chat](http://127.0.0.1:8080/api/chat) \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I connect to the company VPN?"}'
```