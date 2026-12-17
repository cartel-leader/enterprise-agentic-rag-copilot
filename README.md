# Enterprise IT Support Agentic RAG Copilot

A FastAPI app that answers IT support questions using a fictional company handbook and service desk runbook. Try asking where to install the VPN client or when a ticket qualifies as P1.

LangGraph routes greetings to a direct answer. For IT questions it searches the private KB with MiniLM and Qdrant, then asks Ollama to grade the evidence. Weak results get one private query rewrite by default. The app abstains when it cannot return a valid citation.

```mermaid
flowchart TD
    Q[Question] --> R{Route}
    R -->|Greeting| D[Direct answer]
    R -->|Support| K[Rank private chunks]
    K --> G{Enough evidence?}
    G -->|Yes| A[Generate with passage labels]
    G -->|No| T{New rewrite within budget?}
    T -->|Yes| K
    T -->|No| W{Web enabled and question approved?}
    W -->|No| I[Abstain]
    W -->|Yes| H{Public search and grade}
    H -->|Good| A
    H -->|Weak| I
    A --> V{Valid citations?}
    V -->|Yes| B[Answer with selected sources]
    V -->|No| I
```

## Run the tests locally

From the repository root, use Python 3.11 and [uv](https://docs.astral.sh/uv/). The first install downloads packages, including PyTorch. The smoke tests run offline without a model download, database, API keys or paid services.

```bash
uv sync --locked
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

By default uv manages `.venv`. To keep an existing environment untouched, set `UV_PROJECT_ENVIRONMENT` to a separate directory before running these commands.

Alternatively, with pip in a clean Python 3.11 environment:

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
```

For a quick check, run `pytest -m unit`. Use `pytest -m "integration and not live"` to exercise local components together. The offline suite ignores developer credentials, blocks Python socket connections and runs Qdrant and SQLite in temporary directories. One test follows an upload through retrieval, citation selection and the saved audit record.

Run the coverage check from the repository root. It fails below 80% combined line and branch coverage across `app/`.

```bash
uv run --locked --offline pytest -m "not live" -q --cov=app --cov-branch --cov-report=term-missing --cov-fail-under=80
```

Tests marked `live` use local models only. Once the pinned MiniLM snapshot is cached, include the real CPU retrieval check with:

```bash
HF_HUB_OFFLINE=1 TEST_MINILM=1 uv run --locked pytest -q
```

## Try retrieval without a provider account

Use the repository root. Stop the app before opening its local database from another process. The dry run prints the target without touching storage. Provisioning downloads the pinned model if needed and creates an empty collection or validates the existing one.

```bash
export VECTOR_BACKEND=qdrant
uv run --locked python -m scripts.provision_index --dry-run
uv run --locked python -m scripts.provision_index
uv run --locked python -m scripts.ingest --path data/sample_kb --dry-run
uv run --locked python -m scripts.ingest --path data/sample_kb
uv run --locked python -c 'from app.rag.vectorstore import get_retriever; print(get_retriever().invoke("How do I connect to the VPN?")[0])'
```

The default collection is `company_it_kb_v1` under `data/qdrant`. Each query embeds the question and returns up to `TOP_K` chunks ranked by cosine similarity. This example stops before the LLM.

The app checks for 384 dimensions, cosine distance, MiniLM model identity and the pinned revision when opening the store. Missing metadata or a mismatch stops the operation. Choose a fresh collection name and re-embed the original documents. Restart the process after changing settings.

### Updating the knowledge base

Run the same import again after editing a file. The CLI reads supported files directly in the selected directory, skips symlinks and reports missing sources. It parses and splits unchanged files to check the expected IDs, but only embeds missing chunks. The short command `uv run --locked python ingest_sample_kb.py` uses `SAMPLE_KB_DIR`.

- `CHUNK_SIZE=900` and `CHUNK_OVERLAP=120` are character counts. Try `CHUNK_STRATEGY=section` to split Markdown at headings before splitting long sections. Other formats use the recursive splitter.
- Run with `--dry-run` to preview chunk counts and missing sources without opening the vector store. Add `--prune` to a real import only after checking the list. It removes missing sources managed from that directory in the selected collection. Empty directories are refused for real imports.
- Keep `MANIFEST_PATH` (default `data/ingestion.db`) with the corresponding vector store. Retry the same import after an interruption. The retriever excludes IDs awaiting cleanup. Use a fresh collection for legacy random-ID data. The manifest cannot identify those old vectors.
- Use one writer per store. Embedded Qdrant takes an exclusive directory lock. Directory imports and uploads have separate identities. Uploading the same basename updates that uploaded document. Temporary copies are removed, so retain your original files.

### Optional Pinecone backend

`VECTOR_BACKEND=pinecone` requires a key and a compatible index. Model and revision tags apply to the entire index across namespaces. Legacy untagged indexes are rejected and left untouched. Remote creation and CLI imports additionally require the CLI flag `--allow-remote` and may incur charges. Stay with Qdrant for free local use. `INDEX_TIMEOUT_SECONDS` sets the Pinecone readiness budget.

## Local chat

1. Provision and import the sample KB as above. Keep the API on localhost. Queries are unauthenticated and SQLite stores questions and the execution trace.
2. Install Ollama and download the local model once with `ollama pull llama3.2:3b`. Start the server with `OLLAMA_NO_CLOUD=1 ollama serve` if it is not running.
3. In another terminal run `LLM_PROVIDER=ollama VECTOR_BACKEND=qdrant WEB_ENABLED=false uv run --locked python run.py`. Open <http://127.0.0.1:8080>. Set a unique admin key before using uploads.

The local path needs no provider accounts. To run the model tests after caching MiniLM and starting Ollama:

```bash
HF_HUB_OFFLINE=1 TEST_MINILM=1 TEST_OLLAMA=1 uv run --locked --offline pytest -q
```

Set `GRADING_ENABLED=false` to skip KB grading or `REWRITE_ENABLED=false` to skip rewrites. Empty results still require recovery or abstention. `MAX_RETRIES` limits rewrites. `LLM_RETRIES` separately limits provider retries. `QUERY_TIMEOUT_SECONDS` bounds how long the caller waits. An in-flight operation can finish in the background. Capacity is limited to four outstanding operations per process.

Groq is opt-in and receives prompts and evidence. Tavily is disabled by default. With `WEB_ENABLED=true` and a Tavily key, only the two approved questions in `app/rag/policy.py` can trigger fixed public search phrases. Vendor calls can incur charges. The upload handler checks file size after multipart parsing, so enforce a request limit at the proxy before deployment.

| Endpoint | Behavior |
| --- | --- |
| `GET /api/health` | Reports that the process is running. Provider connectivity is unchecked. |
| `POST /api/chat` | Returns the answer, source, execution steps, citations and final query. |
| `POST /api/ingest` | Accepts PDF, TXT, Markdown or DOCX uploads with an `X-Admin-Key` header. |

```bash
curl -X POST http://127.0.0.1:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I connect to the company VPN?"}'
```

The UI shows execution steps after the request finishes. Each citation links a model-selected label to a passage supplied to the model. A valid label does not establish that every claim is supported.

### Optional Langfuse tracing

Each successful `POST /api/chat` returns a random 32-character `trace_id`. Use it to find the matching row in SQLite's `query_audit` table. On startup the app adds a nullable column to older tables and preserves existing records. IDs are generated locally even when tracing is disabled.

Leave `LANGFUSE_ENABLED=false` for local use. No account or telemetry connection is needed. To try the [free Hobby plan](https://langfuse.com/pricing) with fictional data, set these variables in the server environment before starting the app. Keep keys out of source control.

- Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` from your Langfuse project.
- Set `LANGFUSE_BASE_URL` to `https://cloud.langfuse.com` (EU) or `https://us.cloud.langfuse.com` (US).
- Set `LANGFUSE_ENABLED=true` and restart. Send the example chat request above and find its ID in Langfuse after the SDK exports the batch. Each request can consume multiple [usage units](https://langfuse.com/docs/administration/billable-units).

Open `rag.query` to see the executed nodes. Retrieval spans show ranks, methods, available similarity scores and SHA-256 fingerprints of evidence IDs. Generation observations show the configured model, provider, attempt number, latency, outcome and available token counts. A retry creates another generation. A rewrite can cause another retrieval. Missing token counts remain unknown.

The app excludes questions, prompts, answers, document text, filenames, raw URLs and exception messages from tracing. Fingerprints can link repeated hits across queries. The separate local audit database still stores questions. Protect it accordingly.

Missing keys or unsupported endpoints disable export. Delivery is best effort. The SDK batches exports and the server flushes at shutdown. A trace ID does not guarantee delivery. Tests use fake clients and the real SDK with an in-memory exporter, without cloud credentials.

### Docker

This container runs the API. Local inference requires Ollama on the same loopback interface. The container cannot reach a host Ollama server through its own localhost. Use the native setup above for local chat. Use unquoted values in the Docker env file. The example mounts the project data directory. Keep the same absolute path inside the container because the manifest uses it to identify the store. Stop the host app first.

```bash
docker build -t it-support-rag .
docker run --rm -p 127.0.0.1:8080:8080 --env-file .env \
  -e VECTOR_BACKEND=qdrant -e QDRANT_PATH="$PWD/data/qdrant" -e MANIFEST_PATH="$PWD/data/ingestion.db" \
  -v "$PWD/data:$PWD/data" it-support-rag
```

## Updating dependencies

Edit `pyproject.toml`, then regenerate the lock and both pip exports together. Docker installs the runtime export.

```bash
uv lock
uv export --locked --no-dev --no-emit-project --output-file requirements.txt
uv export --locked --group dev --no-emit-project --output-file requirements-dev.txt
```

See [DECISIONS.md](DECISIONS.md) for the reasoning behind the development setup.
