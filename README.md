# Enterprise IT Support Agentic RAG Copilot

A FastAPI app that answers IT support questions using a fictional company handbook and service desk runbook. Try asking where to install the VPN client or when a ticket qualifies as P1.

LangGraph routes greetings directly to Groq. For support questions, the app searches an embedded Qdrant collection using local MiniLM embeddings. A model grades the retrieved text before deciding whether to use it or search the web through Tavily.

```mermaid
flowchart TD
    Q[Question] --> R{Route}
    R -->|Greeting| D[Direct answer]
    R -->|IT support| K[Retrieve private documents]
    K --> G{Enough evidence?}
    G -->|Yes| A[KB answer]
    G -->|No| W[Search the web]
    W --> H{Enough evidence?}
    H -->|Yes| B[Web answer]
    H -->|No| T{Retries left?}
    T -->|Yes| X[Rewrite original question]
    X --> K
    T -->|No| I[Abstain]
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

The default suite tests storage with deterministic vectors in temporary directories. Pinecone calls are mocked. Once the pinned MiniLM snapshot is cached, include the real CPU retrieval check with:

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

## Live demo

Use fictional documents only. Groq receives questions and context. Weak retrieval can send a question to Tavily. SQLite stores the question and execution steps locally. Keep the server on localhost. The query endpoint has no authentication. The upload handler enforces MAX_UPLOAD_MB after multipart parsing. Configure a request size limit at the proxy before exposing the app.

The live demo needs provider accounts. Check free quotas and disable billing before use. Skip this section if free access is unavailable.

1. Copy `.env.example` to `.env` only if you do not already have one. Replace the API key placeholders, set a unique admin key for uploads and keep the Qdrant backend.
2. Follow the local provisioning and import steps above if you have not already done so.
3. Start the development server with `uv run --locked python run.py` and open <http://127.0.0.1:8080>.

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

The UI shows execution steps after the request finishes. Citations list candidate sources. Individual claims are not checked against those sources.

### Docker

The same live-demo limitations apply. Use unquoted values in the Docker env file. The example mounts the project data directory. Keep the same absolute path inside the container because the manifest uses it to identify the store. Stop the host app first.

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
