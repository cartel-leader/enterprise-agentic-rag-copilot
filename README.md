# Enterprise IT Support Agentic RAG Copilot

A FastAPI app that answers IT support questions using ten fictional Aurevix IT guides. Try asking where to install the VPN client or when a ticket qualifies as P1.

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

## Continuous integration and delivery

[GitHub Actions](.github/workflows/ci.yml) checks pull requests to main, pushes to main and manual runs. Run the same checks locally with Python 3.11, uv 0.13.17 and Docker Compose v2. The first run downloads dependencies and the base image. No model server or provider key is required.

```bash
bash ci/check.sh
bash ci/image.sh
```

1. Check the lock and both exports, lint, formatting, dataset, [development replay](evals/regression.py) and offline tests. Combined statement and branch coverage across app and evals must reach 80%.
2. After checks pass, build the CPU image and run isolated smoke tests for user permissions, packaged content, health and authentication.
3. On successful main pushes, download the build inputs and SHA-256 checksum from the run summary within one day. Verify with `shasum -a 256 -c rag-build.tar.gz.sha256` before extracting. The workflow delivers source for rebuilding the tested image. Deployment remains manual.

The replay uses 60 development cases and saved dense rankings and sentence selections from the experimental extraction pipeline. It reruns lexical ranking, fusion, evidence checks and scoring. The gates require at least 97.7272% Recall@4, 96.9696% citation fact recall, 10/14 correct refusals, zero false refusals across 44 answerable cases and 60/60 correct routes. Changes to recorded answers or citations also fail. Review per-case changes before replacing the fixture. A passing replay says nothing about fresh model output or holdout performance.

## Check the evaluation dataset

The [Aurevix evaluation set](evals/README.md) contains 60 development and 40 held-out cases. The 114 labeled evidence spans point to exact passages in the sample guides. These are synthetic, source-checked cases.

```bash
uv run --locked --offline python -m scripts.validate_dataset --inspect-dev D035
```

This validates the data and shows how a development answer combines two sources. It does not measure RAG quality. Index only `data/sample_kb`. Keep evaluation labels out of the retriever, answer prompts and production image. Reimport the sample KB if your local store still contains only the original handbook and runbook.

## Development baseline

One sequential run on an 8 GB Apple M2 used local MiniLM, Qdrant, recursive chunks of 900 characters with 120 overlap, and Ollama llama3.2:3b. All 60 development cases completed. No holdout inference or external API calls were made.

| Measure | Result | Eligible cases |
|---|---:|---:|
| Final fact Recall@4 / Hit@4 | 96.97% / 97.73% | 44 |
| Final MRR / context precision | 0.903 / 0.898 | 44 |
| All required facts retrieved | 42/44 | 44 |
| Required facts covered by citations, macro average | 59.85% | 44 |
| Correct refusal when evidence was insufficient | 3/14 | 14 |
| False refusal when an answer existed | 5/44 | 44 |
| Initial route / final source correct | 58/60 / 42/60 | 60 |
| Graph latency p50 / p95 | 6.30 s / 8.92 s | 60 |

The router sent every question to the KB, including both greetings. Five refusals occurred even though the last search contained every required fact. On D046 the model answered “five” to a question about lock duration. The handbook specifies five failed login attempts and gives no duration. These are reasons to inspect evidence grading, refusal behavior and generation before increasing K.

See [reproduction steps and metric definitions](evals/README.md#reproduce-the-development-run) and [aggregate results](evals/baseline.json). The same local model graded its own answers. Treat those estimates as diagnostics.

## Development experiments

Results cover 60 development questions with 44 answerable cases, 14 expected refusals and two greetings. See [retrieval and generation experiments](evals/EXPERIMENTS.md) and the [review protocol](evals/reliability/README.md). The candidate remains experimental.

### First search with 900-character chunks

| Ranking | Fact Recall@4 | MRR | All facts | Better / worse vs dense |
|---|---:|---:|---:|---:|
| MiniLM | 96.97% | 0.892 | 42/44 | 0 / 0 |
| BM25 | 93.94% | 0.886 | 41/44 | 2 / 3 |
| Hybrid RRF | 99.24% | 0.958 | 43/44 | 1 / 0 |
| Cross-encoder | 95.45% | 0.955 | 41/44 | 2 / 3 |

### End-to-end runs with Llama 3.2 3B

| System | Final fact Recall@4 | Citation fact recall | Correct refusals | False refusals | Model calls | p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| Serving graph baseline | 96.97% | 59.85% | 3/14 | 5/44 | 193 | 6.30 / 8.92 |
| Simple RAG | 96.97% | 69.70% | 0/14 | 0/44 | 60 | 3.47 / 5.57 |
| Hybrid candidate (450 chars) | 97.73% | 70.08% | 2/14 | 0/44 | 56 | 3.10 / 4.97 |

### Provisional AI review on fixed candidate rankings

| Answer policy | Complete | Partial | Correct refusals | False refusals | Citation fact recall |
|---|---:|---:|---:|---:|---:|
| Llama candidate | 22/44 | 18/44 | 2/14 | 0/44 | 70.08% |
| Qwen3 4B sentence selection | 36/44 | 5/44 | 7/14 | 0/44 | 96.97% |
| Selection + unit check | 36/44 | 5/44 | 10/14 | 0/44 | 96.97% |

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

1. Provision the index and import the sample KB as above. Keep the API on localhost. SQLite stores questions for successful queries.
2. Install Ollama and download the local model once with `ollama pull llama3.2:3b`. Start the server with `OLLAMA_NO_CLOUD=1 ollama serve` if it is not running.
3. Generate a temporary query key in a second terminal. Start one worker because embedded Qdrant locks its database directory. Use the same shell environment for the client example below, or supply the same key to your client through a secret manager.

```bash
export QUERY_API_KEY="$(openssl rand -hex 32)"
LLM_PROVIDER=ollama VECTOR_BACKEND=qdrant WEB_ENABLED=false HF_HUB_OFFLINE=1 \
  uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8080 --workers 1
```

Open <http://127.0.0.1:8080> and enter the query key in the password field. The page keeps it in memory. For uploads, set a distinct `ADMIN_API_KEY` before startup. Missing or placeholder keys disable their respective operations. The server rejects identical nonempty keys. Restart to rotate keys. These shared keys grant access to the whole KB. For network deployment, use HTTPS, identity-based authorization, rate limits and request-size limits at the edge. See the [OWASP REST security guidance](https://cheatsheetseries.owasp.org/cheatsheets/REST_Security_Cheat_Sheet.html).

The local path needs no provider accounts. To run the model tests after caching MiniLM and starting Ollama:

```bash
HF_HUB_OFFLINE=1 TEST_MINILM=1 TEST_OLLAMA=1 uv run --locked --offline pytest -q
```

Set `GRADING_ENABLED=false` to skip KB grading or `REWRITE_ENABLED=false` to skip rewrites. Empty results still require recovery or abstention. `MAX_RETRIES` limits rewrites. `LLM_RETRIES` separately limits provider retries. `QUERY_TIMEOUT_SECONDS` bounds how long the caller waits. An in-flight operation can finish in the background. Capacity is limited to four outstanding operations per process.

Tavily is disabled by default. With `WEB_ENABLED=true` and a Tavily key, only the two approved questions in `app/rag/policy.py` can trigger fixed public search phrases. Vendor calls can incur charges. The upload handler checks file size after multipart parsing, so enforce a request limit at the proxy before deployment.

### HTTP API

The generated schema is available at `/openapi.json` and interactive documentation at `/docs`.

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Public liveness check. The process can answer HTTP requests. |
| `GET /ready` | Public readiness check. Returns 200 on success or 503 while unavailable. |
| `POST /query` | Requires `X-API-Key`. Accepts only a question with 2–3000 characters after trimming. Returns the answer, source, trace ID, steps, citations and final query. |
| `POST /api/ingest` | Requires `X-Admin-Key`. Accepts PDF, TXT, Markdown or DOCX uploads. |

`/api/health` and `/api/chat` are aliases. Existing chat clients must also supply the query key.

```bash
curl http://127.0.0.1:8080/ready
curl -X POST http://127.0.0.1:8080/query \
  -H "X-API-Key: $QUERY_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"question":"How do I connect to the company VPN?"}'
```

Readiness checks the query key configuration, SQLite write lock, Ollama model details and a local search for at least one visible KB chunk. A cold MiniLM load can exceed the three-second wait. Callers share the pending check and its result for five seconds after completion. Ollama does not generate text during the probe. Remote retrieval integrations report `configured` because probes skip remote calls. Langfuse is optional.

Each response includes `X-Trace-ID`. API errors carry `code`, `message` and `trace_id`. A 401 indicates an invalid or missing key. Fix the payload on 422. A 429 includes `Retry-After` when all query slots are in use. A 503 signals unavailability, a 504 indicates a timeout and a 500 indicates an unexpected failure. Insufficient evidence is a successful 200 response with `source_used=insufficient_evidence`.

`MAX_CONCURRENT_QUERIES` limits active queries per process (default 2, range 1–4). This limit is shared between both query paths and is separate from the four background worker slots. Authentication, validation and capacity rejections do not run the graph or enter the query audit table. Admitted queries record status, elapsed milliseconds before the audit write and the trace ID. Failed queries omit the question and exception details. A failed audit write blocks a successful answer with 503 and preserves any earlier query error.

The UI shows execution steps after the request finishes. Each citation links a model-selected label to a passage supplied to the model. A valid label does not establish that every claim is supported.

### Optional Langfuse tracing

Each successful `POST /query` returns a random 32-character `trace_id`. Use it to find the matching row in SQLite's `query_audit` table. On startup the app adds a nullable column to older tables and preserves existing records. IDs are generated locally even when tracing is disabled.

Leave `LANGFUSE_ENABLED=false` for local use. No account or telemetry connection is needed. To try the [free Hobby plan](https://langfuse.com/pricing) with fictional data, set these variables in the server environment before starting the app. Keep keys out of source control.

- Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` from your Langfuse project.
- Set `LANGFUSE_BASE_URL` to `https://cloud.langfuse.com` (EU) or `https://us.cloud.langfuse.com` (US).
- Set `LANGFUSE_ENABLED=true` and restart. Send the example chat request above and find its ID in Langfuse after the SDK exports the batch. Each request can consume multiple [usage units](https://langfuse.com/docs/administration/billable-units).

Open `rag.query` to see the executed nodes. Retrieval spans show ranks, methods, available similarity scores and SHA-256 fingerprints of evidence IDs. Generation observations show the configured model, provider, attempt number, latency, outcome and available token counts. A retry creates another generation. A rewrite can cause another retrieval. Missing token counts remain unknown.

The app excludes questions, prompts, answers, document text, filenames, raw URLs and exception messages from tracing. Fingerprints can link repeated hits across queries. The separate local audit database still stores questions. Protect it accordingly.

Missing keys or unsupported endpoints disable export. Delivery is best effort. The SDK batches exports and the server flushes at shutdown. A trace ID does not guarantee delivery. Tests use fake clients and the real SDK with an in-memory exporter, without cloud credentials.

## Docker Compose on Apple Silicon

Run Ollama natively on the Mac and the API in one Linux ARM64 container. The one-shot setup service prepares the sample KB before the API opens embedded Qdrant. The two services share a model cache and a data volume. The native checkout's databases stay separate.

### First run

Use Docker with Compose and Buildx. On an 8 GB Mac, the tested setup is [Colima](https://github.com/abiosoft/colima) with two CPUs and 2 GiB of VM memory. If needed, install `brew install colima docker docker-compose docker-buildx` and follow the Homebrew plugin instructions from `brew info docker-compose`. Check `docker compose version` and `docker buildx version`. These commands assume the repo root.

Start the host model server in one terminal if it is stopped. Cache `llama3.2:3b` once with `ollama pull llama3.2:3b` if needed.

```bash
OLLAMA_NO_CLOUD=1 OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 OLLAMA_CONTEXT_LENGTH=4096 ollama serve
```

In a second terminal, start the dedicated VM and generate a local test key. The export selects the Docker context for this shell. Skip the Colima commands if using an existing compatible Docker engine with host access through `host.docker.internal`.

```bash
colima start rag --activate=false --cpus 2 --memory 2 --disk 12 --mount none --vm-type vz
export DOCKER_CONTEXT=colima-rag
export COMPOSE_DISABLE_ENV_FILE=1
export QUERY_API_KEY="$(openssl rand -hex 32)"
docker compose config -q
docker compose up -d --build --wait --wait-timeout 300
docker compose ps -a
docker compose logs setup
curl -fsS http://127.0.0.1:8080/ready
curl -fsS http://127.0.0.1:8080/query \
  -H "X-API-Key: $QUERY_API_KEY" -H 'Content-Type: application/json' \
  -d '{"question":"What is the minimum password length for company passwords?"}'
```

The setup container should exit with status 0. Docker health checks use `/health`. Check `/ready` separately and retry after five seconds during a cold start. For the sample question, check for 14 and a handbook citation. The first build needs internet for the Python base image and hashed dependencies. Setup downloads the pinned MiniLM snapshot once. The API runs with the Hugging Face cache offline.

The UI is at <http://127.0.0.1:8080>. For a local demo on macOS, `printf %s "$QUERY_API_KEY" | pbcopy` copies the temporary key for the password field. Clear the clipboard afterward. Export a separate `ADMIN_API_KEY` before startup to enable uploads. Keys are runtime environment variables visible to Docker administrators. Avoid sharing resolved Compose output. Set `RAG_PORT` before startup if port 8080 is in use.

### Restart and persistence

Keep the same shell exports for the full session. In a new shell, set them again. Use a fresh key when recreating the API. Reuse the existing VM with `colima start rag`.

```bash
docker compose down
RAG_SETUP_OFFLINE=1 docker compose up -d --wait --wait-timeout 120
docker compose logs setup
docker stats --no-stream
```

Both documents should report zero new vectors on an unchanged restart. Rebuild with `--build` after changing the source. Stop the API before rerunning setup or another importer because Qdrant holds an exclusive file lock. If the offline cache is empty or the model revision changes, leave `RAG_SETUP_OFFLINE` unset for the next setup.

- `state` stores Qdrant, the ingestion manifest and the audit database together under `/var/lib/rag`. Keep that path stable for manifest identity. Back up the volume with the API stopped. Uploaded source files are temporary.
- `models` stores the Hugging Face cache. Ollama weights stay on macOS. These volumes belong to the selected Docker engine. Removing volumes or deleting the VM can erase data.
- Each service has a 1.5 GiB memory ceiling. The API uses one worker and admits one query at a time. Run `docker compose logs --tail=50 api` for startup failures. For a 503 check the setup exit status, Ollama model and audit permissions. Avoid exposing Ollama on all interfaces.

Stop without removing data, then release VM memory. Stop the native Ollama server separately with Ctrl+C if you started it for this session.

```bash
docker compose down
colima stop rag
```

## Updating dependencies

Edit `pyproject.toml`, then regenerate the lock and both pip exports together. Docker installs the runtime export with hash verification. When upgrading PyTorch, update the matching Linux CPU wheel URLs in `pyproject.toml` for both architectures, regenerate the lock and check that the container reports `torch.version.cuda is None`.

```bash
uv lock
uv export --locked --no-dev --no-emit-project --output-file requirements.txt
uv export --locked --group dev --no-emit-project --output-file requirements-dev.txt
```

See [DECISIONS.md](DECISIONS.md) for the reasoning behind the development setup.
