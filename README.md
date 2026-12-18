# Enterprise IT Support Agentic RAG Copilot

[![RAG checks and delivery](https://github.com/cartel-leader/enterprise-agentic-rag-copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/cartel-leader/enterprise-agentic-rag-copilot/actions/workflows/ci.yml)

A local IT help desk assistant built with FastAPI, LangGraph, MiniLM, Qdrant and Qwen3 4B via Ollama. It searches ten fictional company guides, returns citations and can decline questions when evidence is missing. The default path runs on an 8 GB Apple M2 without a hosted model account.

**How do you decide when to answer?** The original graph sometimes returned a login attempt count when asked for a lock duration. The current graph selects sentences from retrieved text, checks identifiers and requested properties, and declines some questions that the guides cannot answer. The [release study](evals/RELEASE.md) measures where this still fails.

[Quickstart](#quickstart) · [Architecture](#architecture) · [Benchmarks](#release-benchmarks) · [Reproduction](#reproduce-the-results) · [API and Docker](docs/OPERATIONS.md) · [Design decisions](DECISIONS.md)

## Quickstart

From a clean checkout, install Python 3.11 and [uv](https://docs.astral.sh/uv/). The first sync downloads locked dependencies including CPU PyTorch on supported Linux platforms. Set `UV_PROJECT_ENVIRONMENT` to a separate directory first if you already maintain a virtual environment.

**Inspect a case and replay the development checks** without downloading model weights or starting a service.

```bash
uv sync --locked
uv run --locked --offline python -m scripts.validate_dataset --inspect-dev D035
uv run --locked --offline python -m evals.replay_release
```

**Try a live answer.** Start [Ollama](https://ollama.com/) with `OLLAMA_NO_CLOUD=1 ollama serve` if it is stopped. In a separate terminal run the following commands. The first setup downloads the language model and pinned MiniLM snapshot. The indexer uses a local collection and can reuse unchanged vectors.

```bash
ollama pull qwen3:4b
export OLLAMA_MODEL=qwen3:4b CHUNK_SIZE=450
export VECTOR_BACKEND=qdrant
uv run --locked python -m scripts.bootstrap
export QUERY_API_KEY="$(openssl rand -hex 32)"
```

Copy the temporary query key locally (on macOS, `printf %s "$QUERY_API_KEY" | pbcopy`). Start the API from the same shell.

```bash
HF_HUB_OFFLINE=1 uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8080 --workers 1
```

Paste the key into the [local UI](http://127.0.0.1:8080) and clear the clipboard. For an API client, see the [curl example](docs/OPERATIONS.md#http-api).

Ask **“What is the minimum password length for company passwords?”** Look for **14** and a citation to [company_handbook.md](data/sample_kb/company_handbook.md). Then ask how long the lock lasts. The guide omits the duration, so the desired outcome is `insufficient_evidence`. Inspect the cited text if the model answers anyway.

Already have an index? Stop the API and rerun bootstrap to migrate the ten sample guides. Reimport custom documents from their originals. Existing environment overrides take precedence over defaults. For the Llama alternative use `OLLAMA_MODEL=llama3.2:3b` and pull that model first. [Migration and Docker settings](docs/OPERATIONS.md#model-and-index-migration).

## Architecture

### Indexing and serving

```mermaid
flowchart LR
    Files[Guides or uploads] --> Split[Parse and split]
    Split --> Index[Incremental indexer]
    Index --> Journal[(SQLite manifest)]
    Index --> Encode[MiniLM]
    Encode --> Store[(Qdrant Local)]
    Client[Browser or API client] --> API[FastAPI]
    API --> Graph[LangGraph]
    Graph --> LLM[Ollama]
    Graph --> Search[MiniLM and BM25]
    Search --> Store
    Journal -. Pending IDs .-> Search
    API --> Audit[(SQLite audit)]
    Graph -. Optional metadata .-> Trace[Langfuse]
```

- [Indexing](app/services/indexing.py) uses stable source IDs, file hashes and splitter settings. It verifies replacement vectors before activating them. A pending list lets a retry clean up an interrupted update.
- [FastAPI](app/api/routes.py) separates reader and upload keys, bounds concurrent queries and requires an audit write before returning a successful answer. A trace ID connects the response to its local record.
- [Compose](compose.yaml) runs setup and the API in sequence because embedded Qdrant locks its directory. Ollama runs on the host. The API uses one worker and a persistent embedding cache.

### Request decisions

```mermaid
flowchart TD
    Q[Question] --> G{Known greeting?}
    G -->|Yes| D[Local direct reply]
    G -->|No| K[MiniLM and BM25 top ten per list]
    K --> R[Fuse ranks and keep four chunks]
    R --> V{Qwen selects usable sentences?}
    V -->|Yes| A[Bind codes to source lines and resolve citations]
    A --> C{Labels and property checks pass?}
    C -->|Yes| B[Return selected text with sources]
    C -->|No| I[Decline and request details]
    V -->|No| T{Valid rewrite within budget?}
    T -->|Yes| K
    T -->|No| I
    R -->|Web enabled and original intent approved| F[Search fixed public phrase]
    F --> H{Web grade good?}
    H -->|Yes| W[Generate and validate web citations]
    W -->|Valid| B
    W -->|Invalid| I
    H -->|No| I
```

In the [default graph](app/rag/workflow.py), sentence selection doubles as private evidence grading. Empty selection can trigger one rewrite. For the two [approved public intents](app/rag/policy.py), enabling web search directs the graph to a fixed public query after private retrieval. Web grading and generation are separate. Web access and the extra model verifier are off by default. [Citation checks](app/rag/citations.py) establish passage membership. They cannot prove semantic support.

## Release benchmarks

| Split | Complete answers (AI review) | All required quotes | Correct refusals | False refusals | Fact Recall@4 | Citation fact recall | p50 / p95 (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Development | 38/44 | 39/44 | 14/14 | 0/44 | 97.73% | 96.97% | 2.54 / 3.88 |
| New guides | 30/36 | 30/36 | 14/24 | 1/36 | 95.83% | 93.06% | 2.83 / 4.42 |

The [new challenge](evals/RELEASE.md) held out four additional guides and 60 questions until the candidate was frozen. The system refused 14/18 unsupported questions and 0/6 ambiguous ones. The AI review counts complete answers and rejects incorrect actions. The automated quote check only measures reference text inclusion. These results support a local demo. Clarification remains unreliable.

## Development benchmarks

These historical runs compare earlier configurations. The serving graph row denotes the original Llama baseline.

[Aurevix v1.0.0](evals/README.md) has 100 synthetic questions and 114 source spans. All measurements below use **60 development cases** with 44 answerable questions, 14 expected refusals and two greetings. The 40 holdout cases use different evidence sources and were later inspected, so they are excluded from release validation. Both splits search the same ten guides.

Recall averages the fraction of required facts recovered per answerable question. Citation fact recall counts only cited passages. MRR measures how early the first complete fact appears. Better and worse count paired changes in recall. Runs were sequential on one 8 GB M2. Latencies cover the answer pipeline and exclude HTTP and offline grading.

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

### What changed the design

- **Retrieval.** Hybrid reciprocal rank fusion recovered one extra complete case, D034. The cross-encoder improved MRR but lost complete evidence on three cases and gained it on two. See [all 11 retrieval settings](evals/EXPERIMENTS.md#retrieval).
- **Latency.** The 450-character candidate used local greeting and identifier checks and skipped model grading and rewriting. Its lower median came with fewer correct refusals. Multiple changes prevent attributing the difference to fusion alone.
- **Answer quality.** For [D035](evals/README.md), the baseline retrieved all three outage facts but cited only one. The local judge accepted the incomplete answer. Across the candidate answers that judge marked 28/44 correct, while a separate unblinded AI review marked 22/44 complete. The last table uses only the latter rubric. Qwen selected sentences from fixed passages. A unit check caught three more unsupported answers but still let four through. That study informed the new release. Its measurements describe the earlier pipeline.

Sources include the [baseline report](evals/baseline.json), [experiment data](evals/experiments.json), [review data](evals/reliability/results.json) and [scoring rubric](evals/reliability/RUBRIC.md). These are development estimates on a small, repeatedly inspected dataset. They cannot establish accuracy on real tickets.

## Reproduce the results

| Goal | Command or guide | What it establishes |
|---|---|---|
| Check published numbers | `uv run --locked --offline python -m scripts.benchmark_tables` | Renders the release and historical development tables from committed aggregates. A unit test compares them to this README. |
| Check the deterministic pipeline | `bash ci/check.sh` | Validates dependencies, formatting, dataset, two development replays, offline tests and an 80% coverage floor. |
| Measure fresh inference | [Run the baseline](evals/README.md#reproduce-the-development-run) and [compare variants](evals/EXPERIMENTS.md#reproduce-locally) | Requires cached models and local Ollama. Use a clean checkout and fresh run files. Timings and model outputs may vary. |
| Inspect the fixed-answer review | [Review protocol](evals/reliability/README.md) | Exact audit regeneration requires the original local predictions. The public replay freezes dense rankings and sentence picks and exercises current downstream code. |
| Verify packaging | `bash ci/image.sh` | Builds and smoke-tests the CPU image with Docker. [CI](.github/workflows/ci.yml) publishes build inputs on successful main pushes. Deployment is manual. |

## Operating limits

Use fictional data on localhost. The small local collection is scanned per query to rebuild BM25. For larger deployments maintain an incrementally updated lexical index. Optional Pinecone retrieval stays dense-only. Shared keys grant access to the whole knowledge base. Successful questions are stored in SQLite. Optional tracing exports selected metadata and is disabled by default. A network deployment would need user identity, document-level permissions, retention controls, request limits and load testing. Multiple API processes would require moving beyond embedded Qdrant.

[Operations guide](docs/OPERATIONS.md) · [Test suite](tests) · [Engineering decisions](DECISIONS.md) · [MIT license](LICENSE)
