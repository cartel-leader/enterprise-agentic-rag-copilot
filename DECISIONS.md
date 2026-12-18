# Engineering decisions

## 001 — Use Python 3.11

The Docker image used 3.11 while the setup guide suggested 3.10. Keeping one minor version makes dependency problems easier to reproduce. The project accepts patch updates within 3.11. Before moving to another minor version, check that PyTorch wheels are available and run the smoke suite in a clean environment.

## 002 — Resolve dependencies once

A fresh install could previously change the text splitter or its dependencies without a change to the application. That complicates comparisons between retrieval experiments.

Keep direct dependencies in `pyproject.toml` and commit `uv.lock`. Docker and pip users still need the requirements files, so regenerate both exports when the lock changes. The extra files are a maintenance cost. Verify them with a clean pip install whenever dependencies change.

The lock covers Python packages. A reproducible retrieval experiment will also need the embedding model revision, document versions and splitter settings.

## 003 — Start with offline checks

A run of the ingestion script can modify a remote index. For quick feedback, test the local steps directly. Load a document, split it, then check that every chunk matches the source at its recorded offset. This catches broken provenance without a database or a model call.

Use Ruff for formatting and linting. Defer strict type checking until the graph has defined contracts for citations and provider responses. The smoke suite checks which labels the router and grader accept. Whether a model chooses the right label needs a separate evaluation.

## 004 — Keep retrieval local by default

A contributor should be able to test a VPN lookup without a cloud account. Embedded Qdrant stores vectors and source metadata on disk. It takes an exclusive lock on the directory, so stop the app before running a separate import. Revisit server mode if we need multiple workers. The Pinecone adapter stays available for existing managed deployments with verified model tags.

## 005 — Check the embedding space on open

Two models can both return 384 numbers and disagree about which documents are closest. Pin the MiniLM revision, measure the output length once on startup of the store and check model identity, revision, size and distance against the collection. This also rejects older indexes with no model record. A new collection and a fresh import cost more time than guessing the provenance of old vectors.

## 006 — Provision separately

The old query path could delete a whole Pinecone index after a dimension change. Only the provisioning command can request creation. A missing collection during retrieval raises an error. No code path needs permission to delete an index. Keep the previous collection available until retrieval checks pass on its replacement.

## 007 — Identify documents separately from their contents

A policy keeps its source ID when someone corrects a paragraph. SHA-256 identifies the file version. The chunk UUID includes the source, version, splitter settings, page and position. Identical imports can reuse vectors. Editing a single line changes the version for the entire document, so large files can be expensive to update.

## 008 — Keep the existing splitter as a baseline

Recursive splitting uses 900 characters with up to 120 characters of overlap. The optional section strategy keeps Markdown headings separate. It may separate useful facts too, so compare both on the same questions before changing the default. Offsets refer to extracted text within a page.

## 009 — Record pending work in SQLite

SQLite and the vector store cannot commit together. Before an upsert, record which new IDs can be discarded. Verify the replacement IDs, then switch the active list and mark the old IDs for removal in one SQLite write. The retriever hides pending IDs. A retry finishes cleanup after an interruption. This trades extra reads and a single-writer constraint for recoverable updates. Only explicit pruning retires a missing source.

## 010 — Run inference locally by default

Ollama runs local inference with an injectable test double. Use `OLLAMA_NO_CLOUD=1 ollama serve` to serve the cached model. Validate structured responses with Pydantic before routing. Each node shares one retry budget across transient failures and invalid output. Disable nested SDK retries to keep the call count predictable. A retrieval rewrite has its own budget because it changes the search query. Record token counts per attempt when available and leave missing counts unknown.

## 011 — Keep private retries local

**When can a question trigger web search?** Only after private retrieval fails and a rewrite is exhausted or rejected. Web search must be enabled and the original question must match an approved public question. Only a fixed search phrase leaves the app.

**Why keep a score and a grade?** A score ranks similar passages. The grade asks whether those passages actually contain an answer.

**Why use short evidence labels?** A small model can select E1 more easily than copy a UUID. Resolve labels against the current passages and return the original IDs. Empty or unknown labels cause abstention. Checking whether a claim follows from a passage is a separate evaluation.

**What happens on timeout?** Return a timeout error. An outstanding call may still finish, so limit concurrent calls and keep failed dependencies separate from weak evidence.

## 012 — Test the path a request takes

**Why script model responses?** They let us reproduce a bad rewrite or a missing citation on demand. The graph tests check the order of the steps, including when search must be skipped.

**Why test concurrent requests?** A VPN answer could cite an MFA document if two requests shared state. The test pauses both requests inside retrieval so they overlap every time.

**What does the 80% check measure?** It counts executed lines and branches in the application. We check answer quality separately. Local model tests are optional so a fresh checkout can run the offline suite without model weights.

## 013 — Trace the execution path without exporting document text

The graph state contains private questions, evidence and generated text. Create explicit Langfuse observations for executed nodes and individual inference attempts. Allow only selected metadata through the adapter. Web search uses URLs as evidence IDs, so fingerprint IDs before export. This preserves comparisons across retries but makes it harder to diagnose an incorrect answer from the dashboard alone. Fingerprints are linkable and do not guarantee anonymity.

Generate the trace ID locally so callers can match a successful response to SQLite even when export is disabled. Copy the request context into each worker and reset it when the observation ends. A worker can finish after the caller times out. Its generation still belongs to the original request.

Keep export off by default and isolate the SDK from other OpenTelemetry instrumentation. A tracing failure can lose diagnostic information but should never trigger a model retry or replace a query error. Check the exported span hierarchy and privacy boundary in memory to keep tests independent of hosted services.

## 014 — Keep the query contract separate from graph state

Expose a typed answer and citations through FastAPI. Graph state also contains raw evidence, attempted queries and internal bookkeeping. Explicit response fields prevent a new internal field from silently becoming part of the public contract. Generate the trace ID before validation so failures can be correlated even when the graph never starts. Send stable error codes without echoing rejected input or upstream error details.

Both query paths require the same reader key. Uploads require an independent writer key. The shared-key design keeps local use simple but cannot identify individual callers or enforce document permissions. Keep the app on loopback until deployment provides the appropriate identity and network controls.

## 015 — Distinguish liveness, readiness and capacity

A model outage should not trigger an API restart. Liveness answers without touching dependencies. Readiness checks the local model metadata, exercises retrieval against visible chunks and tests an audit database write lock. The first search may load MiniLM. Share one pending check and cache the outcome for five seconds to limit probe work. This delays detection and recovery by up to the cache interval. For optional remote services, report configuration only to avoid spending quota.

Admit two concurrent queries per process by default on the 8 GB development machine. Tune this starting limit with load tests. Reject excess work with 429. Keep the separate four-worker bound because a timed-out background call may outlive its query. Use one API process for embedded Qdrant.

## 016 — Require an audit record for successful answers

An admitted query records its trace ID, status and time spent preparing the response. Keep successful questions in the existing local audit table. Omit questions and raw exceptions for failed queries. Older rows keep unknown status and latency as NULL. If a successful answer cannot be audited, return 503. If the query already failed, preserve that failure. This policy makes SQLite a required dependency. Optional observability exports remain best effort.

## 017 — Keep inference native on the 8 GB development Mac

Ollama stays on macOS to use the existing model cache and Metal. The Linux API uses CPU-only PyTorch wheels for MiniLM on ARM64 and x86-64. Pin those URLs in the resolver so the hash-checked pip export selects the correct wheels. This adds two URLs to maintain during upgrades. The tested target is Linux ARM64.

Native clients use loopback. The container uses the Docker host alias. Both readiness and inference accept only these two configured origins. Bind the published API to Mac loopback and keep Ollama on host loopback. This requires a runtime that can route the host alias to the Mac. The setup was exercised with Colima.

## 018 — Separate setup from serving

A single image supplies a short-lived setup process and a single-worker API. Wait for successful setup before starting the API because two processes cannot open the same embedded Qdrant directory. Setup validates the collection and uses the existing incremental indexer. It loads the model to validate the embedding space even on an unchanged import. The API can then use its cached copy offline. A cold start costs extra time, but the processes do not hold model weights in memory together.

Keep the collection, manifest and audit database in one named volume and the replaceable embedding cache in another. Mount temporary uploads in memory. Both services run with an unprivileged UID, a read-only root filesystem and a memory cap. A strict build allowlist keeps local databases, credentials and unrelated files out of the image. Add new bundled documents to both the allowlist and setup explicitly.

## 019 — Label source facts independently of chunking

A change in chunk size, overlap or strategy changes chunk IDs. Label each required fact with a stable name, file, section and exact quotation. Resolve its character offsets against the file version before mapping it to chunks. Reject missing, duplicated or moved evidence. An identifier distractor and its correct counterpart may appear in one chunk. Preserve the distinction at the fact level.

The ten guides are intentionally fictional. Error codes with similar digits test precision and missing policy details test abstention. Structural validation cannot establish semantic correctness.

## 020 — Reserve topics for a final evaluation

Use 60 development questions and 40 held-out questions backed by disjoint sets of guides. Both runs search the same full corpus. Keep the questions and answers outside deployment and require an explicit opt-in to load holdout cases for inference. Record file checksums so accidental edits break validation. This public split depends on experiment discipline. Its topic mix differs from development, and public search and greeting cases are development checks only. Report these limits alongside future metrics.

## 021 — Save each prediction before evaluating it

Run the application graph sequentially against a temporary local index. Only the question and a trace ID enter the graph. Capture each ranking before a refusal can clear the evidence. Commit each completed case to SQLite so a laptop can resume after interruption. Reject changes to the case list, source fingerprints, model digest and settings on resume. A recorded service failure stays in the run, which prevents selective retries from hiding failures.

## 022 — Measure evidence coverage and answer quality separately

A fact can cross a chunk boundary. Track the union of retrieved source offsets for each required fact and count it once when complete. This lets us compare different splitters against the same labels. It can miss equivalent wording elsewhere in the corpus and cannot show whether the model used the passage correctly.

Run support and reference checks separately after generation. Reusing the same local model fits the laptop and avoids transmitting text, but the model can repeat its own mistakes. Publish judge estimates with sample sizes and inspect suspicious examples before using them for model selection. Keep the raw responses and trace IDs local.

## 023 — Compare ranked evidence before changing the answer graph

Run each retrieval variant over isolated indexes and score the same versioned facts. Check dense rankings against the actual Qdrant control. Compare the first search across systems so a later rewrite cannot change the comparison. Separate per-case gains and losses from average recall. Reranking moved useful evidence earlier on average while losing complete evidence on three cases. The additional CPU cost and missed facts argue against enabling it by default.

## 024 — Reuse shared decisions and identify simulated branches

When the first KB grade is weak, removing rewriting with web disabled forces a refusal. Replay that edge with the recorded prefix. Isolate grading by keeping rewriting off in both branches. Reuse generation for unchanged prompts and run the plain generator for previously rejected evidence. Logical model calls can be counted for a replayed path. Use independently timed runs for end-to-end latency. A synthetic web fixture tests the allowed branch without sending user content to an external service.

## 025 — Require useful answers alongside correct refusals

Check both how often unsupported questions are refused and how often answerable questions are blocked. The strict local verifier refused every unsupported case and 42 of 44 answerable cases. A bounded deletion pass did not restore enough useful answers. Keep these experiments outside the serving graph. The same small model also judged its own responses, so inspect disagreements before treating a difference as a gain.

## 026 — Separate the evaluator from the answer graph

The earlier model judge and assisted review disagreed on 20 of 44 candidate decisions. Keep the two estimates separate and use model grades for diagnosis. The regression checks use repeatable local decisions and require no inference credential.

## 027 — Keep extraction and unit checks experimental

On fixed development rankings, selecting source sentences improved citation coverage. The model still combined a cause with the wrong remedy and selected update frequency for a resolution question. An extra Boolean check rejected all proposed answers. The lightweight units rule improved refusal recall but cannot verify the requested meaning. Preserve the existing serving configuration until an end-to-end candidate run justifies a change.

## 028 — Replay development decisions in CI

Keep dense top-ten positions, sentence picks and expected output digests in a versioned fixture. Recompute BM25, fusion and downstream checks against the frozen corpus. Validate case membership and denominators so dropping a hard case cannot improve the score. Live local model tests remain separate. Reserve the holdout for a frozen configuration.

## 029 — Deliver tested build inputs

Run the Docker job only after the offline gates pass. Use a read-only GitHub token and publish a one-day archive with a checksum on main pushes. This avoids storing large model images and keeps deployment credentials out of CI. The checksum detects transfer errors and does not authenticate the publisher.

## 030 — Publish separate comparisons with executable tables

A first-search result with 900-character chunks, an end-to-end candidate with 450-character chunks and a sentence-selection replay answer different questions. Keep the ranking, timing and fixed-evidence comparisons separate. Show paired retrieval changes and both refusal counts so that a high average cannot hide a lost case or a policy that declines every question.

Render the README tables from the committed development aggregates and check the rendered text in the offline suite. A change in cohort size or failed cases requires reviewing the comparison. This adds a maintenance step when the dataset changes. Matching tables establish consistency with the saved reports. Estimating generalization still requires freezing the system and evaluating a separate split.

## 031 — Select source sentences in the local graph

Promote Qwen3 4B on the development gates recorded in the [protocol](evals/PROTOCOL.md). Use hybrid Qdrant retrieval with lexical ranking over visible payloads and a 450-character chunk layout. Keep one bounded structured rewrite and independently graded public fallback. The local scan costs time and memory proportional to collection size. Pinecone remains dense. Llama 3.2 3B remains selectable for the original model-routed graph.

## 032 — Check the requested property before serving an extract

The model chooses numbered sentences. Python checks evidence membership, identifier context, units and a limited set of requested properties. A second model verdict accepted every proposed extract in the pilot, so leave it disabled. Exact checks can reject a valid paraphrase and cannot infer an omitted subject. The [release challenge](evals/RELEASE.md) found that all six ambiguous cases still failed. Require a new study before any claim of safe unattended deployment.

## 033 — Reserve new questions after inspecting the original holdout

Freeze the candidate, then reserve questions about additional sources and keep the previous guides as distractors. Report exact quote coverage separately from an AI-assisted review with answer fingerprints. The public questions are now inspected. Preserve failures in the denominator and use a new split for subsequent tuning cycles.
