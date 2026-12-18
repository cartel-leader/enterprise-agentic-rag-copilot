"""Sequential, local-only predictions for the frozen Aurevix corpus."""

import argparse
import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import httpx

from app.core.config import BASE_DIR, Settings, get_settings
from app.core.exceptions import ProviderError, VectorStoreError
from evals.dataset import KB, ROOT, load_cases


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(folder: Path) -> Settings:
    """The CLI owns its process. Remove provider overrides before importing the graph."""
    Settings.model_config["env_file"] = None
    for name in list(os.environ):
        if name.lower() in Settings.model_fields or name.startswith(
            ("LANGCHAIN_", "LANGSMITH_", "LANGFUSE_", "OTEL_")
        ):
            del os.environ[name]
    os.environ.update(
        OLLAMA_MODEL="llama3.2:3b",
        CHUNK_SIZE="900",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        LANGSMITH_TRACING="false",
        LANGCHAIN_TRACING_V2="false",
        QDRANT_PATH=str(folder / "vectors"),
        MANIFEST_PATH=str(folder / "manifest.db"),
        AUDIT_DB_PATH=str(folder / "audit.db"),
    )
    get_settings.cache_clear()
    cfg = get_settings()
    if (
        cfg.vector_backend != "qdrant"
        or cfg.llm_provider != "ollama"
        or cfg.web_enabled
        or cfg.langfuse_enabled
        or cfg.ollama_base_url != "http://127.0.0.1:11434"
    ):
        raise ValueError("Evaluation requires local-only defaults")
    return cfg


def model_info(cfg):
    with httpx.Client(base_url=cfg.ollama_base_url, timeout=5, trust_env=False) as client:
        installed = client.get("/api/tags").raise_for_status().json()["models"]
        for item in installed:
            if item["name"] == cfg.ollama_model:
                return {
                    "digest": item["digest"],
                    "ollama": client.get("/api/version").raise_for_status().json()["version"],
                }
    raise RuntimeError("Expected cached Ollama model is missing")


def fingerprint(cfg, split, cases):
    config = cfg.model_dump(
        include={
            "embedding_model",
            "embedding_revision",
            "ollama_model",
            "llm_provider",
            "llm_retries",
            "llm_timeout_seconds",
            "query_timeout_seconds",
            "vector_backend",
            "chunk_size",
            "chunk_overlap",
            "chunk_strategy",
            "top_k",
            "grading_enabled",
            "rewrite_enabled",
            "max_retries",
            "web_enabled",
            "verify_selection",
            "evidence_checks",
        }
    )
    sources = sorted((BASE_DIR / "app").rglob("*.py")) + [
        BASE_DIR / "uv.lock",
        ROOT / "dataset.py",
        ROOT / "run.py",
        ROOT / "manifest.json",
    ]
    return dict(
        split=split,
        cases=[c.id for c in cases],
        config=config,
        model=model_info(cfg),
        python=platform.python_version(),
        platform=platform.platform(),
        files={str(p.relative_to(BASE_DIR)): digest(p) for p in sources},
    )


def connect(path, spec):
    db = sqlite3.connect(path)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, spec TEXT, revision TEXT)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS predictions (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
        )
        saved = db.execute("SELECT spec FROM run WHERE id=1").fetchone()
        if saved and json.loads(saved[0]) != spec:
            raise ValueError("Run fingerprint changed. Use a new run name.")
        if not saved:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=BASE_DIR,
                text=True,
                capture_output=True,
                check=False,
            ).stdout.strip()
            db.execute("INSERT INTO run VALUES (1,?,?)", (json.dumps(spec), revision))
            db.commit()
        return db
    except Exception:
        db.close()
        raise


def predict(graph, question):
    """Only the question enters the graph. Capture retrieval before a later node clears it."""
    trace_id = uuid4().hex
    state, searches, nodes = {}, [], []
    error = None
    started = perf_counter()
    try:
        for step in graph.stream(
            {"question": question, "trace_id": trace_id}, stream_mode="updates"
        ):
            for name, update in step.items():
                nodes.append(name)
                state.update(update)
                if name == "retrieve_kb":
                    searches.append(
                        [{"id": h.chunk_id, "score": h.score} for h in update["evidence"]]
                    )
        if not state.get("source_used"):
            raise RuntimeError("Graph returned no outcome")
    except (ProviderError, VectorStoreError) as exc:
        error = type(exc).__name__
        state["model_calls"] = state.get("model_calls", []) + getattr(exc, "calls", [])
    return dict(
        trace_id=trace_id,
        latency_ms=round((perf_counter() - started) * 1000, 2),
        error=error,
        nodes=nodes,
        searches=searches,
        route=state.get("route"),
        source=state.get("source_used"),
        answer=state.get("answer"),
        attempts=state.get("attempted", []),
        calls=state.get("model_calls", []),
        citations=[c["chunk_id"] for c in state.get("citations", [])],
    )


def collect(db, graph, cases):
    for i, case in enumerate(cases, 1):
        if db.execute("SELECT 1 FROM predictions WHERE id=?", (case.id,)).fetchone():
            continue
        row = predict(graph, case.question)
        with db:
            db.execute(
                "INSERT INTO predictions VALUES (?,?)", (case.id, json.dumps(row, allow_nan=False))
            )
        print(
            f"{i}/{len(cases)} {case.id} {row['error'] or row['source']} {row['latency_ms']} ms",
            flush=True,
        )


def chunks(cfg):
    from app.services.ingestion import chunk_documents, load_file

    return chunk_documents([load_file(p)[0] for p in sorted(KB.glob("*.md"))], settings=cfg)


def execute(db, cfg, cases, extra=()):
    from app.rag.vectorstore import close_vectorstore, get_vectorstore, open_store
    from app.rag.workflow import build_graph

    with closing(open_store(cfg, create=True)) as store:
        documents = chunks(cfg) + list(extra)
        store.add_documents(documents)
        ids = {d.id for d in documents}
        if store.existing_ids(list(ids)) != ids:
            raise RuntimeError("Incomplete evaluation index")
    del store
    try:
        get_vectorstore().similarity_search("readiness check", k=1)
        collect(db, build_graph(settings=cfg), cases)
    finally:
        close_vectorstore()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--final-holdout", action="store_true")
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use a simple run name, such as baseline_v1")
    split = "holdout" if args.final_holdout else "dev"
    cases = load_cases(split, allow_holdout=args.final_holdout)
    if args.limit is not None:
        if args.final_holdout or not 1 <= args.limit <= len(cases):
            parser.error("Use --limit only for a valid development subset")
        cases = cases[: args.limit]
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = configure(Path(tmp))
        spec = fingerprint(cfg, split, cases)
        with closing(connect(results / f"{args.name}.db", spec)) as db:
            count = db.execute("SELECT count(*) FROM predictions").fetchone()[0]
            print(f"{count}/{len(cases)} saved predictions", flush=True)
            if count < len(cases):
                execute(db, cfg, cases)


if __name__ == "__main__":
    main()
