#!/usr/bin/env bash
set -euo pipefail
export COMPOSE_DISABLE_ENV_FILE=1 QUERY_API_KEY=ci-ephemeral-only
docker compose config --quiet
image="rag-ci:${GITHUB_SHA:-stage11}"
docker build --tag "$image" .
docker run --rm --env AUDIT_DB_PATH=/tmp/audit.db --network none --read-only --tmpfs /tmp --cap-drop ALL -i "$image" python - <<'PY'
import os
from pathlib import Path
import torch
from fastapi.testclient import TestClient
from app.main import app
from app.core.config import get_settings
assert get_settings().extractive and get_settings().chunk_size == 450

assert os.getuid() == 10001
assert torch.version.cuda is None
assert not any(Path(name).exists() for name in (".env", "evals", "tests", ".git", "uploads"))
assert len(list(Path("data/sample_kb").glob("*.md"))) == 10
with TestClient(app) as client:
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/query", json={"question":"hello"}).status_code == 401
print("Offline image smoke checks passed")
PY
