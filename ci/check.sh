#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
uv lock --check
uv sync --locked --group dev
export UV_OFFLINE=1
uv export --locked --no-dev --no-emit-project --no-header | diff -u <(tail -n +3 requirements.txt) -
uv export --locked --group dev --no-emit-project --no-header | diff -u <(tail -n +3 requirements-dev.txt) -
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m scripts.validate_dataset
uv run --locked python -m evals.regression
uv run --locked python -m evals.replay_release
uv run --locked pytest -q -m "not live" --cov=app --cov=evals --cov-branch --cov-report=term-missing --cov-fail-under=80
