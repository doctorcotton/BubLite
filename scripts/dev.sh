#!/usr/bin/env bash
set -euo pipefail

echo "[dev] Sync dependencies with uv..."
uv sync --group dev --group ml

echo "[dev] Running environment check..."
uv run python scripts/check_env.py

echo "[dev] Starting API service..."
uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload
