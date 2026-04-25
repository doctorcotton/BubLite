Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "[dev] Sync dependencies with uv..."
uv sync --group dev --group ml

Write-Host "[dev] Running environment check..."
uv run python scripts/check_env.py

Write-Host "[dev] Starting API service..."
uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload
