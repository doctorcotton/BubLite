from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_dev_ps1_is_failfast_and_ordered() -> None:
    content = _read(ROOT / "scripts" / "dev.ps1")
    assert "Set-StrictMode -Version Latest" in content
    assert '$ErrorActionPreference = "Stop"' in content

    sync_idx = content.index("uv sync --group dev --group ml")
    check_idx = content.index("uv run python scripts/check_env.py")
    start_idx = content.index("uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload")
    assert sync_idx < check_idx < start_idx


def test_dev_sh_is_failfast_and_ordered() -> None:
    content = _read(ROOT / "scripts" / "dev.sh")
    assert "set -euo pipefail" in content

    sync_idx = content.index("uv sync --group dev --group ml")
    check_idx = content.index("uv run python scripts/check_env.py")
    start_idx = content.index("uv run uvicorn src.service.app:app --host 0.0.0.0 --port 8000 --reload")
    assert sync_idx < check_idx < start_idx
