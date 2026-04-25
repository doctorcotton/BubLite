from __future__ import annotations

from dataclasses import dataclass

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(slots=True)
class BenchmarkResult:
    model_name: str
    mae_count: float
    rmse_count: float
    fps: float


def validate_candidate_metrics(results: list[BenchmarkResult]) -> None:
    if not results:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="benchmark", message="no benchmark results"))
    for item in results:
        if item.fps <= 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid fps for {item.model_name}"))
        if item.mae_count < 0 or item.rmse_count < 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid error metrics for {item.model_name}"))


def score_candidates(results: list[BenchmarkResult], fps_weight: float = 0.3) -> list[tuple[str, float]]:
    validate_candidate_metrics(results)
    max_fps = max(item.fps for item in results)
    scored = []
    for item in results:
        normalized_error = (item.mae_count + item.rmse_count) / 2
        normalized_fps = item.fps / max_fps
        score = normalized_error - fps_weight * normalized_fps
        scored.append((item.model_name, score))
    scored.sort(key=lambda x: x[1])
    return scored
