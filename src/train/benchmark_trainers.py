from __future__ import annotations

from dataclasses import dataclass

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(slots=True)
class BenchmarkResult:
    model_name: str
    mae_count: float
    rmse_count: float
    fps: float
    mask_iou: float | None = None
    duplicate_rate: float | None = None
    diameter_mae_mm: float | None = None
    size_distribution_distance: float | None = None


def validate_candidate_metrics(results: list[BenchmarkResult]) -> None:
    if not results:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="benchmark", message="no benchmark results"))
    for item in results:
        if item.fps <= 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid fps for {item.model_name}"))
        if item.mae_count < 0 or item.rmse_count < 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid error metrics for {item.model_name}"))
        if item.mask_iou is not None and not (0.0 <= item.mask_iou <= 1.0):
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid mask_iou for {item.model_name}"))
        if item.duplicate_rate is not None and not (0.0 <= item.duplicate_rate <= 1.0):
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid duplicate_rate for {item.model_name}"))
        if item.diameter_mae_mm is not None and item.diameter_mae_mm < 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid diameter_mae_mm for {item.model_name}"))
        if item.size_distribution_distance is not None and item.size_distribution_distance < 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="benchmark", message=f"invalid size_distribution_distance for {item.model_name}"))


def score_candidates(results: list[BenchmarkResult], fps_weight: float = 0.3) -> list[tuple[str, float]]:
    validate_candidate_metrics(results)
    max_fps = max(item.fps for item in results)
    scored = []
    for item in results:
        normalized_error = (item.mae_count + item.rmse_count) / 2
        normalized_fps = item.fps / max_fps
        mask_penalty = 0.0 if item.mask_iou is None else 1.0 - item.mask_iou
        duplicate_penalty = item.duplicate_rate or 0.0
        diameter_penalty = item.diameter_mae_mm or 0.0
        distribution_penalty = item.size_distribution_distance or 0.0
        score = normalized_error + mask_penalty + duplicate_penalty + diameter_penalty + distribution_penalty - fps_weight * normalized_fps
        scored.append((item.model_name, score))
    scored.sort(key=lambda x: x[1])
    return scored
