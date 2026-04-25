from __future__ import annotations

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from .benchmark_trainers import BenchmarkResult, score_candidates


def select_best_model(
    results: list[BenchmarkResult],
    max_mae: float,
    min_fps: float,
    min_mask_iou: float | None = None,
    max_duplicate_rate: float | None = None,
    max_diameter_mae_mm: float | None = None,
    max_size_distribution_distance: float | None = None,
) -> BenchmarkResult:
    if max_mae <= 0 or min_fps <= 0:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="model.selection", message="max_mae and min_fps must be positive"))
    if min_mask_iou is not None and not (0.0 <= min_mask_iou <= 1.0):
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="model.selection", message="min_mask_iou must be in [0, 1]"))
    if max_duplicate_rate is not None and not (0.0 <= max_duplicate_rate <= 1.0):
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="model.selection", message="max_duplicate_rate must be in [0, 1]"))
    if max_diameter_mae_mm is not None and max_diameter_mae_mm < 0:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="model.selection", message="max_diameter_mae_mm must be >= 0"))
    if max_size_distribution_distance is not None and max_size_distribution_distance < 0:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="model.selection", message="max_size_distribution_distance must be >= 0"))

    feasible = [
        r
        for r in results
        if r.mae_count <= max_mae
        and r.fps >= min_fps
        and (min_mask_iou is None or (r.mask_iou is not None and r.mask_iou >= min_mask_iou))
        and (max_duplicate_rate is None or (r.duplicate_rate is not None and r.duplicate_rate <= max_duplicate_rate))
        and (max_diameter_mae_mm is None or (r.diameter_mae_mm is not None and r.diameter_mae_mm <= max_diameter_mae_mm))
        and (max_size_distribution_distance is None or (r.size_distribution_distance is not None and r.size_distribution_distance <= max_size_distribution_distance))
    ]
    if not feasible:
        raise PipelineError(ErrorCode.PIPELINE_STAGE_FAILED, PipelineErrorContext(stage="model.selection", message="no candidate satisfies deployment constraints"))

    ranked = score_candidates(feasible)
    best_name = ranked[0][0]
    for item in feasible:
        if item.model_name == best_name:
            return item
    raise PipelineError(ErrorCode.PIPELINE_STAGE_FAILED, PipelineErrorContext(stage="model.selection", message="internal ranking inconsistency"))
