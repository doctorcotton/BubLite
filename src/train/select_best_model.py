from __future__ import annotations

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from .benchmark_trainers import BenchmarkResult, score_candidates


def select_best_model(results: list[BenchmarkResult], max_mae: float, min_fps: float) -> BenchmarkResult:
    if max_mae <= 0 or min_fps <= 0:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="model.selection", message="max_mae and min_fps must be positive"))

    feasible = [r for r in results if r.mae_count <= max_mae and r.fps >= min_fps]
    if not feasible:
        raise PipelineError(ErrorCode.PIPELINE_STAGE_FAILED, PipelineErrorContext(stage="model.selection", message="no candidate satisfies deployment constraints"))

    ranked = score_candidates(feasible)
    best_name = ranked[0][0]
    for item in feasible:
        if item.model_name == best_name:
            return item
    raise PipelineError(ErrorCode.PIPELINE_STAGE_FAILED, PipelineErrorContext(stage="model.selection", message="internal ranking inconsistency"))
