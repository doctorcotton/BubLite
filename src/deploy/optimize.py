from __future__ import annotations

from dataclasses import dataclass

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(slots=True)
class OptimizeConfig:
    precision: str  # fp32/fp16/int8
    target_fps: float
    resolution: tuple[int, int]


@dataclass(slots=True)
class OptimizeReport:
    precision: str
    estimated_fps: float
    latency_ms: float
    notes: str


def optimize_runtime(config: OptimizeConfig, baseline_fps: float) -> OptimizeReport:
    if baseline_fps <= 0:
        raise PipelineError(
            ErrorCode.CONTRACT_VIOLATION,
            PipelineErrorContext(stage="deploy.optimize", message="baseline_fps must be positive"),
        )
    if config.target_fps <= 0:
        raise PipelineError(
            ErrorCode.CONTRACT_VIOLATION,
            PipelineErrorContext(stage="deploy.optimize", message="target_fps must be positive"),
        )
    w, h = config.resolution
    if w <= 0 or h <= 0:
        raise PipelineError(
            ErrorCode.CONTRACT_VIOLATION,
            PipelineErrorContext(stage="deploy.optimize", message="resolution must be positive"),
        )

    p = config.precision.lower()
    if p not in {"fp32", "fp16", "int8"}:
        raise PipelineError(
            ErrorCode.CONTRACT_VIOLATION,
            PipelineErrorContext(stage="deploy.optimize", message=f"unsupported precision: {config.precision}"),
        )

    boost = {"fp32": 1.0, "fp16": 1.35, "int8": 1.7}[p]
    estimated_fps = baseline_fps * boost
    if estimated_fps < config.target_fps:
        raise PipelineError(
            ErrorCode.PIPELINE_STAGE_FAILED,
            PipelineErrorContext(
                stage="deploy.optimize",
                message=f"estimated_fps={estimated_fps:.2f} lower than target={config.target_fps:.2f}",
            ),
        )

    latency_ms = 1000.0 / estimated_fps
    return OptimizeReport(
        precision=p,
        estimated_fps=estimated_fps,
        latency_ms=latency_ms,
        notes="quantization pass accepted",
    )
