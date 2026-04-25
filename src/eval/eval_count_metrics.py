from __future__ import annotations

import math

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


def mae(pred: list[float], gt: list[float]) -> float:
    _validate(pred, gt)
    return sum(abs(p - g) for p, g in zip(pred, gt)) / len(pred)


def rmse(pred: list[float], gt: list[float]) -> float:
    _validate(pred, gt)
    return math.sqrt(sum((p - g) ** 2 for p, g in zip(pred, gt)) / len(pred))


def duplicate_rate(pred_ids: list[str]) -> float:
    if not pred_ids:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="eval.duplicate_rate", message="pred_ids is empty"))
    dup = len(pred_ids) - len(set(pred_ids))
    return dup / len(pred_ids)


def _validate(pred: list[float], gt: list[float]) -> None:
    if not pred or not gt:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="eval.metrics", message="pred/gt must not be empty"))
    if len(pred) != len(gt):
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="eval.metrics", message="pred/gt length mismatch"))
