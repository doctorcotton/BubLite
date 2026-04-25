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


def mask_iou(pred_mask: list[list[bool]], gt_mask: list[list[bool]]) -> float:
    _validate_mask_pair(pred_mask, gt_mask)
    intersection = 0
    union = 0
    for pred_row, gt_row in zip(pred_mask, gt_mask):
        for pred, gt in zip(pred_row, gt_row):
            if pred and gt:
                intersection += 1
            if pred or gt:
                union += 1
    if union == 0:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="eval.mask_iou", message="mask union is empty"))
    return intersection / union


def size_distribution_distance(pred_hist: list[float], gt_hist: list[float]) -> float:
    _validate(pred_hist, gt_hist)
    pred_total = sum(pred_hist)
    gt_total = sum(gt_hist)
    if pred_total <= 0 or gt_total <= 0:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="eval.size_distribution", message="histogram totals must be positive"))
    return sum(abs((p / pred_total) - (g / gt_total)) for p, g in zip(pred_hist, gt_hist)) / 2.0


def _validate(pred: list[float], gt: list[float]) -> None:
    if not pred or not gt:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="eval.metrics", message="pred/gt must not be empty"))
    if len(pred) != len(gt):
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="eval.metrics", message="pred/gt length mismatch"))


def _validate_mask_pair(pred_mask: list[list[bool]], gt_mask: list[list[bool]]) -> None:
    if not pred_mask or not gt_mask:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="eval.mask_iou", message="masks must not be empty"))
    if len(pred_mask) != len(gt_mask):
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="eval.mask_iou", message="mask row count mismatch"))
    for pred_row, gt_row in zip(pred_mask, gt_mask):
        if len(pred_row) != len(gt_row):
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="eval.mask_iou", message="mask column count mismatch"))
