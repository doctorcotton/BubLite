from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ErrorCode(str, Enum):
    EMPTY_INPUT = "EMPTY_INPUT"
    BAD_FRAME = "BAD_FRAME"
    DECODE_FAILED = "DECODE_FAILED"
    CONTRACT_VIOLATION = "CONTRACT_VIOLATION"
    TRACK_BROKEN = "TRACK_BROKEN"
    SPLIT_CONFLICT = "SPLIT_CONFLICT"
    INVALID_PROPERTY = "INVALID_PROPERTY"
    PIPELINE_STAGE_FAILED = "PIPELINE_STAGE_FAILED"


@dataclass(slots=True)
class PipelineErrorContext:
    stage: str
    message: str
    frame_id: int | None = None
    source_id: str | None = None


class PipelineError(RuntimeError):
    def __init__(self, code: ErrorCode, ctx: PipelineErrorContext):
        self.code = code
        self.ctx = ctx
        super().__init__(f"[{code}] stage={ctx.stage} frame_id={ctx.frame_id} {ctx.message}")
