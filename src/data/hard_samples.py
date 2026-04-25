from __future__ import annotations

from dataclasses import asdict, dataclass, field

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(slots=True)
class HardSample:
    source_id: str
    frame_id: int
    reason: str
    score: float | None = None
    review_status: str = "pending"
    usable_for_training: bool = False

    def validate(self) -> None:
        if not self.source_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="hard_sample.validate", frame_id=self.frame_id, message="source_id is required"))
        if self.frame_id < 0:
            raise PipelineError(ErrorCode.BAD_FRAME, PipelineErrorContext(stage="hard_sample.validate", source_id=self.source_id, frame_id=self.frame_id, message="frame_id must be >= 0"))
        if not self.reason:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="hard_sample.validate", source_id=self.source_id, frame_id=self.frame_id, message="reason is required"))
        if self.score is not None and not (0.0 <= self.score <= 1.0):
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="hard_sample.validate", source_id=self.source_id, frame_id=self.frame_id, message="score must be in [0, 1] when set"))
        if self.review_status != "pending":
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="hard_sample.validate", source_id=self.source_id, frame_id=self.frame_id, message="new hard samples must be pending review"))
        if self.usable_for_training:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="hard_sample.validate", source_id=self.source_id, frame_id=self.frame_id, message="new hard samples cannot be training-ready before review"))


@dataclass(slots=True)
class HardSamplePool:
    items: list[HardSample] = field(default_factory=list)

    def add(self, sample: HardSample) -> None:
        sample.validate()
        self.items.append(sample)

    def list_pending(self) -> list[dict]:
        return [asdict(item) for item in self.items if item.review_status == "pending"]
