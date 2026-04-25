from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(slots=True)
class Frame:
    frame_id: int
    timestamp: float
    source_id: str
    image: Any

    def validate(self) -> None:
        if self.frame_id < 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="frame.validate", frame_id=self.frame_id, message="frame_id must be >= 0"))
        if not self.source_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="frame.validate", frame_id=self.frame_id, message="source_id is required"))


@dataclass(slots=True)
class Detection:
    detection_id: str
    score: float
    bbox_xyxy: tuple[float, float, float, float]
    mask_area_px: float


@dataclass(slots=True)
class TrackState:
    track_id: str
    birth_ts: float
    last_seen_ts: float
    area_px: float
    eq_diameter_px: float
    state: str
    parent_track_id: str | None = None

    @property
    def lifetime_ms(self) -> float:
        return (self.last_seen_ts - self.birth_ts) * 1000.0

    def validate(self) -> None:
        if self.eq_diameter_px <= 0 or self.area_px <= 0:
            raise PipelineError(ErrorCode.INVALID_PROPERTY, PipelineErrorContext(stage="track.validate", message="area/diameter must be positive"))
        if self.lifetime_ms < 0:
            raise PipelineError(ErrorCode.INVALID_PROPERTY, PipelineErrorContext(stage="track.validate", message="lifetime must be non-negative"))


@dataclass(slots=True)
class Event:
    event_type: str
    payload: dict[str, Any] = field(default_factory=dict)

    def validate_required(self, required: set[str]) -> None:
        missing = sorted(required.difference(self.payload.keys()))
        if missing:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="event.validate", message=f"missing required fields: {','.join(missing)}"))
