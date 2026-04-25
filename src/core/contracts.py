from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from .errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(slots=True)
class Frame:
    frame_id: int
    timestamp: float
    source_id: str
    image: Any
    session_id: str | None = None

    def validate(self) -> None:
        if self.frame_id < 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="frame.validate", frame_id=self.frame_id, message="frame_id must be >= 0"))
        if not self.source_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="frame.validate", frame_id=self.frame_id, message="source_id is required"))
        if self.session_id is not None and not self.session_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="frame.validate", frame_id=self.frame_id, message="session_id must be non-empty when set"))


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


@dataclass(slots=True)
class Calibration:
    calibration_id: str
    source_id: str
    image_frame_id: int
    point_a_px: tuple[float, float]
    point_b_px: tuple[float, float]
    known_length_mm: float
    px_per_unit: float
    unit: str = "mm"
    session_id: str | None = None
    created_at: str | None = None

    @classmethod
    def from_points(
        cls,
        *,
        calibration_id: str,
        source_id: str,
        image_frame_id: int,
        point_a_px: tuple[float, float],
        point_b_px: tuple[float, float],
        known_length_mm: float,
        session_id: str | None = None,
        created_at: str | None = None,
    ) -> "Calibration":
        pixel_length = _pixel_distance(point_a_px, point_b_px)
        if known_length_mm <= 0:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="calibration.create", frame_id=image_frame_id, source_id=source_id, message="known_length_mm must be positive"),
            )
        return cls(
            calibration_id=calibration_id,
            source_id=source_id,
            image_frame_id=image_frame_id,
            point_a_px=point_a_px,
            point_b_px=point_b_px,
            known_length_mm=known_length_mm,
            px_per_unit=pixel_length / known_length_mm,
            unit="mm",
            session_id=session_id,
            created_at=created_at,
        )

    def validate(self) -> None:
        if not self.calibration_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.validate", message="calibration_id is required"))
        if not self.source_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.validate", message="source_id is required"))
        if self.session_id is not None and not self.session_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.validate", source_id=self.source_id, message="session_id must be non-empty when set"))
        if self.image_frame_id < 0:
            raise PipelineError(ErrorCode.BAD_FRAME, PipelineErrorContext(stage="calibration.validate", source_id=self.source_id, frame_id=self.image_frame_id, message="image_frame_id must be >= 0"))
        if self.unit != "mm":
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.validate", source_id=self.source_id, message="only mm unit is supported in v1"))
        if self.known_length_mm <= 0 or self.px_per_unit <= 0:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.validate", source_id=self.source_id, frame_id=self.image_frame_id, message="known length and px_per_unit must be positive"))
        _pixel_distance(self.point_a_px, self.point_b_px)

    def area_px_to_mm2(self, area_px: float) -> float:
        self.validate()
        if area_px <= 0:
            raise PipelineError(ErrorCode.INVALID_PROPERTY, PipelineErrorContext(stage="calibration.area", source_id=self.source_id, message="area_px must be positive"))
        return area_px / (self.px_per_unit * self.px_per_unit)

    def length_px_to_mm(self, length_px: float) -> float:
        self.validate()
        if length_px <= 0:
            raise PipelineError(ErrorCode.INVALID_PROPERTY, PipelineErrorContext(stage="calibration.length", source_id=self.source_id, message="length_px must be positive"))
        return length_px / self.px_per_unit


def _pixel_distance(point_a_px: tuple[float, float], point_b_px: tuple[float, float]) -> float:
    ax, ay = _validate_point(point_a_px, "point_a_px")
    bx, by = _validate_point(point_b_px, "point_b_px")
    distance = math.hypot(bx - ax, by - ay)
    if distance <= 0:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.points", message="calibration points must not overlap"))
    return distance


def _validate_point(point: tuple[float, float], name: str) -> tuple[float, float]:
    if len(point) != 2:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.points", message=f"{name} must contain two values"))
    x = float(point[0])
    y = float(point[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.points", message=f"{name} values must be finite"))
    return x, y
