from __future__ import annotations

from dataclasses import dataclass, field

from src.core.contracts import Detection, Frame, TrackState
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


def _eq_diameter(area_px: float) -> float:
    # area = pi * (d/2)^2 -> d = sqrt(4*area/pi)
    import math

    return math.sqrt(4.0 * area_px / math.pi)


@dataclass(slots=True)
class SimpleTracker:
    iou_threshold: float = 0.3
    tracks: dict[str, TrackState] = field(default_factory=dict)
    next_id: int = 1

    def update(self, detections: list[Detection], frame: Frame) -> list[TrackState]:
        frame.validate()
        if not detections:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="tracker.update", frame_id=frame.frame_id, message="detections is empty"),
            )

        updated: list[TrackState] = []
        for det in detections:
            if det.mask_area_px <= 0:
                raise PipelineError(
                    ErrorCode.INVALID_PROPERTY,
                    PipelineErrorContext(stage="tracker.update", frame_id=frame.frame_id, message="mask_area_px must be positive"),
                )
            track_id = f"trk-{self.next_id}"
            self.next_id += 1
            state = TrackState(
                track_id=track_id,
                birth_ts=frame.timestamp,
                last_seen_ts=frame.timestamp,
                area_px=det.mask_area_px,
                eq_diameter_px=_eq_diameter(det.mask_area_px),
                state="stable",
            )
            state.validate()
            self.tracks[track_id] = state
            updated.append(state)
        return updated
