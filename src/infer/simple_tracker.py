from __future__ import annotations

from dataclasses import dataclass, field

from src.core.contracts import Detection, Frame, TrackState
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


def _eq_diameter(area_px: float) -> float:
    # area = pi * (d/2)^2 -> d = sqrt(4*area/pi)
    import math

    return math.sqrt(4.0 * area_px / math.pi)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


@dataclass(slots=True)
class SimpleTracker:
    iou_threshold: float = 0.3
    tracks: dict[str, TrackState] = field(default_factory=dict)
    track_boxes: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    next_id: int = 1

    def update(self, detections: list[Detection], frame: Frame) -> list[TrackState]:
        frame.validate()
        if not detections:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="tracker.update", frame_id=frame.frame_id, message="detections is empty"),
            )

        updated: list[TrackState] = []
        matched_track_ids: set[str] = set()
        for det in detections:
            if det.mask_area_px <= 0:
                raise PipelineError(
                    ErrorCode.INVALID_PROPERTY,
                    PipelineErrorContext(stage="tracker.update", frame_id=frame.frame_id, message="mask_area_px must be positive"),
                )
            track_id = self._match_track(det, matched_track_ids)
            if track_id is None:
                track_id = f"trk-{self.next_id}"
                self.next_id += 1
                birth_ts = frame.timestamp
            else:
                birth_ts = self.tracks[track_id].birth_ts
            matched_track_ids.add(track_id)
            state = TrackState(
                track_id=track_id,
                birth_ts=birth_ts,
                last_seen_ts=frame.timestamp,
                area_px=det.mask_area_px,
                eq_diameter_px=_eq_diameter(det.mask_area_px),
                state="stable",
            )
            state.validate()
            self.tracks[track_id] = state
            self.track_boxes[track_id] = det.bbox_xyxy
            updated.append(state)
        return updated

    def _match_track(self, detection: Detection, already_matched: set[str]) -> str | None:
        best_track_id: str | None = None
        best_iou = 0.0
        for track_id, bbox in self.track_boxes.items():
            if track_id in already_matched:
                continue
            score = _iou(bbox, detection.bbox_xyxy)
            if score > best_iou:
                best_iou = score
                best_track_id = track_id
        if best_track_id is None or best_iou < self.iou_threshold:
            return None
        return best_track_id
