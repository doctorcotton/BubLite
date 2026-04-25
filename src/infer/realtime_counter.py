from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from src.core.contracts import Calibration, Event, Frame, TrackState
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.infer.overlap_refine import split_large_track


@dataclass(slots=True)
class CounterConfig:
    split_threshold_area_px: float = 500.0
    histogram_bins: tuple[float, ...] = (0, 20, 40, 80, 160, 320, 640, 1280)


@dataclass(slots=True)
class RealtimeCounter:
    config: CounterConfig = field(default_factory=CounterConfig)
    seen_ids: set[str] = field(default_factory=set)
    calibration_lookup: Callable[[str, str | None], Calibration | None] | None = None

    def process_tracks(self, frame: Frame, tracks: list[TrackState]) -> list[Event]:
        frame.validate()
        if not tracks:
            raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="counter", frame_id=frame.frame_id, message="tracks is empty"))

        refined_tracks: list[TrackState] = []
        for track in tracks:
            track.validate()
            refined_tracks.extend(split_large_track(track, self.config.split_threshold_area_px))

        total_count = len(refined_tracks)
        new_ids = [t.track_id for t in refined_tracks if t.track_id not in self.seen_ids]
        self.seen_ids.update(new_ids)

        size_histogram = self._build_histogram([t.eq_diameter_px for t in refined_tracks])
        lifetimes = [t.lifetime_ms for t in refined_tracks]
        avg_lifetime = sum(lifetimes) / len(lifetimes)
        p95_lifetime = sorted(lifetimes)[math.ceil(len(lifetimes) * 0.95) - 1]
        calibration = self._get_calibration(frame)
        bubbles = [self._build_bubble_property(item, calibration) for item in refined_tracks]
        calibrated = calibration is not None
        calibration_id = calibration.calibration_id if calibration is not None else None

        count_event = Event("count.update", {"frame_id": frame.frame_id, "timestamp": frame.timestamp, "total_count": total_count, "count_delta": len(new_ids)})
        count_event.validate_required({"frame_id", "timestamp", "total_count", "count_delta"})

        prop_event = Event(
            "bubble.property.update",
            {
                "frame_id": frame.frame_id,
                "size_histogram": size_histogram,
                "avg_lifetime_ms": avg_lifetime,
                "p95_lifetime_ms": p95_lifetime,
                "birth_rate": len(new_ids),
                "death_rate": 0,
                "calibrated": calibrated,
                "calibration_id": calibration_id,
                "bubbles": bubbles,
            },
        )
        prop_event.validate_required({"frame_id", "size_histogram", "avg_lifetime_ms", "p95_lifetime_ms", "birth_rate", "death_rate", "calibrated", "calibration_id", "bubbles"})

        events = [count_event, prop_event]
        for item in refined_tracks:
            if item.state in {"disappeared", "ended"}:
                end_event = Event("bubble.lifecycle.end", {"track_id": item.track_id, "lifetime_ms": item.lifetime_ms, "parent_track_id": item.parent_track_id})
                end_event.validate_required({"track_id", "lifetime_ms"})
                events.append(end_event)

        return events

    def _get_calibration(self, frame: Frame) -> Calibration | None:
        if self.calibration_lookup is None:
            return None
        calibration = self.calibration_lookup(frame.source_id, frame.session_id)
        if calibration is not None:
            calibration.validate()
        return calibration

    def _build_bubble_property(self, track: TrackState, calibration: Calibration | None) -> dict:
        item = {
            "track_id": track.track_id,
            "area_px": track.area_px,
            "eq_diameter_px": track.eq_diameter_px,
            "area_mm2": None,
            "eq_diameter_mm": None,
            "calibrated": False,
            "calibration_id": None,
            "state": track.state,
            "parent_track_id": track.parent_track_id,
        }
        if calibration is None:
            return item
        item["area_mm2"] = calibration.area_px_to_mm2(track.area_px)
        item["eq_diameter_mm"] = calibration.length_px_to_mm(track.eq_diameter_px)
        item["calibrated"] = True
        item["calibration_id"] = calibration.calibration_id
        return item

    def _build_histogram(self, diameters: list[float]) -> list[dict[str, float | int]]:
        if not diameters:
            raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="counter.histogram", message="diameters is empty"))
        bins = self.config.histogram_bins
        hist = [{"left": bins[i], "right": bins[i + 1], "count": 0} for i in range(len(bins) - 1)]
        for d in diameters:
            if d <= 0:
                raise PipelineError(ErrorCode.INVALID_PROPERTY, PipelineErrorContext(stage="counter.histogram", message="diameter must be > 0"))
            for idx, item in enumerate(hist):
                if item["left"] <= d < item["right"]:
                    hist[idx]["count"] += 1
                    break
        return hist
