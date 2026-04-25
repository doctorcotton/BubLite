from __future__ import annotations

from src.core.contracts import TrackState
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


def split_large_track(track: TrackState, threshold_area_px: float) -> list[TrackState]:
    if threshold_area_px <= 0:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="overlap.refine", message="threshold_area_px must be positive"))
    track.validate()
    if track.area_px <= threshold_area_px:
        return [track]

    child_area = track.area_px / 2
    child_diameter = max(track.eq_diameter_px / 1.414, 1e-6)
    child1 = TrackState(
        track_id=f"{track.track_id}.a",
        parent_track_id=track.track_id,
        birth_ts=track.birth_ts,
        last_seen_ts=track.last_seen_ts,
        area_px=child_area,
        eq_diameter_px=child_diameter,
        state="split",
    )
    child2 = TrackState(
        track_id=f"{track.track_id}.b",
        parent_track_id=track.track_id,
        birth_ts=track.birth_ts,
        last_seen_ts=track.last_seen_ts,
        area_px=child_area,
        eq_diameter_px=child_diameter,
        state="split",
    )
    return [child1, child2]
