from src.core.contracts import Frame, TrackState
from src.infer.realtime_counter import RealtimeCounter


def test_property_events_emitted() -> None:
    frame = Frame(frame_id=1, timestamp=1.5, source_id="cam-a", image=None)
    tracks = [
        TrackState(track_id="t1", birth_ts=1.0, last_seen_ts=1.5, area_px=80.0, eq_diameter_px=10.0, state="stable"),
        TrackState(track_id="t2", birth_ts=1.2, last_seen_ts=1.5, area_px=120.0, eq_diameter_px=12.0, state="ended"),
    ]
    counter = RealtimeCounter()
    events = counter.process_tracks(frame, tracks)
    event_types = [e.event_type for e in events]
    assert "count.update" in event_types
    assert "bubble.property.update" in event_types
    assert "bubble.lifecycle.end" in event_types
