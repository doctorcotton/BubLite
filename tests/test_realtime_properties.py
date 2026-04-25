from src.core.contracts import Frame, TrackState
from src.core.contracts import Calibration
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
    prop = next(e for e in events if e.event_type == "bubble.property.update")
    assert prop.payload["calibrated"] is False
    assert prop.payload["calibration_id"] is None
    assert prop.payload["bubbles"][0]["eq_diameter_mm"] is None


def test_property_event_uses_manual_calibration_for_real_size() -> None:
    calibration = Calibration.from_points(
        calibration_id="cal-1",
        source_id="cam-a",
        image_frame_id=0,
        point_a_px=(0.0, 0.0),
        point_b_px=(100.0, 0.0),
        known_length_mm=10.0,
    )
    frame = Frame(frame_id=1, timestamp=1.5, source_id="cam-a", image=None)
    tracks = [TrackState(track_id="t1", birth_ts=1.0, last_seen_ts=1.5, area_px=100.0, eq_diameter_px=10.0, state="stable")]
    counter = RealtimeCounter(calibration_lookup=lambda source_id, session_id: calibration)
    prop = next(e for e in counter.process_tracks(frame, tracks) if e.event_type == "bubble.property.update")
    bubble = prop.payload["bubbles"][0]
    assert prop.payload["calibrated"] is True
    assert bubble["eq_diameter_px"] == 10.0
    assert bubble["eq_diameter_mm"] == 1.0
    assert bubble["area_mm2"] == 1.0
