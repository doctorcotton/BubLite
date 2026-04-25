from src.core.contracts import Event, Frame, TrackState
from src.core.errors import PipelineError
from src.infer.realtime_counter import RealtimeCounter


def test_failfast_invalid_diameter() -> None:
    frame = Frame(frame_id=2, timestamp=1.0, source_id="cam-1", image=None)
    track = TrackState(track_id="bad", birth_ts=0.9, last_seen_ts=1.0, area_px=10.0, eq_diameter_px=0.0, state="stable")
    counter = RealtimeCounter()
    try:
        counter.process_tracks(frame, [track])
        assert False, "expected PipelineError"
    except PipelineError:
        assert True


def test_failfast_missing_required_event_field() -> None:
    event = Event(event_type="bubble.property.update", payload={"frame_id": 1})
    try:
        event.validate_required({"frame_id", "size_histogram"})
        assert False, "expected PipelineError"
    except PipelineError:
        assert True
