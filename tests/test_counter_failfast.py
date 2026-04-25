from src.core.contracts import Frame, TrackState
from src.core.errors import PipelineError
from src.infer.realtime_counter import RealtimeCounter


def test_counter_raises_on_empty_tracks() -> None:
    counter = RealtimeCounter()
    frame = Frame(frame_id=1, timestamp=1.0, source_id="cam-1", image=None)
    try:
        counter.process_tracks(frame, [])
        assert False, "expected PipelineError"
    except PipelineError:
        assert True


def test_counter_raises_on_negative_lifetime() -> None:
    counter = RealtimeCounter()
    frame = Frame(frame_id=1, timestamp=2.0, source_id="cam-1", image=None)
    bad_track = TrackState(track_id="t1", birth_ts=3.0, last_seen_ts=2.0, area_px=30, eq_diameter_px=3, state="stable")
    try:
        counter.process_tracks(frame, [bad_track])
        assert False, "expected PipelineError"
    except PipelineError:
        assert True
