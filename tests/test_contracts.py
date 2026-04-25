from src.core.contracts import Event, Frame
from src.core.errors import PipelineError


def test_frame_requires_source_id() -> None:
    frame = Frame(frame_id=0, timestamp=1.0, source_id="", image=None)
    try:
        frame.validate()
        assert False, "expected PipelineError"
    except PipelineError:
        assert True


def test_event_required_fields() -> None:
    ev = Event(event_type="count.update", payload={"frame_id": 1})
    try:
        ev.validate_required({"frame_id", "count_delta"})
        assert False, "expected PipelineError"
    except PipelineError:
        assert True
