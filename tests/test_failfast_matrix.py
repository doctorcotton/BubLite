from src.core.contracts import Event, Frame, TrackState
from src.core.errors import PipelineError
from src.infer.realtime_counter import RealtimeCounter
from src.service.event_bus import InMemoryEventBus
from src.service.pipeline_tasks import PipelineTaskManager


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


def test_failfast_rejects_unsupported_infer_backend() -> None:
    manager = PipelineTaskManager(bus=InMemoryEventBus())
    task_id = manager.submit_video_task(
        {
            "video_path": __import__("pathlib").Path("missing.mp4"),
            "model_path": "missing.pt",
            "infer_backend": "unknown",
            "source_id": "cam-1",
            "max_frames": 1,
            "start_frame": 0,
            "conf_threshold": 0.25,
            "iou_threshold": 0.45,
            "sam2_model_cfg": None,
            "sam2_checkpoint": None,
            "sam2_prompt_points": None,
            "sam2_prompt_labels": None,
            "sam2_obj_id": 1,
            "sam2_device": "cuda",
        }
    )
    import time

    for _ in range(50):
        row = manager.get_task(task_id)
        assert row is not None
        if row["status"] == "failed":
            break
        time.sleep(0.01)
    row = manager.get_task(task_id)
    assert row is not None
    assert row["status"] == "failed"
    assert row["error"]["error_code"] == "CONTRACT_VIOLATION"
