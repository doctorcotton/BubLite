from src.core.contracts import Detection, Frame
from src.core.errors import PipelineError
from src.deploy.optimize import OptimizeConfig, optimize_runtime
from src.infer.simple_tracker import SimpleTracker


def test_simple_tracker_outputs_tracks() -> None:
    tracker = SimpleTracker()
    frame = Frame(frame_id=1, timestamp=1.0, source_id="cam-1", image=None)
    detections = [Detection(detection_id="d1", score=0.9, bbox_xyxy=(0, 0, 10, 10), mask_area_px=100.0)]
    tracks = tracker.update(detections, frame)
    assert len(tracks) == 1
    assert tracks[0].track_id.startswith("trk-")


def test_simple_tracker_keeps_stable_id_across_overlapping_frames() -> None:
    tracker = SimpleTracker()
    first = Frame(frame_id=1, timestamp=1.0, source_id="cam-1", image=None)
    second = Frame(frame_id=2, timestamp=1.1, source_id="cam-1", image=None)
    first_tracks = tracker.update([Detection(detection_id="d1", score=0.9, bbox_xyxy=(0, 0, 10, 10), mask_area_px=100.0)], first)
    second_tracks = tracker.update([Detection(detection_id="d2", score=0.9, bbox_xyxy=(1, 1, 11, 11), mask_area_px=110.0)], second)
    assert second_tracks[0].track_id == first_tracks[0].track_id
    assert second_tracks[0].birth_ts == first_tracks[0].birth_ts


def test_optimize_runtime_fail_fast_when_target_unmet() -> None:
    cfg = OptimizeConfig(precision="fp16", target_fps=100, resolution=(1280, 720))
    try:
        optimize_runtime(cfg, baseline_fps=20)
        assert False, "expected PipelineError"
    except PipelineError:
        assert True
