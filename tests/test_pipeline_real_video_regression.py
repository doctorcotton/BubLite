from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.contracts import Detection
from src.core.errors import ErrorCode, PipelineError
from src.infer.realtime_counter import RealtimeCounter
from src.infer.simple_tracker import SimpleTracker
from src.io.video_file_source import VideoFileSource
from src.pipeline.run_video_pipeline import VideoPipelineRunner
from src.service.event_bus import InMemoryEventBus


@dataclass(slots=True)
class _StubInferEngine:
    def infer(self, frame) -> list[Detection]:  # noqa: ANN001
        return [
            Detection(
                detection_id=f"real-{frame.frame_id}",
                score=0.9,
                bbox_xyxy=(4.0, 4.0, 20.0, 20.0),
                mask_area_px=120.0,
            )
        ]


def test_real_video_source_can_decode_frame() -> None:
    video = Path("tests/fixtures/videos/smoke_3frames.mp4")
    source = VideoFileSource(video_path=video, source_id="fixture-cam", max_frames=3)
    source.open()
    try:
        frame = source.read()
        assert frame.frame_id == 0
        assert frame.timestamp >= 0.0
    finally:
        source.close()


def test_real_video_pipeline_end_to_end_non_mock_video() -> None:
    video = Path("tests/fixtures/videos/smoke_3frames.mp4")
    source = VideoFileSource(video_path=video, source_id="fixture-cam", max_frames=2)
    runner = VideoPipelineRunner(
        source=source,
        infer_engine=_StubInferEngine(),
        tracker=SimpleTracker(),
        counter=RealtimeCounter(),
        bus=InMemoryEventBus(),
    )
    report = runner.run(max_frames=2)
    assert report.frames_processed == 2
    events = runner.bus.query()
    assert any(e.event_type == "count.update" for e in events)
    assert any(e.event_type == "bubble.property.update" for e in events)


def test_real_video_source_failfast_for_missing_file() -> None:
    source = VideoFileSource(video_path=Path("tests/fixtures/videos/not_exists.mp4"), source_id="fixture-cam")
    try:
        source.open()
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.code == ErrorCode.EMPTY_INPUT
        assert exc.ctx.stage == "video.open"
