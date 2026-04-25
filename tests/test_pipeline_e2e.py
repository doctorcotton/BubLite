from __future__ import annotations

from dataclasses import dataclass, field

from src.core.contracts import Detection, Frame
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.pipeline.run_video_pipeline import VideoPipelineRunner
from src.infer.realtime_counter import RealtimeCounter
from src.infer.simple_tracker import SimpleTracker
from src.service.event_bus import InMemoryEventBus


@dataclass(slots=True)
class _FakeSource:
    source_id: str = "cam-1"
    idx: int = 0
    opened: bool = False
    frames: list[Frame] = field(default_factory=lambda: [Frame(frame_id=0, timestamp=1.0, source_id="cam-1", image=object())])

    def open(self) -> None:
        self.opened = True

    def read(self) -> Frame:
        if not self.frames:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="fake.source", frame_id=self.idx, message="no more frames"),
            )
        return self.frames.pop(0)

    def close(self) -> None:
        self.opened = False

    def get_meta(self) -> dict:
        return {"source_id": self.source_id}


@dataclass(slots=True)
class _FakeEngine:
    def infer(self, frame: Frame) -> list[Detection]:
        return [Detection(detection_id=f"d-{frame.frame_id}", score=0.9, bbox_xyxy=(0, 0, 10, 10), mask_area_px=120.0)]


@dataclass(slots=True)
class _FailingEngine:
    def infer(self, frame: Frame) -> list[Detection]:
        raise PipelineError(
            ErrorCode.PIPELINE_STAGE_FAILED,
            PipelineErrorContext(stage="fake.infer", frame_id=frame.frame_id, message="mock infer failed"),
        )


def test_pipeline_runner_emits_events() -> None:
    source = _FakeSource()
    runner = VideoPipelineRunner(
        source=source,
        infer_engine=_FakeEngine(),
        tracker=SimpleTracker(),
        counter=RealtimeCounter(),
        bus=InMemoryEventBus(),
    )
    report = runner.run(max_frames=1)
    assert report.frames_processed == 1
    all_events = runner.bus.query()
    assert any(event.event_type == "count.update" for event in all_events)
    assert any(event.event_type == "bubble.property.update" for event in all_events)


def test_pipeline_runner_publishes_pipeline_error_and_raises() -> None:
    source = _FakeSource()
    runner = VideoPipelineRunner(
        source=source,
        infer_engine=_FailingEngine(),
        tracker=SimpleTracker(),
        counter=RealtimeCounter(),
        bus=InMemoryEventBus(),
    )
    try:
        runner.run(max_frames=1)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.code.value == "PIPELINE_STAGE_FAILED"
        assert exc.ctx.stage == "fake.infer"
    error_events = runner.bus.query("pipeline.error")
    assert len(error_events) == 1
    assert error_events[0].payload["error_code"] == "PIPELINE_STAGE_FAILED"


def test_pipeline_runner_cancel_raises_pipeline_cancel_stage() -> None:
    source = _FakeSource()
    runner = VideoPipelineRunner(
        source=source,
        infer_engine=_FakeEngine(),
        tracker=SimpleTracker(),
        counter=RealtimeCounter(),
        bus=InMemoryEventBus(),
    )
    try:
        runner.run(max_frames=1, should_cancel=lambda: True)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.code.value == "PIPELINE_STAGE_FAILED"
        assert exc.ctx.stage == "pipeline.cancel"
    # 取消审计事件由 task manager 统一发布，runner 不直接发布 pipeline.cancel 事件。
    assert runner.bus.query("pipeline.cancel") == []

