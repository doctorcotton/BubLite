from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from src.core.contracts import Event
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.core.interfaces import FrameSource, InferEngine
from src.infer.realtime_counter import RealtimeCounter
from src.infer.simple_tracker import SimpleTracker
from src.service.event_bus import InMemoryEventBus


@dataclass(slots=True)
class PipelineRunReport:
    frames_processed: int
    detections_total: int
    tracks_total: int
    events_published: int
    last_frame_id: int | None


class PipelineCancelled(RuntimeError):
    pass


@dataclass(slots=True)
class VideoPipelineRunner:
    source: FrameSource
    infer_engine: InferEngine
    tracker: SimpleTracker
    counter: RealtimeCounter
    bus: InMemoryEventBus

    def run(self, max_frames: int | None = None, should_cancel: Callable[[], bool] | None = None) -> PipelineRunReport:
        if max_frames is not None and max_frames <= 0:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="pipeline.run", message="max_frames must be positive when set"),
            )
        frames_processed = 0
        detections_total = 0
        tracks_total = 0
        events_published = 0
        last_frame_id: int | None = None

        self.source.open()
        try:
            while True:
                if should_cancel is not None and should_cancel():
                    raise PipelineCancelled("cancel requested before reading next frame")
                if max_frames is not None and frames_processed >= max_frames:
                    break
                frame = self.source.read()
                last_frame_id = frame.frame_id
                if should_cancel is not None and should_cancel():
                    raise PipelineCancelled("cancel requested after frame read")
                detections = self.infer_engine.infer(frame)
                detections_total += len(detections)
                tracks = self.tracker.update(detections, frame)
                tracks_total += len(tracks)
                events = self.counter.process_tracks(frame, tracks)
                for event in events:
                    self.bus.publish(event)
                    events_published += 1
                frames_processed += 1
                if should_cancel is not None and should_cancel():
                    raise PipelineCancelled("cancel requested after frame processed")
        except PipelineCancelled as exc:
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="pipeline.cancel", frame_id=last_frame_id, message=str(exc)),
            ) from exc
        except PipelineError as exc:
            error_event = Event(
                event_type="pipeline.error",
                payload={
                    "error_code": exc.code.value,
                    "message": exc.ctx.message,
                    "stage": exc.ctx.stage,
                    "frame_id": exc.ctx.frame_id,
                    "source_id": exc.ctx.source_id,
                },
            )
            self.bus.publish(error_event)
            raise
        except Exception as exc:  # noqa: BLE001
            error = PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="pipeline.run", frame_id=last_frame_id, message=f"unexpected failure: {exc!r}"),
            )
            self.bus.publish(
                Event(
                    event_type="pipeline.error",
                    payload={
                        "error_code": error.code.value,
                        "message": error.ctx.message,
                        "stage": error.ctx.stage,
                        "frame_id": error.ctx.frame_id,
                    },
                )
            )
            raise error from exc
        finally:
            self.source.close()

        if frames_processed == 0:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="pipeline.run", message="no frame processed"),
            )
        return PipelineRunReport(
            frames_processed=frames_processed,
            detections_total=detections_total,
            tracks_total=tracks_total,
            events_published=events_published,
            last_frame_id=last_frame_id,
        )
