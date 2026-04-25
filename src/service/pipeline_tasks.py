from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from threading import Lock
from typing import Callable
from uuid import uuid4

from src.core.contracts import Calibration, Event
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.infer.realtime_counter import RealtimeCounter
from src.infer.sam2_engine import Sam2VideoInferEngine
from src.infer.simple_tracker import SimpleTracker
from src.infer.yolo_engine import YoloInferEngine
from src.io.video_file_source import VideoFileSource
from src.pipeline.run_video_pipeline import PipelineRunReport, VideoPipelineRunner
from src.service.event_bus import InMemoryEventBus


class TaskQueueFullError(RuntimeError):
    pass


class TaskCancelConflictError(RuntimeError):
    pass


@dataclass(slots=True)
class PipelineTaskRecord:
    task_id: str
    status: str
    created_at: str
    started_at: str | None
    finished_at: str | None
    request: dict
    report: dict | None
    error: dict | None
    cancel_requested: bool
    cancel_reason: str | None
    cancelled_at: str | None


def _utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class PipelineTaskManager:
    def __init__(
        self,
        bus: InMemoryEventBus,
        max_history: int = 200,
        max_workers: int = 2,
        max_queue_size: int = 32,
        calibration_lookup: Callable[[str, str | None], Calibration | None] | None = None,
    ):
        self.bus = bus
        self.max_history = max_history
        self.max_workers = max_workers
        self.max_queue_size = max_queue_size
        self.calibration_lookup = calibration_lookup
        self._records: dict[str, PipelineTaskRecord] = {}
        self._order: list[str] = []
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="pipeline-task")

    def _publish_cancel_audit_events(self, *, task_id: str, reason: str, cancelled_at: str, stage: str, message: str, frame_id: int | None = None) -> None:
        cancel_payload = {
            "task_id": task_id,
            "status": "cancelled",
            "cancel_reason": reason,
            "cancelled_at": cancelled_at,
            "stage": stage,
        }
        self.bus.publish(
            Event(
                event_type="pipeline.error",
                payload={
                    "error_code": ErrorCode.PIPELINE_STAGE_FAILED.value,
                    "message": message,
                    "stage": "pipeline.cancel",
                    "frame_id": frame_id,
                    "task_id": task_id,
                    "status": "cancelled",
                    "cancel_reason": reason,
                    "cancelled_at": cancelled_at,
                },
            )
        )
        self.bus.publish(Event(event_type="pipeline.cancel", payload=cancel_payload))

    def submit_video_task(self, request: dict) -> str:
        task_id = str(uuid4())
        with self._lock:
            running = sum(1 for rec in self._records.values() if rec.status == "running")
            queued = sum(1 for rec in self._records.values() if rec.status == "queued")
            if running + queued >= self.max_workers + self.max_queue_size:
                raise TaskQueueFullError(
                    f"queue full: running={running}, queued={queued}, "
                    f"max_workers={self.max_workers}, max_queue_size={self.max_queue_size}"
                )

        record = PipelineTaskRecord(
            task_id=task_id,
            status="queued",
            created_at=_utcnow(),
            started_at=None,
            finished_at=None,
            request=request,
            report=None,
            error=None,
            cancel_requested=False,
            cancel_reason=None,
            cancelled_at=None,
        )
        with self._lock:
            self._records[task_id] = record
            self._order.append(task_id)
            while len(self._order) > self.max_history:
                old_task_id = self._order.pop(0)
                self._records.pop(old_task_id, None)

        self._executor.submit(self._run_task, task_id)
        return task_id

    def _run_task(self, task_id: str) -> None:
        with self._lock:
            record = self._records[task_id]
            if record.status == "cancelled":
                return
            record.status = "running"
            record.started_at = _utcnow()
        request = record.request
        try:
            infer_backend = request.get("infer_backend", "yolo")
            if infer_backend == "yolo":
                infer_engine = YoloInferEngine(
                    model_path=request["model_path"],
                    conf_threshold=request["conf_threshold"],
                    iou_threshold=request["iou_threshold"],
                )
            elif infer_backend == "sam2":
                infer_engine = Sam2VideoInferEngine(
                    video_path=request["video_path"],
                    model_cfg_path=request["sam2_model_cfg"],
                    checkpoint_path=request["sam2_checkpoint"],
                    prompt_points=request["sam2_prompt_points"],
                    prompt_labels=request["sam2_prompt_labels"],
                    obj_id=request.get("sam2_obj_id", 1),
                    device=request.get("sam2_device", "cuda"),
                )
            else:
                raise PipelineError(
                    ErrorCode.CONTRACT_VIOLATION,
                    PipelineErrorContext(stage="pipeline.task", message=f"unsupported infer_backend: {infer_backend}"),
                )

            runner = VideoPipelineRunner(
                source=VideoFileSource(
                    video_path=request["video_path"],
                    source_id=request["source_id"],
                    start_frame=request["start_frame"],
                    max_frames=request["max_frames"],
                    session_id=request.get("session_id"),
                ),
                infer_engine=infer_engine,
                tracker=SimpleTracker(),
                counter=RealtimeCounter(calibration_lookup=self.calibration_lookup),
                bus=self.bus,
            )
            run_report = runner.run(max_frames=request["max_frames"], should_cancel=lambda: self._is_cancel_requested(task_id))
            report = self._serialize_report(run_report)
            cancel_event_payload: dict | None = None
            with self._lock:
                record = self._records[task_id]
                if record.cancel_requested:
                    record.status = "cancelled"
                    record.cancelled_at = _utcnow()
                    record.finished_at = record.cancelled_at
                    if record.cancel_reason is None:
                        record.cancel_reason = "cancelled at checkpoint"
                    cancel_event_payload = {
                        "task_id": task_id,
                        "reason": record.cancel_reason,
                        "cancelled_at": record.cancelled_at,
                        "stage": "pipeline.task",
                        "message": "cancelled after pipeline finished checkpoint",
                        "frame_id": run_report.last_frame_id,
                    }
                else:
                    record.status = "succeeded"
                    record.finished_at = _utcnow()
                    record.report = report
            if cancel_event_payload is not None:
                self._publish_cancel_audit_events(
                    task_id=cancel_event_payload["task_id"],
                    reason=cancel_event_payload["reason"],
                    cancelled_at=cancel_event_payload["cancelled_at"],
                    stage=cancel_event_payload["stage"],
                    message=cancel_event_payload["message"],
                    frame_id=cancel_event_payload["frame_id"],
                )
                return
        except PipelineError as exc:
            cancel_event_payload: dict | None = None
            with self._lock:
                record = self._records[task_id]
                if record.cancel_requested and exc.ctx.stage == "pipeline.cancel":
                    record.status = "cancelled"
                    record.cancelled_at = _utcnow()
                    record.finished_at = record.cancelled_at
                    if record.cancel_reason is None:
                        record.cancel_reason = "cancelled during running"
                    cancel_event_payload = {
                        "task_id": task_id,
                        "reason": record.cancel_reason,
                        "cancelled_at": record.cancelled_at,
                        "stage": exc.ctx.stage,
                        "message": exc.ctx.message,
                        "frame_id": exc.ctx.frame_id,
                    }
                else:
                    record.status = "failed"
                    record.finished_at = _utcnow()
                    record.error = {
                        "error_code": exc.code.value,
                        "stage": exc.ctx.stage,
                        "frame_id": exc.ctx.frame_id,
                        "message": exc.ctx.message,
                    }
            if cancel_event_payload is not None:
                self._publish_cancel_audit_events(
                    task_id=cancel_event_payload["task_id"],
                    reason=cancel_event_payload["reason"],
                    cancelled_at=cancel_event_payload["cancelled_at"],
                    stage=cancel_event_payload["stage"],
                    message=cancel_event_payload["message"],
                    frame_id=cancel_event_payload["frame_id"],
                )
                return
        except Exception as exc:  # noqa: BLE001
            err = PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="pipeline.task", message=f"unexpected worker failure: {exc!r}"),
            )
            with self._lock:
                record = self._records[task_id]
                record.status = "failed"
                record.finished_at = _utcnow()
                record.error = {
                    "error_code": err.code.value,
                    "stage": err.ctx.stage,
                    "frame_id": err.ctx.frame_id,
                    "message": err.ctx.message,
                }
            self.bus.publish(
                Event(
                    event_type="pipeline.error",
                    payload={
                        "error_code": err.code.value,
                        "message": err.ctx.message,
                        "stage": err.ctx.stage,
                        "frame_id": err.ctx.frame_id,
                        "task_id": task_id,
                    },
                )
            )

    def _is_cancel_requested(self, task_id: str) -> bool:
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return True
            return record.cancel_requested

    def cancel_task(self, task_id: str, reason: str | None = None) -> dict:
        queued_cancel_payload: dict | None = None
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                raise PipelineError(
                    ErrorCode.EMPTY_INPUT,
                    PipelineErrorContext(stage="pipeline.task.cancel", message=f"task not found: {task_id}"),
                )
            if record.status == "queued":
                record.status = "cancelled"
                record.cancel_requested = True
                record.cancel_reason = reason or "cancelled while queued"
                record.cancelled_at = _utcnow()
                record.finished_at = record.cancelled_at
                queued_cancel_payload = {
                    "task_id": task_id,
                    "reason": record.cancel_reason,
                    "cancelled_at": record.cancelled_at,
                    "stage": "pipeline.task.cancel",
                    "message": "cancelled while queued",
                }
                snapshot = asdict(record)
            elif record.status == "running":
                record.cancel_requested = True
                record.cancel_reason = reason or "cancel requested while running"
                snapshot = asdict(record)
            else:
                raise TaskCancelConflictError(f"task in terminal status cannot be cancelled: {record.status}")
        if queued_cancel_payload is not None:
            self._publish_cancel_audit_events(
                task_id=queued_cancel_payload["task_id"],
                reason=queued_cancel_payload["reason"],
                cancelled_at=queued_cancel_payload["cancelled_at"],
                stage=queued_cancel_payload["stage"],
                message=queued_cancel_payload["message"],
            )
        return snapshot

    def _serialize_report(self, report: PipelineRunReport) -> dict:
        return {
            "frames_processed": report.frames_processed,
            "detections_total": report.detections_total,
            "tracks_total": report.tracks_total,
            "events_published": report.events_published,
            "last_frame_id": report.last_frame_id,
        }

    def get_task(self, task_id: str) -> dict | None:
        with self._lock:
            record = self._records.get(task_id)
            if record is None:
                return None
            return asdict(record)

    def list_tasks(self, limit: int = 20, status: str | None = None) -> list[dict]:
        with self._lock:
            ids = list(reversed(self._order))
            rows: list[dict] = []
            for task_id in ids:
                row = asdict(self._records[task_id])
                if status is not None and row["status"] != status:
                    continue
                rows.append(row)
                if len(rows) >= limit:
                    break
            return rows

    def latest_task(self) -> dict | None:
        with self._lock:
            if not self._order:
                return None
            return asdict(self._records[self._order[-1]])
