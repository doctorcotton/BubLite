from __future__ import annotations

import threading
import time
from pathlib import Path

from src.core.contracts import Event
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.service.event_bus import InMemoryEventBus
from src.service.pipeline_tasks import PipelineTaskManager, TaskCancelConflictError, TaskQueueFullError


class _ControlledTaskManager(PipelineTaskManager):
    def __init__(self):
        super().__init__(bus=InMemoryEventBus(), max_workers=1, max_queue_size=1)
        self.start_event = threading.Event()
        self.release_event = threading.Event()
        self.should_fail = False

    def _run_task(self, task_id: str) -> None:
        with self._lock:
            record = self._records[task_id]
            if record.status == "cancelled":
                return
            record.status = "running"
            record.started_at = "started"
        self.start_event.set()
        while not self.release_event.is_set():
            if self._is_cancel_requested(task_id):
                with self._lock:
                    rec = self._records[task_id]
                    rec.status = "cancelled"
                    rec.cancelled_at = "cancelled"
                    rec.finished_at = "cancelled"
                    if rec.cancel_reason is None:
                        rec.cancel_reason = "cancelled by test"
                    cancel_reason = rec.cancel_reason
                    cancelled_at = rec.cancelled_at
                self._publish_cancel_audit_events(
                    task_id=task_id,
                    reason=cancel_reason,
                    cancelled_at=cancelled_at,
                    stage="pipeline.cancel",
                    message="cancelled by controlled test manager",
                )
                return
            time.sleep(0.01)
        if self.should_fail:
            err = PipelineError(ErrorCode.PIPELINE_STAGE_FAILED, PipelineErrorContext(stage="pipeline.task", message="fail"))
            with self._lock:
                rec = self._records[task_id]
                rec.status = "failed"
                rec.finished_at = "failed"
                rec.error = {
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
            return
        with self._lock:
            rec = self._records[task_id]
            rec.status = "succeeded"
            rec.finished_at = "done"


def _req() -> dict:
    return {
        "video_path": Path("tests/fixtures/videos/smoke_3frames.mp4"),
        "model_path": "dummy.pt",
        "source_id": "cam-1",
        "max_frames": 1,
        "start_frame": 0,
        "conf_threshold": 0.25,
        "iou_threshold": 0.45,
    }


def test_cancel_queued_task_immediately() -> None:
    manager = _ControlledTaskManager()
    manager.release_event.clear()
    task_running = manager.submit_video_task(_req())
    manager.start_event.wait(1.0)
    queued_task = manager.submit_video_task(_req())
    cancelled = manager.cancel_task(queued_task, reason="user cancel")
    assert cancelled["status"] == "cancelled"
    assert cancelled["cancel_requested"] is True
    cancel_events = manager.bus.query("pipeline.cancel")
    error_events = manager.bus.query("pipeline.error")
    assert len(cancel_events) == 1
    assert cancel_events[0].payload["task_id"] == queued_task
    assert cancel_events[0].payload["cancel_reason"] == "user cancel"
    assert len(error_events) == 1
    assert error_events[0].payload["stage"] == "pipeline.cancel"
    assert error_events[0].payload["task_id"] == queued_task
    manager.release_event.set()
    _ = manager.get_task(task_running)


def test_cancel_running_task_cooperatively() -> None:
    manager = _ControlledTaskManager()
    task_id = manager.submit_video_task(_req())
    manager.start_event.wait(1.0)
    state = manager.cancel_task(task_id, reason="stop now")
    assert state["cancel_requested"] is True
    for _ in range(50):
        task = manager.get_task(task_id)
        if task and task["status"] == "cancelled":
            break
        time.sleep(0.02)
    task = manager.get_task(task_id)
    assert task is not None
    assert task["status"] == "cancelled"
    assert task["cancel_reason"] == "stop now"
    cancel_events = manager.bus.query("pipeline.cancel")
    error_events = manager.bus.query("pipeline.error")
    assert len(cancel_events) == 1
    assert cancel_events[0].payload["task_id"] == task_id
    assert cancel_events[0].payload["cancel_reason"] == "stop now"
    assert len(error_events) == 1
    assert error_events[0].payload["task_id"] == task_id
    assert error_events[0].payload["stage"] == "pipeline.cancel"


def test_cancel_terminal_task_conflict() -> None:
    manager = _ControlledTaskManager()
    task_id = manager.submit_video_task(_req())
    manager.start_event.wait(1.0)
    manager.release_event.set()
    for _ in range(50):
        task = manager.get_task(task_id)
        if task and task["status"] == "succeeded":
            break
        time.sleep(0.02)
    try:
        manager.cancel_task(task_id, reason="late")
        assert False, "expected TaskCancelConflictError"
    except TaskCancelConflictError:
        assert True


def test_queue_full_rejects_new_submission() -> None:
    manager = _ControlledTaskManager()
    manager.submit_video_task(_req())
    manager.start_event.wait(1.0)
    manager.submit_video_task(_req())
    try:
        manager.submit_video_task(_req())
        assert False, "expected TaskQueueFullError"
    except TaskQueueFullError:
        assert True
    manager.release_event.set()


def test_worker_unexpected_failure_is_visible_in_error_event() -> None:
    manager = _ControlledTaskManager()
    manager.should_fail = True
    task_id = manager.submit_video_task(_req())
    manager.start_event.wait(1.0)
    manager.release_event.set()
    for _ in range(50):
        task = manager.get_task(task_id)
        if task and task["status"] == "failed":
            break
        time.sleep(0.02)
    task = manager.get_task(task_id)
    assert task is not None
    assert task["status"] == "failed"
    assert task["error"] is not None
    events = manager.bus.query("pipeline.error")
    assert len(events) == 1
    assert events[0].payload["task_id"] == task_id
    assert events[0].payload["stage"] == "pipeline.task"
