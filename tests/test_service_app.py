from fastapi.testclient import TestClient

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.service import app as app_module
from src.service.app import app
from src.service.pipeline_tasks import TaskCancelConflictError, TaskQueueFullError


def test_service_endpoints() -> None:
    client = TestClient(app)

    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True

    bad = client.post("/events", json={"event_type": "count.update", "payload": {"frame_id": 1}})
    assert bad.status_code == 400

    ok = client.post(
        "/events",
        json={
            "event_type": "count.update",
            "payload": {"frame_id": 1, "timestamp": 1.0, "total_count": 5, "count_delta": 2},
        },
    )
    assert ok.status_code == 200

    summary = client.get("/summary")
    assert summary.status_code == 200
    assert summary.json()["ready"] is True


def test_window_metrics_validation() -> None:
    client = TestClient(app)
    r = client.get("/metrics/window", params={"start_ts": 5, "end_ts": 1})
    assert r.status_code == 400


def test_calibration_endpoints() -> None:
    client = TestClient(app)
    app_module.calibration_store.clear()
    created = client.post(
        "/calibrations",
        json={
            "source_id": "cam-1",
            "session_id": "s1",
            "image_frame_id": 0,
            "point_a_px": [0, 0],
            "point_b_px": [100, 0],
            "known_length_mm": 10,
        },
    )
    assert created.status_code == 200
    body = created.json()
    assert body["calibration"]["px_per_unit"] == 10.0

    latest = client.get("/calibrations/cam-1", params={"session_id": "s1"})
    assert latest.status_code == 200
    assert latest.json()["calibration"]["calibration_id"] == body["calibration"]["calibration_id"]

    bad = client.post(
        "/calibrations",
        json={
            "source_id": "cam-1",
            "image_frame_id": 0,
            "point_a_px": [0, 0],
            "point_b_px": [0, 0],
            "known_length_mm": 10,
        },
    )
    assert bad.status_code == 400


def test_pipeline_status_endpoint() -> None:
    client = TestClient(app)
    app_module.task_manager._records.clear()  # noqa: SLF001
    app_module.task_manager._order.clear()  # noqa: SLF001
    r = client.get("/pipeline/video/status")
    assert r.status_code == 200
    assert r.json()["running"] is False


def test_pipeline_submit_and_query_endpoints() -> None:
    client = TestClient(app)
    app_module.task_manager._records.clear()  # noqa: SLF001
    app_module.task_manager._order.clear()  # noqa: SLF001

    task_id = app_module.task_manager.submit_video_task(
        {
            "video_path": __import__("pathlib").Path("missing.mp4"),
            "model_path": "missing.pt",
            "source_id": "cam-1",
            "max_frames": 1,
            "start_frame": 0,
            "conf_threshold": 0.25,
            "iou_threshold": 0.45,
        }
    )
    status = client.get(f"/pipeline/video/status/{task_id}")
    assert status.status_code == 200
    assert status.json()["ready"] is True

    history = client.get("/pipeline/video/history", params={"limit": 10})
    assert history.status_code == 200
    assert history.json()["total"] >= 1

    missing = client.get("/pipeline/video/status/not-found")
    assert missing.status_code == 404


def test_pipeline_submit_validates_sam2_fields() -> None:
    client = TestClient(app)
    bad = client.post(
        "/pipeline/video/run",
        json={
            "video_path": "tests/fixtures/videos/smoke_3frames.mp4",
            "infer_backend": "sam2",
        },
    )
    assert bad.status_code == 400
    assert "sam2_model_cfg" in bad.json()["detail"]


def test_pipeline_submit_returns_429_when_queue_full(monkeypatch) -> None:
    client = TestClient(app)

    def _raise_queue_full(_request: dict) -> str:
        raise TaskQueueFullError("queue full in test")

    monkeypatch.setattr(app_module.task_manager, "submit_video_task", _raise_queue_full)
    r = client.post(
        "/pipeline/video/run",
        json={"video_path": "a.mp4", "model_path": "a.pt", "source_id": "cam-1", "start_frame": 0, "max_frames": 1},
    )
    assert r.status_code == 429
    assert r.json()["detail"]["error_code"] == "TASK_QUEUE_FULL"


def test_pipeline_cancel_endpoint_mapping(monkeypatch) -> None:
    client = TestClient(app)

    def _ok_cancel(_task_id: str, reason: str | None = None) -> dict:
        return {
            "task_id": "t1",
            "status": "running",
            "cancel_requested": True,
            "cancel_reason": reason,
            "cancelled_at": None,
        }

    monkeypatch.setattr(app_module.task_manager, "cancel_task", _ok_cancel)
    ok = client.post("/pipeline/video/cancel/t1", json={"reason": "manual"})
    assert ok.status_code == 200
    assert ok.json()["cancel_requested"] is True

    def _conflict(_task_id: str, reason: str | None = None) -> dict:
        raise TaskCancelConflictError("terminal")

    monkeypatch.setattr(app_module.task_manager, "cancel_task", _conflict)
    conflict = client.post("/pipeline/video/cancel/t1", json={"reason": "manual"})
    assert conflict.status_code == 409

    def _not_found(_task_id: str, reason: str | None = None) -> dict:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="pipeline.task.cancel", message="missing"))

    monkeypatch.setattr(app_module.task_manager, "cancel_task", _not_found)
    missing = client.post("/pipeline/video/cancel/t1")
    assert missing.status_code == 404


def test_pipeline_cancel_rejects_non_string_reason() -> None:
    client = TestClient(app)
    bad = client.post("/pipeline/video/cancel/t1", json={"reason": 123})
    assert bad.status_code == 400
    assert "reason must be a string" in bad.json()["detail"]
