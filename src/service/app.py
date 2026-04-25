from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from src.core.contracts import Event
from src.core.errors import PipelineError
from .api import ApiService
from .calibration_store import InMemoryCalibrationStore
from .event_bus import InMemoryEventBus
from .pipeline_tasks import PipelineTaskManager, TaskCancelConflictError, TaskQueueFullError

app = FastAPI(title="Bubble Counter Service", version="0.1.0")
bus = InMemoryEventBus()
calibration_store = InMemoryCalibrationStore()
api = ApiService(bus)
task_manager = PipelineTaskManager(bus=bus, max_workers=2, max_queue_size=32, calibration_lookup=calibration_store.get_latest)


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.get("/summary")
def summary() -> dict:
    return api.get_current_summary()


@app.get("/metrics/window")
def window_metrics(start_ts: float, end_ts: float) -> dict:
    if end_ts < start_ts:
        raise HTTPException(status_code=400, detail="end_ts must be >= start_ts")
    return api.get_window_metrics(start_ts=start_ts, end_ts=end_ts)


@app.post("/events")
def publish_event(payload: dict) -> dict:
    event_type = payload.get("event_type")
    event_payload = payload.get("payload")
    if not isinstance(event_type, str) or not isinstance(event_payload, dict):
        raise HTTPException(status_code=400, detail="event_type(str) and payload(dict) are required")
    event = Event(event_type=event_type, payload=event_payload)
    try:
        bus.publish(event)
    except PipelineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


def _parse_point(value: object, field_name: str) -> tuple[float, float]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise HTTPException(status_code=400, detail=f"{field_name} must be [x, y]")
    try:
        return float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{field_name} values must be numeric") from exc


@app.post("/calibrations")
def create_calibration(payload: dict) -> dict:
    source_id = payload.get("source_id")
    image_frame_id = payload.get("image_frame_id")
    known_length_mm = payload.get("known_length_mm")
    session_id = payload.get("session_id")
    if not isinstance(source_id, str) or not source_id:
        raise HTTPException(status_code=400, detail="source_id(str) is required")
    if session_id is not None and (not isinstance(session_id, str) or not session_id):
        raise HTTPException(status_code=400, detail="session_id must be a non-empty string when provided")
    if not isinstance(image_frame_id, int):
        raise HTTPException(status_code=400, detail="image_frame_id(int) is required")
    if not isinstance(known_length_mm, int | float):
        raise HTTPException(status_code=400, detail="known_length_mm(number) is required")
    try:
        calibration = calibration_store.create(
            source_id=source_id,
            image_frame_id=image_frame_id,
            point_a_px=_parse_point(payload.get("point_a_px"), "point_a_px"),
            point_b_px=_parse_point(payload.get("point_b_px"), "point_b_px"),
            known_length_mm=float(known_length_mm),
            session_id=session_id,
        )
    except PipelineError as exc:
        raise HTTPException(status_code=400, detail={"error_code": exc.code.value, "stage": exc.ctx.stage, "message": exc.ctx.message}) from exc
    return {"ok": True, "calibration": calibration_store.as_response(calibration)}


@app.get("/calibrations/{source_id}")
def get_latest_calibration(source_id: str, session_id: str | None = None) -> dict:
    try:
        calibration = calibration_store.get_latest(source_id, session_id=session_id)
    except PipelineError as exc:
        raise HTTPException(status_code=400, detail={"error_code": exc.code.value, "stage": exc.ctx.stage, "message": exc.ctx.message}) from exc
    if calibration is None:
        raise HTTPException(status_code=404, detail="calibration not found")
    return {"ready": True, "calibration": calibration_store.as_response(calibration)}


@app.post("/pipeline/video/run")
def run_video_pipeline(payload: dict) -> dict:
    video_path = payload.get("video_path")
    model_path = payload.get("model_path")
    infer_backend = payload.get("infer_backend", "yolo")
    source_id = payload.get("source_id", "video-file")
    session_id = payload.get("session_id")
    max_frames = payload.get("max_frames")
    start_frame = payload.get("start_frame", 0)
    conf_threshold = payload.get("conf_threshold", 0.25)
    iou_threshold = payload.get("iou_threshold", 0.45)
    sam2_model_cfg = payload.get("sam2_model_cfg")
    sam2_checkpoint = payload.get("sam2_checkpoint")
    sam2_prompt_points = payload.get("sam2_prompt_points")
    sam2_prompt_labels = payload.get("sam2_prompt_labels")
    sam2_obj_id = payload.get("sam2_obj_id", 1)
    sam2_device = payload.get("sam2_device", "cuda")

    if not isinstance(video_path, str):
        raise HTTPException(status_code=400, detail="video_path(str) is required")
    if infer_backend not in {"yolo", "sam2"}:
        raise HTTPException(status_code=400, detail="infer_backend must be yolo or sam2")
    if infer_backend == "yolo" and not isinstance(model_path, str):
        raise HTTPException(status_code=400, detail="model_path(str) is required for yolo backend")
    if infer_backend == "sam2":
        if not isinstance(sam2_model_cfg, str) or not isinstance(sam2_checkpoint, str):
            raise HTTPException(status_code=400, detail="sam2_model_cfg(str) and sam2_checkpoint(str) are required for sam2 backend")
        if not isinstance(sam2_prompt_points, list) or not isinstance(sam2_prompt_labels, list):
            raise HTTPException(status_code=400, detail="sam2_prompt_points(list) and sam2_prompt_labels(list) are required for sam2 backend")
        if not isinstance(sam2_obj_id, int) or sam2_obj_id <= 0:
            raise HTTPException(status_code=400, detail="sam2_obj_id must be a positive integer")
        if sam2_device != "cuda":
            raise HTTPException(status_code=400, detail="sam2_device must be cuda")
    if not isinstance(source_id, str):
        raise HTTPException(status_code=400, detail="source_id must be a string")
    if session_id is not None and (not isinstance(session_id, str) or not session_id):
        raise HTTPException(status_code=400, detail="session_id must be a non-empty string when provided")
    if max_frames is not None and not isinstance(max_frames, int):
        raise HTTPException(status_code=400, detail="max_frames must be an integer when provided")
    if not isinstance(start_frame, int):
        raise HTTPException(status_code=400, detail="start_frame must be an integer")
    try:
        task_id = task_manager.submit_video_task(
            {
                "video_path": Path(video_path),
                "model_path": model_path,
                "infer_backend": infer_backend,
                "source_id": source_id,
                "session_id": session_id,
                "max_frames": max_frames,
                "start_frame": start_frame,
                "conf_threshold": float(conf_threshold),
                "iou_threshold": float(iou_threshold),
                "sam2_model_cfg": Path(sam2_model_cfg) if isinstance(sam2_model_cfg, str) else None,
                "sam2_checkpoint": Path(sam2_checkpoint) if isinstance(sam2_checkpoint, str) else None,
                "sam2_prompt_points": sam2_prompt_points,
                "sam2_prompt_labels": sam2_prompt_labels,
                "sam2_obj_id": sam2_obj_id,
                "sam2_device": sam2_device,
            }
        )
    except TaskQueueFullError as exc:
        raise HTTPException(
            status_code=429,
            detail={"error_code": "TASK_QUEUE_FULL", "message": str(exc), "max_workers": task_manager.max_workers, "max_queue_size": task_manager.max_queue_size},
        ) from exc
    except PipelineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "task_id": task_id, "status": "queued"}


@app.get("/pipeline/video/status")
def pipeline_video_status() -> dict:
    latest = task_manager.latest_task()
    if latest is None:
        return api.get_pipeline_status({"running": False, "last_report": None, "last_error": None})
    return api.get_pipeline_status(
        {
            "running": latest["status"] in {"queued", "running"},
            "last_report": latest["report"],
            "last_error": latest["error"],
        }
    )


@app.get("/pipeline/video/status/{task_id}")
def pipeline_video_status_by_task(task_id: str) -> dict:
    task = task_manager.get_task(task_id)
    result = api.get_pipeline_task_status(task)
    if not result["ready"]:
        raise HTTPException(status_code=404, detail=result["message"])
    return result


@app.get("/pipeline/video/history")
def pipeline_video_history(limit: int = 20, status: str | None = None) -> dict:
    if limit <= 0 or limit > 200:
        raise HTTPException(status_code=400, detail="limit must be in [1, 200]")
    if status is not None and status not in {"queued", "running", "succeeded", "failed", "cancelled"}:
        raise HTTPException(status_code=400, detail="unsupported status filter")
    tasks = task_manager.list_tasks(limit=limit, status=status)
    return api.get_pipeline_task_history(tasks)


@app.post("/pipeline/video/cancel/{task_id}")
def cancel_pipeline_video_task(task_id: str, payload: dict | None = None) -> dict:
    reason = None
    if payload is not None:
        reason_value = payload.get("reason")
        if reason_value is not None and not isinstance(reason_value, str):
            raise HTTPException(status_code=400, detail="reason must be a string when provided")
        reason = reason_value
    try:
        cancelled = task_manager.cancel_task(task_id, reason=reason)
    except PipelineError as exc:
        raise HTTPException(
            status_code=404,
            detail={"error_code": exc.code.value, "stage": exc.ctx.stage, "message": exc.ctx.message},
        ) from exc
    except TaskCancelConflictError as exc:
        raise HTTPException(status_code=409, detail={"error_code": "TASK_CANCEL_CONFLICT", "message": str(exc)}) from exc
    return api.get_cancel_response(cancelled)


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket) -> None:
    mode = websocket.query_params.get("mode", "compat")
    cursor_raw = websocket.query_params.get("cursor")
    if mode not in {"compat", "strict"}:
        await websocket.close(code=1008, reason="mode must be compat or strict")
        return
    if mode == "strict" and cursor_raw is None:
        await websocket.close(code=1008, reason="strict mode requires cursor query param")
        return
    cursor = 0
    if cursor_raw is not None:
        try:
            cursor = int(cursor_raw)
        except (TypeError, ValueError):
            await websocket.close(code=1008, reason="cursor must be an integer")
            return
        if cursor < 0:
            await websocket.close(code=1008, reason="cursor must be >= 0")
            return

    await websocket.accept()
    try:
        while True:
            all_events = bus.query_envelopes(after_event_id=cursor)
            for event in all_events:
                payload = {
                    "event_id": event.event_id,
                    "event_type": event.event_type,
                    "payload": event.payload,
                    "published_at": event.published_at,
                    "dedupe_key": event.dedupe_key,
                }
                await websocket.send_json(payload)
                cursor = event.event_id
            try:
                # 兼容客户端心跳与可选 ACK：即使客户端不发送文本，也由服务端主动推送增量事件。
                message = await asyncio.wait_for(websocket.receive_text(), timeout=0.3)
                if mode == "strict":
                    try:
                        parsed = json.loads(message)
                    except json.JSONDecodeError:
                        await websocket.close(code=1008, reason="strict mode message must be valid json")
                        return
                    if not isinstance(parsed, dict):
                        await websocket.close(code=1008, reason="strict mode message must be a json object")
                        return
                    ack = parsed.get("ack_event_id")
                    if ack is not None:
                        if not isinstance(ack, int) or ack < cursor:
                            await websocket.close(code=1008, reason="ack_event_id must be an integer >= current cursor")
                            return
                        cursor = ack
            except asyncio.TimeoutError:
                continue
    except WebSocketDisconnect:
        return
