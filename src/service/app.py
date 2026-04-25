from __future__ import annotations

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from src.core.contracts import Event
from src.core.errors import PipelineError
from .api import ApiService
from .event_bus import InMemoryEventBus

app = FastAPI(title="Bubble Counter Service", version="0.1.0")
bus = InMemoryEventBus()
api = ApiService(bus)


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


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket) -> None:
    await websocket.accept()
    cursor = 0
    try:
        while True:
            await websocket.receive_text()
            all_events = bus.query()
            for event in all_events[cursor:]:
                await websocket.send_json({"event_type": event.event_type, "payload": event.payload})
            cursor = len(all_events)
    except WebSocketDisconnect:
        return
