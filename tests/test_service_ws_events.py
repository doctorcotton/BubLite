from __future__ import annotations

from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from src.core.contracts import Event
from src.service import app as app_module
from src.service.app import app


def _reset_bus() -> None:
    app_module.bus.clear()


def test_ws_pushes_incremental_events_without_client_heartbeat() -> None:
    _reset_bus()
    client = TestClient(app)
    with client.websocket_connect("/ws/events") as ws:
        app_module.bus.publish(
            Event(
                event_type="count.update",
                payload={"frame_id": 1, "timestamp": 1.0, "total_count": 1, "count_delta": 1},
            )
        )
        first = ws.receive_json()
        assert first["event_id"] == 1
        assert first["event_type"] == "count.update"
        assert first["payload"]["frame_id"] == 1
        assert isinstance(first["published_at"], str)
        assert isinstance(first["dedupe_key"], str)

        app_module.bus.publish(
            Event(
                event_type="pipeline.cancel",
                payload={
                    "task_id": "t-1",
                    "status": "cancelled",
                    "cancel_reason": "manual",
                    "cancelled_at": "2026-04-25T03:00:00+00:00",
                    "stage": "pipeline.task.cancel",
                },
            )
        )
        second = ws.receive_json()
        assert second["event_id"] == 2
        assert second["event_type"] == "pipeline.cancel"
        assert second["payload"]["task_id"] == "t-1"


def test_ws_streams_cancel_error_and_cancel_events() -> None:
    _reset_bus()
    client = TestClient(app)
    with client.websocket_connect("/ws/events") as ws:
        app_module.bus.publish(
            Event(
                event_type="pipeline.error",
                payload={
                    "error_code": "PIPELINE_STAGE_FAILED",
                    "message": "cancelled by user",
                    "stage": "pipeline.cancel",
                    "task_id": "task-2",
                    "status": "cancelled",
                    "cancel_reason": "manual stop",
                    "cancelled_at": "2026-04-25T03:00:01+00:00",
                },
            )
        )
        app_module.bus.publish(
            Event(
                event_type="pipeline.cancel",
                payload={
                    "task_id": "task-2",
                    "status": "cancelled",
                    "cancel_reason": "manual stop",
                    "cancelled_at": "2026-04-25T03:00:01+00:00",
                    "stage": "pipeline.cancel",
                },
            )
        )
        first = ws.receive_json()
        second = ws.receive_json()
    assert [first["event_type"], second["event_type"]] == ["pipeline.error", "pipeline.cancel"]
    assert first["event_id"] < second["event_id"]


def test_ws_reconnect_with_cursor_only_receives_new_events() -> None:
    _reset_bus()
    client = TestClient(app)

    app_module.bus.publish(
        Event(
            event_type="count.update",
            payload={"frame_id": 1, "timestamp": 1.0, "total_count": 1, "count_delta": 1},
        )
    )
    app_module.bus.publish(
        Event(
            event_type="count.update",
            payload={"frame_id": 2, "timestamp": 2.0, "total_count": 2, "count_delta": 1},
        )
    )

    with client.websocket_connect("/ws/events?mode=strict&cursor=0") as ws_first:
        first = ws_first.receive_json()
        second = ws_first.receive_json()
    assert first["event_id"] == 1
    assert second["event_id"] == 2

    app_module.bus.publish(
        Event(
            event_type="count.update",
            payload={"frame_id": 3, "timestamp": 3.0, "total_count": 3, "count_delta": 1},
        )
    )

    with client.websocket_connect("/ws/events?mode=strict&cursor=2") as ws_second:
        resumed = ws_second.receive_json()
    assert resumed["event_id"] == 3
    assert resumed["payload"]["frame_id"] == 3


def test_ws_strict_requires_valid_cursor() -> None:
    _reset_bus()
    client = TestClient(app)

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/events?mode=strict"):
            pass

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/events?mode=strict&cursor=-1"):
            pass


def test_ws_strict_rejects_invalid_ack_message() -> None:
    _reset_bus()
    client = TestClient(app)

    app_module.bus.publish(
        Event(
            event_type="count.update",
            payload={"frame_id": 1, "timestamp": 1.0, "total_count": 1, "count_delta": 1},
        )
    )
    with client.websocket_connect("/ws/events?mode=strict&cursor=0") as ws:
        _ = ws.receive_json()
        ws.send_text("not-json")
        disconnected = False
        try:
            ws.receive_json()
        except Exception:
            disconnected = True
    assert disconnected is True
