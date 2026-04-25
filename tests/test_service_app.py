from fastapi.testclient import TestClient

from src.service.app import app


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
