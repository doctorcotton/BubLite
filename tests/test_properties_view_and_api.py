from src.core.contracts import Event
from src.service.api import ApiService
from src.service.event_bus import InMemoryEventBus
from src.service.property_view import render_property_snapshot


def test_property_snapshot_and_query() -> None:
    bus = InMemoryEventBus()
    event = Event(
        "bubble.property.update",
        {
            "frame_id": 1,
            "timestamp": 10.0,
            "size_histogram": [{"left": 0, "right": 20, "count": 2}],
            "avg_lifetime_ms": 120.0,
            "p95_lifetime_ms": 200.0,
            "birth_rate": 2,
            "death_rate": 1,
            "calibrated": False,
            "calibration_id": None,
            "bubbles": [],
        },
    )
    bus.publish(event)
    summary = render_property_snapshot(event)
    assert "avg_lifetime_ms=120.00" in summary

    api = ApiService(bus)
    metrics = api.get_window_metrics(0.0, 20.0)
    assert metrics["events"] == 1
