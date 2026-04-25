from __future__ import annotations

from src.core.contracts import Event
from src.core.errors import PipelineError
from src.service.event_bus import InMemoryEventBus


def test_event_bus_assigns_monotonic_event_id_and_filters_by_cursor() -> None:
    bus = InMemoryEventBus()
    bus.publish(
        Event(
            event_type="count.update",
            payload={"frame_id": 1, "timestamp": 1.0, "total_count": 1, "count_delta": 1},
        )
    )
    bus.publish(
        Event(
            event_type="count.update",
            payload={"frame_id": 2, "timestamp": 2.0, "total_count": 2, "count_delta": 1},
        )
    )

    all_events = bus.query_envelopes()
    assert [event.event_id for event in all_events] == [1, 2]
    assert all_events[0].event_id < all_events[1].event_id

    only_new = bus.query_envelopes(after_event_id=1)
    assert len(only_new) == 1
    assert only_new[0].event_id == 2


def test_event_bus_dedupe_key_missing_primary_field_should_fail_fast() -> None:
    bus = InMemoryEventBus()
    try:
        bus.publish(
            Event(
                event_type="pipeline.cancel",
                payload={
                    "task_id": "t-1",
                    "status": "cancelled",
                    "cancel_reason": "manual",
                    "stage": "pipeline.cancel",
                    # 故意缺失 cancelled_at，验证去重主键字段严格校验。
                },
            )
        )
        assert False, "expected PipelineError for missing dedupe field"
    except PipelineError as exc:
        assert exc.code.value == "CONTRACT_VIOLATION"
        assert "cancelled_at" in exc.ctx.message


def test_event_bus_rejects_negative_cursor_query() -> None:
    bus = InMemoryEventBus()
    try:
        bus.query_envelopes(after_event_id=-1)
        assert False, "expected PipelineError for negative cursor"
    except PipelineError as exc:
        assert exc.code.value == "CONTRACT_VIOLATION"
        assert "after_event_id must be >= 0" in exc.ctx.message
