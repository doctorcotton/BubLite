from __future__ import annotations

from src.core.contracts import Event
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


REQUIRED_FIELDS: dict[str, set[str]] = {
    "count.update": {"frame_id", "timestamp", "total_count", "count_delta"},
    "bubble.property.update": {
        "frame_id",
        "size_histogram",
        "avg_lifetime_ms",
        "p95_lifetime_ms",
        "birth_rate",
        "death_rate",
        "calibrated",
        "calibration_id",
        "bubbles",
    },
    "bubble.lifecycle.end": {"track_id", "lifetime_ms"},
    "track.alert": {"frame_id", "message"},
    "pipeline.error": {"error_code", "message", "stage"},
    "pipeline.cancel": {"task_id", "status", "cancel_reason", "cancelled_at", "stage"},
}


def validate_event_contract(event: Event) -> None:
    required = REQUIRED_FIELDS.get(event.event_type)
    if required is None:
        raise PipelineError(
            ErrorCode.CONTRACT_VIOLATION,
            PipelineErrorContext(stage="event.contract", message=f"unsupported event type: {event.event_type}"),
        )
    event.validate_required(required)
