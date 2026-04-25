from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any

from src.core.contracts import Event
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from .event_contracts import validate_event_contract


@dataclass(slots=True)
class EventEnvelope:
    event_id: int
    event_type: str
    payload: dict[str, Any]
    published_at: str
    dedupe_key: str


_DEDUPE_KEY_FIELDS: dict[str, tuple[str, ...]] = {
    "count.update": ("frame_id",),
    "bubble.property.update": ("frame_id",),
    "bubble.lifecycle.end": ("track_id",),
    "track.alert": ("frame_id", "message"),
    "pipeline.error": ("stage", "error_code", "message"),
    "pipeline.cancel": ("task_id", "cancelled_at"),
}


def _utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _build_dedupe_key(event: Event) -> str:
    dedupe_fields = _DEDUPE_KEY_FIELDS.get(event.event_type)
    if dedupe_fields is None:
        raise PipelineError(
            ErrorCode.CONTRACT_VIOLATION,
            PipelineErrorContext(stage="event_bus.publish", message=f"unsupported dedupe rule for event type: {event.event_type}"),
        )
    missing = [field_name for field_name in dedupe_fields if field_name not in event.payload]
    if missing:
        raise PipelineError(
            ErrorCode.CONTRACT_VIOLATION,
            PipelineErrorContext(
                stage="event_bus.publish",
                message=f"missing dedupe fields for {event.event_type}: {','.join(sorted(missing))}",
            ),
        )
    parts = [event.event_type]
    for field_name in dedupe_fields:
        value = event.payload.get(field_name)
        parts.append(f"{field_name}={value!r}")
    return "|".join(parts)


@dataclass(slots=True)
class InMemoryEventBus:
    events: list[Event] = field(default_factory=list)
    envelopes: list[EventEnvelope] = field(default_factory=list)
    _next_event_id: int = 1
    _lock: Lock = field(default_factory=Lock)

    def publish(self, event: Event) -> None:
        if not event.event_type:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="event_bus.publish", message="event_type is required"))
        validate_event_contract(event)
        dedupe_key = _build_dedupe_key(event)
        with self._lock:
            event_id = self._next_event_id
            self._next_event_id += 1
            self.events.append(event)
            self.envelopes.append(
                EventEnvelope(
                    event_id=event_id,
                    event_type=event.event_type,
                    payload=dict(event.payload),
                    published_at=_utcnow(),
                    dedupe_key=dedupe_key,
                )
            )

    def query(self, event_type: str | None = None) -> list[Event]:
        with self._lock:
            if event_type is None:
                return list(self.events)
            return [e for e in self.events if e.event_type == event_type]

    def query_envelopes(self, event_type: str | None = None, after_event_id: int = 0) -> list[EventEnvelope]:
        if after_event_id < 0:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="event_bus.query_envelopes", message="after_event_id must be >= 0"),
            )
        with self._lock:
            rows = self.envelopes
            if event_type is not None:
                rows = [row for row in rows if row.event_type == event_type]
            return [row for row in rows if row.event_id > after_event_id]

    def clear(self) -> None:
        with self._lock:
            self.events.clear()
            self.envelopes.clear()
            self._next_event_id = 1
