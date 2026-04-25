from __future__ import annotations

from dataclasses import dataclass, field

from src.core.contracts import Event
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from .event_contracts import validate_event_contract


@dataclass(slots=True)
class InMemoryEventBus:
    events: list[Event] = field(default_factory=list)

    def publish(self, event: Event) -> None:
        if not event.event_type:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="event_bus.publish", message="event_type is required"))
        validate_event_contract(event)
        self.events.append(event)

    def query(self, event_type: str | None = None) -> list[Event]:
        if event_type is None:
            return list(self.events)
        return [e for e in self.events if e.event_type == event_type]
