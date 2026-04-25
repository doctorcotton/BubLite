from __future__ import annotations

from dataclasses import dataclass

from src.core.contracts import Event
from .event_bus import InMemoryEventBus


@dataclass(slots=True)
class ApiService:
    bus: InMemoryEventBus

    def get_current_summary(self) -> dict:
        count_events = self.bus.query("count.update")
        if not count_events:
            return {"ready": False, "message": "no count events"}
        last = count_events[-1].payload
        return {"ready": True, **last}

    def get_window_metrics(self, start_ts: float, end_ts: float) -> dict:
        matched: list[Event] = []
        for ev in self.bus.query():
            ts = ev.payload.get("timestamp")
            if ts is not None and start_ts <= ts <= end_ts:
                matched.append(ev)
        return {"events": len(matched), "event_types": sorted({m.event_type for m in matched})}

    def get_pipeline_status(self, state: dict) -> dict:
        return {
            "running": bool(state.get("running", False)),
            "last_report": state.get("last_report"),
            "last_error": state.get("last_error"),
        }

    def get_pipeline_task_status(self, task: dict | None) -> dict:
        if task is None:
            return {"ready": False, "message": "task not found"}
        return {"ready": True, "task": task}

    def get_pipeline_task_history(self, tasks: list[dict]) -> dict:
        return {"items": tasks, "total": len(tasks)}

    def get_cancel_response(self, task: dict) -> dict:
        return {
            "ok": True,
            "task_id": task["task_id"],
            "status": task["status"],
            "cancel_requested": bool(task.get("cancel_requested")),
            "cancel_reason": task.get("cancel_reason"),
            "cancelled_at": task.get("cancelled_at"),
        }
