from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4

from src.core.contracts import Calibration
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.core.interfaces import CalibrationRepository


def _utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass(slots=True)
class InMemoryCalibrationStore(CalibrationRepository):
    _items: dict[str, Calibration] = field(default_factory=dict)
    _latest_by_scope: dict[tuple[str, str | None], str] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def create(
        self,
        *,
        source_id: str,
        image_frame_id: int,
        point_a_px: tuple[float, float],
        point_b_px: tuple[float, float],
        known_length_mm: float,
        session_id: str | None = None,
    ) -> Calibration:
        calibration = Calibration.from_points(
            calibration_id=str(uuid4()),
            source_id=source_id,
            image_frame_id=image_frame_id,
            point_a_px=point_a_px,
            point_b_px=point_b_px,
            known_length_mm=known_length_mm,
            session_id=session_id,
            created_at=_utcnow(),
        )
        self.save(calibration)
        return calibration

    def save(self, calibration: Calibration) -> None:
        calibration.validate()
        with self._lock:
            self._items[calibration.calibration_id] = calibration
            self._latest_by_scope[(calibration.source_id, calibration.session_id)] = calibration.calibration_id

    def get_latest(self, source_id: str, session_id: str | None = None) -> Calibration | None:
        if not source_id:
            raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="calibration.get", message="source_id is required"))
        with self._lock:
            calibration_id = self._latest_by_scope.get((source_id, session_id))
            if calibration_id is None and session_id is not None:
                calibration_id = self._latest_by_scope.get((source_id, None))
            if calibration_id is None:
                return None
            return self._items[calibration_id]

    def as_response(self, calibration: Calibration) -> dict:
        calibration.validate()
        return asdict(calibration)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._latest_by_scope.clear()
