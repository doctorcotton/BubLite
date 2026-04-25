from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.contracts import Detection, Frame
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.core.interfaces import InferEngine


@dataclass(slots=True)
class YoloInferEngine(InferEngine):
    model_path: str
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    _model: Any | None = field(default=None, init=False)

    def _ensure_model(self) -> Any:
        if not self.model_path:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.yolo.init", message="model_path is required"),
            )
        model_file = Path(self.model_path)
        if not model_file.exists() or not model_file.is_file():
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.yolo.init", message=f"model file not found: {self.model_path}"),
            )
        if not (0.0 < self.conf_threshold <= 1.0):
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.yolo.init", message="conf_threshold must be in (0, 1]"),
            )
        if not (0.0 < self.iou_threshold <= 1.0):
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.yolo.init", message="iou_threshold must be in (0, 1]"),
            )
        if self._model is not None:
            return self._model

        try:
            from ultralytics import YOLO  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.yolo.init", message=f"ultralytics import failed: {exc!r}"),
            ) from exc

        try:
            self._model = YOLO(self.model_path)
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.yolo.init", message=f"failed to load yolo model: {exc!r}"),
            ) from exc
        return self._model

    def infer(self, frame: Frame) -> list[Detection]:
        frame.validate()
        model = self._ensure_model()
        try:
            results = model.predict(frame.image, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.yolo.predict", frame_id=frame.frame_id, source_id=frame.source_id, message=f"predict failed: {exc!r}"),
            ) from exc

        if not results:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.yolo.predict", frame_id=frame.frame_id, source_id=frame.source_id, message="empty yolo result"),
            )

        result = results[0]
        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        if masks is None or getattr(masks, "data", None) is None:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.yolo.parse", frame_id=frame.frame_id, source_id=frame.source_id, message="segmentation masks are required"),
            )
        if boxes is None or getattr(boxes, "xyxy", None) is None or getattr(boxes, "conf", None) is None:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.yolo.parse", frame_id=frame.frame_id, source_id=frame.source_id, message="boxes/conf are required"),
            )

        mask_data = masks.data
        xyxy = boxes.xyxy
        conf = boxes.conf
        count = len(mask_data)
        if len(xyxy) != count or len(conf) != count:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.yolo.parse", frame_id=frame.frame_id, source_id=frame.source_id, message="mask and box count mismatch"),
            )
        if count == 0:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.yolo.parse", frame_id=frame.frame_id, source_id=frame.source_id, message="no instances detected"),
            )

        detections: list[Detection] = []
        for idx in range(count):
            score = float(conf[idx].item())
            if score <= 0:
                raise PipelineError(
                    ErrorCode.CONTRACT_VIOLATION,
                    PipelineErrorContext(stage="infer.yolo.parse", frame_id=frame.frame_id, source_id=frame.source_id, message="invalid confidence score"),
                )
            bbox_raw = xyxy[idx]
            bbox = (
                float(bbox_raw[0].item()),
                float(bbox_raw[1].item()),
                float(bbox_raw[2].item()),
                float(bbox_raw[3].item()),
            )
            mask = mask_data[idx]
            area = float(mask.sum().item())
            if area <= 0:
                raise PipelineError(
                    ErrorCode.INVALID_PROPERTY,
                    PipelineErrorContext(stage="infer.yolo.parse", frame_id=frame.frame_id, source_id=frame.source_id, message="mask area must be positive"),
                )
            detections.append(
                Detection(
                    detection_id=f"{frame.frame_id}-{idx}",
                    score=score,
                    bbox_xyxy=bbox,
                    mask_area_px=area,
                )
            )
        return detections
