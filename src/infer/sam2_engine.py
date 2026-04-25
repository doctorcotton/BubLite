from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.core.contracts import Detection, Frame
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.core.interfaces import InferEngine


@dataclass(slots=True)
class Sam2VideoInferEngine(InferEngine):
    video_path: Path
    model_cfg_path: Path
    checkpoint_path: Path
    prompt_points: list[tuple[float, float]]
    prompt_labels: list[int]
    obj_id: int = 1
    device: str = "cuda"
    _predictor: Any | None = field(default=None, init=False)
    _state: Any | None = field(default=None, init=False)
    _propagation: Any | None = field(default=None, init=False)

    def _validate_inputs(self) -> None:
        if self.device != "cuda":
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.sam2.init", message="SAM2 large requires device=cuda"),
            )
        if not self.video_path.exists() or not self.video_path.is_file():
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.sam2.init", message=f"video file not found: {self.video_path}"),
            )
        if not self.model_cfg_path.exists() or not self.model_cfg_path.is_file():
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.sam2.init", message=f"sam2 config file not found: {self.model_cfg_path}"),
            )
        if not self.checkpoint_path.exists() or not self.checkpoint_path.is_file():
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.sam2.init", message=f"sam2 checkpoint file not found: {self.checkpoint_path}"),
            )
        if not self.prompt_points:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.sam2.init", message="prompt_points is required"),
            )
        if len(self.prompt_points) != len(self.prompt_labels):
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.sam2.init", message="prompt_points and prompt_labels length mismatch"),
            )
        if self.obj_id <= 0:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.sam2.init", message="obj_id must be positive"),
            )

    def _ensure_ready(self) -> None:
        if self._propagation is not None:
            return
        self._validate_inputs()
        try:
            import torch  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.sam2.init", message=f"torch import failed: {exc!r}"),
            ) from exc
        if not torch.cuda.is_available():
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.sam2.init", message="cuda is unavailable; SAM2 large cannot run"),
            )
        try:
            from sam2.build_sam import build_sam2  # noqa: PLC0415
            from sam2.sam2_video_predictor import SAM2VideoPredictor  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.sam2.init", message=f"sam2 import failed: {exc!r}"),
            ) from exc

        try:
            sam_model = build_sam2(str(self.model_cfg_path), str(self.checkpoint_path), device=self.device)
            self._predictor = SAM2VideoPredictor(sam_model)
            self._state = self._predictor.init_state(video_path=str(self.video_path))
            self._predictor.add_new_points(
                self._state,
                frame_idx=0,
                obj_id=self.obj_id,
                points=np.asarray(self.prompt_points, dtype=np.float32),
                labels=np.asarray(self.prompt_labels, dtype=np.int32),
            )
            self._propagation = self._predictor.propagate_in_video(self._state)
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.sam2.init", message=f"sam2 initialization failed: {exc!r}"),
            ) from exc

    @staticmethod
    def _foreground_mask(mask: Any) -> np.ndarray:
        if hasattr(mask, "detach"):
            arr = np.asarray(mask.detach().cpu().numpy())
        else:
            arr = np.asarray(mask)
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.sam2.parse", message=f"mask must be 2D after squeeze, got shape={arr.shape}"),
            )
        return arr > 0

    @classmethod
    def _mask_area(cls, mask: Any) -> float:
        try:
            area = float(cls._foreground_mask(mask).sum().item())
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="infer.sam2.parse", message=f"invalid mask tensor: {exc!r}"),
            ) from exc
        if area <= 0:
            raise PipelineError(
                ErrorCode.INVALID_PROPERTY,
                PipelineErrorContext(stage="infer.sam2.parse", message="mask area must be positive"),
            )
        return area

    @classmethod
    def _bbox_from_mask(cls, mask: Any) -> tuple[float, float, float, float]:
        foreground = cls._foreground_mask(mask)
        ys, xs = np.where(foreground)
        if len(xs) == 0 or len(ys) == 0:
            raise PipelineError(
                ErrorCode.INVALID_PROPERTY,
                PipelineErrorContext(stage="infer.sam2.parse", message="mask has no foreground"),
            )
        return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())

    def _build_detections(self, frame_id: int, frame_idx: int, masks: Iterable[Any], obj_ids: Iterable[int]) -> list[Detection]:
        detections: list[Detection] = []
        obj_id_list = list(obj_ids)
        for idx, mask in enumerate(masks):
            area = self._mask_area(mask)
            bbox = self._bbox_from_mask(mask)
            obj_id = obj_id_list[idx] if idx < len(obj_id_list) else self.obj_id
            detections.append(
                Detection(
                    detection_id=f"sam2-{frame_idx}-{obj_id}-{idx}",
                    score=1.0,
                    bbox_xyxy=bbox,
                    mask_area_px=area,
                )
            )
        if not detections:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.sam2.parse", frame_id=frame_id, message="no masks propagated"),
            )
        return detections

    def infer(self, frame: Frame) -> list[Detection]:
        frame.validate()
        self._ensure_ready()
        try:
            frame_idx, obj_ids, masks = next(self._propagation)
        except StopIteration as exc:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="infer.sam2.predict", frame_id=frame.frame_id, source_id=frame.source_id, message="sam2 propagation ended"),
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="infer.sam2.predict", frame_id=frame.frame_id, source_id=frame.source_id, message=f"sam2 propagation failed: {exc!r}"),
            ) from exc

        if int(frame_idx) != frame.frame_id:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(
                    stage="infer.sam2.predict",
                    frame_id=frame.frame_id,
                    source_id=frame.source_id,
                    message=f"frame mismatch: expected {frame.frame_id}, got {frame_idx}",
                ),
            )
        return self._build_detections(frame.frame_id, int(frame_idx), masks, obj_ids)
