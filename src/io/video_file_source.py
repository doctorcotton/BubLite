from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.contracts import Frame
from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.core.interfaces import FrameSource


@dataclass(slots=True)
class VideoFileSource(FrameSource):
    video_path: Path
    source_id: str
    start_frame: int = 0
    max_frames: int | None = None
    session_id: str | None = None
    _capture: Any | None = field(default=None, init=False)
    _next_frame_id: int = field(default=0, init=False)
    _frames_read: int = field(default=0, init=False)

    def open(self) -> None:
        if not self.source_id:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="video.open", message="source_id is required"),
            )
        if self.session_id is not None and not self.session_id:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="video.open", source_id=self.source_id, message="session_id must be non-empty when set"),
            )
        if self.start_frame < 0:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="video.open", message="start_frame must be >= 0"),
            )
        if self.max_frames is not None and self.max_frames <= 0:
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="video.open", message="max_frames must be positive when set"),
            )
        if not self.video_path.exists() or not self.video_path.is_file():
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="video.open", source_id=self.source_id, message=f"video file not found: {self.video_path}"),
            )
        try:
            import cv2  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="video.open", source_id=self.source_id, message=f"opencv import failed: {exc!r}"),
            ) from exc

        capture = cv2.VideoCapture(str(self.video_path))
        if not capture.isOpened():
            raise PipelineError(
                ErrorCode.DECODE_FAILED,
                PipelineErrorContext(stage="video.open", source_id=self.source_id, message=f"failed to open video: {self.video_path}"),
            )
        if self.start_frame > 0 and not capture.set(cv2.CAP_PROP_POS_FRAMES, float(self.start_frame)):
            capture.release()
            raise PipelineError(
                ErrorCode.BAD_FRAME,
                PipelineErrorContext(stage="video.open", source_id=self.source_id, frame_id=self.start_frame, message="failed to seek start_frame"),
            )

        self._capture = capture
        self._next_frame_id = self.start_frame
        self._frames_read = 0

    def read(self) -> Frame:
        if self._capture is None:
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="video.read", source_id=self.source_id, message="source is not opened"),
            )
        if self.max_frames is not None and self._frames_read >= self.max_frames:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="video.read", source_id=self.source_id, frame_id=self._next_frame_id, message="max_frames reached"),
            )

        ok, image = self._capture.read()
        if not ok:
            raise PipelineError(
                ErrorCode.EMPTY_INPUT,
                PipelineErrorContext(stage="video.read", source_id=self.source_id, frame_id=self._next_frame_id, message="end of stream or failed to decode frame"),
            )
        if image is None:
            raise PipelineError(
                ErrorCode.BAD_FRAME,
                PipelineErrorContext(stage="video.read", source_id=self.source_id, frame_id=self._next_frame_id, message="decoded frame is None"),
            )

        ts_ms = float(self._capture.get(0))
        frame = Frame(
            frame_id=self._next_frame_id,
            timestamp=ts_ms / 1000.0,
            source_id=self.source_id,
            image=image,
            session_id=self.session_id,
        )
        frame.validate()
        self._next_frame_id += 1
        self._frames_read += 1
        return frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def get_meta(self) -> dict:
        if self._capture is None:
            raise PipelineError(
                ErrorCode.PIPELINE_STAGE_FAILED,
                PipelineErrorContext(stage="video.meta", source_id=self.source_id, message="source is not opened"),
            )
        return {
            "source_id": self.source_id,
            "session_id": self.session_id,
            "video_path": str(self.video_path),
            "start_frame": self.start_frame,
            "max_frames": self.max_frames,
            "next_frame_id": self._next_frame_id,
            "frames_read": self._frames_read,
            "fps": float(self._capture.get(5)),
            "frame_count": int(self._capture.get(7)),
            "width": int(self._capture.get(3)),
            "height": int(self._capture.get(4)),
        }
