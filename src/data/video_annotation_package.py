from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(frozen=True, slots=True)
class FrameSamplingPolicy:
    every_n_frames: int = 30
    start_frame: int = 0
    max_frames: int | None = None
    jpeg_quality: int = 95

    def validate(self) -> None:
        if self.every_n_frames <= 0:
            _fail("every_n_frames must be positive")
        if self.start_frame < 0:
            _fail("start_frame must be >= 0")
        if self.max_frames is not None and self.max_frames <= 0:
            _fail("max_frames must be positive when set")
        if not (1 <= self.jpeg_quality <= 100):
            _fail("jpeg_quality must be in [1, 100]")


@dataclass(frozen=True, slots=True)
class ExtractedFrame:
    image_id: int
    original_frame_id: int
    timestamp_sec: float
    file_name: str
    width: int
    height: int


@dataclass(frozen=True, slots=True)
class VideoAnnotationPackage:
    video_path: str
    source_id: str
    output_dir: str
    images_dir: str
    coco_file: str
    manifest_file: str
    frame_count: int
    extracted_frames: tuple[ExtractedFrame, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_path": self.video_path,
            "source_id": self.source_id,
            "output_dir": self.output_dir,
            "images_dir": self.images_dir,
            "coco_file": self.coco_file,
            "manifest_file": self.manifest_file,
            "frame_count": self.frame_count,
            "extracted_frames": [asdict(item) for item in self.extracted_frames],
        }


def prepare_cvat_video_annotation_package(
    video_path: Path,
    output_dir: Path,
    policy: FrameSamplingPolicy | None = None,
    source_id: str = "bubble-video",
) -> VideoAnnotationPackage:
    policy = policy or FrameSamplingPolicy()
    policy.validate()
    if not source_id:
        _fail("source_id is required")
    if not video_path.exists() or not video_path.is_file():
        _fail(f"video file not found: {video_path}", code=ErrorCode.EMPTY_INPUT)

    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            ErrorCode.PIPELINE_STAGE_FAILED,
            PipelineErrorContext(stage="data.video_annotation.prepare", message=f"opencv import failed: {exc!r}"),
        ) from exc

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        _fail(f"failed to open video: {video_path}", code=ErrorCode.DECODE_FAILED)

    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    extracted: list[ExtractedFrame] = []
    image_id = 1

    try:
        if policy.start_frame > 0 and not capture.set(cv2.CAP_PROP_POS_FRAMES, float(policy.start_frame)):
            _fail("failed to seek start_frame", code=ErrorCode.BAD_FRAME)

        frame_id = policy.start_frame
        while True:
            ok, image = capture.read()
            if not ok:
                break
            if image is None:
                _fail(f"decoded frame is None: frame_id={frame_id}", code=ErrorCode.BAD_FRAME)

            if (frame_id - policy.start_frame) % policy.every_n_frames == 0:
                height, width = int(image.shape[0]), int(image.shape[1])
                file_name = f"{video_path.stem}_frame_{frame_id:06d}.jpg"
                image_path = images_dir / file_name
                written = cv2.imwrite(str(image_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), policy.jpeg_quality])
                if not written:
                    raise PipelineError(
                        ErrorCode.PIPELINE_STAGE_FAILED,
                        PipelineErrorContext(stage="data.video_annotation.prepare", frame_id=frame_id, message=f"failed to write frame image: {image_path}"),
                    )
                extracted.append(
                    ExtractedFrame(
                        image_id=image_id,
                        original_frame_id=frame_id,
                        timestamp_sec=(frame_id / fps) if fps > 0 else 0.0,
                        file_name=file_name,
                        width=width,
                        height=height,
                    )
                )
                image_id += 1
                if policy.max_frames is not None and len(extracted) >= policy.max_frames:
                    break

            frame_id += 1
    finally:
        capture.release()

    if not extracted:
        _fail("no frames extracted", code=ErrorCode.EMPTY_INPUT)

    coco_file = output_dir / "annotations.coco.json"
    manifest_file = output_dir / "manifest.json"
    _write_empty_coco(coco_file, extracted)

    package = VideoAnnotationPackage(
        video_path=str(video_path),
        source_id=source_id,
        output_dir=str(output_dir),
        images_dir=str(images_dir),
        coco_file=str(coco_file),
        manifest_file=str(manifest_file),
        frame_count=frame_count,
        extracted_frames=tuple(extracted),
    )
    manifest_file.write_text(json.dumps(package.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return package


def _write_empty_coco(coco_file: Path, extracted: list[ExtractedFrame]) -> None:
    coco = {
        "info": {
            "description": "BubLite CVAT draft package. Run SAM/SAM2 pre-annotation before final training export.",
            "version": "draft-empty",
        },
        "images": [
            {
                "id": item.image_id,
                "file_name": item.file_name,
                "width": item.width,
                "height": item.height,
                "original_frame_id": item.original_frame_id,
                "timestamp_sec": item.timestamp_sec,
            }
            for item in extracted
        ],
        "annotations": [],
        "categories": [{"id": 1, "name": "bubble", "supercategory": "bubble"}],
    }
    coco_file.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")


def _fail(message: str, code: ErrorCode = ErrorCode.CONTRACT_VIOLATION) -> None:
    raise PipelineError(code, PipelineErrorContext(stage="data.video_annotation.prepare", message=message))
