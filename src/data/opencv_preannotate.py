from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.data.bubble_cv import BubbleCvPolicy, detect_bubble_candidates


@dataclass(frozen=True, slots=True)
class OpenCvPreannotatePolicy:
    cv: BubbleCvPolicy = BubbleCvPolicy()
    max_candidates_per_image_alert: int = 500
    bad_geometry_ratio_alert: float = 0.5
    min_original_frame_id: int | None = None
    min_timestamp_sec: float | None = None
    baseline_original_frame_ids: tuple[int, ...] = tuple()
    baseline_first_n_frames: int = 0

    def validate(self) -> None:
        self.cv.validate()
        if self.max_candidates_per_image_alert <= 0:
            _fail("max_candidates_per_image_alert must be > 0", stage="data.opencv_preannotate.policy")
        if not (0.0 <= self.bad_geometry_ratio_alert <= 1.0):
            _fail("bad_geometry_ratio_alert must be in [0, 1]", stage="data.opencv_preannotate.policy")
        if self.min_original_frame_id is not None and self.min_original_frame_id < 0:
            _fail("min_original_frame_id must be >= 0", stage="data.opencv_preannotate.policy")
        if self.min_timestamp_sec is not None and self.min_timestamp_sec < 0:
            _fail("min_timestamp_sec must be >= 0", stage="data.opencv_preannotate.policy")
        if self.baseline_first_n_frames < 0:
            _fail("baseline_first_n_frames must be >= 0", stage="data.opencv_preannotate.policy")
        for frame_id in self.baseline_original_frame_ids:
            if frame_id < 0:
                _fail("baseline_original_frame_ids must be >= 0", stage="data.opencv_preannotate.policy")


@dataclass(frozen=True, slots=True)
class OpenCvImageReport:
    image_id: int | str
    file_name: str
    raw_contour_count: int
    candidate_count: int
    kept_count: int
    filtered_small_count: int
    filtered_large_count: int
    filtered_low_circularity_count: int
    filtered_bad_geometry_count: int
    filtered_outside_roi_count: int
    filtered_background_count: int
    deduped_center_count: int
    deduped_nms_count: int
    truncated_count: int
    kept_area_min: float | None
    kept_area_max: float | None
    kept_area_mean: float | None
    skipped_before_start: bool
    anomaly_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OpenCvPreannotateReport:
    image_count: int
    annotation_count: int
    total_candidate_count: int
    total_kept_count: int
    skipped_before_start_count: int
    high_risk_no_annotations: bool
    per_image: tuple[OpenCvImageReport, ...]
    policy: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_count": self.image_count,
            "annotation_count": self.annotation_count,
            "total_candidate_count": self.total_candidate_count,
            "total_kept_count": self.total_kept_count,
            "skipped_before_start_count": self.skipped_before_start_count,
            "high_risk_no_annotations": self.high_risk_no_annotations,
            "per_image": [asdict(row) for row in self.per_image],
            "policy": self.policy,
        }


def preannotate_cvat_frames_with_opencv(
    *,
    dataset_dir: Path,
    policy: OpenCvPreannotatePolicy | None = None,
    output_file_name: str = "annotations.opencv.coco.json",
    overwrite_output: bool = False,
) -> OpenCvPreannotateReport:
    run_policy = policy or OpenCvPreannotatePolicy()
    run_policy.validate()
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        _fail(f"dataset_dir not found: {dataset_dir}", code=ErrorCode.EMPTY_INPUT, stage="data.opencv_preannotate.load")

    images_dir = dataset_dir / "images"
    source_coco = dataset_dir / "annotations.coco.json"
    if not images_dir.exists() or not images_dir.is_dir():
        _fail(f"images dir not found: {images_dir}", code=ErrorCode.EMPTY_INPUT, stage="data.opencv_preannotate.load")
    if not source_coco.exists() or not source_coco.is_file():
        _fail(f"coco file not found: {source_coco}", code=ErrorCode.EMPTY_INPUT, stage="data.opencv_preannotate.load")

    if output_file_name == "annotations.coco.json" and not overwrite_output:
        _fail(
            "refuse to overwrite annotations.coco.json without explicit overwrite_output=true",
            code=ErrorCode.CONTRACT_VIOLATION,
            stage="data.opencv_preannotate.load",
        )
    output_coco = dataset_dir / output_file_name
    report_file = dataset_dir / "opencv_preannotate_report.json"

    source_data = _load_json(source_coco, stage="data.opencv_preannotate.load")
    images = _required_list(source_data, "images", stage="data.opencv_preannotate.load")
    categories = _required_list(source_data, "categories", stage="data.opencv_preannotate.load")
    bubble_category_id = _resolve_bubble_category_id(categories)

    annotations: list[dict[str, Any]] = []
    per_image: list[OpenCvImageReport] = []
    ann_id = 1
    total_candidate_count = 0
    skipped_before_start_count = 0
    baseline_gray = _build_baseline_gray(
        images=images,
        images_dir=images_dir,
        policy=run_policy,
    )

    for image in images:
        image_id = _required_scalar(image, "id", owner="image", stage="data.opencv_preannotate.load")
        file_name = _required_string(image, "file_name", owner=f"image {image_id}", stage="data.opencv_preannotate.load")
        width = _required_positive_int(image, "width", owner=f"image {image_id}", stage="data.opencv_preannotate.load")
        height = _required_positive_int(image, "height", owner=f"image {image_id}", stage="data.opencv_preannotate.load")
        image_path = images_dir / file_name
        image_np = _read_image(image_path)
        if image_np.shape[0] != height or image_np.shape[1] != width:
            _fail(
                f"image shape mismatch for {file_name}: coco=({width},{height}) actual=({image_np.shape[1]},{image_np.shape[0]})",
                stage="data.opencv_preannotate.load",
            )
        if _should_skip_before_start(image=image, policy=run_policy):
            skipped_before_start_count += 1
            per_image.append(
                OpenCvImageReport(
                    image_id=image_id,
                    file_name=file_name,
                    raw_contour_count=0,
                    candidate_count=0,
                    kept_count=0,
                    filtered_small_count=0,
                    filtered_large_count=0,
                    filtered_low_circularity_count=0,
                    filtered_bad_geometry_count=0,
                    filtered_outside_roi_count=0,
                    filtered_background_count=0,
                    deduped_center_count=0,
                    deduped_nms_count=0,
                    truncated_count=0,
                    kept_area_min=None,
                    kept_area_max=None,
                    kept_area_mean=None,
                    skipped_before_start=True,
                    anomaly_reasons=("skipped_before_start",),
                )
            )
            continue

        result = detect_bubble_candidates(image_np, policy=run_policy.cv, baseline_gray=baseline_gray)
        total_candidate_count += result.diagnostics.candidate_count
        kept_areas = [item.instance_area for item in result.candidates]
        anomaly_reasons = _collect_anomaly_reasons(
            candidate_count=result.diagnostics.candidate_count,
            kept_count=len(result.candidates),
            filtered_bad_geometry_count=result.diagnostics.filtered_bad_geometry_count,
            policy=run_policy,
        )
        for candidate in result.candidates:
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": bubble_category_id,
                    "segmentation": [candidate.segmentation],
                    "area": candidate.instance_area,
                    "bbox": [candidate.bbox_xywh[0], candidate.bbox_xywh[1], candidate.bbox_xywh[2], candidate.bbox_xywh[3]],
                    "iscrowd": 0,
                }
            )
            ann_id += 1
        per_image.append(
            OpenCvImageReport(
                image_id=image_id,
                file_name=file_name,
                raw_contour_count=result.diagnostics.raw_contour_count,
                candidate_count=result.diagnostics.candidate_count,
                kept_count=len(result.candidates),
                filtered_small_count=result.diagnostics.filtered_small_count,
                filtered_large_count=result.diagnostics.filtered_large_count,
                filtered_low_circularity_count=result.diagnostics.filtered_low_circularity_count,
                filtered_bad_geometry_count=result.diagnostics.filtered_bad_geometry_count,
                filtered_outside_roi_count=result.diagnostics.filtered_outside_roi_count,
                filtered_background_count=result.diagnostics.filtered_background_count,
                deduped_center_count=result.diagnostics.deduped_center_count,
                deduped_nms_count=result.diagnostics.deduped_nms_count,
                truncated_count=result.diagnostics.truncated_count,
                kept_area_min=min(kept_areas) if kept_areas else None,
                kept_area_max=max(kept_areas) if kept_areas else None,
                kept_area_mean=(sum(kept_areas) / float(len(kept_areas))) if kept_areas else None,
                skipped_before_start=False,
                anomaly_reasons=tuple(anomaly_reasons),
            )
        )

    output_data = {
        "images": images,
        "categories": categories,
        "annotations": annotations,
    }
    if "info" in source_data:
        output_data["info"] = source_data["info"]
    if "licenses" in source_data:
        output_data["licenses"] = source_data["licenses"]

    _write_json(output_coco, output_data, stage="data.opencv_preannotate.write")
    report = OpenCvPreannotateReport(
        image_count=len(images),
        annotation_count=len(annotations),
        total_candidate_count=total_candidate_count,
        total_kept_count=len(annotations),
        skipped_before_start_count=skipped_before_start_count,
        high_risk_no_annotations=(len(images) > 0 and len(annotations) == 0),
        per_image=tuple(per_image),
        policy={
            "min_contour_area": run_policy.cv.min_contour_area,
            "min_instance_area": run_policy.cv.min_instance_area,
            "max_instance_area": run_policy.cv.max_instance_area,
            "min_circularity": run_policy.cv.min_circularity,
            "max_aspect_ratio": run_policy.cv.max_aspect_ratio,
            "center_distance_ratio": run_policy.cv.center_distance_ratio,
            "radius_similarity_ratio": run_policy.cv.radius_similarity_ratio,
            "nms_iou_threshold": run_policy.cv.nms_iou_threshold,
            "polygon_points": run_policy.cv.polygon_points,
            "max_candidates_per_image": run_policy.cv.max_candidates_per_image,
            "use_hough": run_policy.cv.use_hough,
            "hough_dp": run_policy.cv.hough_dp,
            "hough_param1": run_policy.cv.hough_param1,
            "hough_param2": run_policy.cv.hough_param2,
            "hough_min_dist_factor": run_policy.cv.hough_min_dist_factor,
            "max_hough_circles": run_policy.cv.max_hough_circles,
            "pre_dedupe_limit_factor": run_policy.cv.pre_dedupe_limit_factor,
            "max_candidates_per_image_alert": run_policy.max_candidates_per_image_alert,
            "bad_geometry_ratio_alert": run_policy.bad_geometry_ratio_alert,
            "min_original_frame_id": run_policy.min_original_frame_id,
            "min_timestamp_sec": run_policy.min_timestamp_sec,
            "baseline_original_frame_ids": list(run_policy.baseline_original_frame_ids),
            "baseline_first_n_frames": run_policy.baseline_first_n_frames,
            "output_file_name": output_file_name,
            "overwrite_output": overwrite_output,
        },
    )
    _write_json(report_file, report.to_dict(), stage="data.opencv_preannotate.write")
    return report


def _collect_anomaly_reasons(
    *,
    candidate_count: int,
    kept_count: int,
    filtered_bad_geometry_count: int,
    policy: OpenCvPreannotatePolicy,
) -> list[str]:
    reasons: list[str] = []
    if kept_count == 0:
        reasons.append("kept_count_zero")
    if candidate_count > policy.max_candidates_per_image_alert:
        reasons.append("candidate_count_exceed_alert")
    bad_ratio = float(filtered_bad_geometry_count) / float(max(candidate_count, 1))
    if bad_ratio > policy.bad_geometry_ratio_alert:
        reasons.append("bad_geometry_ratio_high")
    return reasons


def _should_skip_before_start(*, image: dict[str, Any], policy: OpenCvPreannotatePolicy) -> bool:
    if policy.min_original_frame_id is not None:
        original_frame_id = image.get("original_frame_id")
        if not isinstance(original_frame_id, int):
            _fail(
                "min_original_frame_id is set but image.original_frame_id is missing or invalid",
                stage="data.opencv_preannotate.load",
            )
        if original_frame_id < policy.min_original_frame_id:
            return True
    if policy.min_timestamp_sec is not None:
        timestamp_sec = image.get("timestamp_sec")
        if not isinstance(timestamp_sec, (int, float)):
            _fail(
                "min_timestamp_sec is set but image.timestamp_sec is missing or invalid",
                stage="data.opencv_preannotate.load",
            )
        if float(timestamp_sec) < policy.min_timestamp_sec:
            return True
    return False


def _build_baseline_gray(
    *,
    images: list[dict[str, Any]],
    images_dir: Path,
    policy: OpenCvPreannotatePolicy,
):
    if policy.cv.background_diff_threshold <= 0:
        return None
    selected: list[dict[str, Any]] = []
    if policy.baseline_original_frame_ids:
        expected = set(policy.baseline_original_frame_ids)
        for row in images:
            original_frame_id = row.get("original_frame_id")
            if isinstance(original_frame_id, int) and original_frame_id in expected:
                selected.append(row)
        found = {int(row.get("original_frame_id")) for row in selected}
        missing = sorted(expected - found)
        if missing:
            _fail(
                f"baseline_original_frame_ids not found in images: {missing}",
                stage="data.opencv_preannotate.load",
            )
    elif policy.baseline_first_n_frames > 0:
        pairs: list[tuple[int, dict[str, Any]]] = []
        for row in images:
            original_frame_id = row.get("original_frame_id")
            if not isinstance(original_frame_id, int):
                _fail(
                    "baseline_first_n_frames requires image.original_frame_id",
                    stage="data.opencv_preannotate.load",
                )
            pairs.append((original_frame_id, row))
        pairs.sort(key=lambda item: item[0])
        selected = [row for _, row in pairs[: policy.baseline_first_n_frames]]
    else:
        _fail(
            "background_diff_threshold > 0 requires baseline_original_frame_ids or baseline_first_n_frames",
            stage="data.opencv_preannotate.policy",
        )

    if len(selected) == 0:
        _fail("baseline selection is empty", stage="data.opencv_preannotate.load")
    gray_frames = []
    expected_shape: tuple[int, int] | None = None
    for row in selected:
        file_name = _required_string(
            row,
            "file_name",
            owner=f"baseline image {row.get('id')}",
            stage="data.opencv_preannotate.load",
        )
        image_path = images_dir / file_name
        image_np = _read_image(image_path)
        gray = _to_gray_uint8(image_np)
        if expected_shape is None:
            expected_shape = gray.shape
        elif gray.shape != expected_shape:
            _fail(
                f"baseline image shape mismatch: expected={expected_shape} actual={gray.shape} file={file_name}",
                stage="data.opencv_preannotate.load",
            )
        gray_frames.append(gray.astype("float32"))
    return sum(gray_frames) / float(len(gray_frames))


def _read_image(path: Path):
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.opencv_preannotate.load")
    if not path.exists() or not path.is_file():
        _fail(f"image file not found: {path}", code=ErrorCode.EMPTY_INPUT, stage="data.opencv_preannotate.load")
    image = cv2.imread(str(path))
    if image is None:
        _fail(f"failed to decode image file: {path}", code=ErrorCode.DECODE_FAILED, stage="data.opencv_preannotate.load")
    return image


def _to_gray_uint8(image_np):
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.opencv_preannotate.load")
    if image_np.ndim == 2:
        gray = image_np
    elif image_np.ndim == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    else:
        _fail(f"image array must be 2D/3D, got shape={image_np.shape}", stage="data.opencv_preannotate.load")
    if gray.dtype == np.uint8:
        return gray
    return gray.clip(0, 255).astype(np.uint8)


def _load_json(path: Path, stage: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"invalid json: {path}: {exc}", stage=stage)
    if not isinstance(payload, dict):
        _fail(f"json root must be object: {path}", stage=stage)
    return payload


def _required_list(data: dict[str, Any], key: str, stage: str) -> list[dict[str, Any]]:
    value = data.get(key)
    if not isinstance(value, list):
        _fail(f"field '{key}' must be list", stage=stage)
    if not all(isinstance(item, dict) for item in value):
        _fail(f"field '{key}' must contain objects", stage=stage)
    return value


def _resolve_bubble_category_id(categories: list[dict[str, Any]]) -> int | str:
    matched = [item for item in categories if item.get("name") == "bubble"]
    if len(matched) != 1:
        _fail(
            "categories must contain exactly one category with name='bubble'",
            code=ErrorCode.CONTRACT_VIOLATION,
            stage="data.opencv_preannotate.load",
        )
    return _required_scalar(matched[0], "id", owner="bubble category", stage="data.opencv_preannotate.load")


def _required_scalar(data: dict[str, Any], key: str, owner: str, stage: str) -> int | str:
    value = data.get(key)
    if not isinstance(value, (int, str)):
        _fail(f"{owner} requires scalar field: {key}", stage=stage)
    return value


def _required_string(data: dict[str, Any], key: str, owner: str, stage: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        _fail(f"{owner} requires non-empty field: {key}", stage=stage)
    return value


def _required_positive_int(data: dict[str, Any], key: str, owner: str, stage: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or value <= 0:
        _fail(f"{owner} requires positive int field: {key}", stage=stage)
    return value


def _write_json(path: Path, payload: dict[str, Any], stage: str) -> None:
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        _fail(f"failed to write json: {path}: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage=stage)


def _fail(message: str, stage: str, code: ErrorCode = ErrorCode.CONTRACT_VIOLATION) -> None:
    raise PipelineError(code, PipelineErrorContext(stage=stage, message=message))
