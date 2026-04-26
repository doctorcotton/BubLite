from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(frozen=True, slots=True)
class Sam2PreannotatePolicy:
    mode: str = "bubble-points"
    min_area: float = 16.0
    max_area_ratio: float = 0.02
    stability_threshold: float = 0.85
    points_per_side: int = 32
    min_bubble_area: float = 12.0
    max_bubble_area: float = 800.0
    min_circularity: float = 0.35
    candidate_threshold: float = 8.0
    max_candidates_per_image: int = 500

    def validate(self) -> None:
        if self.mode not in {"auto-mask", "bubble-points"}:
            _fail("mode must be 'auto-mask' or 'bubble-points'", stage="data.sam2_preannotate.init")
        if self.min_area <= 0:
            _fail("min_area must be > 0", stage="data.sam2_preannotate.init")
        if not (0.0 < self.max_area_ratio <= 1.0):
            _fail("max_area_ratio must be in (0, 1]", stage="data.sam2_preannotate.init")
        if not (0.0 <= self.stability_threshold <= 1.0):
            _fail("stability_threshold must be in [0, 1]", stage="data.sam2_preannotate.init")
        if self.points_per_side <= 0:
            _fail("points_per_side must be > 0", stage="data.sam2_preannotate.init")
        if self.min_bubble_area <= 0:
            _fail("min_bubble_area must be > 0", stage="data.sam2_preannotate.init")
        if self.max_bubble_area <= 0:
            _fail("max_bubble_area must be > 0", stage="data.sam2_preannotate.init")
        if self.max_bubble_area < self.min_bubble_area:
            _fail("max_bubble_area must be >= min_bubble_area", stage="data.sam2_preannotate.init")
        if not (0.0 <= self.min_circularity <= 1.0):
            _fail("min_circularity must be in [0, 1]", stage="data.sam2_preannotate.init")
        if self.candidate_threshold < 0:
            _fail("candidate_threshold must be >= 0", stage="data.sam2_preannotate.init")
        if self.max_candidates_per_image <= 0:
            _fail("max_candidates_per_image must be > 0", stage="data.sam2_preannotate.init")


@dataclass(frozen=True, slots=True)
class Sam2ImageReport:
    image_id: int | str
    file_name: str
    mode: str
    candidate_point_count: int
    sam_mask_count: int
    candidate_count: int
    kept_count: int
    filtered_empty_count: int
    filtered_small_count: int
    filtered_large_count: int
    filtered_low_stability_count: int
    filtered_low_circularity_count: int
    filtered_bad_geometry_count: int
    filtered_outside_roi_count: int
    kept_area_min: float | None
    kept_area_max: float | None
    kept_area_mean: float | None


@dataclass(frozen=True, slots=True)
class Sam2PreannotateReport:
    image_count: int
    annotation_count: int
    total_candidate_count: int
    total_kept_count: int
    filtered_empty_count: int
    filtered_small_count: int
    filtered_large_count: int
    filtered_low_stability_count: int
    filtered_low_circularity_count: int
    filtered_bad_geometry_count: int
    filtered_outside_roi_count: int
    per_image: tuple[Sam2ImageReport, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_count": self.image_count,
            "annotation_count": self.annotation_count,
            "total_candidate_count": self.total_candidate_count,
            "total_kept_count": self.total_kept_count,
            "filtered_empty_count": self.filtered_empty_count,
            "filtered_small_count": self.filtered_small_count,
            "filtered_large_count": self.filtered_large_count,
            "filtered_low_stability_count": self.filtered_low_stability_count,
            "filtered_low_circularity_count": self.filtered_low_circularity_count,
            "filtered_bad_geometry_count": self.filtered_bad_geometry_count,
            "filtered_outside_roi_count": self.filtered_outside_roi_count,
            "per_image": [asdict(item) for item in self.per_image],
        }


def preannotate_cvat_frames_with_sam2(
    dataset_dir: Path,
    model_cfg_path: Path,
    checkpoint_path: Path,
    policy: Sam2PreannotatePolicy | None = None,
) -> Sam2PreannotateReport:
    run_policy = policy or Sam2PreannotatePolicy()
    run_policy.validate()
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        _fail(f"dataset_dir not found: {dataset_dir}", code=ErrorCode.EMPTY_INPUT, stage="data.sam2_preannotate.load")

    images_dir = dataset_dir / "images"
    coco_file = dataset_dir / "annotations.coco.json"
    report_file = dataset_dir / "sam2_preannotate_report.json"
    if not images_dir.exists() or not images_dir.is_dir():
        _fail(f"images dir not found: {images_dir}", code=ErrorCode.EMPTY_INPUT, stage="data.sam2_preannotate.load")
    if not coco_file.exists() or not coco_file.is_file():
        _fail(f"coco file not found: {coco_file}", code=ErrorCode.EMPTY_INPUT, stage="data.sam2_preannotate.load")

    data = _load_coco(coco_file)
    images = _required_list(data, "images", stage="data.sam2_preannotate.load")
    categories = _required_list(data, "categories", stage="data.sam2_preannotate.load")
    bubble_category_id = _resolve_bubble_category_id(categories)
    predictor = _create_sam2_image_predictor(model_cfg_path=model_cfg_path, checkpoint_path=checkpoint_path, policy=run_policy)

    annotations: list[dict[str, Any]] = []
    per_image: list[Sam2ImageReport] = []
    ann_id = 1
    filtered_empty_total = 0
    filtered_small_total = 0
    filtered_large_total = 0
    filtered_low_stability_total = 0
    filtered_low_circularity_total = 0
    filtered_bad_geometry_total = 0
    filtered_outside_roi_total = 0
    total_candidates = 0

    for image in images:
        image_id = _required_scalar(image, "id", owner="image", stage="data.sam2_preannotate.load")
        file_name = _required_string(image, "file_name", owner=f"image {image_id}", stage="data.sam2_preannotate.load")
        width = _required_positive_int(image, "width", owner=f"image {image_id}", stage="data.sam2_preannotate.load")
        height = _required_positive_int(image, "height", owner=f"image {image_id}", stage="data.sam2_preannotate.load")
        image_path = images_dir / file_name
        if not image_path.exists() or not image_path.is_file():
            _fail(f"image file not found: {image_path}", code=ErrorCode.EMPTY_INPUT, stage="data.sam2_preannotate.load")
        image_np = _read_image(image_path)
        roi_mask = _bubble_roi_mask(image_np)
        candidate_points = (
            _detect_bubble_candidate_points(image_np=image_np, policy=run_policy, roi_mask=roi_mask)
            if run_policy.mode == "bubble-points"
            else []
        )

        masks = _generate_masks_for_image(
            predictor,
            image_np=image_np,
            image_path=image_path,
            policy=run_policy,
            candidate_points=candidate_points,
        )
        if not isinstance(masks, list):
            _fail(
                f"predictor output must be list, got {type(masks).__name__}",
                stage="data.sam2_preannotate.predict",
            )
        total_candidates += len(masks)

        kept_areas: list[float] = []
        filtered_empty = 0
        filtered_small = 0
        filtered_large = 0
        filtered_low_stability = 0
        filtered_low_circularity = 0
        filtered_bad_geometry = 0
        filtered_outside_roi = 0
        image_area = float(width * height)
        min_allowed_area = run_policy.min_area if run_policy.mode == "auto-mask" else run_policy.min_bubble_area
        max_allowed_area = (
            image_area * run_policy.max_area_ratio
            if run_policy.mode == "auto-mask"
            else min(run_policy.max_bubble_area, image_area * run_policy.max_area_ratio)
        )

        for candidate in masks:
            parsed = _parse_candidate_mask(candidate, image_id=image_id)
            if parsed is None:
                filtered_empty += 1
                continue
            binary_mask, area, stability = parsed

            if stability is not None and stability < run_policy.stability_threshold:
                filtered_low_stability += 1
                continue
            if area < min_allowed_area:
                filtered_small += 1
                continue
            if area > max_allowed_area:
                filtered_large += 1
                continue
            metrics = _mask_shape_metrics(binary_mask)
            if metrics is None:
                filtered_bad_geometry += 1
                continue
            if metrics["aspect_ratio"] > 4.0 or metrics["bbox_w"] < 2.0 or metrics["bbox_h"] < 2.0:
                filtered_bad_geometry += 1
                continue
            if metrics["circularity"] < run_policy.min_circularity:
                filtered_low_circularity += 1
                continue
            if not _point_inside_roi(roi_mask, metrics["center_x"], metrics["center_y"]):
                filtered_outside_roi += 1
                continue

            segmentation = _mask_to_polygons(binary_mask, image_id=image_id)
            if not segmentation:
                filtered_bad_geometry += 1
                continue
            x, y, w, h = _bbox_from_mask(binary_mask, image_id=image_id)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": bubble_category_id,
                    "segmentation": segmentation,
                    "area": area,
                    "bbox": [x, y, w, h],
                    "iscrowd": 0,
                }
            )
            ann_id += 1
            kept_areas.append(area)

        filtered_empty_total += filtered_empty
        filtered_small_total += filtered_small
        filtered_large_total += filtered_large
        filtered_low_stability_total += filtered_low_stability
        filtered_low_circularity_total += filtered_low_circularity
        filtered_bad_geometry_total += filtered_bad_geometry
        filtered_outside_roi_total += filtered_outside_roi
        kept_count = len(kept_areas)
        per_image.append(
            Sam2ImageReport(
                image_id=image_id,
                file_name=file_name,
                mode=run_policy.mode,
                candidate_point_count=len(candidate_points),
                sam_mask_count=len(masks),
                candidate_count=len(masks),
                kept_count=kept_count,
                filtered_empty_count=filtered_empty,
                filtered_small_count=filtered_small,
                filtered_large_count=filtered_large,
                filtered_low_stability_count=filtered_low_stability,
                filtered_low_circularity_count=filtered_low_circularity,
                filtered_bad_geometry_count=filtered_bad_geometry,
                filtered_outside_roi_count=filtered_outside_roi,
                kept_area_min=min(kept_areas) if kept_areas else None,
                kept_area_max=max(kept_areas) if kept_areas else None,
                kept_area_mean=(sum(kept_areas) / kept_count) if kept_areas else None,
            )
        )

    data["annotations"] = annotations
    _write_json(coco_file, data, stage="data.sam2_preannotate.write")
    report = Sam2PreannotateReport(
        image_count=len(images),
        annotation_count=len(annotations),
        total_candidate_count=total_candidates,
        total_kept_count=len(annotations),
        filtered_empty_count=filtered_empty_total,
        filtered_small_count=filtered_small_total,
        filtered_large_count=filtered_large_total,
        filtered_low_stability_count=filtered_low_stability_total,
        filtered_low_circularity_count=filtered_low_circularity_total,
        filtered_bad_geometry_count=filtered_bad_geometry_total,
        filtered_outside_roi_count=filtered_outside_roi_total,
        per_image=tuple(per_image),
    )
    _write_json(report_file, report.to_dict(), stage="data.sam2_preannotate.write")
    return report


def _create_sam2_image_predictor(model_cfg_path: Path, checkpoint_path: Path, policy: Sam2PreannotatePolicy) -> Any:
    if not model_cfg_path.exists() or not model_cfg_path.is_file():
        _fail(f"sam2 config file not found: {model_cfg_path}", code=ErrorCode.EMPTY_INPUT, stage="data.sam2_preannotate.init")
    if not checkpoint_path.exists() or not checkpoint_path.is_file():
        _fail(f"sam2 checkpoint file not found: {checkpoint_path}", code=ErrorCode.EMPTY_INPUT, stage="data.sam2_preannotate.init")
    try:
        import torch  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"torch import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.init")
    if not torch.cuda.is_available():
        _fail("cuda is unavailable; SAM2 image preannotation requires GPU", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.init")

    try:
        from sam2.build_sam import build_sam2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"sam2 build import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.init")
    try:
        sam_model = build_sam2(str(model_cfg_path), str(checkpoint_path), device="cuda")
    except Exception as exc:  # noqa: BLE001
        _fail(f"sam2 model build failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.init")

    if policy.mode == "auto-mask":
        try:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore[attr-defined]  # noqa: PLC0415

            return SAM2AutomaticMaskGenerator(
                model=sam_model,
                points_per_side=policy.points_per_side,
                stability_score_thresh=policy.stability_threshold,
            )
        except Exception:
            # 某些版本没有 automatic_mask_generator，走 image predictor 兼容路径。
            pass
    try:
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[attr-defined]  # noqa: PLC0415

        return SAM2ImagePredictor(sam_model)
    except Exception as exc:  # noqa: BLE001
        _fail(
            f"sam2 image predictor import failed: {exc!r}",
            code=ErrorCode.PIPELINE_STAGE_FAILED,
            stage="data.sam2_preannotate.init",
        )


def _generate_masks_for_image(
    predictor: Any,
    image_np: np.ndarray,
    image_path: Path,
    policy: Sam2PreannotatePolicy,
    candidate_points: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    if policy.mode == "auto-mask" and hasattr(predictor, "generate"):
        try:
            generated = predictor.generate(image_np)
        except Exception as exc:  # noqa: BLE001
            _fail(
                f"sam2 automatic generation failed for {image_path.name}: {exc!r}",
                code=ErrorCode.PIPELINE_STAGE_FAILED,
                stage="data.sam2_preannotate.predict",
            )
        return generated
    if hasattr(predictor, "set_image") and hasattr(predictor, "predict"):
        try:
            predictor.set_image(image_np)
            height, width = image_np.shape[0], image_np.shape[1]
            points = candidate_points if policy.mode == "bubble-points" else _grid_points(width=width, height=height, per_side=policy.points_per_side)
            all_candidates: list[dict[str, Any]] = []
            for point in points:
                masks, scores, _logits = predictor.predict(
                    point_coords=np.asarray([[point[0], point[1]]], dtype=np.float32),
                    point_labels=np.asarray([1], dtype=np.int32),
                    multimask_output=True,
                )
                masks_array = np.asarray(masks)
                if masks_array.ndim == 2:
                    masks_array = masks_array[np.newaxis, :, :]
                if len(masks_array) == 0:
                    continue
                scores_array = np.asarray(scores, dtype=np.float32)
                best_idx = int(scores_array.argmax()) if len(scores_array) else 0
                score = float(scores_array[best_idx]) if best_idx < len(scores_array) else None
                all_candidates.append({"segmentation": masks_array[best_idx], "stability_score": score, "prompt_point": [point[0], point[1]]})
            return all_candidates
        except Exception as exc:  # noqa: BLE001
            _fail(
                f"sam2 image predictor failed for {image_path.name}: {exc!r}",
                code=ErrorCode.PIPELINE_STAGE_FAILED,
                stage="data.sam2_preannotate.predict",
            )
    _fail(
        "unsupported sam2 predictor instance: missing generate() and set_image()/predict()",
        code=ErrorCode.CONTRACT_VIOLATION,
        stage="data.sam2_preannotate.predict",
    )


def _detect_bubble_candidate_points(
    image_np: np.ndarray,
    policy: Sam2PreannotatePolicy,
    roi_mask: np.ndarray | None = None,
) -> list[tuple[float, float]]:
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.detect")
    gray = _to_gray_uint8(image_np)
    if roi_mask is None:
        roi_mask = _bubble_roi_mask(image_np)

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresholded = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        4,
    )
    thresholded = cv2.bitwise_and(thresholded, thresholded, mask=roi_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, kernel)
    contours, _hierarchy = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates: list[tuple[float, float, float]] = []
    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if contour_area < policy.candidate_threshold:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        bbox_area = float(w * h)
        if bbox_area < policy.min_bubble_area or bbox_area > policy.max_bubble_area:
            continue
        if w < 3 or h < 3:
            continue
        aspect_ratio = max(float(w) / float(h), float(h) / float(w))
        if aspect_ratio > 3.0:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        circularity = min(1.0, (4.0 * math.pi * max(contour_area, 1.0)) / (perimeter * perimeter))
        if circularity < policy.min_circularity:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            center_x = float(x) + (float(w) / 2.0)
            center_y = float(y) + (float(h) / 2.0)
        else:
            center_x = float(moments["m10"] / moments["m00"])
            center_y = float(moments["m01"] / moments["m00"])
        if not _point_inside_roi(roi_mask, center_x, center_y):
            continue
        score = circularity * bbox_area
        candidates.append((center_x, center_y, score))

    min_radius = max(1, int(math.sqrt(policy.min_bubble_area / math.pi) * 0.5))
    max_radius = max(min_radius + 1, int(math.sqrt(policy.max_bubble_area / math.pi)))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(4.0, float(min_radius * 2)),
        param1=80,
        param2=max(4.0, min(30.0, policy.candidate_threshold)),
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is not None:
        for center_x, center_y, radius in np.round(circles[0, :]).astype(float):
            bbox_area = float((radius * 2.0) ** 2)
            if bbox_area < policy.min_bubble_area or bbox_area > policy.max_bubble_area:
                continue
            if not _point_inside_roi(roi_mask, center_x, center_y):
                continue
            candidates.append((float(center_x), float(center_y), bbox_area))

    candidates.sort(key=lambda item: item[2], reverse=True)
    deduped: list[tuple[float, float]] = []
    min_distance = 3.0
    for center_x, center_y, _score in candidates:
        if any(((center_x - existing_x) ** 2 + (center_y - existing_y) ** 2) < (min_distance * min_distance) for existing_x, existing_y in deduped):
            continue
        deduped.append((center_x, center_y))
        if len(deduped) >= policy.max_candidates_per_image:
            break
    return deduped


def _bubble_roi_mask(image_np: np.ndarray) -> np.ndarray:
    height, width = image_np.shape[0], image_np.shape[1]
    mask = np.zeros((height, width), dtype=np.uint8)
    # CVAT frames include a ruler band at the bottom; bubble candidates should come from the dish workspace.
    usable_bottom = max(1, int(height * 0.86))
    mask[:usable_bottom, :] = 255
    return mask


def _to_gray_uint8(image_np: np.ndarray) -> np.ndarray:
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.detect")
    if image_np.ndim == 2:
        gray = image_np
    elif image_np.ndim == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    else:
        _fail(f"image array must be 2D or 3D, got shape={image_np.shape}", stage="data.sam2_preannotate.detect")
    if gray.dtype == np.uint8:
        return gray
    return np.clip(gray, 0, 255).astype(np.uint8)


def _grid_points(width: int, height: int, per_side: int) -> list[tuple[float, float]]:
    if per_side <= 1:
        return [(width / 2.0, height / 2.0)]
    xs = np.linspace(0, max(width - 1, 0), per_side)
    ys = np.linspace(0, max(height - 1, 0), per_side)
    return [(float(x), float(y)) for y in ys for x in xs]


def _parse_candidate_mask(candidate: dict[str, Any], image_id: int | str) -> tuple[np.ndarray, float, float | None] | None:
    if not isinstance(candidate, dict):
        _fail(
            f"image {image_id} candidate must be object",
            code=ErrorCode.CONTRACT_VIOLATION,
            stage="data.sam2_preannotate.filter",
        )
    seg = candidate.get("segmentation")
    if seg is None:
        return None
    arr = np.asarray(seg)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim != 2:
        _fail(
            f"image {image_id} mask must be 2D, got shape={arr.shape}",
            code=ErrorCode.CONTRACT_VIOLATION,
            stage="data.sam2_preannotate.filter",
        )
    binary = arr > 0
    area = float(binary.sum().item())
    if area <= 0:
        return None
    stability_raw = candidate.get("stability_score")
    stability: float | None = None
    if stability_raw is not None:
        if not isinstance(stability_raw, (int, float)):
            _fail(
                f"image {image_id} stability_score must be numeric",
                code=ErrorCode.CONTRACT_VIOLATION,
                stage="data.sam2_preannotate.filter",
            )
        stability = float(stability_raw)
    return binary, area, stability


def _bbox_from_mask(mask: np.ndarray, image_id: int | str) -> tuple[float, float, float, float]:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        _fail(
            f"image {image_id} mask has no foreground when building bbox",
            code=ErrorCode.INVALID_PROPERTY,
            stage="data.sam2_preannotate.filter",
        )
    x_min = float(xs.min())
    x_max = float(xs.max())
    y_min = float(ys.min())
    y_max = float(ys.max())
    return x_min, y_min, x_max - x_min + 1.0, y_max - y_min + 1.0


def _mask_shape_metrics(mask: np.ndarray) -> dict[str, float] | None:
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.filter")
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    binary = mask.astype(np.uint8)
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = sum(float(cv2.arcLength(contour, True)) for contour in contours)
    if perimeter <= 0:
        return None
    area = float(mask.sum().item())
    x_min = float(xs.min())
    x_max = float(xs.max())
    y_min = float(ys.min())
    y_max = float(ys.max())
    bbox_w = x_max - x_min + 1.0
    bbox_h = y_max - y_min + 1.0
    circularity = min(1.0, (4.0 * math.pi * area) / (perimeter * perimeter))
    return {
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "aspect_ratio": max(bbox_w / bbox_h, bbox_h / bbox_w),
        "circularity": circularity,
        "center_x": (x_min + x_max) / 2.0,
        "center_y": (y_min + y_max) / 2.0,
    }


def _point_inside_roi(roi_mask: np.ndarray, x: float, y: float) -> bool:
    height, width = roi_mask.shape[0], roi_mask.shape[1]
    xi = int(round(x))
    yi = int(round(y))
    if xi < 0 or yi < 0 or xi >= width or yi >= height:
        return False
    return bool(roi_mask[yi, xi] > 0)


def _mask_to_polygons(mask: np.ndarray, image_id: int | str) -> list[list[float]]:
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.filter")
    if not mask.any():
        _fail(
            f"image {image_id} mask has no foreground when building polygon",
            code=ErrorCode.INVALID_PROPERTY,
            stage="data.sam2_preannotate.filter",
        )
    binary = mask.astype(np.uint8)
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        perimeter = float(cv2.arcLength(contour, True))
        epsilon = max(0.5, perimeter * 0.003)
        approx = cv2.approxPolyDP(contour, epsilon, True)
        if len(approx) < 3:
            continue
        polygon: list[float] = []
        for point in approx.reshape(-1, 2):
            polygon.extend([float(point[0]), float(point[1])])
        if len(polygon) >= 6:
            polygons.append(polygon)
    return polygons


def _read_image(image_path: Path) -> np.ndarray:
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.sam2_preannotate.load")
    image = cv2.imread(str(image_path))
    if image is None:
        _fail(
            f"failed to read image file: {image_path}",
            code=ErrorCode.DECODE_FAILED,
            stage="data.sam2_preannotate.load",
        )
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _load_coco(coco_file: Path) -> dict[str, Any]:
    try:
        data = json.loads(coco_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"invalid coco json: {exc}", stage="data.sam2_preannotate.load")
    if not isinstance(data, dict):
        _fail("coco root must be object", stage="data.sam2_preannotate.load")
    return data


def _required_list(data: dict[str, Any], key: str, stage: str) -> list[dict[str, Any]]:
    value = data.get(key)
    if not isinstance(value, list):
        _fail(f"coco field '{key}' must be a list", stage=stage)
    if not value:
        _fail(f"coco field '{key}' is empty", code=ErrorCode.EMPTY_INPUT, stage=stage)
    if not all(isinstance(item, dict) for item in value):
        _fail(f"coco field '{key}' must contain objects", stage=stage)
    return value


def _resolve_bubble_category_id(categories: list[dict[str, Any]]) -> int | str:
    bubble = [item for item in categories if item.get("name") == "bubble"]
    if len(bubble) != 1:
        _fail(
            "categories must contain exactly one 'bubble' entry",
            code=ErrorCode.CONTRACT_VIOLATION,
            stage="data.sam2_preannotate.load",
        )
    return _required_scalar(bubble[0], "id", owner="category bubble", stage="data.sam2_preannotate.load")


def _required_scalar(data: dict[str, Any], key: str, owner: str, stage: str) -> int | str:
    value = data.get(key)
    if not isinstance(value, (int, str)):
        _fail(f"{owner} requires scalar {key}", stage=stage)
    return value


def _required_string(data: dict[str, Any], key: str, owner: str, stage: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        _fail(f"{owner} requires non-empty {key}", stage=stage)
    return value


def _required_positive_int(data: dict[str, Any], key: str, owner: str, stage: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or value <= 0:
        _fail(f"{owner} requires positive integer {key}", stage=stage)
    return value


def _write_json(path: Path, payload: dict[str, Any], stage: str) -> None:
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        _fail(f"failed to write json file: {path}: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage=stage)


def _fail(message: str, stage: str, code: ErrorCode = ErrorCode.CONTRACT_VIOLATION) -> None:
    raise PipelineError(code, PipelineErrorContext(stage=stage, message=message))
