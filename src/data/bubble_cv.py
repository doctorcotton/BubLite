from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(frozen=True, slots=True)
class BubbleCvPolicy:
    min_contour_area: float = 3.0
    min_instance_area: float = 5.0
    max_instance_area: float = 800.0
    min_circularity: float = 0.18
    max_aspect_ratio: float = 3.0
    max_candidates_per_image: int = 1200
    center_distance_ratio: float = 0.3
    radius_similarity_ratio: float = 0.6
    nms_iou_threshold: float = 0.55
    polygon_points: int = 24
    roi_bottom_ratio: float = 0.86
    use_hough: bool = True
    hough_dp: float = 1.2
    hough_param1: float = 80.0
    hough_param2: float = 6.0
    hough_min_dist_factor: float = 1.8
    max_hough_circles: int = 1000
    pre_dedupe_limit_factor: float = 4.0
    background_diff_threshold: float = 0.0

    def validate(self) -> None:
        if self.min_contour_area <= 0:
            _fail("min_contour_area must be > 0", stage="data.bubble_cv.policy")
        if self.min_instance_area <= 0:
            _fail("min_instance_area must be > 0", stage="data.bubble_cv.policy")
        if self.max_instance_area < self.min_instance_area:
            _fail("max_instance_area must be >= min_instance_area", stage="data.bubble_cv.policy")
        if not (0.0 <= self.min_circularity <= 1.0):
            _fail("min_circularity must be in [0, 1]", stage="data.bubble_cv.policy")
        if self.max_aspect_ratio <= 1.0:
            _fail("max_aspect_ratio must be > 1", stage="data.bubble_cv.policy")
        if self.max_candidates_per_image <= 0:
            _fail("max_candidates_per_image must be > 0", stage="data.bubble_cv.policy")
        if self.center_distance_ratio <= 0:
            _fail("center_distance_ratio must be > 0", stage="data.bubble_cv.policy")
        if not (0.0 <= self.radius_similarity_ratio <= 1.0):
            _fail("radius_similarity_ratio must be in [0, 1]", stage="data.bubble_cv.policy")
        if not (0.0 < self.nms_iou_threshold < 1.0):
            _fail("nms_iou_threshold must be in (0, 1)", stage="data.bubble_cv.policy")
        if self.polygon_points < 12:
            _fail("polygon_points must be >= 12", stage="data.bubble_cv.policy")
        if not (0.0 < self.roi_bottom_ratio <= 1.0):
            _fail("roi_bottom_ratio must be in (0, 1]", stage="data.bubble_cv.policy")
        if self.hough_dp <= 0:
            _fail("hough_dp must be > 0", stage="data.bubble_cv.policy")
        if self.hough_param1 <= 0 or self.hough_param2 <= 0:
            _fail("hough_param1/hough_param2 must be > 0", stage="data.bubble_cv.policy")
        if self.hough_min_dist_factor <= 0:
            _fail("hough_min_dist_factor must be > 0", stage="data.bubble_cv.policy")
        if self.max_hough_circles <= 0:
            _fail("max_hough_circles must be > 0", stage="data.bubble_cv.policy")
        if self.pre_dedupe_limit_factor < 1.0:
            _fail("pre_dedupe_limit_factor must be >= 1", stage="data.bubble_cv.policy")
        if self.background_diff_threshold < 0:
            _fail("background_diff_threshold must be >= 0", stage="data.bubble_cv.policy")


@dataclass(frozen=True, slots=True)
class BubbleCandidate:
    center_x: float
    center_y: float
    radius: float
    contour_area: float
    circularity: float
    score: float
    bbox_xywh: tuple[float, float, float, float]
    segmentation: list[float]

    @property
    def instance_area(self) -> float:
        return math.pi * self.radius * self.radius


@dataclass(frozen=True, slots=True)
class BubbleDetectDiagnostics:
    raw_contour_count: int
    candidate_count: int
    filtered_small_count: int
    filtered_large_count: int
    filtered_low_circularity_count: int
    filtered_bad_geometry_count: int
    filtered_outside_roi_count: int
    filtered_background_count: int
    deduped_center_count: int
    deduped_nms_count: int
    truncated_count: int


@dataclass(frozen=True, slots=True)
class BubbleDetectResult:
    candidates: tuple[BubbleCandidate, ...]
    diagnostics: BubbleDetectDiagnostics


def bubble_roi_mask(image_np: np.ndarray, roi_bottom_ratio: float = 0.86) -> np.ndarray:
    if image_np.ndim < 2:
        _fail(f"image array must be 2D/3D, got shape={image_np.shape}", stage="data.bubble_cv.roi")
    height, width = image_np.shape[0], image_np.shape[1]
    if height <= 0 or width <= 0:
        _fail(f"image shape is invalid: {image_np.shape}", stage="data.bubble_cv.roi")
    usable_bottom = max(1, int(height * roi_bottom_ratio))
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[:usable_bottom, :] = 255
    return mask


def detect_bubble_candidates(
    image_np: np.ndarray,
    policy: BubbleCvPolicy,
    baseline_gray: np.ndarray | None = None,
) -> BubbleDetectResult:
    policy.validate()
    cv2 = _cv2()
    gray = _to_gray_uint8(image_np)
    if baseline_gray is not None:
        if baseline_gray.shape != gray.shape:
            _fail(
                f"baseline shape mismatch: baseline={baseline_gray.shape} current={gray.shape}",
                stage="data.bubble_cv.detect",
            )
        if baseline_gray.dtype != np.uint8:
            baseline_gray = np.clip(baseline_gray, 0, 255).astype(np.uint8)
    roi_mask = bubble_roi_mask(image_np, roi_bottom_ratio=policy.roi_bottom_ratio)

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
    thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_OPEN, kernel)
    contours, _hierarchy = cv2.findContours(thresholded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    provisional: list[BubbleCandidate] = []
    filtered_small = 0
    filtered_large = 0
    filtered_low_circularity = 0
    filtered_bad_geometry = 0
    filtered_outside_roi = 0
    filtered_background = 0

    height, width = gray.shape[0], gray.shape[1]
    for contour in contours:
        contour_area = float(cv2.contourArea(contour))
        if contour_area < policy.min_contour_area:
            filtered_small += 1
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            filtered_bad_geometry += 1
            continue
        circularity = min(1.0, (4.0 * math.pi * contour_area) / (perimeter * perimeter))
        if circularity < policy.min_circularity:
            filtered_low_circularity += 1
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if w < 2 or h < 2:
            filtered_bad_geometry += 1
            continue
        aspect_ratio = max(float(w) / float(h), float(h) / float(w))
        if aspect_ratio > policy.max_aspect_ratio:
            filtered_bad_geometry += 1
            continue

        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        radius = float(radius)
        if radius <= 0:
            filtered_bad_geometry += 1
            continue
        if not _circle_inside_roi(roi_mask, center_x, center_y, radius):
            filtered_outside_roi += 1
            continue

        instance_area = math.pi * radius * radius
        if instance_area < policy.min_instance_area:
            filtered_small += 1
            continue
        if instance_area > policy.max_instance_area:
            filtered_large += 1
            continue
        if not _passes_background_filter(
            gray=gray,
            baseline_gray=baseline_gray,
            policy=policy,
            center_x=center_x,
            center_y=center_y,
            radius=radius,
        ):
            filtered_background += 1
            continue

        bbox = _bbox_from_circle(center_x, center_y, radius, width=width, height=height)
        segmentation = _circle_polygon(center_x, center_y, radius, points=policy.polygon_points, width=width, height=height)
        score = circularity * instance_area
        provisional.append(
            BubbleCandidate(
                center_x=float(center_x),
                center_y=float(center_y),
                radius=radius,
                contour_area=contour_area,
                circularity=circularity,
                score=score,
                bbox_xywh=bbox,
                segmentation=segmentation,
            )
        )

    if policy.use_hough:
        min_radius = max(1, int(math.sqrt(policy.min_instance_area / math.pi) * 0.5))
        max_radius = max(min_radius + 1, int(math.sqrt(policy.max_instance_area / math.pi)))
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=policy.hough_dp,
            minDist=max(4.0, float(min_radius) * policy.hough_min_dist_factor),
            param1=policy.hough_param1,
            param2=policy.hough_param2,
            minRadius=min_radius,
            maxRadius=max_radius,
        )
        if circles is not None:
            hough_added = 0
            for center_x, center_y, radius in np.round(circles[0, :]).astype(float):
                if radius <= 0:
                    continue
                if not _circle_inside_roi(roi_mask, center_x, center_y, float(radius)):
                    continue
                instance_area = math.pi * radius * radius
                if instance_area < policy.min_instance_area or instance_area > policy.max_instance_area:
                    continue
                if not _passes_background_filter(
                    gray=gray,
                    baseline_gray=baseline_gray,
                    policy=policy,
                    center_x=center_x,
                    center_y=center_y,
                    radius=float(radius),
                ):
                    filtered_background += 1
                    continue
                bbox = _bbox_from_circle(center_x, center_y, radius, width=width, height=height)
                segmentation = _circle_polygon(center_x, center_y, radius, points=policy.polygon_points, width=width, height=height)
                provisional.append(
                    BubbleCandidate(
                        center_x=float(center_x),
                        center_y=float(center_y),
                        radius=float(radius),
                        contour_area=float(instance_area),
                        circularity=1.0,
                        score=float(instance_area),
                        bbox_xywh=bbox,
                        segmentation=segmentation,
                    )
                )
                hough_added += 1
                if hough_added >= policy.max_hough_circles:
                    break

    provisional.sort(key=lambda item: item.score, reverse=True)
    pre_dedupe_limit = max(policy.max_candidates_per_image, int(policy.max_candidates_per_image * policy.pre_dedupe_limit_factor))
    if len(provisional) > pre_dedupe_limit:
        provisional = provisional[:pre_dedupe_limit]
    after_center, deduped_center = _center_distance_dedupe(
        provisional,
        ratio=policy.center_distance_ratio,
        radius_similarity_ratio=policy.radius_similarity_ratio,
    )
    after_nms, deduped_nms = _nms_by_iou(after_center, threshold=policy.nms_iou_threshold)

    truncated = 0
    if len(after_nms) > policy.max_candidates_per_image:
        truncated = len(after_nms) - policy.max_candidates_per_image
        after_nms = after_nms[: policy.max_candidates_per_image]

    return BubbleDetectResult(
        candidates=tuple(after_nms),
        diagnostics=BubbleDetectDiagnostics(
            raw_contour_count=len(contours),
            candidate_count=len(provisional),
            filtered_small_count=filtered_small,
            filtered_large_count=filtered_large,
            filtered_low_circularity_count=filtered_low_circularity,
            filtered_bad_geometry_count=filtered_bad_geometry,
            filtered_outside_roi_count=filtered_outside_roi,
            filtered_background_count=filtered_background,
            deduped_center_count=deduped_center,
            deduped_nms_count=deduped_nms,
            truncated_count=truncated,
        ),
    )


def _center_distance_dedupe(
    candidates: list[BubbleCandidate],
    ratio: float,
    radius_similarity_ratio: float,
) -> tuple[list[BubbleCandidate], int]:
    kept: list[BubbleCandidate] = []
    removed = 0
    for candidate in candidates:
        too_close = False
        for existing in kept:
            if _is_same_instance_candidate(
                candidate=candidate,
                existing=existing,
                center_distance_ratio=ratio,
                radius_similarity_ratio=radius_similarity_ratio,
            ):
                too_close = True
                break
        if too_close:
            removed += 1
            continue
        kept.append(candidate)
    return kept, removed


def _is_same_instance_candidate(
    *,
    candidate: BubbleCandidate,
    existing: BubbleCandidate,
    center_distance_ratio: float,
    radius_similarity_ratio: float,
) -> bool:
    distance = math.hypot(candidate.center_x - existing.center_x, candidate.center_y - existing.center_y)
    # 阈值按较大半径计算，优先合并同一气泡附近的重复候选。
    distance_threshold = max(1.0, max(candidate.radius, existing.radius) * center_distance_ratio)
    if distance > distance_threshold:
        return False
    radius_delta = abs(candidate.radius - existing.radius)
    radius_threshold = max(1.0, max(candidate.radius, existing.radius) * radius_similarity_ratio)
    return radius_delta <= radius_threshold


def _nms_by_iou(candidates: list[BubbleCandidate], threshold: float) -> tuple[list[BubbleCandidate], int]:
    kept: list[BubbleCandidate] = []
    removed = 0
    for candidate in candidates:
        suppressed = False
        for existing in kept:
            if _bbox_iou(candidate.bbox_xywh, existing.bbox_xywh) > threshold:
                suppressed = True
                break
        if suppressed:
            removed += 1
            continue
        kept.append(candidate)
    return kept, removed


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2 = ax1 + aw
    ay2 = ay1 + ah
    bx2 = bx1 + bw
    by2 = by1 + bh
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    union = (aw * ah) + (bw * bh) - inter
    if union <= 0:
        return 0.0
    return inter / union


def _circle_polygon(center_x: float, center_y: float, radius: float, points: int, width: int, height: int) -> list[float]:
    polygon: list[float] = []
    for idx in range(points):
        theta = (2.0 * math.pi * float(idx)) / float(points)
        x = center_x + radius * math.cos(theta)
        y = center_y + radius * math.sin(theta)
        polygon.append(float(min(max(x, 0.0), float(width - 1))))
        polygon.append(float(min(max(y, 0.0), float(height - 1))))
    return polygon


def _bbox_from_circle(center_x: float, center_y: float, radius: float, width: int, height: int) -> tuple[float, float, float, float]:
    x1 = max(0.0, center_x - radius)
    y1 = max(0.0, center_y - radius)
    x2 = min(float(width - 1), center_x + radius)
    y2 = min(float(height - 1), center_y + radius)
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return float(x1), float(y1), float(w), float(h)


def _to_gray_uint8(image_np: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    if image_np.ndim == 2:
        gray = image_np
    elif image_np.ndim == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
    else:
        _fail(f"image array must be 2D/3D, got shape={image_np.shape}", stage="data.bubble_cv.detect")
    if gray.dtype == np.uint8:
        return gray
    return np.clip(gray, 0, 255).astype(np.uint8)


def _point_inside_roi(roi_mask: np.ndarray, x: float, y: float) -> bool:
    height, width = roi_mask.shape[0], roi_mask.shape[1]
    xi = int(round(x))
    yi = int(round(y))
    if xi < 0 or yi < 0 or xi >= width or yi >= height:
        return False
    return bool(roi_mask[yi, xi] > 0)


def _circle_inside_roi(roi_mask: np.ndarray, center_x: float, center_y: float, radius: float) -> bool:
    if radius <= 0:
        return False
    check_points = (
        (center_x, center_y),
        (center_x - radius, center_y),
        (center_x + radius, center_y),
        (center_x, center_y - radius),
        (center_x, center_y + radius),
    )
    return all(_point_inside_roi(roi_mask, x, y) for x, y in check_points)


def _passes_background_filter(
    *,
    gray: np.ndarray,
    baseline_gray: np.ndarray | None,
    policy: BubbleCvPolicy,
    center_x: float,
    center_y: float,
    radius: float,
) -> bool:
    if baseline_gray is None or policy.background_diff_threshold <= 0:
        return True
    # 仅在候选圆附近做差分，避免全图噪声影响。
    x1, y1, w, h = _bbox_from_circle(center_x, center_y, radius, width=gray.shape[1], height=gray.shape[0])
    xi1 = int(round(x1))
    yi1 = int(round(y1))
    xi2 = int(round(x1 + w))
    yi2 = int(round(y1 + h))
    xi1 = max(0, min(xi1, gray.shape[1] - 1))
    yi1 = max(0, min(yi1, gray.shape[0] - 1))
    xi2 = max(xi1 + 1, min(xi2, gray.shape[1]))
    yi2 = max(yi1 + 1, min(yi2, gray.shape[0]))
    current_patch = gray[yi1:yi2, xi1:xi2].astype(np.int16)
    baseline_patch = baseline_gray[yi1:yi2, xi1:xi2].astype(np.int16)
    if current_patch.size == 0 or baseline_patch.size == 0:
        return False
    mean_abs_diff = float(np.abs(current_patch - baseline_patch).mean())
    return mean_abs_diff >= policy.background_diff_threshold


def _cv2() -> Any:
    try:
        import cv2  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        _fail(f"opencv import failed: {exc!r}", code=ErrorCode.PIPELINE_STAGE_FAILED, stage="data.bubble_cv.detect")
    return cv2


def _fail(message: str, stage: str, code: ErrorCode = ErrorCode.CONTRACT_VIOLATION) -> None:
    raise PipelineError(code, PipelineErrorContext(stage=stage, message=message))
