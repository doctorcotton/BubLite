from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(frozen=True, slots=True)
class Sam2PreannotatePolicy:
    min_area: float = 16.0
    max_area_ratio: float = 0.75
    stability_threshold: float = 0.90
    points_per_side: int = 32

    def validate(self) -> None:
        if self.min_area <= 0:
            _fail("min_area must be > 0", stage="data.sam2_preannotate.init")
        if not (0.0 < self.max_area_ratio <= 1.0):
            _fail("max_area_ratio must be in (0, 1]", stage="data.sam2_preannotate.init")
        if not (0.0 <= self.stability_threshold <= 1.0):
            _fail("stability_threshold must be in [0, 1]", stage="data.sam2_preannotate.init")
        if self.points_per_side <= 0:
            _fail("points_per_side must be > 0", stage="data.sam2_preannotate.init")


@dataclass(frozen=True, slots=True)
class Sam2ImageReport:
    image_id: int | str
    file_name: str
    candidate_count: int
    kept_count: int
    filtered_empty_count: int
    filtered_small_count: int
    filtered_large_count: int
    filtered_low_stability_count: int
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

        masks = _generate_masks_for_image(
            predictor,
            image_np=image_np,
            image_path=image_path,
            points_per_side=run_policy.points_per_side,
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
        image_area = float(width * height)

        for candidate in masks:
            parsed = _parse_candidate_mask(candidate, image_id=image_id)
            if parsed is None:
                filtered_empty += 1
                continue
            binary_mask, area, stability = parsed

            if stability is not None and stability < run_policy.stability_threshold:
                filtered_low_stability += 1
                continue
            if area < run_policy.min_area:
                filtered_small += 1
                continue
            if area > image_area * run_policy.max_area_ratio:
                filtered_large += 1
                continue

            segmentation = _mask_to_polygon(binary_mask, image_id=image_id)
            x, y, w, h = _bbox_from_mask(binary_mask, image_id=image_id)
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": bubble_category_id,
                    "segmentation": [segmentation],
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
        kept_count = len(kept_areas)
        per_image.append(
            Sam2ImageReport(
                image_id=image_id,
                file_name=file_name,
                candidate_count=len(masks),
                kept_count=kept_count,
                filtered_empty_count=filtered_empty,
                filtered_small_count=filtered_small,
                filtered_large_count=filtered_large,
                filtered_low_stability_count=filtered_low_stability,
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
    points_per_side: int,
) -> list[dict[str, Any]]:
    if hasattr(predictor, "generate"):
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
            points = _grid_points(width=width, height=height, per_side=points_per_side)
            all_candidates: list[dict[str, Any]] = []
            for point in points:
                masks, scores, _logits = predictor.predict(
                    point_coords=np.asarray([[point[0], point[1]]], dtype=np.float32),
                    point_labels=np.asarray([1], dtype=np.int32),
                    multimask_output=True,
                )
                for idx, mask in enumerate(np.asarray(masks)):
                    score = float(np.asarray(scores)[idx]) if idx < len(scores) else None
                    all_candidates.append({"segmentation": mask, "stability_score": score})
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


def _mask_to_polygon(mask: np.ndarray, image_id: int | str) -> list[float]:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        _fail(
            f"image {image_id} mask has no foreground when building polygon",
            code=ErrorCode.INVALID_PROPERTY,
            stage="data.sam2_preannotate.filter",
        )
    x_min = float(xs.min())
    x_max = float(xs.max())
    y_min = float(ys.min())
    y_max = float(ys.max())
    # 用外接矩形近似多边形，保证COCO实例分割字段完整可导入。
    return [x_min, y_min, x_max, y_min, x_max, y_max, x_min, y_max]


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
    return image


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
