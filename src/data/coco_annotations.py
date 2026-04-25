from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


@dataclass(frozen=True, slots=True)
class AnnotationPolicy:
    required_categories: tuple[str, ...] = ("bubble",)
    min_area: float = 16.0
    max_area_ratio: float = 0.75
    require_existing_images: bool = True
    allow_crowd: bool = False


@dataclass(frozen=True, slots=True)
class ImageAnnotationStats:
    image_id: int | str
    file_name: str
    width: int
    height: int
    instance_count: int
    total_area: float
    min_area: float | None
    max_area: float | None
    coverage_ratio: float
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DatasetValidationReport:
    image_count: int
    annotation_count: int
    category_names: tuple[str, ...]
    image_stats: tuple[ImageAnnotationStats, ...]
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_count": self.image_count,
            "annotation_count": self.annotation_count,
            "category_names": list(self.category_names),
            "image_stats": [asdict(item) for item in self.image_stats],
            "warnings": list(self.warnings),
        }


@dataclass(slots=True)
class _MutableImageStats:
    image_id: int | str
    file_name: str
    width: int
    height: int
    areas: list[float] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def freeze(self) -> ImageAnnotationStats:
        total_area = sum(self.areas)
        image_area = self.width * self.height
        return ImageAnnotationStats(
            image_id=self.image_id,
            file_name=self.file_name,
            width=self.width,
            height=self.height,
            instance_count=len(self.areas),
            total_area=total_area,
            min_area=min(self.areas) if self.areas else None,
            max_area=max(self.areas) if self.areas else None,
            coverage_ratio=total_area / image_area if image_area else 0.0,
            warnings=tuple(self.warnings),
        )


def validate_coco_instance_dataset(
    coco_file: Path,
    image_root: Path | None = None,
    policy: AnnotationPolicy | None = None,
) -> DatasetValidationReport:
    policy = policy or AnnotationPolicy()
    _validate_policy(policy)
    data = _load_coco_json(coco_file)
    images = _required_list(data, "images")
    annotations = _required_list(data, "annotations")
    categories = _required_list(data, "categories")

    category_names, allowed_category_ids = _validate_categories(categories, policy)
    image_index = _validate_images(images, image_root, policy)
    mutable_stats = {
        image_id: _MutableImageStats(
            image_id=image_id,
            file_name=image["file_name"],
            width=image["width"],
            height=image["height"],
        )
        for image_id, image in image_index.items()
    }

    seen_annotation_ids: set[int | str] = set()
    dataset_warnings: list[str] = []
    for annotation in annotations:
        annotation_id = _required_scalar(annotation, "id", "annotation")
        if annotation_id in seen_annotation_ids:
            _fail(f"duplicate annotation id: {annotation_id}")
        seen_annotation_ids.add(annotation_id)

        image_id = _required_scalar(annotation, "image_id", f"annotation {annotation_id}")
        if image_id not in image_index:
            _fail(f"annotation {annotation_id} references missing image_id: {image_id}")

        category_id = _required_scalar(annotation, "category_id", f"annotation {annotation_id}")
        if category_id not in allowed_category_ids:
            _fail(f"annotation {annotation_id} has illegal category_id: {category_id}")

        iscrowd = annotation.get("iscrowd", 0)
        if not isinstance(iscrowd, int):
            _fail(f"annotation {annotation_id} iscrowd must be an integer")
        if not policy.allow_crowd and iscrowd != 0:
            _fail(f"annotation {annotation_id} is crowd, but instance masks must be individual bubbles")

        mask_area = _annotation_area(annotation, annotation_id)
        if mask_area < policy.min_area:
            _fail(f"annotation {annotation_id} area {mask_area:.2f} is below min_area {policy.min_area:.2f}")

        image = image_index[image_id]
        image_area = image["width"] * image["height"]
        if mask_area > image_area * policy.max_area_ratio:
            mutable_stats[image_id].warnings.append(
                f"annotation {annotation_id} area {mask_area:.2f} exceeds {policy.max_area_ratio:.0%} of image area"
            )

        mutable_stats[image_id].areas.append(mask_area)

    for image_id, stats in mutable_stats.items():
        if not stats.areas:
            dataset_warnings.append(f"image {image_id} has no bubble annotations")

    return DatasetValidationReport(
        image_count=len(images),
        annotation_count=len(annotations),
        category_names=category_names,
        image_stats=tuple(stats.freeze() for stats in mutable_stats.values()),
        warnings=tuple(dataset_warnings),
    )


def _load_coco_json(coco_file: Path) -> dict[str, Any]:
    if not coco_file.exists():
        _fail(f"COCO file not found: {coco_file}", code=ErrorCode.EMPTY_INPUT)
    try:
        data = json.loads(coco_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        _fail(f"invalid COCO JSON: {exc}")
    if not isinstance(data, dict):
        _fail("COCO root must be an object")
    return data


def _validate_policy(policy: AnnotationPolicy) -> None:
    if not policy.required_categories:
        _fail("required_categories must not be empty")
    if policy.min_area <= 0:
        _fail("min_area must be > 0")
    if not (0.0 < policy.max_area_ratio <= 1.0):
        _fail("max_area_ratio must be in (0, 1]")


def _required_list(data: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = data.get(key)
    if not isinstance(value, list):
        _fail(f"COCO field '{key}' must be a list")
    if not value:
        _fail(f"COCO field '{key}' is empty", code=ErrorCode.EMPTY_INPUT)
    if not all(isinstance(item, dict) for item in value):
        _fail(f"COCO field '{key}' must contain objects")
    return value


def _validate_categories(categories: list[dict[str, Any]], policy: AnnotationPolicy) -> tuple[tuple[str, ...], set[int | str]]:
    seen_ids: set[int | str] = set()
    names: list[str] = []
    ids_by_name: dict[str, int | str] = {}
    for category in categories:
        category_id = _required_scalar(category, "id", "category")
        if category_id in seen_ids:
            _fail(f"duplicate category id: {category_id}")
        seen_ids.add(category_id)

        name = category.get("name")
        if not isinstance(name, str) or not name:
            _fail(f"category {category_id} requires non-empty name")
        if name in ids_by_name:
            _fail(f"duplicate category name: {name}")
        names.append(name)
        ids_by_name[name] = category_id

    unexpected = sorted(set(names).difference(policy.required_categories))
    missing = sorted(set(policy.required_categories).difference(names))
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing categories: {','.join(missing)}")
        if unexpected:
            details.append(f"unexpected categories: {','.join(unexpected)}")
        _fail("; ".join(details))
    return tuple(names), {ids_by_name[name] for name in policy.required_categories}


def _validate_images(
    images: list[dict[str, Any]],
    image_root: Path | None,
    policy: AnnotationPolicy,
) -> dict[int | str, dict[str, Any]]:
    image_index: dict[int | str, dict[str, Any]] = {}
    for image in images:
        image_id = _required_scalar(image, "id", "image")
        if image_id in image_index:
            _fail(f"duplicate image id: {image_id}")

        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            _fail(f"image {image_id} requires non-empty file_name")
        width = _required_positive_int(image, "width", f"image {image_id}")
        height = _required_positive_int(image, "height", f"image {image_id}")

        if image_root is not None and policy.require_existing_images:
            image_path = image_root / file_name
            if not image_path.exists():
                _fail(f"image file not found for image {image_id}: {image_path}", code=ErrorCode.EMPTY_INPUT)

        image_index[image_id] = {"file_name": file_name, "width": width, "height": height}
    return image_index


def _annotation_area(annotation: dict[str, Any], annotation_id: int | str) -> float:
    segmentation = annotation.get("segmentation")
    if not segmentation:
        _fail(f"annotation {annotation_id} has empty segmentation")

    if isinstance(segmentation, list):
        return _polygon_area(segmentation, annotation_id)

    if isinstance(segmentation, dict):
        size = segmentation.get("size")
        counts = segmentation.get("counts")
        if not (
            isinstance(size, list)
            and len(size) == 2
            and all(isinstance(value, int) and value > 0 for value in size)
            and isinstance(counts, (list, str))
            and counts
        ):
            _fail(f"annotation {annotation_id} has invalid RLE segmentation")
        area = annotation.get("area")
        if not isinstance(area, (int, float)) or area <= 0:
            _fail(f"annotation {annotation_id} uses RLE segmentation and requires positive area")
        return float(area)

    _fail(f"annotation {annotation_id} segmentation must be polygon list or RLE object")


def _polygon_area(segmentation: list[Any], annotation_id: int | str) -> float:
    total = 0.0
    for polygon in segmentation:
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2 != 0:
            _fail(f"annotation {annotation_id} has invalid polygon segmentation")
        if not all(isinstance(value, (int, float)) for value in polygon):
            _fail(f"annotation {annotation_id} polygon contains non-numeric coordinates")
        points = list(zip(polygon[0::2], polygon[1::2], strict=True))
        area = 0.0
        for idx, (x1, y1) in enumerate(points):
            x2, y2 = points[(idx + 1) % len(points)]
            area += (float(x1) * float(y2)) - (float(x2) * float(y1))
        total += abs(area) / 2.0
    if total <= 0:
        _fail(f"annotation {annotation_id} polygon area must be positive")
    return total


def _required_scalar(data: dict[str, Any], key: str, owner: str) -> int | str:
    value = data.get(key)
    if not isinstance(value, (int, str)):
        _fail(f"{owner} requires scalar {key}")
    return value


def _required_positive_int(data: dict[str, Any], key: str, owner: str) -> int:
    value = data.get(key)
    if not isinstance(value, int) or value <= 0:
        _fail(f"{owner} requires positive integer {key}")
    return value


def _fail(message: str, code: ErrorCode = ErrorCode.CONTRACT_VIOLATION) -> None:
    raise PipelineError(code, PipelineErrorContext(stage="data.coco_validate", message=message))
