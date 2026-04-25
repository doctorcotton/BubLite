import json
from pathlib import Path

from src.core.errors import PipelineError
from src.data.coco_annotations import AnnotationPolicy, validate_coco_instance_dataset


def _write_dataset(path: Path, image_name: str = "img.jpg", annotations: list[dict] | None = None) -> None:
    annotations = annotations if annotations is not None else [
        {
            "id": 1,
            "image_id": 1,
            "category_id": 1,
            "segmentation": [[0, 0, 10, 0, 10, 10, 0, 10]],
            "area": 100,
            "iscrowd": 0,
        }
    ]
    path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": image_name, "width": 100, "height": 80}],
                "categories": [{"id": 1, "name": "bubble"}],
                "annotations": annotations,
            }
        ),
        encoding="utf-8",
    )


def test_validate_coco_instance_dataset_reports_image_stats(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    image_root.mkdir()
    (image_root / "img.jpg").write_bytes(b"not-a-real-image-but-present")
    coco_file = tmp_path / "annotations.json"
    _write_dataset(coco_file)

    report = validate_coco_instance_dataset(coco_file, image_root)

    assert report.image_count == 1
    assert report.annotation_count == 1
    assert report.category_names == ("bubble",)
    assert report.image_stats[0].instance_count == 1
    assert report.image_stats[0].total_area == 100
    assert report.image_stats[0].coverage_ratio == 100 / 8000


def test_validate_coco_requires_bubble_category_only(tmp_path: Path) -> None:
    coco_file = tmp_path / "annotations.json"
    _write_dataset(coco_file)
    data = json.loads(coco_file.read_text(encoding="utf-8"))
    data["categories"].append({"id": 2, "name": "foam"})
    coco_file.write_text(json.dumps(data), encoding="utf-8")

    try:
        validate_coco_instance_dataset(coco_file, policy=AnnotationPolicy(require_existing_images=False))
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert "unexpected categories: foam" in str(exc)


def test_validate_coco_rejects_tiny_masks(tmp_path: Path) -> None:
    coco_file = tmp_path / "annotations.json"
    _write_dataset(
        coco_file,
        annotations=[
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [[0, 0, 2, 0, 2, 2, 0, 2]],
                "area": 4,
                "iscrowd": 0,
            }
        ],
    )

    try:
        validate_coco_instance_dataset(coco_file, policy=AnnotationPolicy(require_existing_images=False, min_area=16))
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert "below min_area" in str(exc)


def test_validate_coco_rejects_missing_image_files(tmp_path: Path) -> None:
    coco_file = tmp_path / "annotations.json"
    _write_dataset(coco_file, image_name="missing.jpg")

    try:
        validate_coco_instance_dataset(coco_file, tmp_path / "images")
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert "image file not found" in str(exc)


def test_validate_coco_warns_about_empty_images_and_large_masks(tmp_path: Path) -> None:
    coco_file = tmp_path / "annotations.json"
    coco_file.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "img1.jpg", "width": 100, "height": 100},
                    {"id": 2, "file_name": "img2.jpg", "width": 100, "height": 100},
                ],
                "categories": [{"id": 1, "name": "bubble"}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "segmentation": [[0, 0, 90, 0, 90, 90, 0, 90]],
                        "area": 8100,
                        "iscrowd": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    report = validate_coco_instance_dataset(
        coco_file,
        policy=AnnotationPolicy(require_existing_images=False, max_area_ratio=0.75),
    )

    assert "image 2 has no bubble annotations" in report.warnings
    assert "exceeds 75%" in report.image_stats[0].warnings[0]
