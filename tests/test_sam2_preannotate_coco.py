import json
from pathlib import Path

import numpy as np
import pytest

from src.core.errors import PipelineError
from src.data.coco_annotations import AnnotationPolicy, validate_coco_instance_dataset
from src.data.sam2_preannotate import (
    Sam2PreannotatePolicy,
    _detect_bubble_candidate_points,
    _mask_to_polygons,
    preannotate_cvat_frames_with_sam2,
)


def _write_dataset(dataset_dir: Path) -> None:
    images_dir = dataset_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    (images_dir / "img1.jpg").write_bytes(b"fake-image")
    (images_dir / "img2.jpg").write_bytes(b"fake-image")
    (dataset_dir / "annotations.coco.json").write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "img1.jpg", "width": 100, "height": 80},
                    {"id": 2, "file_name": "img2.jpg", "width": 100, "height": 80},
                ],
                "categories": [{"id": 1, "name": "bubble", "supercategory": "bubble"}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )


def test_preannotate_writes_coco_and_report(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)
    cfg = tmp_path / "sam2.yaml"
    ckpt = tmp_path / "sam2.pt"
    cfg.write_text("x", encoding="utf-8")
    ckpt.write_bytes(b"x")

    class _FakePredictor:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, _image):
            self.calls += 1
            if self.calls == 1:
                good = np.zeros((80, 100), dtype=np.uint8)
                good[10:15, 10:20] = 1  # area=50
                tiny = np.zeros((80, 100), dtype=np.uint8)
                tiny[1:2, 1:2] = 1  # area=1
                large = np.ones((80, 100), dtype=np.uint8)  # area=8000
                return [
                    {"segmentation": good, "stability_score": 0.95},
                    {"segmentation": tiny, "stability_score": 0.95},
                    {"segmentation": large, "stability_score": 0.95},
                    {"segmentation": np.zeros((80, 100), dtype=np.uint8), "stability_score": 0.95},
                    {"segmentation": good, "stability_score": 0.1},
                ]
            good2 = np.zeros((80, 100), dtype=np.uint8)
            good2[20:26, 30:36] = 1  # area=36
            return [{"segmentation": good2, "stability_score": 0.99}]

    monkeypatch.setattr("src.data.sam2_preannotate._create_sam2_image_predictor", lambda *args, **kwargs: _FakePredictor())
    monkeypatch.setattr("src.data.sam2_preannotate._read_image", lambda *_args, **_kwargs: np.zeros((80, 100, 3), dtype=np.uint8))

    report = preannotate_cvat_frames_with_sam2(
        dataset_dir=dataset_dir,
        model_cfg_path=cfg,
        checkpoint_path=ckpt,
        policy=Sam2PreannotatePolicy(mode="auto-mask", min_area=16, max_area_ratio=0.75, stability_threshold=0.9),
    )

    assert report.image_count == 2
    assert report.total_candidate_count == 6
    assert report.annotation_count == 2
    assert report.filtered_small_count == 1
    assert report.filtered_large_count == 1
    assert report.filtered_empty_count == 1
    assert report.filtered_low_stability_count == 1
    assert report.filtered_low_circularity_count == 0

    coco_data = json.loads((dataset_dir / "annotations.coco.json").read_text(encoding="utf-8"))
    assert len(coco_data["annotations"]) == 2
    assert coco_data["annotations"][0]["id"] == 1
    assert coco_data["annotations"][1]["id"] == 2
    assert coco_data["annotations"][0]["image_id"] == 1
    assert coco_data["annotations"][1]["image_id"] == 2
    assert coco_data["annotations"][0]["category_id"] == 1
    assert isinstance(coco_data["annotations"][0]["segmentation"], list)

    validate_coco_instance_dataset(
        dataset_dir / "annotations.coco.json",
        dataset_dir / "images",
        policy=AnnotationPolicy(min_area=16, max_area_ratio=0.75),
    )

    report_data = json.loads((dataset_dir / "sam2_preannotate_report.json").read_text(encoding="utf-8"))
    assert report_data["image_count"] == 2
    assert report_data["annotation_count"] == 2
    assert len(report_data["per_image"]) == 2
    assert report_data["per_image"][0]["mode"] == "auto-mask"
    assert report_data["per_image"][0]["sam_mask_count"] == 5


def test_bubble_points_mode_uses_cv_candidates_as_sam_prompts(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)
    cfg = tmp_path / "sam2.yaml"
    ckpt = tmp_path / "sam2.pt"
    cfg.write_text("x", encoding="utf-8")
    ckpt.write_bytes(b"x")

    class _FakePredictor:
        def __init__(self) -> None:
            self.points: list[tuple[float, float]] = []

        def set_image(self, _image) -> None:
            return None

        def predict(self, point_coords, point_labels, multimask_output):
            assert point_labels.tolist() == [1]
            assert multimask_output is True
            self.points.append((float(point_coords[0][0]), float(point_coords[0][1])))
            mask = np.zeros((80, 100), dtype=np.uint8)
            x = int(point_coords[0][0])
            y = int(point_coords[0][1])
            mask[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4] = 1
            return np.asarray([mask]), np.asarray([0.99]), None

    fake_predictor = _FakePredictor()
    monkeypatch.setattr("src.data.sam2_preannotate._create_sam2_image_predictor", lambda *args, **kwargs: fake_predictor)
    monkeypatch.setattr("src.data.sam2_preannotate._read_image", lambda *_args, **_kwargs: np.zeros((80, 100, 3), dtype=np.uint8))
    monkeypatch.setattr(
        "src.data.sam2_preannotate._detect_bubble_candidate_points",
        lambda **_kwargs: [(20.0, 20.0), (40.0, 30.0)],
    )

    report = preannotate_cvat_frames_with_sam2(
        dataset_dir=dataset_dir,
        model_cfg_path=cfg,
        checkpoint_path=ckpt,
        policy=Sam2PreannotatePolicy(mode="bubble-points", max_area_ratio=0.75),
    )

    assert report.image_count == 2
    assert report.total_candidate_count == 4
    assert report.annotation_count == 4
    assert report.per_image[0].candidate_point_count == 2
    assert fake_predictor.points[:2] == [(20.0, 20.0), (40.0, 30.0)]


def test_cv_candidate_detection_filters_ruler_band() -> None:
    cv2 = pytest.importorskip("cv2")
    image = np.full((120, 160, 3), 220, dtype=np.uint8)
    cv2.circle(image, (40, 40), 8, (40, 40, 40), 1)
    cv2.circle(image, (80, 112), 8, (40, 40, 40), 1)

    points = _detect_bubble_candidate_points(
        image_np=image,
        policy=Sam2PreannotatePolicy(
            mode="bubble-points",
            min_bubble_area=20,
            max_bubble_area=1000,
            min_circularity=0.15,
            candidate_threshold=4,
        ),
    )

    assert any(abs(x - 40) <= 3 and abs(y - 40) <= 3 for x, y in points)
    assert all(y < 103 for _x, y in points)


def test_mask_to_polygons_uses_real_contour() -> None:
    mask = np.zeros((30, 30), dtype=np.uint8)
    mask[5:20, 5:8] = 1
    mask[17:20, 5:18] = 1

    polygons = _mask_to_polygons(mask, image_id=1)

    assert polygons
    assert len(polygons[0]) > 8


def test_preannotate_failfast_when_category_invalid(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)
    cfg = tmp_path / "sam2.yaml"
    ckpt = tmp_path / "sam2.pt"
    cfg.write_text("x", encoding="utf-8")
    ckpt.write_bytes(b"x")

    coco_path = dataset_dir / "annotations.coco.json"
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    data["categories"] = [{"id": 1, "name": "foam"}]
    coco_path.write_text(json.dumps(data), encoding="utf-8")

    monkeypatch.setattr("src.data.sam2_preannotate._create_sam2_image_predictor", lambda *args, **kwargs: object())
    monkeypatch.setattr("src.data.sam2_preannotate._read_image", lambda *_args, **_kwargs: np.zeros((80, 100, 3), dtype=np.uint8))

    try:
        preannotate_cvat_frames_with_sam2(
            dataset_dir=dataset_dir,
            model_cfg_path=cfg,
            checkpoint_path=ckpt,
        )
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "data.sam2_preannotate.load"
        assert "bubble" in exc.ctx.message
