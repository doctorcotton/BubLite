from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.core.errors import PipelineError
from src.data.bubble_cv import (
    BubbleCandidate,
    BubbleCvPolicy,
    BubbleDetectDiagnostics,
    BubbleDetectResult,
    _bbox_from_circle,
    _center_distance_dedupe,
    detect_bubble_candidates,
)
from src.data.opencv_preannotate import OpenCvPreannotatePolicy, preannotate_cvat_frames_with_opencv


@pytest.fixture(autouse=True)
def _mock_opencv_image_read(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.data.opencv_preannotate._read_image",
        lambda *_args, **_kwargs: np.zeros((80, 100, 3), dtype=np.uint8),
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
                "categories": [{"id": 9, "name": "bubble", "supercategory": "bubble"}],
                "annotations": [],
            }
        ),
        encoding="utf-8",
    )


def _candidate(center_x: float, center_y: float, radius: float, score: float) -> BubbleCandidate:
    polygon: list[float] = []
    for idx in range(12):
        polygon.extend([center_x + float(idx % 3), center_y + float(idx % 4)])
    bbox = (center_x - radius, center_y - radius, radius * 2.0, radius * 2.0)
    return BubbleCandidate(
        center_x=center_x,
        center_y=center_y,
        radius=radius,
        contour_area=60.0,
        circularity=0.8,
        score=score,
        bbox_xywh=bbox,
        segmentation=polygon,
    )


def test_opencv_preannotate_writes_new_coco_without_overwriting_baseline(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)

    def _fake_detect(_image_np, policy, baseline_gray=None):  # noqa: ANN001
        return BubbleDetectResult(
            candidates=(
                _candidate(20.0, 20.0, 6.0, 100.0),
                _candidate(40.0, 30.0, 5.0, 90.0),
            ),
            diagnostics=BubbleDetectDiagnostics(
                raw_contour_count=5,
                candidate_count=2,
                filtered_small_count=0,
                filtered_large_count=0,
                filtered_low_circularity_count=0,
                filtered_bad_geometry_count=0,
                filtered_outside_roi_count=0,
                filtered_background_count=0,
                deduped_center_count=0,
                deduped_nms_count=0,
                truncated_count=0,
            ),
        )

    monkeypatch.setattr("src.data.opencv_preannotate.detect_bubble_candidates", _fake_detect)
    report = preannotate_cvat_frames_with_opencv(dataset_dir=dataset_dir)

    assert report.image_count == 2
    assert report.annotation_count == 4
    assert report.high_risk_no_annotations is False
    base = json.loads((dataset_dir / "annotations.coco.json").read_text(encoding="utf-8"))
    assert base["annotations"] == []
    out = json.loads((dataset_dir / "annotations.opencv.coco.json").read_text(encoding="utf-8"))
    assert len(out["annotations"]) == 4
    assert out["annotations"][0]["id"] == 1
    assert out["annotations"][3]["id"] == 4
    assert out["annotations"][0]["category_id"] == 9


def test_opencv_preannotate_kept_count_zero_does_not_fail_batch(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)

    def _fake_detect(_image_np, policy, baseline_gray=None):  # noqa: ANN001
        return BubbleDetectResult(
            candidates=tuple(),
            diagnostics=BubbleDetectDiagnostics(
                raw_contour_count=4,
                candidate_count=3,
                filtered_small_count=1,
                filtered_large_count=0,
                filtered_low_circularity_count=1,
                filtered_bad_geometry_count=1,
                filtered_outside_roi_count=0,
                filtered_background_count=0,
                deduped_center_count=0,
                deduped_nms_count=0,
                truncated_count=0,
            ),
        )

    monkeypatch.setattr("src.data.opencv_preannotate.detect_bubble_candidates", _fake_detect)
    report = preannotate_cvat_frames_with_opencv(dataset_dir=dataset_dir)

    assert report.annotation_count == 0
    assert report.high_risk_no_annotations is True
    assert all("kept_count_zero" in row.anomaly_reasons for row in report.per_image)
    out = json.loads((dataset_dir / "annotations.opencv.coco.json").read_text(encoding="utf-8"))
    assert out["annotations"] == []


def test_opencv_preannotate_failfast_when_category_not_unique(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)
    coco_path = dataset_dir / "annotations.coco.json"
    payload = json.loads(coco_path.read_text(encoding="utf-8"))
    payload["categories"] = [{"id": 1, "name": "foam"}]
    coco_path.write_text(json.dumps(payload), encoding="utf-8")
    try:
        preannotate_cvat_frames_with_opencv(dataset_dir=dataset_dir)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "data.opencv_preannotate.load"
        assert "bubble" in exc.ctx.message


def test_opencv_preannotate_failfast_when_overwrite_disabled(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)
    try:
        preannotate_cvat_frames_with_opencv(dataset_dir=dataset_dir, output_file_name="annotations.coco.json", overwrite_output=False)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "data.opencv_preannotate.load"
        assert "overwrite" in exc.ctx.message


def test_opencv_preannotate_report_contains_hough_policy(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)

    def _fake_detect(_image_np, policy, baseline_gray=None):  # noqa: ANN001
        return BubbleDetectResult(
            candidates=tuple(),
            diagnostics=BubbleDetectDiagnostics(
                raw_contour_count=1,
                candidate_count=0,
                filtered_small_count=0,
                filtered_large_count=0,
                filtered_low_circularity_count=0,
                filtered_bad_geometry_count=0,
                filtered_outside_roi_count=0,
                filtered_background_count=0,
                deduped_center_count=0,
                deduped_nms_count=0,
                truncated_count=0,
            ),
        )

    monkeypatch.setattr("src.data.opencv_preannotate.detect_bubble_candidates", _fake_detect)
    report = preannotate_cvat_frames_with_opencv(dataset_dir=dataset_dir)
    assert report.policy["use_hough"] is True
    assert report.policy["hough_param2"] == 6.0
    assert report.policy["max_instance_area"] == 800.0
    assert report.policy["radius_similarity_ratio"] == 0.6


def test_detect_bubble_candidates_keeps_small_bubbles_with_aggressive_defaults() -> None:
    cv2 = pytest.importorskip("cv2")
    image = np.full((120, 120, 3), 220, dtype=np.uint8)
    # 这两个半径很小，验证默认策略对小气泡保持高召回。
    cv2.circle(image, (28, 30), 2, (30, 30, 30), 1)
    cv2.circle(image, (60, 40), 3, (30, 30, 30), 1)

    result = detect_bubble_candidates(image, policy=BubbleCvPolicy())

    assert len(result.candidates) >= 2
    assert result.diagnostics.filtered_small_count >= 0


def test_detect_bubble_candidates_rejects_large_and_ruler_crossing_candidates() -> None:
    cv2 = pytest.importorskip("cv2")
    image = np.full((120, 160, 3), 220, dtype=np.uint8)
    cv2.circle(image, (35, 35), 4, (30, 30, 30), 1)
    cv2.circle(image, (85, 55), 30, (30, 30, 30), 1)
    cv2.circle(image, (120, 99), 8, (30, 30, 30), 1)

    result = detect_bubble_candidates(image, policy=BubbleCvPolicy(use_hough=False))

    assert any(abs(candidate.center_x - 35) <= 3 and abs(candidate.center_y - 35) <= 3 for candidate in result.candidates)
    assert all(candidate.instance_area <= 800.0 for candidate in result.candidates)
    assert all(candidate.center_y + candidate.radius < 103 for candidate in result.candidates)


def test_center_distance_dedupe_merges_same_bubble_candidates() -> None:
    candidates = [
        _candidate(40.0, 40.0, 8.0, 120.0),
        _candidate(42.0, 41.0, 8.5, 110.0),
        _candidate(80.0, 80.0, 8.0, 100.0),
    ]

    kept, removed = _center_distance_dedupe(
        candidates,
        ratio=0.3,
        radius_similarity_ratio=0.6,
    )

    assert len(kept) == 2
    assert removed == 1
    assert any(abs(item.center_x - 40.0) <= 0.1 and abs(item.center_y - 40.0) <= 0.1 for item in kept)
    assert any(abs(item.center_x - 80.0) <= 0.1 and abs(item.center_y - 80.0) <= 0.1 for item in kept)


def test_bbox_from_circle_does_not_expand_by_one_pixel() -> None:
    x, y, w, h = _bbox_from_circle(center_x=10.0, center_y=10.0, radius=2.0, width=100, height=80)

    assert x == 8.0
    assert y == 8.0
    assert w == 4.0
    assert h == 4.0


def test_opencv_preannotate_report_exposes_truncated_count(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)

    def _fake_detect(_image_np, policy, baseline_gray=None):  # noqa: ANN001
        return BubbleDetectResult(
            candidates=(
                _candidate(20.0, 20.0, 3.0, 10.0),
                _candidate(30.0, 30.0, 3.0, 9.0),
            ),
            diagnostics=BubbleDetectDiagnostics(
                raw_contour_count=80,
                candidate_count=60,
                filtered_small_count=20,
                filtered_large_count=2,
                filtered_low_circularity_count=10,
                filtered_bad_geometry_count=5,
                filtered_outside_roi_count=0,
                filtered_background_count=0,
                deduped_center_count=8,
                deduped_nms_count=7,
                truncated_count=15,
            ),
        )

    monkeypatch.setattr("src.data.opencv_preannotate.detect_bubble_candidates", _fake_detect)
    report = preannotate_cvat_frames_with_opencv(dataset_dir=dataset_dir)

    assert report.annotation_count == 4
    assert report.per_image[0].truncated_count == 15
    assert report.per_image[1].truncated_count == 15


def test_opencv_preannotate_skip_before_start_by_frame_id(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    _write_dataset(dataset_dir)
    coco_path = dataset_dir / "annotations.coco.json"
    payload = json.loads(coco_path.read_text(encoding="utf-8"))
    payload["images"][0]["original_frame_id"] = 30
    payload["images"][1]["original_frame_id"] = 960
    coco_path.write_text(json.dumps(payload), encoding="utf-8")

    detect_called = {"count": 0}

    def _fake_detect(_image_np, policy, baseline_gray=None):  # noqa: ANN001
        detect_called["count"] += 1
        return BubbleDetectResult(
            candidates=(_candidate(20.0, 20.0, 6.0, 100.0),),
            diagnostics=BubbleDetectDiagnostics(
                raw_contour_count=5,
                candidate_count=1,
                filtered_small_count=0,
                filtered_large_count=0,
                filtered_low_circularity_count=0,
                filtered_bad_geometry_count=0,
                filtered_outside_roi_count=0,
                filtered_background_count=0,
                deduped_center_count=0,
                deduped_nms_count=0,
                truncated_count=0,
            ),
        )

    monkeypatch.setattr("src.data.opencv_preannotate.detect_bubble_candidates", _fake_detect)
    report = preannotate_cvat_frames_with_opencv(
        dataset_dir=dataset_dir,
        policy=OpenCvPreannotatePolicy(min_original_frame_id=100),
    )

    assert detect_called["count"] == 1
    assert report.skipped_before_start_count == 1
    assert report.per_image[0].skipped_before_start is True
    assert report.per_image[1].skipped_before_start is False


def test_detect_bubble_candidates_baseline_filter_rejects_static_structures() -> None:
    cv2 = pytest.importorskip("cv2")
    baseline = np.full((120, 120, 3), 220, dtype=np.uint8)
    cv2.circle(baseline, (40, 40), 6, (30, 30, 30), 1)
    current = baseline.copy()
    cv2.circle(current, (80, 80), 6, (30, 30, 30), 1)

    without_filter = detect_bubble_candidates(current, policy=BubbleCvPolicy(use_hough=False))
    with_filter = detect_bubble_candidates(
        current,
        policy=BubbleCvPolicy(use_hough=False, background_diff_threshold=8.0),
        baseline_gray=cv2.cvtColor(baseline, cv2.COLOR_BGR2GRAY),
    )

    assert len(without_filter.candidates) >= 2
    assert len(with_filter.candidates) < len(without_filter.candidates)
    assert with_filter.diagnostics.filtered_background_count >= 1
