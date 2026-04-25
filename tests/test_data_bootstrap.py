import csv
from pathlib import Path

from src.core.errors import PipelineError
from src.data.build_pseudo_labels import export_training_labels, generate_pseudo_labels, mark_review_result, stage_sam2_assisted_labels
from src.data.hard_samples import HardSample, HardSamplePool


def test_generate_and_review(tmp_path: Path) -> None:
    seed = tmp_path / "seed.csv"
    with seed.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["bubble_id", "x1", "y1", "x2", "y2"])
        writer.writeheader()
        writer.writerow({"bubble_id": "b1", "x1": 1, "y1": 2, "x2": 3, "y2": 4})

    out = tmp_path / "pseudo.csv"
    count = generate_pseudo_labels(seed, [10, 11], out)
    assert count == 2

    updated = mark_review_result(out, "alice", {"b1"})
    assert updated == 2
    with out.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert all(row["review_status"] == "approved_by:alice" for row in rows)
    assert all(row["usable_for_training"] == "true" for row in rows)


def test_review_requires_updates(tmp_path: Path) -> None:
    dataset = tmp_path / "dataset.csv"
    with dataset.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "bubble_id", "x1", "y1", "x2", "y2", "review_status"])
        writer.writeheader()
        writer.writerow({"frame_id": 1, "bubble_id": "b1", "x1": 1, "y1": 1, "x2": 2, "y2": 2, "review_status": "pending"})
    try:
        mark_review_result(dataset, "alice", {"x"})
        assert False, "expected PipelineError"
    except PipelineError:
        assert True


def test_sam2_assisted_labels_are_staged_for_review_only(tmp_path: Path) -> None:
    source = tmp_path / "sam2.csv"
    with source.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "bubble_id", "x1", "y1", "x2", "y2"])
        writer.writeheader()
        writer.writerow({"frame_id": 1, "bubble_id": "b1", "x1": 1, "y1": 1, "x2": 2, "y2": 2})
    out = tmp_path / "staged.csv"
    assert stage_sam2_assisted_labels(source, out) == 1
    with out.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["annotation_source"] == "sam2_assisted"
    assert rows[0]["review_status"] == "pending"
    assert rows[0]["usable_for_training"] == "false"


def test_training_export_requires_human_approved_labels(tmp_path: Path) -> None:
    source = tmp_path / "sam2.csv"
    with source.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "bubble_id", "x1", "y1", "x2", "y2"])
        writer.writeheader()
        writer.writerow({"frame_id": 1, "bubble_id": "b1", "x1": 1, "y1": 1, "x2": 2, "y2": 2})
    staged = tmp_path / "staged.csv"
    stage_sam2_assisted_labels(source, staged)
    try:
        export_training_labels(staged, tmp_path / "train.csv")
        assert False, "expected PipelineError"
    except PipelineError:
        assert True

    mark_review_result(staged, "human-reviewer", {"b1"})
    assert export_training_labels(staged, tmp_path / "train.csv") == 1
    with (tmp_path / "train.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert "review_status" not in rows[0]


def test_hard_sample_pool_requires_pending_review() -> None:
    pool = HardSamplePool()
    pool.add(HardSample(source_id="cam-1", frame_id=5, reason="low_confidence", score=0.2))
    assert pool.list_pending()[0]["usable_for_training"] is False
    try:
        pool.add(HardSample(source_id="cam-1", frame_id=5, reason="low_confidence", usable_for_training=True))
        assert False, "expected PipelineError"
    except PipelineError:
        assert True
