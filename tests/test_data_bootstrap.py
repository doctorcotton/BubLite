import csv
from pathlib import Path

from src.core.errors import PipelineError
from src.data.build_pseudo_labels import generate_pseudo_labels, mark_review_result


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
