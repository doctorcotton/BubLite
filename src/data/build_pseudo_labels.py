from __future__ import annotations

import csv
from pathlib import Path

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext


def generate_pseudo_labels(seed_label_file: Path, target_frames: list[int], output_file: Path) -> int:
    if not seed_label_file.exists():
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.bootstrap", message=f"seed label file not found: {seed_label_file}"))
    if not target_frames:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.bootstrap", message="target_frames is empty"))

    with seed_label_file.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        seed_rows = list(reader)
    if not seed_rows:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.bootstrap", message="seed rows is empty"))

    rows: list[dict[str, str]] = []
    for frame_id in target_frames:
        if frame_id < 0:
            raise PipelineError(ErrorCode.BAD_FRAME, PipelineErrorContext(stage="data.bootstrap", frame_id=frame_id, message="frame id must be >= 0"))
        for item in seed_rows:
            rows.append({
                "frame_id": str(frame_id),
                "bubble_id": item["bubble_id"],
                "x1": item["x1"],
                "y1": item["y1"],
                "x2": item["x2"],
                "y2": item["y2"],
                "annotation_source": "human_seed",
                "review_status": "pending",
                "usable_for_training": "false",
            })

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "bubble_id", "x1", "y1", "x2", "y2", "annotation_source", "review_status", "usable_for_training"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def mark_review_result(dataset_file: Path, reviewer: str, approved_ids: set[str]) -> int:
    if not reviewer:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="data.review", message="reviewer is required"))
    if not dataset_file.exists():
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.review", message=f"dataset file not found: {dataset_file}"))

    with dataset_file.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.review", message="dataset is empty"))

    updated = 0
    for row in rows:
        if row["bubble_id"] in approved_ids:
            row["review_status"] = f"approved_by:{reviewer}"
            row["usable_for_training"] = "true"
            updated += 1
    if updated == 0:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="data.review", message="no rows were approved"))

    with dataset_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return updated


def export_training_labels(reviewed_dataset_file: Path, output_file: Path) -> int:
    if not reviewed_dataset_file.exists():
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.training_export", message=f"reviewed dataset file not found: {reviewed_dataset_file}"))

    with reviewed_dataset_file.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.training_export", message="reviewed dataset is empty"))

    required = {"frame_id", "bubble_id", "x1", "y1", "x2", "y2", "review_status", "usable_for_training"}
    missing = sorted(required.difference(rows[0].keys()))
    if missing:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="data.training_export", message=f"missing reviewed label columns: {','.join(missing)}"))

    approved = []
    for row in rows:
        if row["usable_for_training"] == "true" and row["review_status"].startswith("approved_by:"):
            approved.append({key: row[key] for key in ["frame_id", "bubble_id", "x1", "y1", "x2", "y2"]})
        elif row["usable_for_training"] == "true":
            raise PipelineError(
                ErrorCode.CONTRACT_VIOLATION,
                PipelineErrorContext(stage="data.training_export", message=f"training label not human-approved: bubble_id={row.get('bubble_id')}"),
            )

    if not approved:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.training_export", message="no human-approved training labels"))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame_id", "bubble_id", "x1", "y1", "x2", "y2"])
        writer.writeheader()
        writer.writerows(approved)
    return len(approved)


def stage_sam2_assisted_labels(sam2_label_file: Path, output_file: Path) -> int:
    if not sam2_label_file.exists():
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.sam2_stage", message=f"sam2 label file not found: {sam2_label_file}"))

    with sam2_label_file.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise PipelineError(ErrorCode.EMPTY_INPUT, PipelineErrorContext(stage="data.sam2_stage", message="sam2 label rows is empty"))

    required = {"frame_id", "bubble_id", "x1", "y1", "x2", "y2"}
    missing = sorted(required.difference(rows[0].keys()))
    if missing:
        raise PipelineError(ErrorCode.CONTRACT_VIOLATION, PipelineErrorContext(stage="data.sam2_stage", message=f"missing sam2 label columns: {','.join(missing)}"))

    staged: list[dict[str, str]] = []
    for row in rows:
        staged.append(
            {
                "frame_id": row["frame_id"],
                "bubble_id": row["bubble_id"],
                "x1": row["x1"],
                "y1": row["y1"],
                "x2": row["x2"],
                "y2": row["y2"],
                "annotation_source": "sam2_assisted",
                "review_status": "pending",
                "usable_for_training": "false",
            }
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_id",
                "bubble_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "annotation_source",
                "review_status",
                "usable_for_training",
            ],
        )
        writer.writeheader()
        writer.writerows(staged)
    return len(staged)
