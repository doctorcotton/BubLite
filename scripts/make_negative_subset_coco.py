from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="从现有 COCO 中抽取无标注负样本子集。")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-coco", type=Path, default=None)
    parser.add_argument("--frames", nargs="+", required=True, help="文件名列表，例如 a.jpg b.jpg")
    parser.add_argument("--output-coco", type=Path, default=None)
    parser.add_argument("--copy-images-dir", type=Path, default=None)
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    images_dir = dataset_dir / "images"
    source_coco = args.source_coco or (dataset_dir / "annotations.coco.json")
    output_coco = args.output_coco or (dataset_dir / "annotations.negative_subset.coco.json")
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset_dir not found: {dataset_dir}")
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"images dir not found: {images_dir}")
    if not source_coco.exists() or not source_coco.is_file():
        raise FileNotFoundError(f"source coco not found: {source_coco}")

    source = json.loads(source_coco.read_text(encoding="utf-8"))
    if not isinstance(source, dict):
        raise ValueError("source coco root must be object")
    images = source.get("images")
    categories = source.get("categories")
    if not isinstance(images, list) or not isinstance(categories, list):
        raise ValueError("source coco requires images/categories list")

    wanted = set(args.frames)
    selected = []
    for row in images:
        if not isinstance(row, dict):
            continue
        file_name = row.get("file_name")
        if isinstance(file_name, str) and file_name in wanted:
            selected.append(row)

    found = {row["file_name"] for row in selected if isinstance(row.get("file_name"), str)}
    missing = sorted(wanted.difference(found))
    if missing:
        raise ValueError(f"frames not found in coco images: {missing}")

    output = {
        "images": selected,
        "categories": categories,
        "annotations": [],
    }
    if "info" in source:
        output["info"] = source["info"]
    if "licenses" in source:
        output["licenses"] = source["licenses"]

    output_coco.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    copied = 0
    if args.copy_images_dir is not None:
        target_dir = args.copy_images_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for row in selected:
            file_name = row["file_name"]
            src = images_dir / file_name
            dst = target_dir / file_name
            dst.write_bytes(src.read_bytes())
            copied += 1

    summary = {
        "source_coco": str(source_coco),
        "output_coco": str(output_coco),
        "image_count": len(selected),
        "annotation_count": 0,
        "copied_images": copied,
        "missing": missing,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
