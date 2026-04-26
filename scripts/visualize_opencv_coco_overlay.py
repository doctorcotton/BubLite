from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="将 COCO 标注叠加到图像，便于快速抽检。")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="CVAT 抽帧包目录（包含 images/）")
    parser.add_argument(
        "--coco-file",
        type=Path,
        default=None,
        help="COCO 文件路径，默认使用 <dataset-dir>/annotations.opencv.coco.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录，默认使用 <dataset-dir>/preview_overlay",
    )
    parser.add_argument("--max-images", type=int, default=120, help="最多导出多少张叠加图")
    parser.add_argument("--only-anomaly", action="store_true", help="只导出 report 中异常图")
    parser.add_argument(
        "--report-file",
        type=Path,
        default=None,
        help="report 路径，only-anomaly 模式下默认 <dataset-dir>/opencv_preannotate_report.json",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    images_dir = dataset_dir / "images"
    coco_file = args.coco_file or (dataset_dir / "annotations.opencv.coco.json")
    output_dir = args.output_dir or (dataset_dir / "preview_overlay")
    report_file = args.report_file or (dataset_dir / "opencv_preannotate_report.json")
    if args.max_images <= 0:
        raise ValueError("max-images 必须 > 0")
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset dir not found: {dataset_dir}")
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"images dir not found: {images_dir}")
    if not coco_file.exists() or not coco_file.is_file():
        raise FileNotFoundError(f"coco file not found: {coco_file}")

    cv2, np = _cv2_and_np()
    coco = _load_json(coco_file)
    images = _required_list(coco, "images")
    annotations = _required_list(coco, "annotations")
    _required_list(coco, "categories")

    # 按 image_id 聚合，避免每张图重复扫描 annotation。
    ann_by_image: dict[int | str, list[dict]] = defaultdict(list)
    for ann in annotations:
        image_id = ann.get("image_id")
        ann_by_image[image_id].append(ann)

    anomaly_ids: set[int | str] | None = None
    if args.only_anomaly:
        if not report_file.exists() or not report_file.is_file():
            raise FileNotFoundError(f"report file not found (only-anomaly enabled): {report_file}")
        report = _load_json(report_file)
        per_image = _required_list(report, "per_image")
        anomaly_ids = set()
        for row in per_image:
            reasons = row.get("anomaly_reasons")
            if isinstance(reasons, list) and len(reasons) > 0:
                anomaly_ids.add(row.get("image_id"))

    output_dir.mkdir(parents=True, exist_ok=True)
    exported = 0
    skipped = 0
    for image_row in images:
        if exported >= args.max_images:
            break
        image_id = image_row.get("id")
        if anomaly_ids is not None and image_id not in anomaly_ids:
            continue
        file_name = image_row.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            raise ValueError(f"invalid image file_name: {image_row}")
        image_path = images_dir / file_name
        if not image_path.exists() or not image_path.is_file():
            raise FileNotFoundError(f"image file not found: {image_path}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise RuntimeError(f"failed to decode image: {image_path}")

        anns = ann_by_image.get(image_id, [])
        if len(anns) == 0:
            skipped += 1
        rendered = _draw_annotations(cv2, np, image, anns)
        out_name = f"{Path(file_name).stem}.overlay.jpg"
        ok = cv2.imwrite(str(output_dir / out_name), rendered)
        if not ok:
            raise RuntimeError(f"failed to write overlay image: {output_dir / out_name}")
        exported += 1

    summary = {
        "dataset_dir": str(dataset_dir),
        "coco_file": str(coco_file),
        "output_dir": str(output_dir),
        "exported": exported,
        "skipped_no_annotation": skipped,
        "only_anomaly": args.only_anomaly,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _draw_annotations(cv2, np, image, anns: list[dict]):  # noqa: ANN001
    canvas = image.copy()
    for idx, ann in enumerate(anns):
        color = _color_by_index(idx)
        bbox = ann.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            x, y, w, h = bbox
            x1 = int(round(float(x)))
            y1 = int(round(float(y)))
            x2 = int(round(float(x + w)))
            y2 = int(round(float(y + h)))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1)
        segs = ann.get("segmentation")
        if isinstance(segs, list):
            for seg in segs:
                if not isinstance(seg, list) or len(seg) < 6 or len(seg) % 2 != 0:
                    continue
                pts = []
                for i in range(0, len(seg), 2):
                    pts.append([int(round(float(seg[i]))), int(round(float(seg[i + 1])))])
                contour = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(canvas, [contour], True, color, 1)
        text = f"id={ann.get('id')} area={float(ann.get('area', 0.0)):.1f}"
        anchor_y = 18 + idx * 18
        cv2.putText(canvas, text, (8, anchor_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return canvas


def _color_by_index(index: int) -> tuple[int, int, int]:
    palette = [
        (0, 255, 0),
        (0, 200, 255),
        (255, 200, 0),
        (255, 0, 255),
        (0, 128, 255),
        (255, 128, 0),
    ]
    return palette[index % len(palette)]


def _load_json(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"json root must be object: {path}")
    return payload


def _required_list(payload: dict, key: str) -> list[dict]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise ValueError(f"field '{key}' must be list")
    if not all(isinstance(item, dict) for item in value):
        raise ValueError(f"field '{key}' must contain objects")
    return value


def _cv2_and_np():
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"opencv/numpy import failed: {exc!r}") from exc
    return cv2, np


if __name__ == "__main__":
    raise SystemExit(main())
