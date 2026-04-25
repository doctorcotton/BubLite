from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.coco_annotations import AnnotationPolicy, validate_coco_instance_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate CVAT/SAM-reviewed COCO bubble instance annotations.")
    parser.add_argument("coco_file", type=Path)
    parser.add_argument("--image-root", type=Path, default=None)
    parser.add_argument("--min-area", type=float, default=16.0)
    parser.add_argument("--max-area-ratio", type=float, default=0.75)
    parser.add_argument("--allow-missing-images", action="store_true")
    args = parser.parse_args()

    policy = AnnotationPolicy(
        min_area=args.min_area,
        max_area_ratio=args.max_area_ratio,
        require_existing_images=not args.allow_missing_images,
    )
    report = validate_coco_instance_dataset(args.coco_file, args.image_root, policy)
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
