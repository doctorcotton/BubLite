from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.video_annotation_package import FrameSamplingPolicy, prepare_cvat_video_annotation_package


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract video frames and create a draft CVAT COCO package for bubble masks.")
    parser.add_argument("video_path", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--every-n-frames", type=int, default=30)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--source-id", default="bubble-video")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    args = parser.parse_args()

    package = prepare_cvat_video_annotation_package(
        args.video_path,
        args.output_dir,
        FrameSamplingPolicy(
            every_n_frames=args.every_n_frames,
            start_frame=args.start_frame,
            max_frames=args.max_frames,
            jpeg_quality=args.jpeg_quality,
        ),
        source_id=args.source_id,
    )
    print(json.dumps(package.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
