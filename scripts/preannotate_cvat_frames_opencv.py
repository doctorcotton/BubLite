from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.bubble_cv import BubbleCvPolicy
from src.data.opencv_preannotate import OpenCvPreannotatePolicy, preannotate_cvat_frames_with_opencv


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-annotate CVAT frame package with pure OpenCV (fail-fast).")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--output-file-name", type=str, default="annotations.opencv.coco.json")
    parser.add_argument("--overwrite-output", action="store_true")
    parser.add_argument("--min-contour-area", type=float, default=3.0)
    parser.add_argument("--min-instance-area", type=float, default=5.0)
    parser.add_argument("--max-instance-area", type=float, default=800.0)
    parser.add_argument("--min-circularity", type=float, default=0.18)
    parser.add_argument("--max-aspect-ratio", type=float, default=3.0)
    parser.add_argument("--max-candidates-per-image", type=int, default=1200)
    parser.add_argument("--center-distance-ratio", type=float, default=0.3)
    parser.add_argument("--radius-similarity-ratio", type=float, default=0.6)
    parser.add_argument("--nms-iou-threshold", type=float, default=0.55)
    parser.add_argument("--polygon-points", type=int, default=24)
    parser.add_argument("--roi-bottom-ratio", type=float, default=0.86)
    parser.add_argument("--disable-hough", action="store_true")
    parser.add_argument("--hough-dp", type=float, default=1.2)
    parser.add_argument("--hough-param1", type=float, default=80.0)
    parser.add_argument("--hough-param2", type=float, default=6.0)
    parser.add_argument("--hough-min-dist-factor", type=float, default=1.8)
    parser.add_argument("--max-hough-circles", type=int, default=1000)
    parser.add_argument("--pre-dedupe-limit-factor", type=float, default=4.0)
    parser.add_argument("--background-diff-threshold", type=float, default=0.0)
    parser.add_argument("--min-original-frame-id", type=int, default=None)
    parser.add_argument("--min-timestamp-sec", type=float, default=None)
    parser.add_argument("--baseline-original-frame-ids", type=int, nargs="*", default=[])
    parser.add_argument("--baseline-first-n-frames", type=int, default=0)
    parser.add_argument("--max-candidates-per-image-alert", type=int, default=500)
    parser.add_argument("--bad-geometry-ratio-alert", type=float, default=0.5)
    args = parser.parse_args()

    report = preannotate_cvat_frames_with_opencv(
        dataset_dir=args.dataset_dir,
        output_file_name=args.output_file_name,
        overwrite_output=args.overwrite_output,
        policy=OpenCvPreannotatePolicy(
            cv=BubbleCvPolicy(
                min_contour_area=args.min_contour_area,
                min_instance_area=args.min_instance_area,
                max_instance_area=args.max_instance_area,
                min_circularity=args.min_circularity,
                max_aspect_ratio=args.max_aspect_ratio,
                max_candidates_per_image=args.max_candidates_per_image,
                center_distance_ratio=args.center_distance_ratio,
                radius_similarity_ratio=args.radius_similarity_ratio,
                nms_iou_threshold=args.nms_iou_threshold,
                polygon_points=args.polygon_points,
                roi_bottom_ratio=args.roi_bottom_ratio,
                use_hough=not args.disable_hough,
                hough_dp=args.hough_dp,
                hough_param1=args.hough_param1,
                hough_param2=args.hough_param2,
                hough_min_dist_factor=args.hough_min_dist_factor,
                max_hough_circles=args.max_hough_circles,
                pre_dedupe_limit_factor=args.pre_dedupe_limit_factor,
                background_diff_threshold=args.background_diff_threshold,
            ),
            max_candidates_per_image_alert=args.max_candidates_per_image_alert,
            bad_geometry_ratio_alert=args.bad_geometry_ratio_alert,
            min_original_frame_id=args.min_original_frame_id,
            min_timestamp_sec=args.min_timestamp_sec,
            baseline_original_frame_ids=tuple(args.baseline_original_frame_ids),
            baseline_first_n_frames=args.baseline_first_n_frames,
        ),
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
