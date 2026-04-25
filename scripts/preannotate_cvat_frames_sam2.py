from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.errors import ErrorCode, PipelineError, PipelineErrorContext
from src.data.sam2_preannotate import Sam2PreannotatePolicy, preannotate_cvat_frames_with_sam2


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-annotate CVAT frame package with SAM2 image masks (fail-fast).")
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--min-area", type=float, default=16.0)
    parser.add_argument("--max-area-ratio", type=float, default=0.75)
    parser.add_argument("--stability-threshold", type=float, default=0.90)
    parser.add_argument("--points-per-side", type=int, default=32)
    parser.add_argument("--model-cfg-path", type=Path, default=None)
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    args = parser.parse_args()

    model_cfg_path = args.model_cfg_path or _resolve_path(
        env_key="SAM2_MODEL_CFG_PATH",
        fallback=Path("models/sam2.1_hiera_l.yaml"),
        flag_name="--model-cfg-path",
    )
    checkpoint_path = args.checkpoint_path or _resolve_path(
        env_key="SAM2_CHECKPOINT_PATH",
        fallback=Path("models/sam2.1_hiera_large.pt"),
        flag_name="--checkpoint-path",
    )

    report = preannotate_cvat_frames_with_sam2(
        dataset_dir=args.dataset_dir,
        model_cfg_path=model_cfg_path,
        checkpoint_path=checkpoint_path,
        policy=Sam2PreannotatePolicy(
            min_area=args.min_area,
            max_area_ratio=args.max_area_ratio,
            stability_threshold=args.stability_threshold,
            points_per_side=args.points_per_side,
        ),
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _resolve_path(env_key: str, fallback: Path, flag_name: str) -> Path:
    env_value = os.getenv(env_key)
    if env_value:
        return Path(env_value)
    if fallback.exists():
        return fallback
    raise PipelineError(
        ErrorCode.EMPTY_INPUT,
        PipelineErrorContext(
            stage="data.sam2_preannotate.init",
            message=f"SAM2 path not found: set {env_key} or pass {flag_name}; tried fallback {fallback}",
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
