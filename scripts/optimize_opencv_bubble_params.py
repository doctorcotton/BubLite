from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.bubble_cv import BubbleCvPolicy, detect_bubble_candidates
from src.data.opencv_preannotate import _load_json, _required_list


@dataclass(frozen=True, slots=True)
class ParamSpec:
    name: str
    low: float
    high: float
    is_int: bool = False


@dataclass(frozen=True, slots=True)
class FrameEval:
    original_frame_id: int
    kept_count: int
    candidate_count: int
    deduped_nms_count: int
    truncated_count: int
    kept_area_mean: float


def main() -> int:
    parser = argparse.ArgumentParser(description="OpenCV 气泡参数自迭代优化器（30 组科学采样 + 多轮优化）")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--target-original-frame-ids", type=int, nargs="+", default=[30, 960])
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260426)
    parser.add_argument("--score-empty-frame-id", type=int, default=30)
    parser.add_argument("--score-dense-frame-id", type=int, default=960)
    parser.add_argument("--min-improvement", type=float, default=5.0)
    args = parser.parse_args()

    if args.samples < 10:
        raise ValueError("samples 必须 >= 10")
    if args.rounds <= 0:
        raise ValueError("rounds 必须 > 0")
    if args.top_k <= 0:
        raise ValueError("top-k 必须 > 0")

    rng = random.Random(args.seed)
    dataset_dir = args.dataset_dir
    output_dir = args.output_dir or (dataset_dir / "opencv_param_optimization")
    output_dir.mkdir(parents=True, exist_ok=True)

    images_dir = dataset_dir / "images"
    coco_file = dataset_dir / "annotations.coco.json"
    if not images_dir.exists() or not images_dir.is_dir():
        raise FileNotFoundError(f"images dir not found: {images_dir}")
    if not coco_file.exists() or not coco_file.is_file():
        raise FileNotFoundError(f"coco file not found: {coco_file}")

    cv2, np = _cv2_and_np()
    coco = _load_json(coco_file, stage="optimize_opencv_bubble_params.load")
    images = _required_list(coco, "images", stage="optimize_opencv_bubble_params.load")

    targets = _resolve_target_frames(images, args.target_original_frame_ids)
    frame_images: dict[int, Any] = {}
    for frame_id, row in targets.items():
        image_path = images_dir / row["file_name"]
        image_np = cv2.imread(str(image_path))
        if image_np is None:
            raise RuntimeError(f"failed to decode target image: {image_path}")
        frame_images[frame_id] = image_np

    specs = _default_specs()
    best_score_history: list[float] = []
    previous_top: list[dict[str, Any]] = []
    stop_reason = "round_limit_reached"
    for round_idx in range(1, args.rounds + 1):
        round_dir = output_dir / f"round_{round_idx:02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        if round_idx == 1:
            params = _generate_initial_params(rng=rng, specs=specs, samples=args.samples)
        else:
            params = _generate_next_round_params(
                rng=rng,
                specs=specs,
                previous_top=previous_top,
                samples=args.samples,
            )
        _write_json(round_dir / "params.json", {"round": round_idx, "params": params})

        metrics: list[dict[str, Any]] = []
        preview_dir = round_dir / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        for idx, policy_kwargs in enumerate(params):
            policy = BubbleCvPolicy(**policy_kwargs)
            rows: list[FrameEval] = []
            for frame_id in args.target_original_frame_ids:
                result = detect_bubble_candidates(frame_images[frame_id], policy=policy)
                kept_areas = [item.instance_area for item in result.candidates]
                rows.append(
                    FrameEval(
                        original_frame_id=frame_id,
                        kept_count=len(result.candidates),
                        candidate_count=result.diagnostics.candidate_count,
                        deduped_nms_count=result.diagnostics.deduped_nms_count,
                        truncated_count=result.diagnostics.truncated_count,
                        kept_area_mean=(sum(kept_areas) / float(len(kept_areas))) if kept_areas else 0.0,
                    )
                )
                rendered = _render_overlay(cv2=cv2, np=np, image=frame_images[frame_id], result=result, title=f"run={idx:03d} frame={frame_id}")
                out_file = preview_dir / f"run_{idx:03d}_frame_{frame_id}.overlay.jpg"
                ok = cv2.imwrite(str(out_file), rendered)
                if not ok:
                    raise RuntimeError(f"failed to write preview: {out_file}")
            score = _score_rows(
                rows=rows,
                empty_frame_id=args.score_empty_frame_id,
                dense_frame_id=args.score_dense_frame_id,
            )
            by_frame = {row.original_frame_id: asdict(row) for row in rows}
            metrics.append(
                {
                    "run_index": idx,
                    "score": score,
                    "policy": policy_kwargs,
                    "frames": by_frame,
                }
            )

        metrics.sort(key=lambda item: float(item["score"]), reverse=True)
        _write_json(round_dir / "metrics.json", {"round": round_idx, "metrics": metrics})
        _write_csv(round_dir / "metrics.csv", metrics=metrics, target_frame_ids=args.target_original_frame_ids)
        _write_markdown_ranking(round_dir / "ranking.md", round_idx=round_idx, metrics=metrics, top_k=args.top_k)

        previous_top = [item["policy"] for item in metrics[: args.top_k]]
        best_score = float(metrics[0]["score"]) if metrics else -math.inf
        best_score_history.append(best_score)
        if len(best_score_history) >= 2:
            improvement = best_score_history[-1] - best_score_history[-2]
            if improvement < args.min_improvement:
                stop_reason = f"converged_improvement_lt_{args.min_improvement}"
                break

    summary = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "target_original_frame_ids": args.target_original_frame_ids,
        "rounds_executed": len(best_score_history),
        "best_score_history": best_score_history,
        "stop_reason": stop_reason,
    }
    _write_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _default_specs() -> tuple[ParamSpec, ...]:
    return (
        ParamSpec("hough_param2", 5.0, 16.0, False),
        ParamSpec("hough_min_dist_factor", 1.0, 2.2, False),
        ParamSpec("center_distance_ratio", 0.15, 0.55, False),
        ParamSpec("nms_iou_threshold", 0.35, 0.8, False),
        ParamSpec("max_hough_circles", 300.0, 1400.0, True),
        ParamSpec("max_candidates_per_image", 300.0, 1800.0, True),
        ParamSpec("min_instance_area", 5.0, 30.0, False),
        ParamSpec("max_instance_area", 300.0, 900.0, False),
    )


def _generate_initial_params(*, rng: random.Random, specs: tuple[ParamSpec, ...], samples: int) -> list[dict[str, Any]]:
    anchor_params = _anchor_params()
    lhs_count = max(0, samples - len(anchor_params))
    generated = _latin_hypercube(rng=rng, specs=specs, samples=lhs_count)
    merged = anchor_params + generated
    return merged[:samples]


def _generate_next_round_params(
    *,
    rng: random.Random,
    specs: tuple[ParamSpec, ...],
    previous_top: list[dict[str, Any]],
    samples: int,
) -> list[dict[str, Any]]:
    if not previous_top:
        return _generate_initial_params(rng=rng, specs=specs, samples=samples)
    params: list[dict[str, Any]] = []
    max_trials = samples * 20
    trials = 0
    while len(params) < samples and trials < max_trials:
        trials += 1
        base = rng.choice(previous_top)
        candidate = dict(base)
        for spec in specs:
            span = spec.high - spec.low
            # 局部扰动半径按参数区间的 10% 处理，平衡探索与收敛。
            delta = (rng.random() * 2.0 - 1.0) * span * 0.1
            value = float(candidate.get(spec.name, spec.low)) + delta
            value = max(spec.low, min(spec.high, value))
            if spec.is_int:
                value = int(round(value))
            candidate[spec.name] = value
        params.append(_normalize_policy_kwargs(candidate))
    return params


def _anchor_params() -> list[dict[str, Any]]:
    anchors = [
        BubbleCvPolicy(),
        BubbleCvPolicy(hough_param2=5.0, max_hough_circles=1200, max_candidates_per_image=1500, center_distance_ratio=0.2, nms_iou_threshold=0.75),
        BubbleCvPolicy(hough_param2=12.0, max_hough_circles=500, max_candidates_per_image=600, center_distance_ratio=0.45, nms_iou_threshold=0.45),
        BubbleCvPolicy(hough_param2=8.0, max_hough_circles=1000, max_candidates_per_image=1600, center_distance_ratio=0.25, nms_iou_threshold=0.7),
        BubbleCvPolicy(hough_param2=6.0, min_instance_area=4.0, max_instance_area=700, max_hough_circles=1200, max_candidates_per_image=1800),
        BubbleCvPolicy(hough_param2=9.0, center_distance_ratio=0.15, nms_iou_threshold=0.8, max_hough_circles=900),
    ]
    return [_policy_to_dict(item) for item in anchors]


def _latin_hypercube(*, rng: random.Random, specs: tuple[ParamSpec, ...], samples: int) -> list[dict[str, Any]]:
    if samples <= 0:
        return []
    per_spec_values: dict[str, list[float]] = {}
    for spec in specs:
        bins = list(range(samples))
        rng.shuffle(bins)
        values: list[float] = []
        for bin_idx in bins:
            lower = float(bin_idx) / float(samples)
            upper = float(bin_idx + 1) / float(samples)
            unit = lower + (upper - lower) * rng.random()
            val = spec.low + (spec.high - spec.low) * unit
            if spec.is_int:
                val = int(round(val))
            values.append(val)
        per_spec_values[spec.name] = values
    output: list[dict[str, Any]] = []
    for idx in range(samples):
        row: dict[str, Any] = {}
        for spec in specs:
            row[spec.name] = per_spec_values[spec.name][idx]
        output.append(_normalize_policy_kwargs(row))
    return output


def _normalize_policy_kwargs(policy_kwargs: dict[str, Any]) -> dict[str, Any]:
    merged = _policy_to_dict(BubbleCvPolicy())
    merged.update(policy_kwargs)
    if float(merged["max_instance_area"]) < float(merged["min_instance_area"]):
        merged["max_instance_area"] = float(merged["min_instance_area"]) + 100.0
    merged["max_hough_circles"] = int(round(float(merged["max_hough_circles"])))
    merged["max_candidates_per_image"] = int(round(float(merged["max_candidates_per_image"])))
    return merged


def _policy_to_dict(policy: BubbleCvPolicy) -> dict[str, Any]:
    return {
        "min_contour_area": policy.min_contour_area,
        "min_instance_area": policy.min_instance_area,
        "max_instance_area": policy.max_instance_area,
        "min_circularity": policy.min_circularity,
        "max_aspect_ratio": policy.max_aspect_ratio,
        "max_candidates_per_image": policy.max_candidates_per_image,
        "center_distance_ratio": policy.center_distance_ratio,
        "nms_iou_threshold": policy.nms_iou_threshold,
        "polygon_points": policy.polygon_points,
        "roi_bottom_ratio": policy.roi_bottom_ratio,
        "use_hough": policy.use_hough,
        "hough_dp": policy.hough_dp,
        "hough_param1": policy.hough_param1,
        "hough_param2": policy.hough_param2,
        "hough_min_dist_factor": policy.hough_min_dist_factor,
        "max_hough_circles": policy.max_hough_circles,
        "pre_dedupe_limit_factor": policy.pre_dedupe_limit_factor,
        "background_diff_threshold": policy.background_diff_threshold,
    }


def _score_rows(*, rows: list[FrameEval], empty_frame_id: int, dense_frame_id: int) -> float:
    empty = _find_frame(rows, empty_frame_id)
    dense = _find_frame(rows, dense_frame_id)
    if empty is None or dense is None:
        raise ValueError("score frame id not found in target frames")
    # 强惩罚空杯误检，再考虑密集帧召回与重复压制。
    score = 0.0
    score -= float(empty.kept_count) * 1000.0
    score += float(dense.kept_count) * 8.0
    score -= float(dense.deduped_nms_count) * 0.5
    score -= float(dense.truncated_count) * 30.0
    return score


def _find_frame(rows: list[FrameEval], frame_id: int) -> FrameEval | None:
    for row in rows:
        if row.original_frame_id == frame_id:
            return row
    return None


def _render_overlay(cv2, np, image, result, title: str):  # noqa: ANN001
    canvas = image.copy()
    for idx, candidate in enumerate(result.candidates):
        x, y, w, h = candidate.bbox_xywh
        x1 = int(round(float(x)))
        y1 = int(round(float(y)))
        x2 = int(round(float(x + w)))
        y2 = int(round(float(y + h)))
        color = _color_by_index(idx)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    cv2.putText(canvas, f"{title} kept={len(result.candidates)}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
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


def _resolve_target_frames(images: list[dict[str, Any]], target_ids: list[int]) -> dict[int, dict[str, Any]]:
    by_original_frame_id: dict[int, dict[str, Any]] = {}
    for row in images:
        original_frame_id = row.get("original_frame_id")
        if isinstance(original_frame_id, int) and original_frame_id not in by_original_frame_id:
            by_original_frame_id[original_frame_id] = row
    output: dict[int, dict[str, Any]] = {}
    missing: list[int] = []
    for frame_id in target_ids:
        row = by_original_frame_id.get(frame_id)
        if row is None:
            missing.append(frame_id)
        else:
            output[frame_id] = row
    if missing:
        raise ValueError(f"target original_frame_id not found in annotations.coco.json: {missing}")
    return output


def _write_csv(path: Path, *, metrics: list[dict[str, Any]], target_frame_ids: list[int]) -> None:
    fields = [
        "run_index",
        "score",
        "hough_param2",
        "hough_min_dist_factor",
        "center_distance_ratio",
        "nms_iou_threshold",
        "max_hough_circles",
        "max_candidates_per_image",
        "min_instance_area",
        "max_instance_area",
    ]
    for frame_id in target_frame_ids:
        fields.extend(
            [
                f"frame_{frame_id}_kept_count",
                f"frame_{frame_id}_candidate_count",
                f"frame_{frame_id}_deduped_nms_count",
                f"frame_{frame_id}_truncated_count",
                f"frame_{frame_id}_kept_area_mean",
            ]
        )
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for item in metrics:
            row: dict[str, Any] = {
                "run_index": item["run_index"],
                "score": item["score"],
            }
            policy = item["policy"]
            for key in (
                "hough_param2",
                "hough_min_dist_factor",
                "center_distance_ratio",
                "nms_iou_threshold",
                "max_hough_circles",
                "max_candidates_per_image",
                "min_instance_area",
                "max_instance_area",
            ):
                row[key] = policy[key]
            frames = item["frames"]
            for frame_id in target_frame_ids:
                frame = frames[frame_id]
                row[f"frame_{frame_id}_kept_count"] = frame["kept_count"]
                row[f"frame_{frame_id}_candidate_count"] = frame["candidate_count"]
                row[f"frame_{frame_id}_deduped_nms_count"] = frame["deduped_nms_count"]
                row[f"frame_{frame_id}_truncated_count"] = frame["truncated_count"]
                row[f"frame_{frame_id}_kept_area_mean"] = frame["kept_area_mean"]
            writer.writerow(row)


def _write_markdown_ranking(path: Path, *, round_idx: int, metrics: list[dict[str, Any]], top_k: int) -> None:
    lines = [f"# Round {round_idx} 排名", "", "|rank|run|score|030_kept|960_kept|hough_param2|max_hough_circles|", "|---:|---:|---:|---:|---:|---:|---:|"]
    for rank, item in enumerate(metrics[:top_k], start=1):
        frames = item["frames"]
        frame_30 = frames.get(30, {}).get("kept_count", "-")
        frame_960 = frames.get(960, {}).get("kept_count", "-")
        policy = item["policy"]
        lines.append(
            f"|{rank}|{item['run_index']}|{item['score']:.2f}|{frame_30}|{frame_960}|{policy['hough_param2']:.2f}|{policy['max_hough_circles']}|"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _cv2_and_np():
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"opencv/numpy import failed: {exc!r}") from exc
    return cv2, np


if __name__ == "__main__":
    raise SystemExit(main())
