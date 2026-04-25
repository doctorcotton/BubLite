from src.core.errors import PipelineError
from src.train.benchmark_trainers import BenchmarkResult, score_candidates
from src.train.select_best_model import select_best_model


def test_select_best_model() -> None:
    results = [
        BenchmarkResult("model-a", mae_count=2.0, rmse_count=3.0, fps=22.0),
        BenchmarkResult("model-b", mae_count=1.8, rmse_count=2.2, fps=18.0),
    ]
    best = select_best_model(results, max_mae=3.0, min_fps=15.0)
    assert best.model_name in {"model-a", "model-b"}
    ranked = score_candidates(results)
    assert ranked[0][0] in {"model-a", "model-b"}


def test_select_best_model_raises_when_no_feasible() -> None:
    results = [BenchmarkResult("model-a", mae_count=4.0, rmse_count=5.0, fps=10.0)]
    try:
        select_best_model(results, max_mae=2.0, min_fps=20.0)
        assert False, "expected PipelineError"
    except PipelineError:
        assert True


def test_select_best_model_enforces_yolo_quality_metrics() -> None:
    results = [
        BenchmarkResult("yolo-good", mae_count=1.0, rmse_count=1.5, fps=25.0, mask_iou=0.82, duplicate_rate=0.03, diameter_mae_mm=0.2, size_distribution_distance=0.1),
        BenchmarkResult("yolo-fast-bad-mask", mae_count=0.8, rmse_count=1.2, fps=40.0, mask_iou=0.4, duplicate_rate=0.03, diameter_mae_mm=0.2, size_distribution_distance=0.1),
    ]
    best = select_best_model(
        results,
        max_mae=2.0,
        min_fps=20.0,
        min_mask_iou=0.75,
        max_duplicate_rate=0.05,
        max_diameter_mae_mm=0.3,
        max_size_distribution_distance=0.2,
    )
    assert best.model_name == "yolo-good"
