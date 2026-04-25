from src.eval.eval_count_metrics import mask_iou, size_distribution_distance


def test_mask_iou_and_size_distribution_distance() -> None:
    assert mask_iou([[True, False], [True, True]], [[True, True], [False, True]]) == 0.5
    assert size_distribution_distance([1, 3], [2, 2]) == 0.25
