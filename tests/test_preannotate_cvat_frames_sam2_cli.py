import sys
from pathlib import Path

from src.core.errors import PipelineError
from scripts import preannotate_cvat_frames_sam2 as cli


def test_cli_failfast_when_model_path_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("SAM2_MODEL_CFG_PATH", raising=False)
    monkeypatch.delenv("SAM2_CHECKPOINT_PATH", raising=False)
    monkeypatch.setattr(sys, "argv", ["preannotate_cvat_frames_sam2.py", str(tmp_path)])

    try:
        cli.main()
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "data.sam2_preannotate.init"
        assert "SAM2 path not found" in exc.ctx.message


def test_cli_parses_args_and_runs_preannotate(tmp_path: Path, monkeypatch) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    cfg = tmp_path / "sam2.yaml"
    ckpt = tmp_path / "sam2.pt"
    cfg.write_text("x", encoding="utf-8")
    ckpt.write_bytes(b"x")
    monkeypatch.setenv("SAM2_MODEL_CFG_PATH", str(cfg))
    monkeypatch.setenv("SAM2_CHECKPOINT_PATH", str(ckpt))

    called: dict[str, object] = {}

    class _FakeReport:
        def to_dict(self) -> dict[str, object]:
            return {"image_count": 1, "annotation_count": 1}

    def _fake_preannotate(dataset_dir, model_cfg_path, checkpoint_path, policy):
        called["dataset_dir"] = dataset_dir
        called["model_cfg_path"] = model_cfg_path
        called["checkpoint_path"] = checkpoint_path
        called["policy"] = policy
        return _FakeReport()

    monkeypatch.setattr(cli, "preannotate_cvat_frames_with_sam2", _fake_preannotate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preannotate_cvat_frames_sam2.py",
            str(dataset_dir),
            "--min-area",
            "20",
            "--max-area-ratio",
            "0.7",
            "--stability-threshold",
            "0.88",
            "--points-per-side",
            "24",
        ],
    )

    code = cli.main()
    assert code == 0
    assert called["dataset_dir"] == dataset_dir
    assert called["model_cfg_path"] == cfg
    assert called["checkpoint_path"] == ckpt
    policy = called["policy"]
    assert policy.min_area == 20
    assert policy.max_area_ratio == 0.7
    assert policy.stability_threshold == 0.88
    assert policy.points_per_side == 24
