from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from src.core.contracts import Frame
from src.core.errors import PipelineError
from src.infer.sam2_engine import Sam2VideoInferEngine


def _build_engine(tmp_path: Path) -> Sam2VideoInferEngine:
    video = tmp_path / "video.mp4"
    cfg = tmp_path / "sam2.1_hiera_l.yaml"
    ckpt = tmp_path / "sam2.1_hiera_large.pt"
    video.write_bytes(b"fake-video")
    cfg.write_text("fake-cfg", encoding="utf-8")
    ckpt.write_bytes(b"fake-ckpt")
    return Sam2VideoInferEngine(
        video_path=video,
        model_cfg_path=cfg,
        checkpoint_path=ckpt,
        prompt_points=[(10.0, 12.0)],
        prompt_labels=[1],
    )


def test_sam2_engine_failfast_when_checkpoint_missing(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    cfg = tmp_path / "sam2.1_hiera_l.yaml"
    video.write_bytes(b"fake-video")
    cfg.write_text("fake-cfg", encoding="utf-8")
    engine = Sam2VideoInferEngine(
        video_path=video,
        model_cfg_path=cfg,
        checkpoint_path=tmp_path / "missing.pt",
        prompt_points=[(10.0, 12.0)],
        prompt_labels=[1],
    )
    frame = Frame(frame_id=0, timestamp=0.0, source_id="cam-1", image=object())
    try:
        engine.infer(frame)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "infer.sam2.init"
        assert "checkpoint file not found" in exc.ctx.message


def test_sam2_engine_failfast_when_cuda_unavailable(tmp_path: Path, monkeypatch) -> None:
    engine = _build_engine(tmp_path)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return False

    class _FakeTorch:
        __version__ = "2.3.1"
        cuda = _FakeCuda()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    frame = Frame(frame_id=0, timestamp=0.0, source_id="cam-1", image=object())
    try:
        engine.infer(frame)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "infer.sam2.init"
        assert "cuda is unavailable" in exc.ctx.message


def test_sam2_engine_failfast_when_prompt_mismatch(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    cfg = tmp_path / "sam2.1_hiera_l.yaml"
    ckpt = tmp_path / "sam2.1_hiera_large.pt"
    video.write_bytes(b"fake-video")
    cfg.write_text("fake-cfg", encoding="utf-8")
    ckpt.write_bytes(b"fake-ckpt")
    engine = Sam2VideoInferEngine(
        video_path=video,
        model_cfg_path=cfg,
        checkpoint_path=ckpt,
        prompt_points=[(10.0, 12.0)],
        prompt_labels=[1, 1],
    )
    frame = Frame(frame_id=0, timestamp=0.0, source_id="cam-1", image=object())
    try:
        engine.infer(frame)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "infer.sam2.init"
        assert "length mismatch" in exc.ctx.message


def test_sam2_engine_parses_propagated_masks(tmp_path: Path, monkeypatch) -> None:
    engine = _build_engine(tmp_path)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class _FakeTorch:
        __version__ = "2.3.1"
        cuda = _FakeCuda()

    class _FakePredictor:
        def __init__(self, _model) -> None:
            self._iter = iter([(0, [1], [np.array([[0, 1], [1, 1]], dtype=np.uint8)])])

        def init_state(self, video_path: str) -> dict:
            assert video_path
            return {"ok": True}

        def add_new_points(self, _state, frame_idx: int, obj_id: int, points, labels) -> None:  # noqa: ANN001
            assert frame_idx == 0
            assert obj_id == 1
            assert points.shape == (1, 2)
            assert labels.shape == (1,)

        def propagate_in_video(self, _state):  # noqa: ANN001
            return self._iter

    class _FakeBuildSam:
        def __call__(self, cfg: str, ckpt: str, device: str) -> object:
            assert cfg.endswith(".yaml")
            assert ckpt.endswith(".pt")
            assert device == "cuda"
            return object()

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", type("M", (), {"build_sam2": _FakeBuildSam()}))
    monkeypatch.setitem(sys.modules, "sam2.sam2_video_predictor", type("M", (), {"SAM2VideoPredictor": _FakePredictor}))

    frame = Frame(frame_id=0, timestamp=0.0, source_id="cam-1", image=object())
    detections = engine.infer(frame)
    assert len(detections) == 1
    assert detections[0].mask_area_px > 0


def test_sam2_engine_thresholds_logits_and_squeezes_channel(tmp_path: Path, monkeypatch) -> None:
    engine = _build_engine(tmp_path)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class _FakeTorch:
        __version__ = "2.3.1"
        cuda = _FakeCuda()

    class _FakePredictor:
        def __init__(self, _model) -> None:
            logits = np.array([[[-0.5, 0.2], [1.0, -0.1]]], dtype=np.float32)
            self._iter = iter([(0, [1], [logits])])

        def init_state(self, video_path: str) -> dict:
            assert video_path
            return {}

        def add_new_points(self, _state, frame_idx: int, obj_id: int, points, labels) -> None:  # noqa: ANN001
            assert frame_idx == 0
            assert obj_id == 1
            assert points.shape == (1, 2)
            assert labels.shape == (1,)

        def propagate_in_video(self, _state):  # noqa: ANN001
            return self._iter

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", type("M", (), {"build_sam2": lambda *args, **kwargs: object()}))
    monkeypatch.setitem(sys.modules, "sam2.sam2_video_predictor", type("M", (), {"SAM2VideoPredictor": _FakePredictor}))

    frame = Frame(frame_id=0, timestamp=0.0, source_id="cam-1", image=object())
    detections = engine.infer(frame)
    assert detections[0].mask_area_px == 2.0
    assert detections[0].bbox_xyxy == (0.0, 0.0, 1.0, 1.0)


def test_sam2_engine_failfast_on_frame_mismatch(tmp_path: Path, monkeypatch) -> None:
    engine = _build_engine(tmp_path)

    class _FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

    class _FakeTorch:
        __version__ = "2.3.1"
        cuda = _FakeCuda()

    class _FakePredictor:
        def __init__(self, _model) -> None:
            self._iter = iter([(1, [1], [np.array([[1]], dtype=np.uint8)])])

        def init_state(self, video_path: str) -> dict:
            assert video_path
            return {}

        def add_new_points(self, _state, frame_idx: int, obj_id: int, points, labels) -> None:  # noqa: ANN001
            assert frame_idx == 0
            assert obj_id == 1
            assert points.shape == (1, 2)
            assert labels.shape == (1,)

        def propagate_in_video(self, _state):  # noqa: ANN001
            return self._iter

    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", type("M", (), {"build_sam2": lambda *args, **kwargs: object()}))
    monkeypatch.setitem(sys.modules, "sam2.sam2_video_predictor", type("M", (), {"SAM2VideoPredictor": _FakePredictor}))

    frame = Frame(frame_id=0, timestamp=0.0, source_id="cam-1", image=object())
    try:
        engine.infer(frame)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "infer.sam2.predict"
        assert "frame mismatch" in exc.ctx.message
