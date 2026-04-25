from __future__ import annotations

import sys
from pathlib import Path

from src.core.contracts import Frame
from src.core.errors import PipelineError
from src.infer.yolo_engine import YoloInferEngine


class _Scalar:
    def __init__(self, value: float):
        self._value = value

    def item(self) -> float:
        return self._value


class _Mask:
    def __init__(self, area: float):
        self._area = area

    def sum(self) -> _Scalar:
        return _Scalar(self._area)


class _ResultOk:
    def __init__(self):
        self.masks = type("Masks", (), {"data": [_Mask(20.0)]})
        self.boxes = type(
            "Boxes",
            (),
            {
                "xyxy": [[_Scalar(1.0), _Scalar(2.0), _Scalar(10.0), _Scalar(12.0)]],
                "conf": [_Scalar(0.9)],
            },
        )


class _ResultNoMask:
    def __init__(self):
        self.masks = None
        self.boxes = type(
            "Boxes",
            (),
            {
                "xyxy": [[_Scalar(1.0), _Scalar(2.0), _Scalar(10.0), _Scalar(12.0)]],
                "conf": [_Scalar(0.9)],
            },
        )


class _FakeYOLO:
    def __init__(self, _model_path: str):
        pass

    def predict(self, _image, conf: float, iou: float, verbose: bool):  # noqa: ANN001
        assert conf > 0
        assert iou > 0
        assert verbose is False
        return [_ResultOk()]


class _FakeYOLONoMask(_FakeYOLO):
    def predict(self, _image, conf: float, iou: float, verbose: bool):  # noqa: ANN001
        return [_ResultNoMask()]


def test_yolo_engine_parses_detection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", type("M", (), {"YOLO": _FakeYOLO}))
    model = tmp_path / "model.pt"
    model.write_bytes(b"fake")
    engine = YoloInferEngine(model_path=str(model))
    frame = Frame(frame_id=1, timestamp=1.0, source_id="cam-1", image=object())
    detections = engine.infer(frame)
    assert len(detections) == 1
    assert detections[0].mask_area_px == 20.0


def test_yolo_engine_failfast_when_mask_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "ultralytics", type("M", (), {"YOLO": _FakeYOLONoMask}))
    model = tmp_path / "model.pt"
    model.write_bytes(b"fake")
    engine = YoloInferEngine(model_path=str(model))
    frame = Frame(frame_id=2, timestamp=2.0, source_id="cam-1", image=object())
    try:
        engine.infer(frame)
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.code.value == "CONTRACT_VIOLATION"
        assert exc.ctx.stage == "infer.yolo.parse"
        assert exc.ctx.frame_id == 2

