from pathlib import Path
import sys

import numpy as np

from src.core.errors import PipelineError
from src.data.video_annotation_package import FrameSamplingPolicy, prepare_cvat_video_annotation_package


class _FakeCapture:
    def __init__(self, _path: str):
        self.opened = True
        self.pos = 0
        self.frames = [
            np.zeros((8, 10, 3), dtype=np.uint8),
            np.ones((8, 10, 3), dtype=np.uint8),
            np.ones((8, 10, 3), dtype=np.uint8) * 2,
            np.ones((8, 10, 3), dtype=np.uint8) * 3,
        ]
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self.opened

    def set(self, _key: int, value: float) -> bool:
        self.pos = int(value)
        self.frames = self.frames[self.pos :]
        return True

    def read(self):
        if not self.frames:
            return False, None
        frame = self.frames.pop(0)
        self.pos += 1
        return True, frame

    def get(self, key: int) -> float:
        if key == _FakeCv2.CAP_PROP_FPS:
            return 20.0
        if key == _FakeCv2.CAP_PROP_FRAME_COUNT:
            return 4.0
        return 0.0

    def release(self) -> None:
        self.released = True


class _FakeCv2:
    CAP_PROP_FPS = 5
    CAP_PROP_FRAME_COUNT = 7
    CAP_PROP_POS_FRAMES = 1
    IMWRITE_JPEG_QUALITY = 1

    def VideoCapture(self, path: str) -> _FakeCapture:  # noqa: N802
        return _FakeCapture(path)

    def imwrite(self, path: str, _image, _params) -> bool:
        Path(path).write_bytes(b"jpg")
        return True


def test_prepare_cvat_video_annotation_package_extracts_frames_and_coco(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2())
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake")

    package = prepare_cvat_video_annotation_package(
        video,
        tmp_path / "out",
        FrameSamplingPolicy(every_n_frames=2, max_frames=2),
        source_id="cam-1",
    )

    assert len(package.extracted_frames) == 2
    assert package.extracted_frames[0].original_frame_id == 0
    assert package.extracted_frames[1].original_frame_id == 2
    assert (tmp_path / "out" / "images" / "sample_frame_000000.jpg").exists()
    coco = (tmp_path / "out" / "annotations.coco.json").read_text(encoding="utf-8")
    assert '"name": "bubble"' in coco
    assert '"annotations": []' in coco
    assert (tmp_path / "out" / "manifest.json").exists()


def test_prepare_cvat_video_annotation_package_requires_positive_sampling(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    video.write_bytes(b"fake")

    try:
        prepare_cvat_video_annotation_package(video, tmp_path / "out", FrameSamplingPolicy(every_n_frames=0))
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.ctx.stage == "data.video_annotation.prepare"
