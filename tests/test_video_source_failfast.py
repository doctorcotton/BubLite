from __future__ import annotations

import sys
from pathlib import Path

from src.core.errors import PipelineError
from src.io.video_file_source import VideoFileSource


class _FakeCapture:
    def __init__(self, path: str):
        self.path = path
        self.opened = True
        self.pos = 0.0
        self.frames = [object()]
        self.released = False

    def isOpened(self) -> bool:  # noqa: N802
        return self.opened

    def set(self, _key: int, value: float) -> bool:
        self.pos = value
        return True

    def read(self) -> tuple[bool, object | None]:
        if not self.frames:
            return (False, None)
        return (True, self.frames.pop(0))

    def get(self, key: int) -> float:
        if key == 0:
            return 1000.0
        if key == 5:
            return 30.0
        if key == 7:
            return 100.0
        if key == 3:
            return 1280.0
        if key == 4:
            return 720.0
        return self.pos

    def release(self) -> None:
        self.released = True


class _FakeCv2:
    CAP_PROP_POS_FRAMES = 1

    def VideoCapture(self, path: str) -> _FakeCapture:  # noqa: N802
        return _FakeCapture(path)


def test_video_source_open_requires_existing_file(tmp_path: Path) -> None:
    source = VideoFileSource(video_path=tmp_path / "missing.mp4", source_id="cam-1")
    try:
        source.open()
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.code.value == "EMPTY_INPUT"
        assert exc.ctx.stage == "video.open"


def test_video_source_read_failfast_on_end_of_stream(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "cv2", _FakeCv2())
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"fake")
    source = VideoFileSource(video_path=video_file, source_id="cam-1", max_frames=1)
    source.open()
    frame = source.read()
    assert frame.frame_id == 0
    try:
        source.read()
        assert False, "expected PipelineError"
    except PipelineError as exc:
        assert exc.code.value == "EMPTY_INPUT"
        assert exc.ctx.stage == "video.read"
        assert exc.ctx.frame_id == 1
    source.close()

