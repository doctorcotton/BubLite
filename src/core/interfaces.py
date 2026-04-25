from __future__ import annotations

from abc import ABC, abstractmethod

from .contracts import Detection, Event, Frame, TrackState


class FrameSource(ABC):
    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def read(self) -> Frame: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def get_meta(self) -> dict: ...


class InferEngine(ABC):
    @abstractmethod
    def infer(self, frame: Frame) -> list[Detection]: ...


class Tracker(ABC):
    @abstractmethod
    def update(self, detections: list[Detection], frame: Frame) -> list[TrackState]: ...


class Publisher(ABC):
    @abstractmethod
    def publish(self, event: Event) -> None: ...
