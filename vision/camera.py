from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np


CameraSource = Union[int, str]


class CameraStream:
    """Simple OpenCV capture wrapper with frame skipping and resizing."""

    def __init__(
        self,
        source: CameraSource,
        resolution: tuple[int, int],
        frame_skip: int = 3,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.source = self._normalize_source(source)
        self.resolution = resolution
        self.frame_skip = max(1, frame_skip)
        self._frame_counter = 0
        self.capture = cv2.VideoCapture(self.source)

        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open camera/video source: {self.source}")

    @staticmethod
    def _normalize_source(source: CameraSource) -> CameraSource:
        if isinstance(source, int):
            return source
        source_str = str(source)
        if source_str.isdigit():
            return int(source_str)
        return str(Path(source_str))

    def get_frame(self) -> Optional[np.ndarray]:
        """Return every Nth frame after resizing, or None when stream ends."""
        while True:
            success, frame = self.capture.read()
            if not success:
                return None

            self._frame_counter += 1
            if self._frame_counter % self.frame_skip != 0:
                continue

            resized = cv2.resize(frame, self.resolution)
            return resized

    def close(self) -> None:
        if self.capture and self.capture.isOpened():
            self.capture.release()

    def __enter__(self) -> "CameraStream":
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()
