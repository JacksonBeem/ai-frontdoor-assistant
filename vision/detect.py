from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO


CLASS_ALIASES: dict[str, str] = {
    "package": "box",
    "parcel": "box",
    "carton": "box",
}


@dataclass
class Detection:
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]
    track_id: Optional[int]


class Detector:
    """Ultralytics YOLO wrapper with class filtering + built-in tracking."""

    def __init__(
        self,
        model_name: str,
        confidence_threshold: float,
        target_classes: list[str],
        device: str = "cuda",
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.logger = logger or logging.getLogger(__name__)
        self.model_name = model_name
        self.model = YOLO(model_name)
        self.confidence_threshold = confidence_threshold
        self.target_classes = set(target_classes)
        self.target_classes.add("box")
        self.device = device
        self._class_ids = self._resolve_class_ids()

    def _resolve_class_ids(self) -> Optional[list[int]]:
        names = self.model.names
        class_ids = [class_id for class_id, name in names.items() if name in self.target_classes]
        return class_ids or None

    @staticmethod
    def _normalize_class_name(class_name: str) -> str:
        return CLASS_ALIASES.get(class_name, class_name)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.track(
            source=frame,
            conf=self.confidence_threshold,
            persist=True,
            verbose=False,
            device=self.device,
            classes=self._class_ids,
            tracker="botsort.yaml",
        )
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        xyxy = boxes.xyxy.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        track_ids: list[Optional[int]]
        if boxes.id is None:
            track_ids = [None] * len(xyxy)
        else:
            track_ids = [int(track_id) for track_id in boxes.id.int().cpu().tolist()]

        detections: list[Detection] = []
        for bbox, confidence, class_id, track_id in zip(xyxy, confs, class_ids, track_ids):
            raw_name = result.names.get(class_id, str(class_id))
            class_name = self._normalize_class_name(raw_name)
            if class_name not in self.target_classes:
                continue

            x1, y1, x2, y2 = [int(value) for value in bbox]
            detections.append(
                Detection(
                    class_name=class_name,
                    confidence=float(confidence),
                    bbox=(x1, y1, x2, y2),
                    track_id=track_id,
                )
            )

        return detections
