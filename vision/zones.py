from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


ZONE_COLORS: dict[str, tuple[int, int, int]] = {
    "porch": (80, 200, 120),
    "door": (40, 120, 220),
    "package": (0, 180, 240),
}


@dataclass
class Zone:
    name: str
    vertices: list[tuple[float, float]]
    color: tuple[int, int, int]

    def to_pixels(self, frame_shape: tuple[int, ...]) -> np.ndarray:
        height, width = frame_shape[:2]
        points = [(int(x * width), int(y * height)) for x, y in self.vertices]
        return np.array(points, dtype=np.int32)

    def contains(self, bbox_center: tuple[int, int], frame_shape: tuple[int, ...]) -> bool:
        polygon = self.to_pixels(frame_shape)
        return cv2.pointPolygonTest(polygon, bbox_center, False) >= 0


class ZoneManager:
    def __init__(self, zones: dict[str, Zone]) -> None:
        self.zones = zones

    @classmethod
    def from_config(cls, zones_config: dict[str, list[list[float]]]) -> "ZoneManager":
        zones: dict[str, Zone] = {}
        for zone_name, vertices in zones_config.items():
            zones[zone_name] = Zone(
                name=zone_name,
                vertices=[(float(x), float(y)) for x, y in vertices],
                color=ZONE_COLORS.get(zone_name, (200, 200, 200)),
            )
        return cls(zones)

    def zone_for_point(
        self,
        point: tuple[int, int],
        frame_shape: tuple[int, ...],
    ) -> Optional[str]:
        for zone in self.zones.values():
            if zone.contains(point, frame_shape):
                return zone.name
        return None

    def draw_zones(self, frame: np.ndarray) -> np.ndarray:
        overlay = frame.copy()
        for zone in self.zones.values():
            polygon = zone.to_pixels(frame.shape)
            cv2.fillPoly(overlay, [polygon], zone.color)
            cv2.polylines(frame, [polygon], isClosed=True, color=zone.color, thickness=2)
            label_pos = tuple(polygon[0])
            cv2.putText(
                frame,
                zone.name,
                (label_pos[0] + 6, label_pos[1] + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                zone.color,
                2,
                cv2.LINE_AA,
            )
        cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
        return frame
