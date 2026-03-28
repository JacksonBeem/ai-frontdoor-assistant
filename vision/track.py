from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from vision.detect import Detection
from vision.zones import ZoneManager


@dataclass
class TrackedObject:
    track_id: int
    class_name: str
    first_seen: float
    last_seen: float
    current_zone: Optional[str]
    zone_entered_at: float
    missing_frames: int = 0
    zone_history: list[str] = field(default_factory=list)


class TrackManager:
    """Maintains lightweight per-track context for debugging/logging."""

    def __init__(self, max_absent_frames: int) -> None:
        self.max_absent_frames = max_absent_frames
        self.active_tracks: dict[int, TrackedObject] = {}

    @staticmethod
    def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def update(
        self,
        detections: list[Detection],
        zone_manager: ZoneManager,
        frame_shape: tuple[int, ...],
        now_monotonic: Optional[float] = None,
    ) -> dict[int, TrackedObject]:
        now = now_monotonic or time.monotonic()
        seen_ids: set[int] = set()

        for detection in detections:
            if detection.track_id is None:
                continue
            seen_ids.add(detection.track_id)
            center = self._bbox_center(detection.bbox)
            zone_name = zone_manager.zone_for_point(center, frame_shape)

            tracked = self.active_tracks.get(detection.track_id)
            if tracked is None:
                history = [zone_name] if zone_name else []
                self.active_tracks[detection.track_id] = TrackedObject(
                    track_id=detection.track_id,
                    class_name=detection.class_name,
                    first_seen=now,
                    last_seen=now,
                    current_zone=zone_name,
                    zone_entered_at=now,
                    zone_history=history,
                )
                continue

            if tracked.current_zone != zone_name:
                tracked.current_zone = zone_name
                tracked.zone_entered_at = now
                if zone_name:
                    tracked.zone_history.append(zone_name)
            tracked.class_name = detection.class_name
            tracked.last_seen = now
            tracked.missing_frames = 0

        stale_ids: list[int] = []
        for track_id, tracked in self.active_tracks.items():
            if track_id in seen_ids:
                continue
            tracked.missing_frames += 1
            if tracked.missing_frames > self.max_absent_frames:
                stale_ids.append(track_id)

        for track_id in stale_ids:
            del self.active_tracks[track_id]

        return self.active_tracks

    def zone_summaries(self, now_monotonic: Optional[float] = None) -> list[str]:
        now = now_monotonic or time.monotonic()
        summaries: list[str] = []
        for tracked in self.active_tracks.values():
            if tracked.current_zone is None:
                continue
            duration = now - tracked.zone_entered_at
            summaries.append(
                f"Track #{tracked.track_id} ({tracked.class_name}) in {tracked.current_zone}_zone for {duration:.1f}s"
            )
        return summaries
