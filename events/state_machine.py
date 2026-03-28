from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Optional

from events.rules import (
    CooldownKey,
    Event,
    classify_package_delivered,
    classify_package_removed,
    classify_visitor_detected,
    classify_visitor_lingering,
)
from vision.detect import Detection
from vision.zones import Zone


PACKAGE_CLASSES = {"suitcase", "backpack", "handbag", "box"}


@dataclass
class TrackState:
    track_id: int
    class_name: str
    current_zone: Optional[str]
    entered_at: float
    last_seen: float
    consecutive_absent_frames: int


class PorchState:
    """Maintains track + package state and emits one event per update cycle."""

    def __init__(self, event_config: dict[str, Any]) -> None:
        self.event_config = event_config
        self.active_tracks: dict[int, TrackState] = {}
        self.package_present: bool = False
        self.package_location: Optional[tuple[int, int]] = None
        self.last_event: Optional[Event] = None
        self.last_event_time: float = 0.0
        self.cooldowns: dict[CooldownKey, float] = {}

        self._last_person_porch_seen: Optional[float] = None
        self._package_detected_frames: int = 0
        self._package_missing_since: Optional[float] = None
        self._package_delivery_candidate_since: Optional[float] = None

    @staticmethod
    def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @staticmethod
    def _find_zone_name(
        center: tuple[int, int],
        zones: dict[str, Zone],
        frame_shape: tuple[int, ...],
    ) -> Optional[str]:
        for zone in zones.values():
            if zone.contains(center, frame_shape):
                return zone.name
        return None

    def _record_event(self, event: Event) -> Event:
        self.last_event = event
        self.last_event_time = event.timestamp
        return event

    def update(
        self,
        detections: list[Detection],
        zones: dict[str, Zone],
        frame_shape: tuple[int, ...],
    ) -> Optional[Event]:
        now_monotonic = time.monotonic()
        seen_track_ids: set[int] = set()

        for detection in detections:
            if detection.track_id is None:
                continue

            center = self._bbox_center(detection.bbox)
            zone_name = self._find_zone_name(center, zones, frame_shape)
            seen_track_ids.add(detection.track_id)

            existing = self.active_tracks.get(detection.track_id)
            if existing is None:
                self.active_tracks[detection.track_id] = TrackState(
                    track_id=detection.track_id,
                    class_name=detection.class_name,
                    current_zone=zone_name,
                    entered_at=now_monotonic,
                    last_seen=now_monotonic,
                    consecutive_absent_frames=0,
                )
                continue

            if existing.current_zone != zone_name:
                existing.current_zone = zone_name
                existing.entered_at = now_monotonic
            existing.class_name = detection.class_name
            existing.last_seen = now_monotonic
            existing.consecutive_absent_frames = 0

        max_absent_frames = int(self.event_config["track_max_absent_frames"])
        stale_track_ids: list[int] = []
        for track_id, track in self.active_tracks.items():
            if track_id in seen_track_ids:
                continue
            track.consecutive_absent_frames += 1
            if track.consecutive_absent_frames > max_absent_frames:
                stale_track_ids.append(track_id)
        for track_id in stale_track_ids:
            del self.active_tracks[track_id]

        person_in_porch = any(
            track.class_name == "person" and track.current_zone == "porch" for track in self.active_tracks.values()
        )
        if person_in_porch:
            self._last_person_porch_seen = now_monotonic

        package_visible_now = False
        package_center_now: Optional[tuple[int, int]] = None
        for detection in detections:
            if detection.class_name not in PACKAGE_CLASSES:
                continue
            center = self._bbox_center(detection.bbox)
            zone_name = self._find_zone_name(center, zones, frame_shape)
            if zone_name == "package":
                package_visible_now = True
                package_center_now = center
                break

        if package_visible_now:
            self._package_detected_frames += 1
            self._package_missing_since = None
            self.package_location = package_center_now
        else:
            self._package_detected_frames = 0
            if self.package_present and self._package_missing_since is None:
                self._package_missing_since = now_monotonic

        package_confirm_frames = int(self.event_config["package_confirm_frames"])
        package_appeared = False
        if not self.package_present and self._package_detected_frames >= package_confirm_frames:
            self.package_present = True
            package_appeared = True
            self._package_delivery_candidate_since = now_monotonic

        track_states = list(self.active_tracks.values())

        event = classify_visitor_detected(
            tracks=track_states,
            now_monotonic=now_monotonic,
            detect_seconds=float(self.event_config["visitor_detect_seconds"]),
            cooldown_seconds=float(self.event_config["cooldown_seconds"]),
            cooldowns=self.cooldowns,
            package_present=self.package_present,
        )
        if event is not None:
            return self._record_event(event)

        event = classify_package_delivered(
            package_appeared=(package_appeared or self._package_delivery_candidate_since is not None),
            person_recent_porch_time=self._last_person_porch_seen,
            person_recent_window_seconds=float(self.event_config["package_recent_person_seconds"]),
            person_currently_in_porch=person_in_porch,
            now_monotonic=now_monotonic,
            cooldown_seconds=float(self.event_config["cooldown_seconds"]),
            cooldowns=self.cooldowns,
            package_present=self.package_present,
            package_location=self.package_location,
        )
        if event is not None:
            self._package_delivery_candidate_since = None
            return self._record_event(event)
        if self._package_delivery_candidate_since is not None:
            person_recent_window = float(self.event_config["package_recent_person_seconds"])
            person_recent = (
                self._last_person_porch_seen is not None
                and (now_monotonic - self._last_person_porch_seen) <= person_recent_window
            )
            if (not person_recent) or (not self.package_present):
                self._package_delivery_candidate_since = None

        event = classify_visitor_lingering(
            tracks=track_states,
            now_monotonic=now_monotonic,
            linger_seconds=float(self.event_config["visitor_linger_seconds"]),
            cooldown_seconds=float(self.event_config["visitor_lingering_cooldown_seconds"]),
            cooldowns=self.cooldowns,
            package_present=self.package_present,
        )
        if event is not None:
            return self._record_event(event)

        event = classify_package_removed(
            package_present=self.package_present,
            package_missing_since=self._package_missing_since,
            now_monotonic=now_monotonic,
            package_removed_seconds=float(self.event_config["package_removed_seconds"]),
            cooldown_seconds=float(self.event_config["cooldown_seconds"]),
            cooldowns=self.cooldowns,
        )
        if event is not None:
            self.package_present = False
            self.package_location = None
            self._package_detected_frames = 0
            self._package_missing_since = None
            self._package_delivery_candidate_since = None
            return self._record_event(event)

        return None
