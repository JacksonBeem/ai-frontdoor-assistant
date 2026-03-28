from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol


CooldownKey = tuple[str, Optional[int]]


class TrackLike(Protocol):
    track_id: int
    class_name: str
    current_zone: Optional[str]
    entered_at: float


@dataclass
class Event:
    event_type: str
    timestamp: float
    details: dict[str, Any] = field(default_factory=dict)


def _on_cooldown(
    cooldowns: dict[CooldownKey, float],
    event_type: str,
    track_id: Optional[int],
    now_monotonic: float,
    cooldown_seconds: float,
) -> bool:
    last_fired = cooldowns.get((event_type, track_id))
    if last_fired is None:
        return False
    return (now_monotonic - last_fired) < cooldown_seconds


def _mark_cooldown(
    cooldowns: dict[CooldownKey, float],
    event_type: str,
    track_id: Optional[int],
    now_monotonic: float,
) -> None:
    cooldowns[(event_type, track_id)] = now_monotonic


def classify_visitor_detected(
    tracks: list[TrackLike],
    now_monotonic: float,
    detect_seconds: float,
    cooldown_seconds: float,
    cooldowns: dict[CooldownKey, float],
    package_present: bool,
) -> Optional[Event]:
    for track in tracks:
        if track.class_name != "person":
            continue
        if track.current_zone != "porch":
            continue
        duration = now_monotonic - track.entered_at
        if duration < detect_seconds:
            continue
        if _on_cooldown(cooldowns, "visitor_detected", track.track_id, now_monotonic, cooldown_seconds):
            continue
        _mark_cooldown(cooldowns, "visitor_detected", track.track_id, now_monotonic)
        return Event(
            event_type="visitor_detected",
            timestamp=time.time(),
            details={
                "track_id": track.track_id,
                "duration_seconds": round(duration, 2),
                "package_present": package_present,
            },
        )
    return None


def classify_package_delivered(
    package_appeared: bool,
    person_recent_porch_time: Optional[float],
    person_recent_window_seconds: float,
    person_currently_in_porch: bool,
    now_monotonic: float,
    cooldown_seconds: float,
    cooldowns: dict[CooldownKey, float],
    package_present: bool,
    package_location: Optional[tuple[int, int]],
) -> Optional[Event]:
    if not package_appeared:
        return None
    if person_recent_porch_time is None:
        return None
    if person_currently_in_porch:
        return None
    if (now_monotonic - person_recent_porch_time) > person_recent_window_seconds:
        return None
    if _on_cooldown(cooldowns, "package_delivered", None, now_monotonic, cooldown_seconds):
        return None

    _mark_cooldown(cooldowns, "package_delivered", None, now_monotonic)
    return Event(
        event_type="package_delivered",
        timestamp=time.time(),
        details={
            "track_id": None,
            "duration_seconds": None,
            "package_present": package_present,
            "package_location": package_location,
        },
    )


def classify_visitor_lingering(
    tracks: list[TrackLike],
    now_monotonic: float,
    linger_seconds: float,
    cooldown_seconds: float,
    cooldowns: dict[CooldownKey, float],
    package_present: bool,
) -> Optional[Event]:
    for track in tracks:
        if track.class_name != "person":
            continue
        if track.current_zone != "porch":
            continue
        duration = now_monotonic - track.entered_at
        if duration < linger_seconds:
            continue
        if _on_cooldown(cooldowns, "visitor_lingering", track.track_id, now_monotonic, cooldown_seconds):
            continue
        _mark_cooldown(cooldowns, "visitor_lingering", track.track_id, now_monotonic)
        return Event(
            event_type="visitor_lingering",
            timestamp=time.time(),
            details={
                "track_id": track.track_id,
                "duration_seconds": round(duration, 2),
                "package_present": package_present,
            },
        )
    return None


def classify_package_removed(
    package_present: bool,
    package_missing_since: Optional[float],
    now_monotonic: float,
    package_removed_seconds: float,
    cooldown_seconds: float,
    cooldowns: dict[CooldownKey, float],
) -> Optional[Event]:
    if not package_present:
        return None
    if package_missing_since is None:
        return None
    if (now_monotonic - package_missing_since) < package_removed_seconds:
        return None
    if _on_cooldown(cooldowns, "package_removed", None, now_monotonic, cooldown_seconds):
        return None

    _mark_cooldown(cooldowns, "package_removed", None, now_monotonic)
    return Event(
        event_type="package_removed",
        timestamp=time.time(),
        details={
            "track_id": None,
            "duration_seconds": round(now_monotonic - package_missing_since, 2),
            "package_present": False,
        },
    )
